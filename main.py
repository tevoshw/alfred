"""Sobe as threads do Alfred: microfone, VAD, Whisper, fluxo e LLM."""

import os
import queue
import sys
import threading
from pathlib import Path


def _register_cuda_dlls() -> None:
    """Coloca a cuBLAS 12 no caminho antes de o CTranslate2 carregar."""
    nvidia_root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    bins: list[str] = []
    for name in ("cublas", "cudnn", "cuda_nvrtc"):
        bin_dir = nvidia_root / name / "bin"
        if not bin_dir.is_dir():
            continue
        os.add_dll_directory(str(bin_dir))
        bins.append(str(bin_dir))
    if bins:
        os.environ["PATH"] = os.pathsep.join(bins) + os.pathsep + os.environ.get("PATH", "")


_register_cuda_dlls()

import numpy as np
import sounddevice as sd
import torch
from faster_whisper import WhisperModel
from silero_vad import load_silero_vad

from pywebrtc_audio import AudioProcessor

from banco import iniciar_banco
from fluxo import _load_env, flow_loop, idle_watch
from llm import llm_loop, resumo_idle_loop
from tts import ler_referencia, marcar_saida_externa, tts_loop
from vad import BLOCK_SAMPLES, SAMPLE_RATE, vad_loop
from whisper import whisper_device, whisper_loop


def main() -> None:
    _load_env(Path(__file__).with_name(".env"))
    iniciar_banco()

    # Define o device
    device = whisper_device()

    # Carrega o modelo do Whisper
    model = WhisperModel("large-v3-turbo", device=device, compute_type="int8")

    # Carrega o VAD
    vad = load_silero_vad(onnx=True)

    # Cria as filas
    block_queue: queue.Queue = queue.Queue()
    utterance_queue: queue.Queue = queue.Queue()

    # Cria as threads
    threading.Thread(target=vad_loop, args=(vad, block_queue, utterance_queue), daemon=True).start()
    threading.Thread(target=whisper_loop, args=(model, utterance_queue), daemon=True).start()
    printer = threading.Thread(target=flow_loop, daemon=True)
    printer.start()
    threading.Thread(target=llm_loop, daemon=True).start()
    threading.Thread(target=resumo_idle_loop, daemon=True).start()
    threading.Thread(target=idle_watch, daemon=True).start()

    marcar_saida_externa()
    aec = AudioProcessor(sample_rate=SAMPLE_RATE, echo_cancellation=True)

    def audio_callback(indata, outdata, frames, _time, _status) -> None:
        far = ler_referencia(frames)
        outdata[:, 0] = far
        near = np.ascontiguousarray(indata[:, 0], dtype=np.float32)
        clean = aec.process(near, far)
        block_queue.put(np.ascontiguousarray(clean, dtype=np.float32))

    stream = sd.Stream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=BLOCK_SAMPLES,
        callback=audio_callback,
    )
    stream.start()
    threading.Thread(target=tts_loop, daemon=True).start()
    print("Ouvindo. Fale; o texto entra na fila depois de 700 ms de silêncio. Ctrl+C para sair.", flush=True)
    try:
        printer.join()
    except KeyboardInterrupt:
        print(flush=True)
    finally:
        stream.stop()
        stream.close()
        block_queue.put(None)


if __name__ == "__main__":
    main()
