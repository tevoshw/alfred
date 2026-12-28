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
from filas import utterance_queue
from google_agenda import preparar_agenda
from fluxo import _load_env, flow_loop, idle_watch
from servidor import iniciar_servidor
from llm import llm_loop, resumo_idle_loop
from tts import ler_referencia, marcar_saida_externa, tts_loop
from vad import BLOCK_SAMPLES, SAMPLE_RATE, vad_loop
from whisper import whisper_device, whisper_loop

CAPTURE_RATE = 48_000
AEC_BLOCK = CAPTURE_RATE // 100  # 10 ms, quadro do AEC
DECIMACAO = CAPTURE_RATE // SAMPLE_RATE  # 48 kHz -> 16 kHz
BLOCO_48K = BLOCK_SAMPLES * DECIMACAO  # 32 ms a 48 kHz


def _fir_passa_baixa(taps: int = 63, corte_hz: float = 7200.0) -> np.ndarray:
    """FIR de janela para cortar acima da faixa do VAD antes de decimar."""
    n = np.arange(taps) - (taps - 1) / 2
    h = np.sinc(2 * corte_hz / CAPTURE_RATE * n) * np.hamming(taps)
    h /= h.sum()
    return h.astype(np.float32)


class Decimador3:
    """Passa-baixa e fica com uma amostra a cada três, de 48 kHz para 16 kHz."""

    def __init__(self) -> None:
        self._h = _fir_passa_baixa()
        self._estado = np.zeros(len(self._h) - 1, dtype=np.float32)

    def processar(self, bloco: np.ndarray) -> np.ndarray:
        x = np.concatenate([self._estado, bloco])
        y = np.convolve(x, self._h, mode="valid")
        self._estado = x[-(len(self._h) - 1) :]
        return y[::DECIMACAO].astype(np.float32)


def _atraso_stream_ms(stream: sd.Stream) -> int:
    """Atraso entre o alto-falante e o eco no microfone, em milissegundos."""
    latencia = stream.latency
    if isinstance(latencia, tuple):
        segundos = float(latencia[0]) + float(latencia[1])
    else:
        segundos = float(latencia)
    return max(int(round(segundos * 1000)), 0)


def _aec_loop(
    capture_queue: queue.Queue,
    block_queue: queue.Queue,
    delay_ms: int,
) -> None:
    """Cancela o eco em 48 kHz e entrega blocos de 32 ms a 16 kHz ao VAD."""
    aec = AudioProcessor(
        sample_rate=CAPTURE_RATE,
        echo_cancellation=True,
        noise_suppression=False,
        auto_gain_control=False,
        stream_delay_ms=delay_ms,
    )
    decimador = Decimador3()
    pendente = np.zeros(0, dtype=np.float32)
    while True:
        item = capture_queue.get()
        if item is None:
            block_queue.put(None)
            return
        near, far = item
        limpo = np.ascontiguousarray(aec.process(near, far), dtype=np.float32)
        pendente = np.concatenate([pendente, limpo])
        while pendente.size >= BLOCO_48K:
            bloco = pendente[:BLOCO_48K]
            pendente = pendente[BLOCO_48K:]
            block_queue.put(decimador.processar(bloco))


def main() -> None:
    _load_env(Path(__file__).with_name(".env"))
    iniciar_banco()
    preparar_agenda()

    # Define o device
    device = whisper_device()

    # Carrega o modelo do Whisper
    model = WhisperModel("large-v3-turbo", device=device, compute_type="int8")

    # Carrega o VAD
    vad = load_silero_vad(onnx=True)

    # Cria as filas
    block_queue: queue.Queue = queue.Queue()
    capture_queue: queue.Queue = queue.Queue()

    # Cria as threads
    threading.Thread(target=vad_loop, args=(vad, block_queue), daemon=True).start()
    threading.Thread(target=whisper_loop, args=(model,), daemon=True).start()
    printer = threading.Thread(target=flow_loop, daemon=True)
    printer.start()
    threading.Thread(target=llm_loop, daemon=True).start()
    threading.Thread(target=resumo_idle_loop, daemon=True).start()
    threading.Thread(target=idle_watch, daemon=True).start()

    marcar_saida_externa()

    def audio_callback(indata, outdata, frames, _time, _status) -> None:
        far = ler_referencia(frames)
        outdata[:, 0] = far
        near = np.ascontiguousarray(indata[:, 0], dtype=np.float32)
        capture_queue.put((near, far.copy()))

    stream = sd.Stream(
        samplerate=CAPTURE_RATE,
        channels=1,
        dtype="float32",
        blocksize=AEC_BLOCK,
        callback=audio_callback,
    )
    stream.start()
    delay_ms = _atraso_stream_ms(stream)
    threading.Thread(
        target=_aec_loop,
        args=(capture_queue, block_queue, delay_ms),
        daemon=True,
    ).start()
    threading.Thread(target=tts_loop, daemon=True).start()
    iniciar_servidor(utterance_queue, vad)
    print("Ouvindo. Fale; o texto entra na fila depois de 700 ms de silêncio. Ctrl+C para sair.", flush=True)
    try:
        printer.join()
    except KeyboardInterrupt:
        print(flush=True)
    finally:
        stream.stop()
        stream.close()
        capture_queue.put(None)


if __name__ == "__main__":
    main()
