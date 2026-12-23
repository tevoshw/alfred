"""Transcreve cada frase fechada e coloca o texto na fila."""

import queue
import sys

import numpy as np
from faster_whisper import WhisperModel

from banco import registrar
from filas import text_queue, transcricoes
from fluxo import _flow_state_now
from tts import tts_ocupado
from vad import SAMPLE_RATE


def whisper_device() -> str:
    """Usa a GPU se o CTranslate2 enxergar a placa."""
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda"
    except Exception as exc:
        print(f"CUDA indisponível para o Whisper: {exc}", file=sys.stderr, flush=True)
        return "cpu"
    print(
        "CUDA indisponível para o Whisper: nenhum dispositivo CUDA encontrado.",
        file=sys.stderr,
        flush=True,
    )
    return "cpu"


def whisper_loop(model: WhisperModel, utterance_queue: queue.Queue) -> None:
    while True:
        audio = utterance_queue.get()
        if audio is None:
            text_queue.put(None)
            return
        if tts_ocupado():
            continue
        segments, _info = model.transcribe(
            audio,
            language="pt",
            beam_size=5,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        if tts_ocupado():
            continue
        transcricoes.append(text)
        print(
            f"{len(transcricoes)}: {len(audio) / SAMPLE_RATE:.2f}s | {text}",
            flush=True,
        )
        if text:
            registrar("user", "fala", _flow_state_now().value, text)
            text_queue.put(text)
