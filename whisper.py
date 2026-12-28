"""Transcreve cada frase fechada e coloca o texto na fila."""

import queue
import sys

import numpy as np
from faster_whisper import WhisperModel

from banco import registrar
from filas import (
    frase_transcrita,
    publicar_texto,
    transcricoes,
    turno_celular_aberto,
    utterance_queue,
)
from fluxo import _flow_state_now
from ponte import notificar_transcricao
from tts import parece_eco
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


def whisper_loop(model: WhisperModel, frases: queue.Queue | None = None) -> None:
    destino = utterance_queue if frases is None else frases
    while True:
        item = destino.get()
        if item is None:
            publicar_texto(None)
            return
        audio, origem = item
        try:
            try:
                segments, _info = model.transcribe(
                    audio,
                    language="pt",
                    beam_size=5,
                    vad_filter=False,
                    condition_on_previous_text=False,
                )
                text = " ".join(segment.text.strip() for segment in segments).strip()
                if parece_eco(text):
                    continue
                if origem == "pc" and turno_celular_aberto():
                    continue
                transcricoes.append(text)
                print(
                    f"{len(transcricoes)}: {len(audio) / SAMPLE_RATE:.2f}s | {text}",
                    flush=True,
                )
                if text:
                    registrar("user", "fala", _flow_state_now().value, text)
                    notificar_transcricao(text, origem)
                    publicar_texto((text, origem))
            except Exception as exc:
                print(f"Whisper: {exc}", file=sys.stderr, flush=True)
        finally:
            frase_transcrita(origem)
