"""Fila e playback da resposta do Alfred com o Grok TTS."""

import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import requests
import sounddevice as sd

from fluxo import _load_env

VOZ = "leo"
IDIOMA = "pt-BR"
SAMPLE_RATE = 24000

tts_queue: queue.Queue[str | None] = queue.Queue()
_estado_lock = threading.Lock()
_falando = False
_fim_playback: float | None = None
# Um pouco acima dos 700 ms do VAD, para o Whisper não pegar o fim da fala.
JANELA_ECO_S = 1.0


def _tts_url() -> str:
    url = os.environ.get("GROK_URL", "https://api.x.ai/v1/chat/completions").rstrip("/")
    if url.endswith("/chat/completions"):
        url = url[: -len("/chat/completions")]
    return url.rstrip("/") + "/tts"


def tts_ocupado() -> bool:
    """True durante o TTS e na janela curta depois do playback."""
    with _estado_lock:
        if _falando or not tts_queue.empty():
            return True
        if _fim_playback is None:
            return False
        return (time.monotonic() - _fim_playback) < JANELA_ECO_S


def _marcar_falando(valor: bool) -> None:
    global _falando, _fim_playback
    with _estado_lock:
        if _falando and not valor:
            _fim_playback = time.monotonic()
        _falando = valor


def falar(texto: str) -> None:
    _load_env(Path(__file__).with_name(".env"))
    api_key = os.environ.get("GROK_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROK_API_KEY ausente no .env")

    response = requests.post(
        _tts_url(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "text": texto,
            "voice_id": VOZ,
            "language": IDIOMA,
            "output_format": {
                "codec": "pcm",
                "sample_rate": SAMPLE_RATE,
            },
        },
        timeout=120,
    )
    if not response.ok:
        raise RuntimeError(f"TTS {response.status_code}: {response.text}")
    if not response.content:
        raise RuntimeError("TTS devolveu áudio vazio.")

    audio = np.frombuffer(response.content, dtype=np.int16)
    sd.play(audio, SAMPLE_RATE)
    sd.wait()


def enfileirar_fala(texto: str) -> None:
    texto = texto.strip()
    if not texto:
        return
    _marcar_falando(True)
    tts_queue.put(texto)


def esperar_tts() -> None:
    """Espera a fila esvaziar e o áudio terminar."""
    tts_queue.join()
    _marcar_falando(False)


def tts_loop() -> None:
    while True:
        texto = tts_queue.get()
        if texto is None:
            tts_queue.task_done()
            return
        _marcar_falando(True)
        try:
            falar(texto)
        except Exception as exc:
            print(f"TTS: {exc}", file=sys.stderr, flush=True)
        finally:
            tts_queue.task_done()
            if tts_queue.empty():
                _marcar_falando(False)
