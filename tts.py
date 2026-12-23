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

VOZ = "zagan"
IDIOMA = "pt-BR"
TTS_RATE = 24000
PLAYBACK_RATE = 16000
SAMPLE_RATE = TTS_RATE

tts_queue: queue.Queue[str | None] = queue.Queue()
_estado_lock = threading.Lock()
_falando = False
_fim_playback: float | None = None
JANELA_ECO_S = 1.0

_play_lock = threading.Lock()
_play_buf = np.zeros(0, dtype=np.float32)
_saida_externa = False
_saida_local_iniciada = False
_ultima_resposta = ""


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


def marcar_saida_externa() -> None:
    """O duplex do main.py passa a consumir o buffer de playback."""
    global _saida_externa
    _saida_externa = True


def marcar_resposta(texto: str) -> None:
    global _ultima_resposta
    _ultima_resposta = texto.strip()


def _normalizar(texto: str) -> str:
    limpo = "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in texto)
    return " ".join(limpo.split())


def parece_eco(texto: str) -> bool:
    """True se a transcrição for praticamente a última resposta falada."""
    ouvido = _normalizar(texto)
    falado = _normalizar(_ultima_resposta)
    if not ouvido or not falado:
        return False
    return ouvido in falado or falado in ouvido


def _reamostrar_16k(audio_i16: np.ndarray) -> np.ndarray:
    if audio_i16.size == 0:
        return np.zeros(0, dtype=np.float32)
    origem = audio_i16.astype(np.float32) / 32768.0
    n_dst = int(round(origem.size * PLAYBACK_RATE / TTS_RATE))
    if n_dst <= 0:
        return np.zeros(0, dtype=np.float32)
    x_old = np.linspace(0.0, 1.0, origem.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_dst, endpoint=False)
    return np.interp(x_new, x_old, origem).astype(np.float32)


def ler_referencia(n: int) -> np.ndarray:
    """Devolve as próximas n amostras do alto-falante, ou silêncio."""
    global _play_buf
    saida = np.zeros(n, dtype=np.float32)
    with _play_lock:
        disponivel = min(n, _play_buf.size)
        if disponivel:
            saida[:disponivel] = _play_buf[:disponivel]
            _play_buf = _play_buf[disponivel:]
    return saida


def _buffer_vazio() -> bool:
    with _play_lock:
        return _play_buf.size == 0


def _garantir_saida_local() -> None:
    """Toca o buffer quando o duplex do main.py não está ativo."""
    global _saida_local_iniciada
    if _saida_externa or _saida_local_iniciada:
        return
    _saida_local_iniciada = True

    def _loop() -> None:
        with sd.OutputStream(
            samplerate=PLAYBACK_RATE,
            channels=1,
            dtype="float32",
            blocksize=512,
        ) as stream:
            while True:
                stream.write(ler_referencia(512).reshape(-1, 1))

    threading.Thread(target=_loop, daemon=True).start()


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
                "sample_rate": TTS_RATE,
            },
        },
        timeout=120,
    )
    if not response.ok:
        raise RuntimeError(f"TTS {response.status_code}: {response.text}")
    if not response.content:
        raise RuntimeError("TTS devolveu áudio vazio.")

    audio = _reamostrar_16k(np.frombuffer(response.content, dtype=np.int16))
    global _play_buf
    with _play_lock:
        _play_buf = np.concatenate([_play_buf, audio])
    _garantir_saida_local()
    while not _buffer_vazio():
        time.sleep(0.01)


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
