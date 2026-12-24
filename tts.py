"""Fila e playback da resposta do Alfred com o Grok TTS."""

import base64
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import sounddevice as sd
from websockets.sync.client import connect

from fluxo import _load_env

VOZ = "altair"
IDIOMA = "pt-BR"
TTS_RATE = 48000
PLAYBACK_RATE = 48000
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


def _tts_http_url() -> str:
    url = os.environ.get("GROK_URL", "https://api.x.ai/v1/chat/completions").rstrip("/")
    if url.endswith("/chat/completions"):
        url = url[: -len("/chat/completions")]
    return url.rstrip("/") + "/tts"


def _tts_ws_url() -> str:
    http = _tts_http_url()
    if http.startswith("https://"):
        base = "wss://" + http[len("https://") :]
    elif http.startswith("http://"):
        base = "ws://" + http[len("http://") :]
    else:
        base = http
    query = urlencode(
        {
            "language": IDIOMA,
            "voice": VOZ,
            "codec": "pcm",
            "sample_rate": str(TTS_RATE),
            "optimize_streaming_latency": "0",
            "text_normalization": "true",
        }
    )
    return f"{base}?{query}"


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


def _anexar_pcm(pcm: bytes) -> None:
    if not pcm:
        return
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    global _play_buf
    with _play_lock:
        _play_buf = np.concatenate([_play_buf, audio])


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
        bloco = PLAYBACK_RATE // 100
        with sd.OutputStream(
            samplerate=PLAYBACK_RATE,
            channels=1,
            dtype="float32",
            blocksize=bloco,
        ) as stream:
            while True:
                stream.write(ler_referencia(bloco).reshape(-1, 1))

    threading.Thread(target=_loop, daemon=True).start()


def falar(texto: str) -> None:
    _load_env(Path(__file__).with_name(".env"))
    api_key = os.environ.get("GROK_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROK_API_KEY ausente no .env")

    _garantir_saida_local()
    resto = b""
    with connect(
        _tts_ws_url(),
        additional_headers={"Authorization": f"Bearer {api_key}"},
        open_timeout=30,
        close_timeout=5,
    ) as ws:
        ws.send(json.dumps({"type": "text.delta", "delta": texto}))
        ws.send(json.dumps({"type": "text.done"}))
        while True:
            evento = json.loads(ws.recv(timeout=120))
            tipo = evento.get("type")
            if tipo == "audio.delta":
                resto += base64.b64decode(evento.get("delta") or "")
                n = len(resto) - (len(resto) % 2)
                if n:
                    _anexar_pcm(resto[:n])
                    resto = resto[n:]
            elif tipo == "audio.done":
                break
            elif tipo == "error":
                raise RuntimeError(evento.get("message") or "erro no TTS")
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
