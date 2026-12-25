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
_geracao = 0
_corte = False
_em_falar = False
_destino = "pc"
_remoto_pcm = bytearray()
_remoto_lock = threading.Lock()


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


def definir_destino(destino: str) -> None:
    """Escolhe se a próxima fala sai no PC ou fica guardada para um celular."""
    global _destino
    _destino = destino or "pc"
    with _remoto_lock:
        _remoto_pcm.clear()


def destino_atual() -> str:
    return _destino


def pcm_remoto() -> bytes:
    with _remoto_lock:
        return bytes(_remoto_pcm)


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


def _geracao_atual() -> int:
    with _estado_lock:
        return _geracao


def _playback_cortado(geracao: int) -> bool:
    with _estado_lock:
        return _corte or geracao != _geracao


def _anexar_pcm(pcm: bytes, geracao: int) -> None:
    if not pcm or _playback_cortado(geracao):
        return
    if _destino != "pc":
        with _remoto_lock:
            _remoto_pcm.extend(pcm)
        return
    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    global _play_buf
    with _play_lock:
        # O corte zera o buffer neste mesmo lock depois de subir a geração.
        if geracao != _geracao:
            return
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

    geracao = _geracao_atual()
    if _playback_cortado(geracao):
        return

    if _destino == "pc":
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
            if _playback_cortado(geracao):
                return
            try:
                evento = json.loads(ws.recv(timeout=0.1))
            except TimeoutError:
                continue
            tipo = evento.get("type")
            if tipo == "audio.delta":
                resto += base64.b64decode(evento.get("delta") or "")
                n = len(resto) - (len(resto) % 2)
                if n:
                    _anexar_pcm(resto[:n], geracao)
                    resto = resto[n:]
            elif tipo == "audio.done":
                break
            elif tipo == "error":
                raise RuntimeError(evento.get("message") or "erro no TTS")
    if _destino == "pc":
        while not _buffer_vazio():
            if _playback_cortado(geracao):
                return
            time.sleep(0.01)


def enfileirar_fala(texto: str) -> None:
    global _corte
    texto = texto.strip()
    if not texto:
        return
    with _estado_lock:
        _corte = False
    _marcar_falando(True)
    tts_queue.put(texto)


def tts_em_curso() -> bool:
    """True enquanto houver texto na fila, síntese ou áudio ainda no buffer."""
    with _estado_lock:
        if _falando or _em_falar or not tts_queue.empty():
            return True
    return not _buffer_vazio()


def interromper_fala() -> None:
    """Corta o playback e descarta o que ainda não foi falado."""
    global _geracao, _corte, _play_buf
    with _estado_lock:
        _corte = True
        _geracao += 1
    with _play_lock:
        _play_buf = np.zeros(0, dtype=np.float32)
    with _remoto_lock:
        _remoto_pcm.clear()
    while True:
        try:
            item = tts_queue.get_nowait()
        except queue.Empty:
            break
        tts_queue.task_done()
        if item is None:
            tts_queue.put(None)
            break
    _marcar_falando(False)


def esperar_fala_parar() -> None:
    """Espera a thread do TTS sair da síntese depois de um corte."""
    while True:
        with _estado_lock:
            ocupado = _em_falar
        if not ocupado and tts_queue.empty() and _buffer_vazio():
            return
        time.sleep(0.01)


def esperar_tts() -> None:
    """Espera a fila esvaziar e o áudio terminar."""
    tts_queue.join()
    _marcar_falando(False)


def tts_loop() -> None:
    global _em_falar
    while True:
        texto = tts_queue.get()
        if texto is None:
            tts_queue.task_done()
            return
        with _estado_lock:
            _em_falar = True
        _marcar_falando(True)
        try:
            falar(texto)
        except Exception as exc:
            print(f"TTS: {exc}", file=sys.stderr, flush=True)
        finally:
            with _estado_lock:
                _em_falar = False
            tts_queue.task_done()
            if tts_queue.empty():
                _marcar_falando(False)
