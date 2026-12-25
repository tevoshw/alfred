"""Avisos do Alfred para quem estiver ouvindo, como o servidor do celular."""

import threading
from collections.abc import Callable

_lock = threading.Lock()
_ouvintes_estado: list[Callable[[str], None]] = []
_ouvintes_transcricao: list[Callable[[str, str], None]] = []
_ouvintes_ignorado: list[Callable[[str, str], None]] = []
_ouvintes_resposta: list[Callable[[str, str, bytes], None]] = []


def ouvir_estado(callback: Callable[[str], None]) -> None:
    with _lock:
        _ouvintes_estado.append(callback)


def ouvir_transcricao(callback: Callable[[str, str], None]) -> None:
    with _lock:
        _ouvintes_transcricao.append(callback)


def ouvir_ignorado(callback: Callable[[str, str], None]) -> None:
    with _lock:
        _ouvintes_ignorado.append(callback)


def ouvir_resposta(callback: Callable[[str, str, bytes], None]) -> None:
    with _lock:
        _ouvintes_resposta.append(callback)


def notificar_estado(estado: str) -> None:
    with _lock:
        ouvintes = list(_ouvintes_estado)
    for callback in ouvintes:
        callback(estado)


def notificar_transcricao(texto: str, origem: str) -> None:
    with _lock:
        ouvintes = list(_ouvintes_transcricao)
    for callback in ouvintes:
        callback(texto, origem)


def notificar_ignorado(texto: str, origem: str) -> None:
    with _lock:
        ouvintes = list(_ouvintes_ignorado)
    for callback in ouvintes:
        callback(texto, origem)


def notificar_resposta(texto: str, origem: str, pcm: bytes) -> None:
    with _lock:
        ouvintes = list(_ouvintes_resposta)
    for callback in ouvintes:
        callback(texto, origem, pcm)
