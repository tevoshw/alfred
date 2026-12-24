"""Filas compartilhadas entre as threads. Nenhum outro módulo importa este de volta."""

import queue
import threading

import numpy as np

# Textos já transcritos, prontos para o fluxo.
text_queue: queue.Queue[str | None] = queue.Queue()

# Prompts já montados, prontos para a LLM.
prompt_queue: queue.Queue[tuple[str, str] | None] = queue.Queue()

# Frases fechadas pelo SpeechBuffer, na ordem em que foram faladas.
buffers: list[np.ndarray] = []
transcricoes: list[str] = []

# Falas ouvidas em IDLE, sem a palavra de ativação.
# A cada 50 itens o bloco vira um resumo, que conta como um item.
LIMITE_IDLE = 50
falas_idle: list[str] = []
_falas_lock = threading.Lock()
_falas_cv = threading.Condition(_falas_lock)
_compactando = False
_ativando = False


def guardar_fala_idle(texto: str) -> None:
    with _falas_cv:
        falas_idle.append(texto)
        _falas_cv.notify_all()


def esperar_bloco_idle() -> list[str]:
    """Espera 50 itens livres e reserva esse bloco para o resumo."""
    global _compactando
    with _falas_cv:
        while _ativando or _compactando or len(falas_idle) < LIMITE_IDLE:
            _falas_cv.wait()
        _compactando = True
        return list(falas_idle[:LIMITE_IDLE])


def concluir_resumo_idle(bloco: list[str], resumo: str) -> None:
    """Troca o bloco resumido por um item. Falas novas ficam depois dele."""
    global _compactando
    with _falas_cv:
        if falas_idle[: len(bloco)] == bloco:
            falas_idle[: len(bloco)] = [resumo]
        _compactando = False
        _falas_cv.notify_all()


def falhar_resumo_idle() -> None:
    global _compactando
    with _falas_cv:
        _compactando = False
        _falas_cv.notify_all()


def iniciar_ativacao_idle() -> list[str]:
    """Espera o resumo em andamento e devolve o que ficou guardado."""
    global _ativando
    with _falas_cv:
        _ativando = True
        while _compactando:
            _falas_cv.wait()
        return list(falas_idle)


def terminar_ativacao_idle(limpar: bool) -> None:
    global _ativando
    with _falas_cv:
        if limpar:
            falas_idle.clear()
        _ativando = False
        _falas_cv.notify_all()
