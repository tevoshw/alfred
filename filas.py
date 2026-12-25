"""Filas compartilhadas entre as threads. Nenhum outro módulo importa este de volta."""

import queue
import threading

import numpy as np

# Textos já transcritos, prontos para o fluxo. Cada item é (texto, origem).
# origem é "pc" ou o id do celular que mandou o pedido.
text_queue: queue.Queue[tuple[str, str] | None] = queue.Queue()

# Prompts já montados, prontos para a LLM. Cada item é (prompt, texto, origem).
prompt_queue: queue.Queue[tuple[str, str, str] | None] = queue.Queue()

# Frases fechadas pelo VAD e ainda não terminadas pelo Whisper.
utterance_queue: queue.Queue = queue.Queue()

# Fala ainda no caminho até o texto: buffer do VAD, frase na fila ou texto.
_entrada_lock = threading.Lock()
_entrada_cv = threading.Condition(_entrada_lock)
_fala_vad = False
_frases_pendentes = 0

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


def avisar_entrada() -> None:
    """Acorda quem espera a fala fechar ou um texto chegar."""
    with _entrada_cv:
        _entrada_cv.notify_all()


def marcar_fala_vad(ativa: bool) -> None:
    """Publica se o buffer do VAD está no meio de uma frase."""
    global _fala_vad
    with _entrada_cv:
        _fala_vad = ativa
        _entrada_cv.notify_all()


def fala_vad_ativa() -> bool:
    with _entrada_cv:
        return _fala_vad


def frase_enfileirada() -> None:
    """Conta uma frase que o VAD fechou e o Whisper ainda não terminou."""
    global _frases_pendentes
    with _entrada_cv:
        _frases_pendentes += 1
        _entrada_cv.notify_all()


def frase_transcrita() -> None:
    """Baixa a frase depois da transcrição, do eco ou do texto vazio."""
    global _frases_pendentes
    with _entrada_cv:
        if _frases_pendentes > 0:
            _frases_pendentes -= 1
        _entrada_cv.notify_all()


def publicar_texto(item: tuple[str, str] | None) -> None:
    """Coloca o texto na fila e avisa quem espera a entrada."""
    text_queue.put(item)
    avisar_entrada()


def fala_em_curso() -> bool:
    """True se o VAD ainda monta uma frase ou o Whisper ainda não terminou."""
    with _entrada_cv:
        return _fala_vad or _frases_pendentes > 0


def entrada_pendente() -> bool:
    """True se ainda há fala aberta, frase no Whisper ou texto na fila."""
    return fala_em_curso() or not text_queue.empty()


def esperar_entrada(timeout: float | None = None) -> None:
    """Espera um aviso do VAD, do Whisper ou da fila de textos."""
    with _entrada_cv:
        _entrada_cv.wait(timeout=timeout)
