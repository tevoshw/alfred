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
_fala_ms = 0
_frases_pendentes = 0
_frases_por_origem: dict[str, int] = {}
_corte_celular: set[str] = set()

# Pedido do celular em aberto. Enquanto isso, o microfone do PC não vira pergunta.
_turno_lock = threading.Lock()
_turno_celular: str | None = None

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


def marcar_fala_vad(ativa: bool, fala_ms: int = 0) -> None:
    """Publica se o buffer do VAD está no meio de uma frase e quanto já falou."""
    global _fala_vad, _fala_ms
    with _entrada_cv:
        _fala_vad = ativa
        _fala_ms = fala_ms if ativa else 0
        _entrada_cv.notify_all()


def fala_vad_ativa() -> bool:
    with _entrada_cv:
        return _fala_vad


def fala_vad_ms() -> int:
    with _entrada_cv:
        return _fala_ms


def pedir_corte_celular(origem: str) -> None:
    """Marca que o celular mandou um pedido novo capaz de cortar a fala atual."""
    if not origem or origem == "pc":
        return
    with _entrada_cv:
        _corte_celular.add(origem)
        _entrada_cv.notify_all()


def corte_celular_pedido(origem: str) -> bool:
    with _entrada_cv:
        return origem in _corte_celular


def consumir_corte_celular(origem: str) -> bool:
    with _entrada_cv:
        if origem not in _corte_celular:
            return False
        _corte_celular.discard(origem)
        return True


def frase_enfileirada(origem: str = "pc") -> None:
    """Conta uma frase que o VAD fechou e o Whisper ainda não terminou."""
    global _frases_pendentes
    with _entrada_cv:
        _frases_pendentes += 1
        _frases_por_origem[origem] = _frases_por_origem.get(origem, 0) + 1
        _entrada_cv.notify_all()


def frase_transcrita(origem: str = "pc") -> None:
    """Baixa a frase depois da transcrição, do eco ou do texto vazio."""
    global _frases_pendentes
    with _entrada_cv:
        if _frases_pendentes > 0:
            _frases_pendentes -= 1
        atual = _frases_por_origem.get(origem, 0)
        if atual > 0:
            _frases_por_origem[origem] = atual - 1
        _entrada_cv.notify_all()


def abrir_turno_celular(origem: str) -> None:
    """Marca que o celular mandou um pedido e a resposta ainda não saiu."""
    global _turno_celular
    if not origem or origem == "pc":
        return
    with _turno_lock:
        _turno_celular = origem


def fechar_turno_celular(origem: str | None = None) -> None:
    """Libera o microfone do PC depois da resposta, da recusa ou da queda."""
    global _turno_celular
    with _turno_lock:
        if origem is None or _turno_celular == origem:
            _turno_celular = None


def turno_celular_aberto() -> bool:
    with _turno_lock:
        return _turno_celular is not None


def publicar_texto(item: tuple[str, str] | None) -> None:
    """Coloca o texto na fila e avisa quem espera a entrada."""
    text_queue.put(item)
    avisar_entrada()


def fala_em_curso(origem: str | None = None) -> bool:
    """True se ainda há fala a caminho do texto. Sem origem, olha o PC e o celular."""
    with _entrada_cv:
        if origem is None:
            return _fala_vad or _frases_pendentes > 0
        if origem == "pc":
            return _fala_vad or _frases_por_origem.get("pc", 0) > 0
        return _frases_por_origem.get(origem, 0) > 0


def texto_na_fila(origem: str) -> bool:
    """True se a fila ainda guarda um texto dessa origem."""
    with text_queue.mutex:
        return any(item is not None and item[1] == origem for item in text_queue.queue)


def entrada_pendente(origem: str | None = None) -> bool:
    """True se ainda há fala ou texto. Com origem, só conta esse servidor."""
    if origem is None:
        return fala_em_curso() or not text_queue.empty()
    return fala_em_curso(origem) or texto_na_fila(origem)


def esperar_entrada(timeout: float | None = None) -> None:
    """Espera um aviso do VAD, do Whisper ou da fila de textos."""
    with _entrada_cv:
        _entrada_cv.wait(timeout=timeout)
