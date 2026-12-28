"""Estados idle, ativo e processando, e a montagem do prompt."""

import os
import time
import threading
from enum import Enum
from pathlib import Path

from banco import registrar
from filas import fechar_turno_celular, guardar_fala_idle, prompt_queue, text_queue
from ponte import notificar_estado, notificar_ignorado


class FlowState(Enum):
    IDLE = "idle"
    ATIVO = "ativo"
    PROCESSANDO = "processando"


IDLE_AFTER_S = 20
_state_cv = threading.Condition()
_flow_state = FlowState.IDLE
_active_at: float | None = None
_pedido_idle = False


def _load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _set_flow_state(state: FlowState) -> None:
    global _flow_state, _active_at
    with _state_cv:
        if state is _flow_state:
            return
        previous = _flow_state
        _flow_state = state
        _active_at = time.monotonic() if state is FlowState.ATIVO else None
        _state_cv.notify_all()
        print(f"estado: {previous.value} -> {state.value}", flush=True)
    notificar_estado(state.value)


def pedir_idle() -> None:
    """Marca que o Alfred deve voltar para IDLE depois da resposta."""
    global _pedido_idle
    with _state_cv:
        _pedido_idle = True


def consumir_pedido_idle() -> bool:
    """Lê e zera o pedido de voltar para IDLE."""
    global _pedido_idle
    with _state_cv:
        pedido = _pedido_idle
        _pedido_idle = False
        return pedido


def idle_watch() -> None:
    """20 s em ATIVO sem montagem nova devolve o fluxo para IDLE."""
    global _flow_state, _active_at
    while True:
        with _state_cv:
            if _flow_state is not FlowState.ATIVO or _active_at is None:
                _state_cv.wait()
                continue

            remaining = IDLE_AFTER_S - (time.monotonic() - _active_at)
            if remaining > 0:
                _state_cv.wait(timeout=remaining)
                continue

            _flow_state = FlowState.IDLE
            _active_at = None
            _state_cv.notify_all()
            print("estado: ativo -> idle", flush=True)
        notificar_estado(FlowState.IDLE.value)


def montar_prompt(
    text: str,
    memoria_longa: str = "",
    memoria_curta: list[str] | None = None,
) -> str:
    """Junta as partes do pedido. Não lê fila e não muda o estado do fluxo."""
    _load_env(Path(__file__).with_name(".env"))
    system = os.environ.get("SYSTEM_PROMPT", "")
    curta = "\n".join(memoria_curta or [])
    partes = [system, memoria_longa, curta, text.strip()]
    return "\n\n".join(parte for parte in partes if parte)


def decidir_fluxo(state: FlowState, text: str) -> FlowState | None:
    """IDLE segue só com 'alfred'. ATIVO segue direto. Aceito vira PROCESSANDO."""
    if state is FlowState.PROCESSANDO:
        return state
    if state is FlowState.IDLE and "alfred" not in text.casefold():
        return None
    return FlowState.PROCESSANDO


def _flow_state_now() -> FlowState:
    with _state_cv:
        return _flow_state


def _wait_until_listening() -> None:
    with _state_cv:
        while _flow_state is FlowState.PROCESSANDO:
            _state_cv.wait()


def flow_loop() -> None:
    while True:
        _wait_until_listening()
        item = text_queue.get()
        if item is None:
            prompt_queue.put(None)
            return

        text, origem = item
        nxt = decidir_fluxo(_flow_state_now(), text)
        if nxt is None:
            guardar_fala_idle(text)
            if origem != "pc":
                fechar_turno_celular(origem)
            notificar_ignorado(text, origem)
            continue

        _set_flow_state(nxt)
        registrar("user", "pergunta", nxt.value, text)
        prompt_queue.put((montar_prompt(text), text, origem))
