"""Janela de contexto e resumo das falas do IDLE."""

import sys
import time

from langchain_core.messages import HumanMessage, RemoveMessage
from langchain_openai import ChatOpenAI
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langchain.agents.middleware import before_agent, wrap_model_call

from banco import registrar
from filas import iniciar_ativacao_idle, terminar_ativacao_idle
from fluxo import _flow_state_now
from prompts import RESUMO_IDLE

# Define o número de turnos que o modelo enxerga
TURNOS = 30

# Silêncio que zera a janela enviada ao modelo
JANELA_S = 45 * 60

# Instante da última query e se esta chamada começa do zero
_ultimo: float | None = None
_do_zero = False


def marcar_query() -> None:
    """Marca o instante desta query e se a janela começa do zero."""
    global _ultimo, _do_zero
    agora = time.monotonic()
    _do_zero = _ultimo is not None and agora - _ultimo > JANELA_S
    _ultimo = agora


def _texto_da_resposta(content) -> str:
    if isinstance(content, list):
        content = "".join(
            parte.get("text", "") if isinstance(parte, dict) else str(parte)
            for parte in content
        )
    return str(content).strip()


def resumir_falas(llm: ChatOpenAI, falas: list[str]) -> str:
    resposta = llm.invoke(RESUMO_IDLE.format(falas="\n".join(falas)))
    return _texto_da_resposta(resposta.content)


@wrap_model_call
def janela_de_contexto(request, handler):
    """Manda só os últimos 30 turnos. Depois de 45 min sem query, manda só a atual."""

    # Request é o state completo
    # Pega as todas as messages do state
    messages = request.messages

    # Separa as messages humanas. O resumo do IDLE não conta como turno.
    humanos = [
        i
        for i, message in enumerate(messages)
        if getattr(message, "type", None) == "human"
        and not getattr(message, "additional_kwargs", {}).get("resumo_idle")
    ]

    # Se não houver messages humanas, retorna o state completo
    if not humanos:
        return handler(request)

    # Se _do_zero é True, pega a última message humana (query nova)
    # Ou seja, se ja existir última query e ja passou de 45min
    if _do_zero:
        inicio = humanos[-1]
        # O resumo da ativação fica imediatamente antes da query.
        if inicio > 0 and getattr(messages[inicio - 1], "additional_kwargs", {}).get("resumo_idle"):
            inicio -= 1

    # Se o número de messages humanas é maior que o número de turnos, pega o último turno
    # Ou seja, se a ultima mensagem foi dentro do intervalo de 45min, mas passamos de 30 mensagens no geral
    elif len(humanos) > TURNOS:
        inicio = humanos[-TURNOS]

    # Pega da primeira message humana até a última
    # Se não tiver passado de 45min e nem 30 mensagens, pega todas as messages humanas
    else:
        inicio = 0

    # Pega as messages do estado, a partir do índice de inicio
    return handler(request.override(messages=messages[inicio:]))


def criar_resumo_idle(llm: ChatOpenAI):
    """Devolve o before_agent que resume falas_idle antes da query."""

    @before_agent
    def resumir_idle(state, runtime):
        """Resume as falas do IDLE e coloca o resumo antes da query."""
        falas = iniciar_ativacao_idle()
        if not falas:
            terminar_ativacao_idle(False)
            return None

        try:
            resumo = resumir_falas(llm, falas)
        except Exception as exc:
            print(f"Resumo IDLE: {exc}", file=sys.stderr, flush=True)
            terminar_ativacao_idle(False)
            return None

        if not resumo:
            terminar_ativacao_idle(False)
            return None

        print(f"RESUMO IDLE: {resumo}", flush=True)
        registrar("resumo", "resumo", _flow_state_now().value, resumo)
        terminar_ativacao_idle(True)

        atual = state["messages"][-1]
        texto = atual.content if isinstance(atual.content, str) else str(atual.content)
        return {
            "messages": [
                RemoveMessage(id=REMOVE_ALL_MESSAGES),
                *state["messages"][:-1],
                HumanMessage(
                    content=f"Resumo do que foi falado antes:\n{resumo}",
                    additional_kwargs={"resumo_idle": True},
                ),
                HumanMessage(content=texto),
            ]
        }

    return resumir_idle
