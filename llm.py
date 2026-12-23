"""Agente e a thread que consome os prompts prontos."""

# Libs padrões
import os
import sys
import threading
import time
from pathlib import Path

# Importa as classes necessárias do langchain
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent

# Func de outros arquivos
from filas import (
    concluir_resumo_idle,
    esperar_bloco_idle,
    falhar_resumo_idle,
    prompt_queue,
)
from fluxo import FlowState, _load_env, _set_flow_state
from middleware import criar_resumo_idle, janela_de_contexto, marcar_query, resumir_falas
from prompts import SYSTEM_PROMPT
from tools import abertura, computador, horario, luz

# Define o agente
_agent = None
# Define o lock do agente
_agent_lock = threading.Lock()

# Cria o checkpoint para manter o contexto do thread
checkpointer = InMemorySaver()

# Define o ID do thread
THREAD_ID = "alfred"


# Função para chamar API GROK
def _grok_base_url(url: str) -> str:
    url = url.rstrip("/")
    suffix = "/chat/completions"
    if url.endswith(suffix):
        url = url[: -len(suffix)]
    return url


def _criar_llm() -> ChatOpenAI:
    _load_env(Path(__file__).with_name(".env"))
    api_key = os.environ.get("GROK_API_KEY", "")
    model = os.environ.get("LLM_MODEL", "")
    url = os.environ.get("GROK_URL", "")
    if not api_key:
        raise RuntimeError("GROK_API_KEY ausente no .env")
    if not model or not url:
        raise RuntimeError("LLM_MODEL ou GROK_URL ausente no .env")
    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=_grok_base_url(url),
        timeout=120,
    )


def resumo_idle_loop() -> None:
    """A cada 50 itens do IDLE, troca o bloco por um resumo."""
    llm = _criar_llm()
    while True:
        bloco = esperar_bloco_idle()
        try:
            resumo = resumir_falas(llm, bloco)
        except Exception as exc:
            print(f"Resumo IDLE: {exc}", file=sys.stderr, flush=True)
            falhar_resumo_idle()
            time.sleep(2)
            continue
        if not resumo:
            falhar_resumo_idle()
            time.sleep(2)
            continue
        # print(f"RESUMO IDLE: {resumo}", flush=True)
        concluir_resumo_idle(bloco, resumo)


# Função para criar o agente
def _get_agent():
    """Um agente só, reutilizado. As tools rodam nesta mesma thread da LLM."""
    global _agent

    # Trava a thread para evitar concorrência
    with _agent_lock:

        # Se o agente já foi criado, retorna ele
        if _agent is not None:
            return _agent

        # Cria o LLM
        llm = _criar_llm()

        # Cria o agente
        _agent = create_agent(
            llm,
            tools=[horario, luz, abertura, computador],
            middleware=[criar_resumo_idle(llm), janela_de_contexto],
            checkpointer=checkpointer,
            system_prompt=SYSTEM_PROMPT,
        )

        # Retorna o agente
        return _agent


def _texto_do_pedaco(content) -> str:
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content) if content else ""


def chamar_llm(prompt: str) -> str:
    """Chama o agente e imprime a resposta enquanto ela chega."""
    marcar_query()

    partes: list[str] = []
    comecou = False
    for token, _meta in _get_agent().stream(
        {"messages": [("user", prompt)]},
        config={"configurable": {"thread_id": THREAD_ID}},
        stream_mode="messages",
    ):
        if getattr(token, "type", None) not in ("ai", "AIMessageChunk"):
            continue
        if getattr(token, "tool_call_chunks", None) or getattr(token, "tool_calls", None):
            continue
        texto = _texto_do_pedaco(token.content)
        if not texto:
            continue
        if not comecou:
            print("ALFRED: ", end="", flush=True)
            comecou = True
        print(texto, end="", flush=True)
        partes.append(texto)

    if comecou:
        print(flush=True)
    return "".join(partes).strip()

# Se o modelo respondeu, coloca o estado como ativo
def resposta_terminou() -> None:
    _set_flow_state(FlowState.ATIVO)


def llm_loop() -> None:
    while True:

        # Pega o prompt da fila
        prompt = prompt_queue.get()
        if prompt is None:
            return
        try:
            # Chama o agente
            reply = chamar_llm(prompt)
        except Exception as exc:
            print(f"LLM: {exc}", file=sys.stderr, flush=True)
            reply = None

        # Se o agente respondeu, coloca o estado como ativo
        if reply:
            resposta_terminou()
        else:
            print("Não teve resposta", file=sys.stderr, flush=True)
            # Se o agente não respondeu, coloca o estado como inativo
            resposta_terminou()
