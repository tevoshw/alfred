"""Agente e a thread que consome os prompts prontos."""

# Libs padrões
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

# Importa as classes necessárias do langchain
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent

# Func de outros arquivos
from banco import registrar
from filas import (
    concluir_resumo_idle,
    esperar_bloco_idle,
    falhar_resumo_idle,
    prompt_queue,
    text_queue,
)
from fluxo import (
    FlowState,
    _flow_state_now,
    _load_env,
    _set_flow_state,
    consumir_pedido_idle,
    montar_prompt,
)
from middleware import criar_resumo_idle, janela_de_contexto, marcar_query, resumir_falas
from prompts import SYSTEM_PROMPT
from google_agenda import marcar_resumo_hoje, texto_resumo_hoje
from tools import (
    abertura,
    add_event,
    add_weekly,
    computador,
    delete_event,
    dormir,
    horario,
    list_day,
    luz,
    update_event,
)
from tts import enfileirar_fala, esperar_tts, marcar_resposta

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
        registrar("resumo", "resumo", _flow_state_now().value, resumo)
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
            tools=[
                horario,
                luz,
                abertura,
                computador,
                dormir,
                add_weekly,
                add_event,
                list_day,
                update_event,
                delete_event,
            ],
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


def _campo_tool(item, chave: str):
    if isinstance(item, dict):
        return item.get(chave)
    return getattr(item, chave, None)


def _registrar_tool_calls(token, vistos: set[str], pendentes: dict[str, dict]) -> None:
    """Junta chunks de tool e grava a chamada quando o nome já existe."""
    for chunk in getattr(token, "tool_call_chunks", None) or []:
        chave = str(_campo_tool(chunk, "id") or _campo_tool(chunk, "index") or "")
        atual = pendentes.setdefault(chave, {"nome": "", "args": ""})
        nome = _campo_tool(chunk, "name")
        args = _campo_tool(chunk, "args")
        if nome:
            atual["nome"] = nome
        if args:
            atual["args"] += str(args)

    for call in getattr(token, "tool_calls", None) or []:
        chave = str(_campo_tool(call, "id") or _campo_tool(call, "name") or "")
        atual = pendentes.setdefault(chave, {"nome": "", "args": ""})
        nome = _campo_tool(call, "name")
        args = _campo_tool(call, "args")
        if nome:
            atual["nome"] = nome
        if args:
            atual["args"] = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)


def _gravar_tool_calls(vistos: set[str], pendentes: dict[str, dict]) -> None:
    estado = _flow_state_now().value
    for chave, atual in pendentes.items():
        if not atual["nome"] or chave in vistos:
            continue
        vistos.add(chave)
        registrar(
            "tool",
            "tool_call",
            estado,
            atual["nome"],
            extra={"nome": atual["nome"], "args": atual["args"]},
        )


def _fechar_frases(buffer: str) -> tuple[list[str], str]:
    """Separa frases fechadas por . ? ! e devolve o resto."""
    frases: list[str] = []
    atual: list[str] = []
    for ch in buffer:
        atual.append(ch)
        if ch in ".?!":
            frase = "".join(atual).strip()
            if frase:
                frases.append(frase)
            atual = []
    return frases, "".join(atual)


def chamar_llm(prompt: str) -> str:
    """Chama o agente e imprime a resposta enquanto ela chega."""
    marcar_query()

    partes: list[str] = []
    frase_atual = ""
    comecou = False
    tools_vistas: set[str] = set()
    tools_pendentes: dict[str, dict] = {}
    resultados_vistos: set[str] = set()
    for token, meta in _get_agent().stream(
        {"messages": [("user", prompt)]},
        config={"configurable": {"thread_id": THREAD_ID}},
        stream_mode="messages",
    ):
        node = meta.get("langgraph_node")
        tipo = getattr(token, "type", None)

        if node == "tools" or tipo == "tool":
            _gravar_tool_calls(tools_vistas, tools_pendentes)
            texto_tool = _texto_do_pedaco(getattr(token, "content", ""))
            nome = getattr(token, "name", "") or ""
            chave = str(getattr(token, "tool_call_id", "") or f"{nome}:{texto_tool}")
            if texto_tool and chave not in resultados_vistos:
                resultados_vistos.add(chave)
                registrar(
                    "tool",
                    "tool_result",
                    _flow_state_now().value,
                    texto_tool,
                    extra={"nome": nome},
                )
            continue

        if node != "model":
            continue
        if tipo not in ("ai", "AIMessageChunk"):
            continue
        if getattr(token, "tool_call_chunks", None) or getattr(token, "tool_calls", None):
            _registrar_tool_calls(token, tools_vistas, tools_pendentes)
            continue
        texto = _texto_do_pedaco(token.content)
        if not texto:
            continue
        if not comecou:
            print("ALFRED: ", end="", flush=True)
            comecou = True
        print(texto, end="", flush=True)
        partes.append(texto)

    _gravar_tool_calls(tools_vistas, tools_pendentes)
    if comecou:
        print(flush=True)
    return "".join(partes).strip()


def _falar_resposta(texto: str) -> None:
    """Manda a resposta final ao TTS, frase a frase."""
    marcar_resposta(texto)
    frases, resto = _fechar_frases(texto)
    for frase in frases:
        enfileirar_fala(frase)
    if resto.strip():
        enfileirar_fala(resto)


def _drenar_textos() -> list[str] | None:
    """Tira da fila as falas que chegaram durante o processamento."""
    extras: list[str] = []
    while True:
        try:
            item = text_queue.get_nowait()
        except queue.Empty:
            return extras
        if item is None:
            text_queue.put(None)
            return None
        texto = item.strip()
        if texto:
            extras.append(texto)


def _prompt_da_leva(textos: list[str]) -> str:
    junto = "\n".join(textos)
    return montar_prompt(
        "O usuário falou isto em partes. Trate como um único pedido:\n" + junto
    )

# Se o modelo pediu para dormir, volta para IDLE. Senão, fica ativo.
def resposta_terminou() -> None:
    if consumir_pedido_idle():
        _set_flow_state(FlowState.IDLE)
        return
    _set_flow_state(FlowState.ATIVO)


def llm_loop() -> None:
    while True:

        # Pega o prompt da fila
        item = prompt_queue.get()
        if item is None:
            return
        prompt, texto = item
        leva = [texto]
        reply = None
        encerrar = False
        try:
            reply = chamar_llm(prompt)
            while True:
                extras = _drenar_textos()
                if extras is None:
                    encerrar = True
                    break
                if not extras:
                    break
                for extra in extras:
                    registrar("user", "pergunta", _flow_state_now().value, extra)
                leva.extend(extras)
                reply = chamar_llm(_prompt_da_leva(leva))
        except Exception as exc:
            print(f"LLM: {exc}", file=sys.stderr, flush=True)
            reply = None

        if reply:
            registrar("alfred", "resposta", _flow_state_now().value, reply)
            resumo = texto_resumo_hoje()
            if resumo:
                print(f"ALFRED: {resumo}", flush=True)
                _falar_resposta(resumo)
                esperar_tts()
                marcar_resumo_hoje()
            _falar_resposta(reply)
            esperar_tts()
            resposta_terminou()
        else:
            print("Não teve resposta", file=sys.stderr, flush=True)
            esperar_tts()
            resposta_terminou()
        if encerrar:
            return
