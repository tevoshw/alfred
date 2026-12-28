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
from langchain_core.messages import RemoveMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent

# Func de outros arquivos
from banco import registrar
from ponte import notificar_resposta
from filas import (
    concluir_resumo_idle,
    entrada_pendente,
    esperar_bloco_idle,
    esperar_entrada,
    consumir_corte_celular,
    fala_em_curso,
    fala_vad_ms,
    falhar_resumo_idle,
    fechar_turno_celular,
    prompt_queue,
    publicar_texto,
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
from vad import CORTE_FALA_MS
from tools import (
    abertura,
    add_contact,
    add_event,
    add_task,
    add_weekly,
    complete_task,
    computador,
    create_doc,
    default_browser,
    delete_event,
    delete_task,
    dormir,
    find_contact,
    horario,
    list_day,
    list_mail,
    list_tasks,
    luz,
    open_route,
    open_site,
    read_doc,
    read_mail,
    read_page,
    route,
    search_files,
    search_place,
    search_site,
    search_video,
    send_mail,
    translate,
    update_event,
    weather,
)
from tts import (
    definir_destino,
    enfileirar_fala,
    esperar_fala_parar,
    interromper_fala,
    marcar_resposta,
    pcm_remoto,
    tts_em_curso,
)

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
                add_task,
                list_tasks,
                complete_task,
                delete_task,
                list_mail,
                read_mail,
                send_mail,
                find_contact,
                add_contact,
                search_place,
                route,
                open_route,
                search_files,
                read_doc,
                create_doc,
                search_video,
                translate,
                weather,
                default_browser,
                open_site,
                search_site,
                read_page,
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


def chamar_llm(prompt: str, thread_id: str = THREAD_ID) -> str:
    """Chama o agente e imprime a resposta enquanto ela chega."""
    marcar_query()

    partes: list[str] = []
    comecou = False
    tools_vistas: set[str] = set()
    tools_pendentes: dict[str, dict] = {}
    resultados_vistos: set[str] = set()
    for token, meta in _get_agent().stream(
        {"messages": [("user", prompt)]},
        config={"configurable": {"thread_id": thread_id}},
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
    """Manda a resposta final ao TTS de uma vez, para a entonação não recomeçar."""
    marcar_resposta(texto)
    enfileirar_fala(texto)


def _drenar_textos() -> list[tuple[str, str]] | None:
    """Tira da fila as falas que chegaram durante o processamento."""
    extras: list[tuple[str, str]] = []
    while True:
        try:
            item = text_queue.get_nowait()
        except queue.Empty:
            return extras
        if item is None:
            text_queue.put(None)
            return None
        texto, origem = item
        texto = texto.strip()
        if texto:
            extras.append((texto, origem))


def separar_falas_do_turno(
    extras: list[tuple[str, str]],
    origem_turno: str,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Separa a continuação do mesmo servidor das falas que esperam outro turno."""
    mesmas: list[tuple[str, str]] = []
    outras: list[tuple[str, str]] = []
    for texto, origem in extras:
        if origem == origem_turno:
            mesmas.append((texto, origem))
        else:
            outras.append((texto, origem))
    return mesmas, outras


def _origem_da_leva(origens: list[str]) -> str:
    """A resposta sai no servidor que abriu o turno."""
    return origens[0] if origens else "pc"


def _prompt_da_leva(textos: list[str]) -> str:
    junto = "\n".join(textos)
    return montar_prompt(
        "O usuário falou isto em partes. Trate como um único pedido:\n" + junto
    )


def _config_thread() -> dict:
    return {"configurable": {"thread_id": THREAD_ID}}


def _ids_mensagens() -> set[str]:
    """Ids que já estavam no histórico antes desta chamada."""
    estado = _get_agent().get_state(_config_thread())
    mensagens = (estado.values or {}).get("messages") or []
    return {mid for mid in (getattr(m, "id", None) for m in mensagens) if mid}


def _descartar_chamada(ids_antes: set[str]) -> None:
    """Tira do histórico a resposta que não foi falada. O resumo do IDLE fica."""
    consumir_pedido_idle()
    estado = _get_agent().get_state(_config_thread())
    mensagens = (estado.values or {}).get("messages") or []
    remover = []
    for mensagem in mensagens:
        mid = getattr(mensagem, "id", None)
        if not mid or mid in ids_antes:
            continue
        if getattr(mensagem, "additional_kwargs", {}).get("resumo_idle"):
            continue
        remover.append(RemoveMessage(id=mid))
    if remover:
        _get_agent().update_state(_config_thread(), {"messages": remover})
    print("resposta descartada: ainda havia fala", flush=True)


def _esperar_frases_fecharem(origem_turno: str) -> None:
    """Segura enquanto o mesmo servidor ainda está fechando uma frase."""
    avisou = False
    while fala_em_curso(origem_turno):
        if not avisou:
            print("fala em curso: a resposta espera a frase fechar", flush=True)
            avisou = True
        esperar_entrada(0.05)


def _juntar_falas(
    leva: list[str],
    reply: str | None,
    ids_antes: set[str],
    origens: list[str],
    origem_turno: str,
) -> tuple[str | None, set[str], bool]:
    """Espera a entrada quieta. Se chegou fala nova do mesmo servidor, responde a leva."""
    while True:
        _esperar_frases_fecharem(origem_turno)
        extras = _drenar_textos()
        if extras is None:
            return reply, ids_antes, True
        mesmas, outras = separar_falas_do_turno(extras, origem_turno)
        for texto, origem in outras:
            publicar_texto((texto, origem))
        if not mesmas:
            if entrada_pendente(origem_turno):
                continue
            return reply, ids_antes, False
        for extra, origem_extra in mesmas:
            registrar("user", "pergunta", _flow_state_now().value, extra)
            origens.append(origem_extra)
        if reply:
            _descartar_chamada(ids_antes)
        leva.extend(extra for extra, _origem in mesmas)
        ids_antes = _ids_mensagens()
        reply = chamar_llm(_prompt_da_leva(leva))


def _esperar_tts_ou_corte(origem_turno: str) -> bool:
    """Espera o TTS. Corta no PC com 1 s de fala, e no celular com pedido novo."""
    while tts_em_curso():
        if origem_turno == "pc" and fala_vad_ms() >= CORTE_FALA_MS:
            interromper_fala()
            esperar_fala_parar()
            return True
        if origem_turno != "pc" and consumir_corte_celular(origem_turno):
            interromper_fala()
            esperar_fala_parar()
            return True
        esperar_entrada(0.02)
    if origem_turno != "pc":
        consumir_corte_celular(origem_turno)
    return False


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
        prompt, texto, origem = item
        origem_turno = origem or "pc"
        leva = [texto]
        origens = [origem_turno]
        reply = None
        ids_antes: set[str] = set()
        encerrar = False
        definir_destino(origem_turno)
        try:
            ids_antes = _ids_mensagens()
            reply = chamar_llm(prompt)
            reply, ids_antes, encerrar = _juntar_falas(
                leva, reply, ids_antes, origens, origem_turno
            )
            while reply and not encerrar:
                if entrada_pendente(origem_turno):
                    reply, ids_antes, encerrar = _juntar_falas(
                        leva, reply, ids_antes, origens, origem_turno
                    )
                    continue
                definir_destino(origem_turno)
                resumo = texto_resumo_hoje()
                if resumo:
                    print(f"ALFRED: {resumo}", flush=True)
                    _falar_resposta(resumo)
                    if _esperar_tts_ou_corte(origem_turno):
                        reply, ids_antes, encerrar = _juntar_falas(
                            leva, reply, ids_antes, origens, origem_turno
                        )
                        continue
                    marcar_resumo_hoje()
                _falar_resposta(reply)
                if not _esperar_tts_ou_corte(origem_turno):
                    registrar("alfred", "resposta", _flow_state_now().value, reply)
                    notificar_resposta(
                        reply,
                        origem_turno,
                        pcm_remoto() if origem_turno != "pc" else b"",
                    )
                    break
                reply, ids_antes, encerrar = _juntar_falas(
                    leva, reply, ids_antes, origens, origem_turno
                )
        except Exception as exc:
            print(f"LLM: {exc}", file=sys.stderr, flush=True)
            reply = None

        if not reply:
            print("Não teve resposta", file=sys.stderr, flush=True)
        resposta_terminou()
        if origem_turno != "pc":
            fechar_turno_celular(origem_turno)
        definir_destino("pc")
        if encerrar:
            return
