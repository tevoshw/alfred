"""Agente e a thread que consome os prompts prontos."""

# Libs padrões
import os
import sys
import threading
from datetime import datetime
from pathlib import Path

# Importa as classes necessárias do langchain
from langchain_core.messages import RemoveMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
from langchain.agents.middleware import before_model

# Func de outros arquivos
from filas import prompt_queue
from fluxo import FlowState, _load_env, _set_flow_state
 
casa: dict[str, bool] = {}
_casa_lock = threading.Lock()
# Define o agente
_agent = None
# Define o lock do agente
_agent_lock = threading.Lock()

# Cria o checkpoint para manter o contexto do thread
checkpointer = InMemorySaver()
# Define o número de turnos para manter o contexto do thread
TURNOS = 30
# Define o ID do thread
THREAD_ID = "alfred"

@before_model
def manter_ultimos_turnos(state: dict):
    """Apaga do histórico o que ficou antes dos últimos 10 turnos."""

    # Pega todas as messages do estado
    messages = state["messages"]

    # Define quais messages são humanos
    humanos = [i for i, message in enumerate(messages) if getattr(message, "type", None) == "human"]

    # Se o número de humanos for menor ou igual a TURNOS, retorna o estado sem alterações
    if len(humanos) <= TURNOS:
        return {}
    
    # Define o corte para o número de turnos
    corte = humanos[-TURNOS]

    # Define quais messages serão removidas
    remover = [
        RemoveMessage(id=message.id)
        for message in messages[:corte]
        if getattr(message, "id", None)
    ]
    return {"messages": remover}


@tool
def horario() -> str:
    """Diz a data e a hora atuais."""
    return datetime.now().strftime("%d/%m/%Y %H:%M")


# Função para chamar API GROK
def _grok_base_url(url: str) -> str:
    url = url.rstrip("/")
    suffix = "/chat/completions"
    if url.endswith(suffix):
        url = url[: -len(suffix)]
    return url


# Função para criar o agente
def _get_agent():
    """Um agente só, reutilizado. As tools rodam nesta mesma thread da LLM."""
    global _agent
    
    # Trava a thread para evitar concorrência
    with _agent_lock:

        # Se o agente já foi criado, retorna ele
        if _agent is not None:
            return _agent
        
        # Carrega as variáveis de ambiente
        _load_env(Path(__file__).with_name(".env"))

        # Pega as chaves da API GROK
        api_key = os.environ.get("GROK_API_KEY", "")
        model = os.environ.get("LLM_MODEL", "")
        url = os.environ.get("GROK_URL", "")

        # Verifica se as chaves estão presentes
        if not api_key:
            raise RuntimeError("GROK_API_KEY ausente no .env")
        if not model or not url:
            raise RuntimeError("LLM_MODEL ou GROK_URL ausente no .env")
        
        # Cria o LLM
        llm = ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=_grok_base_url(url),
            timeout=120,
        )

        # Cria o agente
        _agent = create_agent(
            llm,
            tools=[horario],
            checkpointer=checkpointer,
            middleware=[manter_ultimos_turnos],
        )

        # Retorna o agente
        return _agent


def chamar_llm(prompt: str) -> str:
    """Chama o agente com o prompt."""

    # Chama o agente, colocando no thread ID, para manter o contexto do thread
    result = _get_agent().invoke(
        {"messages": [("user", prompt)]},
        config={"configurable": {"thread_id": THREAD_ID}},
    )

    # Pega o conteúdo da última mensagem
    content = result["messages"][-1].content

    # Se o conteúdo for uma lista, concatena as partes
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content).strip()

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
            print(f"ALFRED: {reply}", flush=True)
            resposta_terminou()
        else:
            print("Não teve resposta", file=sys.stderr, flush=True)
            # Se o agente não respondeu, coloca o estado como inativo
            resposta_terminou()
