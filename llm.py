"""Agente e a thread que consome os prompts prontos."""

# Libs padrões
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

# Importa as classes necessárias do langchain
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call

# Func de outros arquivos
from filas import prompt_queue
from fluxo import FlowState, _load_env, _set_flow_state
from prompts import SYSTEM_PROMPT
 
casa: dict[str, bool] = {}
_casa_lock = threading.Lock()
# Define o agente
_agent = None
# Define o lock do agente
_agent_lock = threading.Lock()

# Cria o checkpoint para manter o contexto do thread
checkpointer = InMemorySaver()

# Define o número de turnos que o modelo enxerga
TURNOS = 30

# Silêncio que zera a janela enviada ao modelo
JANELA_S = 45 * 60

# Define o ID do thread
THREAD_ID = "alfred"

# Instante da última query e se esta chamada começa do zero
_ultimo: float | None = None
_do_zero = False


@wrap_model_call
def janela_de_contexto(request, handler):
    """Manda só os últimos 30 turnos. Depois de 45 min sem query, manda só a atual."""

    # Request é o state completo
    # Pega as todas as messages do state
    messages = request.messages

    # Separa as messages humanas
    humanos = [i for i, message in enumerate(messages) if getattr(message, "type", None) == "human"]

    # Se não houver messages humanas, retorna o state completo
    if not humanos:
        return handler(request)

    # Se _do_zero é True, pega a última message humana (query nova)
    # Ou seja, se ja existir última query e ja passou de 45min
    if _do_zero:
        inicio = humanos[-1]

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
            middleware=[janela_de_contexto],
            checkpointer=checkpointer,
            system_prompt=SYSTEM_PROMPT,
        )

        # Retorna o agente
        return _agent


def chamar_llm(prompt: str) -> str:
    """Chama o agente com o prompt."""
    global _ultimo, _do_zero

    # Começa a contar o tempo de silêncio
    agora = time.monotonic() # 100

    # Verifica se o tempo de silêncio é maior que a janela de contexto
    _do_zero = _ultimo is not None and agora - _ultimo > JANELA_S # 100 - 40 == 60 > 45

    # Atualiza o tempo de silêncio
    _ultimo = agora # 40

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
