"""Tools do agente e o estado dos objetos da casa."""

import threading
from datetime import datetime

from langchain_core.tools import tool

import google_agenda
from fluxo import pedir_idle

casa: dict[str, bool] = {}
_casa_lock = threading.Lock()


@tool
def horario() -> str:
    """Diz a data e a hora atuais."""
    return datetime.now().strftime("%d/%m/%Y %H:%M")


@tool
def luz(comodo: str, objeto: str, acao: str) -> str:
    """Liga ou desliga uma luz. acao é 'ligar' ou 'desligar'."""
    if acao not in ("ligar", "desligar"):
        return "Ação inválida. Use ligar ou desligar."
    chave = f"luz:{comodo.casefold()}:{objeto.casefold()}"
    with _casa_lock:
        casa[chave] = acao == "ligar"
    estado = "ligada" if acao == "ligar" else "desligada"
    return f"{objeto} do {comodo} {estado}."


@tool
def abertura(comodo: str, objeto: str, acao: str) -> str:
    """Abre ou fecha um objeto da casa, como portão ou porta. acao é 'abrir' ou 'fechar'."""
    if acao not in ("abrir", "fechar"):
        return "Ação inválida. Use abrir ou fechar."
    chave = f"abertura:{comodo.casefold()}:{objeto.casefold()}"
    with _casa_lock:
        casa[chave] = acao == "abrir"
    estado = "aberto" if acao == "abrir" else "fechado"
    return f"{objeto} do {comodo} {estado}."


@tool
def computador(comodo: str, objeto: str, acao: str) -> str:
    """Liga, desliga ou reinicia um computador. acao é 'ligar', 'desligar' ou 'reiniciar'."""
    if acao not in ("ligar", "desligar", "reiniciar"):
        return "Ação inválida. Use ligar, desligar ou reiniciar."
    chave = f"computador:{comodo.casefold()}:{objeto.casefold()}"
    with _casa_lock:
        casa[chave] = acao != "desligar"
    estado = {"ligar": "ligado", "desligar": "desligado", "reiniciar": "reiniciado"}[acao]
    return f"{objeto} do {comodo} {estado}."


@tool
def dormir() -> str:
    """Encerra a conversa e faz o Alfred voltar a dormir.
    Use só quando a pessoa quiser dispensar o Alfred, por exemplo
    'pode dormir', 'tchau', 'era só isso' ou 'pode descansar'.
    Não use para luz, porta, portão ou computador."""
    pedir_idle()
    return "Pedido para voltar a dormir registrado."


def _erro_agenda(exc: Exception) -> str:
    return str(exc)


@tool
def add_weekly(titulo: str, dias: str, horario: str) -> str:
    """Cria no Google Agenda uma rotina fixa que se repete toda semana.
    dias: segunda, quarta. horario: 19:00. Se faltar o horário, não invente."""
    try:
        return google_agenda.add_weekly(titulo, dias, horario)
    except Exception as exc:
        return _erro_agenda(exc)


@tool
def add_event(titulo: str, data: str, horario: str) -> str:
    """Cria no Google Agenda um compromisso avulso.
    data: hoje, amanhã, daqui a 14 dias, DD/MM/AAAA. horario: 19:00."""
    try:
        return google_agenda.add_event(titulo, data, horario)
    except Exception as exc:
        return _erro_agenda(exc)


@tool
def list_day(data: str = "") -> str:
    """Lista o Google Agenda de uma data. Sem data, lista hoje."""
    try:
        return google_agenda.list_day(data)
    except Exception as exc:
        return _erro_agenda(exc)


@tool
def update_event(
    evento: str,
    titulo: str = "",
    data: str = "",
    horario: str = "",
    serie: bool = False,
) -> str:
    """Muda um evento do Google Agenda. evento é o id ou o título.
    serie=True altera a rotina inteira. Sem isso, altera só aquela ocorrência."""
    try:
        return google_agenda.update_event(evento, titulo, data, horario, serie)
    except Exception as exc:
        return _erro_agenda(exc)


@tool
def delete_event(evento: str, data: str = "", serie: bool = False) -> str:
    """Apaga um evento do Google Agenda. evento é o id ou o título.
    serie=True apaga a rotina inteira. Sem isso, apaga só aquela ocorrência."""
    try:
        return google_agenda.delete_event(evento, data, serie)
    except Exception as exc:
        return _erro_agenda(exc)
