"""Google Tasks: criar, listar, concluir e apagar tarefas."""

from __future__ import annotations

from google_agenda import AgendaErro, formatar_data, parse_data
from google_conta import ContaErro, servico


class TasksErro(RuntimeError):
    """Falha ao falar com o Google Tasks."""


def _servico():
    try:
        return servico("tasks", "v1")
    except ContaErro as exc:
        raise TasksErro(str(exc)) from exc


def _lista_id(lista: str) -> tuple[str, str]:
    nome = lista.strip()
    listas = _servico().tasklists().list(maxResults=20).execute().get("items") or []
    if not listas:
        raise TasksErro("Não achei nenhuma lista no Google Tasks.")
    if not nome:
        primeira = listas[0]
        return primeira["id"], primeira.get("title") or "lista principal"
    alvo = nome.casefold()
    for item in listas:
        if (item.get("title") or "").casefold() == alvo:
            return item["id"], item.get("title") or nome
    raise TasksErro(f"Não achei a lista {nome}.")


def _tarefas(lista_id: str) -> list[dict]:
    return (
        _servico()
        .tasks()
        .list(tasklist=lista_id, showCompleted=False, maxResults=50)
        .execute()
        .get("items")
        or []
    )


def _achar(titulo: str, lista: str) -> tuple[str, dict]:
    if not titulo.strip():
        raise TasksErro("Diga o nome da tarefa.")
    lista_id, _nome = _lista_id(lista)
    alvo = titulo.strip().casefold()
    achadas = [item for item in _tarefas(lista_id) if alvo in (item.get("title") or "").casefold()]
    if not achadas:
        raise TasksErro(f"Não achei a tarefa {titulo.strip()}.")
    if len(achadas) > 1:
        nomes = ", ".join(item.get("title") or "sem título" for item in achadas[:5])
        raise TasksErro(f"Achei mais de uma tarefa: {nomes}. Diga o nome completo.")
    return lista_id, achadas[0]


def add_task(titulo: str, lista: str = "", data: str = "") -> str:
    if not titulo.strip():
        raise TasksErro("A tarefa precisa de um título.")
    lista_id, nome_lista = _lista_id(lista)
    corpo: dict = {"title": titulo.strip()}
    prazo = ""
    if data.strip():
        try:
            dia = parse_data(data)
        except AgendaErro as exc:
            raise TasksErro(str(exc)) from exc
        corpo["due"] = f"{dia.isoformat()}T00:00:00.000Z"
        prazo = f" para {formatar_data(dia)}"
    criada = _servico().tasks().insert(tasklist=lista_id, body=corpo).execute()
    return f"Salvei no Google Tasks: {criada.get('title')}{prazo}, na lista {nome_lista}."


def list_tasks(lista: str = "") -> str:
    lista_id, nome_lista = _lista_id(lista)
    itens = _tarefas(lista_id)
    if not itens:
        return f"A lista {nome_lista} não tem tarefa aberta."
    linhas = []
    for item in itens:
        titulo = item.get("title") or "sem título"
        due = item.get("due") or ""
        if due:
            linhas.append(f"{titulo}, prazo {due[:10]}")
        else:
            linhas.append(titulo)
    return f"Tarefas em {nome_lista}: " + "; ".join(linhas) + "."


def complete_task(titulo: str, lista: str = "") -> str:
    lista_id, item = _achar(titulo, lista)
    item["status"] = "completed"
    _servico().tasks().update(tasklist=lista_id, task=item["id"], body=item).execute()
    return f"Concluí a tarefa {item.get('title')}."


def delete_task(titulo: str, lista: str = "") -> str:
    lista_id, item = _achar(titulo, lista)
    _servico().tasks().delete(tasklist=lista_id, task=item["id"]).execute()
    return f"Apaguei a tarefa {item.get('title')}."
