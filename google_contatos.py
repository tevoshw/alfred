"""Contatos Google: procurar por nome e criar contato."""

from __future__ import annotations

from google_conta import ContaErro, servico


class ContatosErro(RuntimeError):
    """Falha ao falar com os contatos do Google."""


def _servico():
    try:
        return servico("people", "v1")
    except ContaErro as exc:
        raise ContatosErro(str(exc)) from exc


def _campo(pessoa: dict, chave: str, interno: str) -> str:
    itens = pessoa.get(chave) or []
    if not itens:
        return ""
    return itens[0].get(interno) or ""


def find_contact(nome: str) -> str:
    busca = nome.strip()
    if not busca:
        raise ContatosErro("Diga o nome do contato.")
    resposta = (
        _servico()
        .people()
        .searchContacts(query=busca, readMask="names,emailAddresses,phoneNumbers", pageSize=5)
        .execute()
    )
    achados = resposta.get("results") or []
    if not achados:
        return f"Não achei o contato {busca}."
    linhas = []
    for item in achados:
        pessoa = item.get("person") or {}
        nome_achado = _campo(pessoa, "names", "displayName") or busca
        telefone = _campo(pessoa, "phoneNumbers", "value")
        email = _campo(pessoa, "emailAddresses", "value")
        partes = [nome_achado]
        if telefone:
            partes.append(f"telefone {telefone}")
        if email:
            partes.append(f"e-mail {email}")
        linhas.append(", ".join(partes))
    return "Contatos: " + "; ".join(linhas) + "."


def add_contact(nome: str, telefone: str = "", email: str = "") -> str:
    if not nome.strip():
        raise ContatosErro("O contato precisa de um nome.")
    if not telefone.strip() and not email.strip():
        raise ContatosErro("Para salvar o contato, preciso do telefone ou do e-mail.")
    corpo: dict = {"names": [{"givenName": nome.strip()}]}
    if telefone.strip():
        corpo["phoneNumbers"] = [{"value": telefone.strip()}]
    if email.strip():
        if "@" not in email:
            raise ContatosErro("O e-mail do contato não parece válido.")
        corpo["emailAddresses"] = [{"value": email.strip()}]
    _servico().people().createContact(body=corpo).execute()
    return f"Salvei o contato {nome.strip()}."
