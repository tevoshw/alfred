"""Gmail: listar não lidos, ler um e-mail e enviar quando o pedido estiver completo."""

from __future__ import annotations

import base64
from email.mime.text import MIMEText

from google_conta import ContaErro, servico


class GmailErro(RuntimeError):
    """Falha ao falar com o Gmail."""


def _servico():
    try:
        return servico("gmail", "v1")
    except ContaErro as exc:
        raise GmailErro(str(exc)) from exc


def _cabecalho(mensagem: dict, nome: str) -> str:
    for item in (mensagem.get("payload") or {}).get("headers") or []:
        if (item.get("name") or "").casefold() == nome.casefold():
            return item.get("value") or ""
    return ""


def _texto(payload: dict) -> str:
    if payload.get("mimeType") == "text/plain" and payload.get("body", {}).get("data"):
        bruto = payload["body"]["data"]
        return base64.urlsafe_b64decode(bruto.encode("ascii")).decode("utf-8", errors="replace")
    for parte in payload.get("parts") or []:
        texto = _texto(parte)
        if texto:
            return texto
    return ""


def list_mail(consulta: str = "") -> str:
    busca = consulta.strip() or "is:unread"
    resposta = (
        _servico()
        .users()
        .messages()
        .list(userId="me", q=busca, maxResults=8)
        .execute()
    )
    ids = resposta.get("messages") or []
    if not ids:
        return "Não achei e-mail com esse pedido."
    linhas = []
    for item in ids:
        mensagem = (
            _servico()
            .users()
            .messages()
            .get(userId="me", id=item["id"], format="metadata", metadataHeaders=["From", "Subject"])
            .execute()
        )
        assunto = _cabecalho(mensagem, "Subject") or "sem assunto"
        remetente = _cabecalho(mensagem, "From") or "remetente desconhecido"
        linhas.append(f"{assunto}, de {remetente}, id {item['id']}")
    return "E-mails: " + "; ".join(linhas) + "."


def read_mail(email: str) -> str:
    chave = email.strip()
    if not chave:
        raise GmailErro("Diga o id ou o assunto do e-mail.")
    servico_gmail = _servico()
    if " " not in chave and len(chave) > 8:
        mensagem_id = chave
    else:
        achados = (
            servico_gmail.users()
            .messages()
            .list(userId="me", q=chave, maxResults=5)
            .execute()
            .get("messages")
            or []
        )
        if not achados:
            raise GmailErro(f"Não achei o e-mail {chave}.")
        if len(achados) > 1:
            raise GmailErro("Achei mais de um e-mail. Peça a lista e use o id.")
        mensagem_id = achados[0]["id"]
    mensagem = servico_gmail.users().messages().get(userId="me", id=mensagem_id, format="full").execute()
    assunto = _cabecalho(mensagem, "Subject") or "sem assunto"
    remetente = _cabecalho(mensagem, "From") or "remetente desconhecido"
    corpo = _texto(mensagem.get("payload") or {}).strip() or (mensagem.get("snippet") or "")
    if len(corpo) > 1200:
        corpo = corpo[:1200] + "..."
    return f"De {remetente}. Assunto: {assunto}. {corpo}"


def send_mail(para: str, assunto: str, texto: str) -> str:
    destino = para.strip()
    if "@" not in destino:
        raise GmailErro("Para enviar, preciso do e-mail do destinatário.")
    if not assunto.strip():
        raise GmailErro("Para enviar, preciso do assunto.")
    if not texto.strip():
        raise GmailErro("Para enviar, preciso do texto do e-mail.")
    carta = MIMEText(texto.strip(), "plain", "utf-8")
    carta["to"] = destino
    carta["subject"] = assunto.strip()
    bruto = base64.urlsafe_b64encode(carta.as_bytes()).decode("ascii")
    _servico().users().messages().send(userId="me", body={"raw": bruto}).execute()
    return f"Enviei o e-mail para {destino}, com o assunto {assunto.strip()}."
