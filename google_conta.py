"""Login Google compartilhado: um token para Agenda, Tasks, Gmail, Contatos e Drive."""

from __future__ import annotations

import json
import threading
from pathlib import Path

_RAIZ = Path(__file__).resolve().parent
_CREDENTIALS = _RAIZ / "credentials.json"
_TOKEN = _RAIZ / "token.json"

ESCOPOS = [
    "https://www.googleapis.com/auth/calendar",
    "https://www.googleapis.com/auth/tasks",
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/contacts",
    "https://www.googleapis.com/auth/drive",
    "https://www.googleapis.com/auth/documents",
]

_lock = threading.RLock()
_creds = None
_servicos: dict[tuple[str, str], object] = {}


class ContaErro(RuntimeError):
    """Falha ao entrar na conta Google."""


def _escopos_do_token() -> set[str]:
    if not _TOKEN.exists():
        return set()
    try:
        dados = json.loads(_TOKEN.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    brutos = dados.get("scopes") or dados.get("scope") or []
    if isinstance(brutos, str):
        return {parte for parte in brutos.split() if parte}
    return {str(item) for item in brutos}


def credenciais():
    """Autentica uma vez e reutiliza o token salvo."""
    global _creds
    with _lock:
        if _creds is not None and _creds.valid:
            return _creds
        try:
            from google.auth.transport.requests import Request
            from google.oauth2.credentials import Credentials
            from google_auth_oauthlib.flow import InstalledAppFlow
        except ImportError as exc:
            raise ContaErro(
                "Faltam as bibliotecas do Google. Instale google-api-python-client e google-auth-oauthlib."
            ) from exc

        if not _CREDENTIALS.exists():
            raise ContaErro(
                "Falta credentials.json na pasta do Alfred. "
                "Baixe o cliente OAuth de aplicativo para computador no Google Cloud e salve com esse nome."
            )

        creds = None
        if _TOKEN.exists() and set(ESCOPOS).issubset(_escopos_do_token()):
            creds = Credentials.from_authorized_user_file(str(_TOKEN), ESCOPOS)
        if creds is None or not creds.valid:
            if (
                creds is not None
                and creds.expired
                and creds.refresh_token
                and set(ESCOPOS).issubset(_escopos_do_token())
            ):
                creds.refresh(Request())
            else:
                fluxo = InstalledAppFlow.from_client_secrets_file(str(_CREDENTIALS), ESCOPOS)
                creds = fluxo.run_local_server(port=0)
            _TOKEN.write_text(creds.to_json(), encoding="utf-8")
        _creds = creds
        return _creds


def servico(nome: str, versao: str):
    """Devolve o cliente da API pedida, autenticado com o token da casa."""
    chave = (nome, versao)
    with _lock:
        if chave in _servicos:
            return _servicos[chave]
        try:
            from googleapiclient.discovery import build
        except ImportError as exc:
            raise ContaErro(
                "Faltam as bibliotecas do Google. Instale google-api-python-client e google-auth-oauthlib."
            ) from exc
        cliente = build(nome, versao, credentials=credenciais(), cache_discovery=False)
        _servicos[chave] = cliente
        return cliente
