"""Google Tradutor: traduz um texto com a chave do .env."""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from fluxo import _load_env

_IDIOMAS = {
    "portugues": "pt",
    "português": "pt",
    "pt": "pt",
    "ingles": "en",
    "inglês": "en",
    "en": "en",
    "espanhol": "es",
    "es": "es",
    "frances": "fr",
    "francês": "fr",
    "fr": "fr",
    "italiano": "it",
    "it": "it",
    "alemao": "de",
    "alemão": "de",
    "de": "de",
    "japones": "ja",
    "japonês": "ja",
    "ja": "ja",
    "chines": "zh-CN",
    "chinês": "zh-CN",
    "zh": "zh-CN",
    "coreano": "ko",
    "ko": "ko",
}


class TradutorErro(RuntimeError):
    """Falha ao falar com o Google Tradutor."""


def _chave() -> str:
    _load_env(Path(__file__).with_name(".env"))
    chave = os.environ.get("GOOGLE_MAPS_KEY", "").strip()
    if not chave:
        raise TradutorErro("Falta GOOGLE_MAPS_KEY no .env para consultar o Google Tradutor.")
    return chave


def _codigo(idioma: str) -> str:
    nome = idioma.strip().casefold()
    if not nome:
        raise TradutorErro("Diga o idioma para traduzir.")
    if nome in _IDIOMAS:
        return _IDIOMAS[nome]
    if len(nome) in (2, 5) and nome.replace("-", "").isalpha():
        return idioma.strip()
    raise TradutorErro(f"Não reconheci o idioma {idioma.strip()}.")


def translate(texto: str, idioma: str) -> str:
    frase = texto.strip()
    if not frase:
        raise TradutorErro("Diga o texto que você quer traduzir.")
    destino = _codigo(idioma)
    pedido = Request(
        "https://translation.googleapis.com/language/translate/v2",
        data=json.dumps({"q": frase, "target": destino, "format": "text"}).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Goog-Api-Key": _chave(),
        },
        method="POST",
    )
    try:
        with urlopen(pedido, timeout=20) as resposta:
            dados = json.loads(resposta.read().decode("utf-8"))
    except HTTPError as exc:
        raise TradutorErro(f"O Google Tradutor recusou a consulta: {exc.code}.") from exc
    except URLError as exc:
        raise TradutorErro("Não consegui falar com o Google Tradutor.") from exc
    traducoes = ((dados.get("data") or {}).get("translations")) or []
    if not traducoes:
        raise TradutorErro("O Google Tradutor não devolveu a tradução.")
    traduzido = (traducoes[0].get("translatedText") or "").strip()
    if not traduzido:
        raise TradutorErro("O Google Tradutor não devolveu a tradução.")
    return f"Tradução: {traduzido}"
