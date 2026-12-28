"""YouTube: procurar vídeo e devolver título e link."""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from fluxo import _load_env


class YoutubeErro(RuntimeError):
    """Falha ao falar com o YouTube."""


def _chave() -> str:
    _load_env(Path(__file__).with_name(".env"))
    chave = os.environ.get("GOOGLE_MAPS_KEY", "").strip()
    if not chave:
        raise YoutubeErro("Falta GOOGLE_MAPS_KEY no .env para consultar o YouTube.")
    return chave


def search_video(consulta: str) -> str:
    busca = consulta.strip()
    if not busca:
        raise YoutubeErro("Diga o que você quer procurar no YouTube.")
    parametros = urlencode(
        {
            "part": "snippet",
            "type": "video",
            "maxResults": 3,
            "q": busca,
            "key": _chave(),
        }
    )
    try:
        with urlopen(f"https://www.googleapis.com/youtube/v3/search?{parametros}", timeout=20) as resposta:
            dados = json.loads(resposta.read().decode("utf-8"))
    except HTTPError as exc:
        raise YoutubeErro(f"O YouTube recusou a consulta: {exc.code}.") from exc
    except URLError as exc:
        raise YoutubeErro("Não consegui falar com o YouTube.") from exc
    itens = dados.get("items") or []
    if not itens:
        return f"Não achei vídeo sobre {busca}."
    linhas = []
    for item in itens:
        video_id = (item.get("id") or {}).get("videoId") or ""
        titulo = (item.get("snippet") or {}).get("title") or "sem título"
        if video_id:
            linhas.append(f"{titulo}: https://www.youtube.com/watch?v={video_id}")
    if not linhas:
        return f"Não achei vídeo sobre {busca}."
    return "Vídeos: " + "; ".join(linhas) + "."
