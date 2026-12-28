"""Clima: acha o lugar no Maps e consulta a Weather API com a chave do .env."""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from fluxo import _load_env


class ClimaErro(RuntimeError):
    """Falha ao consultar o clima."""


def _chave() -> str:
    _load_env(Path(__file__).with_name(".env"))
    chave = os.environ.get("GOOGLE_MAPS_KEY", "").strip()
    if not chave:
        raise ClimaErro("Falta GOOGLE_MAPS_KEY no .env para consultar o clima.")
    return chave


def _lugar(consulta: str) -> tuple[str, float, float]:
    pedido = Request(
        "https://places.googleapis.com/v1/places:searchText",
        data=json.dumps(
            {"textQuery": consulta, "languageCode": "pt-BR", "maxResultCount": 1}
        ).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Goog-Api-Key": _chave(),
            "X-Goog-FieldMask": "places.displayName,places.formattedAddress,places.location",
        },
        method="POST",
    )
    try:
        with urlopen(pedido, timeout=20) as resposta:
            dados = json.loads(resposta.read().decode("utf-8"))
    except HTTPError as exc:
        raise ClimaErro(f"O Google Maps recusou a busca do lugar: {exc.code}.") from exc
    except URLError as exc:
        raise ClimaErro("Não consegui achar o lugar no Google Maps.") from exc
    lugares = dados.get("places") or []
    if not lugares:
        raise ClimaErro(f"Não achei o lugar {consulta}.")
    lugar = lugares[0]
    ponto = lugar.get("location") or {}
    lat = ponto.get("latitude")
    lng = ponto.get("longitude")
    if lat is None or lng is None:
        raise ClimaErro(f"Não achei a localização de {consulta}.")
    nome = (lugar.get("displayName") or {}).get("text") or consulta
    endereco = lugar.get("formattedAddress") or ""
    rotulo = f"{nome}, {endereco}" if endereco else nome
    return rotulo, float(lat), float(lng)


def weather(lugar: str) -> str:
    busca = lugar.strip()
    if not busca:
        raise ClimaErro("Diga a cidade ou o lugar para ver o clima.")
    nome, lat, lng = _lugar(busca)
    parametros = urlencode(
        {
            "key": _chave(),
            "location.latitude": f"{lat:.6f}",
            "location.longitude": f"{lng:.6f}",
            "languageCode": "pt-BR",
        }
    )
    try:
        with urlopen(
            f"https://weather.googleapis.com/v1/currentConditions:lookup?{parametros}",
            timeout=20,
        ) as resposta:
            dados = json.loads(resposta.read().decode("utf-8"))
    except HTTPError as exc:
        raise ClimaErro(f"O Google recusou a consulta do clima: {exc.code}.") from exc
    except URLError as exc:
        raise ClimaErro("Não consegui falar com o serviço de clima.") from exc

    condicao = ((dados.get("weatherCondition") or {}).get("description") or {}).get("text")
    temperatura = (dados.get("temperature") or {}).get("degrees")
    sensacao = (dados.get("feelsLikeTemperature") or {}).get("degrees")
    chuva = ((dados.get("precipitation") or {}).get("probability") or {}).get("percent")
    partes = [f"Clima em {nome}"]
    if condicao:
        partes.append(str(condicao))
    if temperatura is not None:
        partes.append(f"{round(float(temperatura))} graus")
    if sensacao is not None:
        partes.append(f"sensação de {round(float(sensacao))} graus")
    if chuva is not None:
        partes.append(f"chance de chuva {int(chuva)}%")
    if len(partes) == 1:
        raise ClimaErro("O serviço de clima não devolveu os dados.")
    return ": ".join([partes[0], ", ".join(partes[1:])]) + "."
