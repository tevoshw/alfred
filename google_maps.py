"""Google Maps: procurar lugar, calcular caminho e montar o link da rota."""

from __future__ import annotations

import json
import os
import unicodedata
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from fluxo import _load_env

_MODOS_API = {
    "carro": "DRIVE",
    "drive": "DRIVE",
    "driving": "DRIVE",
    "a pe": "WALK",
    "pe": "WALK",
    "andando": "WALK",
    "caminhando": "WALK",
    "walk": "WALK",
    "walking": "WALK",
    "onibus": "TRANSIT",
    "transporte": "TRANSIT",
    "metro": "TRANSIT",
    "transit": "TRANSIT",
    "bicicleta": "BICYCLE",
    "bike": "BICYCLE",
    "bicycling": "BICYCLE",
}

_MODOS_URL = {
    "DRIVE": "driving",
    "WALK": "walking",
    "TRANSIT": "transit",
    "BICYCLE": "bicycling",
}

_MODOS_FALA = {
    "DRIVE": "de carro",
    "WALK": "a pé",
    "TRANSIT": "de ônibus",
    "BICYCLE": "de bicicleta",
}


class MapsErro(RuntimeError):
    """Falha ao falar com o Google Maps."""


def _chave() -> str:
    _load_env(Path(__file__).with_name(".env"))
    chave = os.environ.get("GOOGLE_MAPS_KEY", "").strip()
    if not chave:
        raise MapsErro("Falta GOOGLE_MAPS_KEY no .env para consultar o Google Maps.")
    return chave


def _post(url: str, corpo: dict, mascara: str) -> dict:
    pedido = Request(
        url,
        data=json.dumps(corpo).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Goog-Api-Key": _chave(),
            "X-Goog-FieldMask": mascara,
        },
        method="POST",
    )
    try:
        with urlopen(pedido, timeout=20) as resposta:
            return json.loads(resposta.read().decode("utf-8"))
    except HTTPError as exc:
        raise MapsErro(f"O Google Maps recusou a consulta: {exc.code}.") from exc
    except URLError as exc:
        raise MapsErro("Não consegui falar com o Google Maps.") from exc


def _sem_acento(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def modo_api(modo: str = "") -> str:
    bruto = _sem_acento(modo.strip().casefold())
    if not bruto:
        return "DRIVE"
    if bruto in _MODOS_API:
        return _MODOS_API[bruto]
    raise MapsErro("Diga o modo: carro, a pé, ônibus ou bicicleta.")


def _corpo_rota(
    origem: str,
    destino: str,
    modo: str = "",
    evitar_pedagio: bool = False,
    alternativa: bool = False,
) -> dict:
    viagem = modo_api(modo)
    corpo: dict = {
        "origin": {"address": origem.strip()},
        "destination": {"address": destino.strip()},
        "travelMode": viagem,
        "languageCode": "pt-BR",
    }
    if evitar_pedagio and viagem == "DRIVE":
        corpo["routeModifiers"] = {"avoidTolls": True}
    if alternativa and viagem == "DRIVE":
        corpo["computeAlternativeRoutes"] = True
    return corpo


def _texto_rota(origem: str, destino: str, rota: dict, modo: str) -> str:
    metros = int(rota.get("distanceMeters") or 0)
    duracao = str(rota.get("duration") or "")
    segundos = int(duracao.rstrip("s") or 0) if duracao.endswith("s") else 0
    minutos = max(1, round(segundos / 60)) if segundos else 0
    km = metros / 1000
    tempo = f"{minutos} min" if minutos else "tempo não informado"
    return (
        f"De {origem.strip()} até {destino.strip()}: {km:.1f} km, "
        f"cerca de {tempo} {_MODOS_FALA[modo]}."
    )


def search_place(consulta: str) -> str:
    busca = consulta.strip()
    if not busca:
        raise MapsErro("Diga o lugar que você quer procurar.")
    dados = _post(
        "https://places.googleapis.com/v1/places:searchText",
        {"textQuery": busca, "languageCode": "pt-BR", "maxResultCount": 3},
        "places.displayName,places.formattedAddress,places.currentOpeningHours.openNow",
    )
    lugares = dados.get("places") or []
    if not lugares:
        return f"Não achei o lugar {busca}."
    linhas = []
    for lugar in lugares:
        nome = (lugar.get("displayName") or {}).get("text") or busca
        endereco = lugar.get("formattedAddress") or "endereço não informado"
        aberto = (lugar.get("currentOpeningHours") or {}).get("openNow")
        if aberto is True:
            estado = "aberto agora"
        elif aberto is False:
            estado = "fechado agora"
        else:
            estado = "horário não informado"
        linhas.append(f"{nome}, {endereco}, {estado}")
    return "Lugares: " + "; ".join(linhas) + "."


def route(
    origem: str,
    destino: str,
    modo: str = "",
    evitar_pedagio: bool = False,
    alternativa: bool = False,
) -> str:
    if not origem.strip() or not destino.strip():
        raise MapsErro("Para calcular o caminho, preciso da origem e do destino.")
    viagem = modo_api(modo)
    dados = _post(
        "https://routes.googleapis.com/directions/v2:computeRoutes",
        _corpo_rota(origem, destino, modo, evitar_pedagio, alternativa),
        "routes.duration,routes.distanceMeters",
    )
    rotas = dados.get("routes") or []
    if not rotas:
        return f"Não achei caminho de {origem.strip()} até {destino.strip()}."
    linhas = [_texto_rota(origem, destino, rotas[0], viagem)]
    if alternativa and len(rotas) > 1:
        mais_curta = min(rotas, key=lambda item: int(item.get("distanceMeters") or 0))
        if mais_curta is not rotas[0]:
            linhas.append("Rota alternativa mais curta: " + _texto_rota(origem, destino, mais_curta, viagem))
        else:
            linhas.append("A rota padrão já é a mais curta entre as opções.")
        if mais_curta is rotas[0] and len(rotas) > 1:
            outra = rotas[1]
            linhas.append("Outra opção: " + _texto_rota(origem, destino, outra, viagem))
    if viagem in {"WALK", "BICYCLE"}:
        linhas.append("Caminhos a pé ou de bicicleta podem não ter calçada ou ciclovia em todo o trecho.")
    return " ".join(linhas)


def url_rota(
    origem: str = "",
    destino: str = "",
    modo: str = "",
    iniciar: bool = False,
) -> str:
    if not destino.strip():
        raise MapsErro("Diga o destino.")
    params = {
        "api": "1",
        "destination": destino.strip(),
        "travelmode": _MODOS_URL[modo_api(modo)],
    }
    if origem.strip():
        params["origin"] = origem.strip()
    if iniciar:
        params["dir_action"] = "navigate"
    return "https://www.google.com/maps/dir/?" + urlencode(params)


def open_route(
    origem: str = "",
    destino: str = "",
    modo: str = "",
    iniciar: bool = False,
) -> str:
    import navegador

    endereco = url_rota(origem, destino, modo, iniciar)
    onde = navegador.abrir_url(endereco)
    if iniciar:
        return f"Abri a rota no Maps, no {onde}."
    return f"Mostrei a rota no Maps, no {onde}."
