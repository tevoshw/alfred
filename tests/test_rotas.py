"""Links de rota, modo de viagem e recusa sem destino."""

import google_maps
import pytest


def test_link_de_carro_com_origem_e_destino():
    url = google_maps.url_rota("Araçatuba", "São Paulo", "carro")
    assert url.startswith("https://www.google.com/maps/dir/?")
    assert "api=1" in url
    assert "Ara" in url
    assert "Paulo" in url
    assert "travelmode=driving" in url
    assert "dir_action" not in url


def test_link_a_pe():
    url = google_maps.url_rota("Centro", "Praça Rui Barbosa", "a pé")
    assert "travelmode=walking" in url


def test_iniciar_coloca_dir_action():
    url = google_maps.url_rota("Casa", "Trabalho", iniciar=True)
    assert "dir_action=navigate" in url


def test_sem_destino_pede_o_destino():
    with pytest.raises(google_maps.MapsErro, match="destino"):
        google_maps.url_rota("Araçatuba", "")
    with pytest.raises(google_maps.MapsErro, match="destino"):
        google_maps.open_route("Araçatuba", "")


def test_modo_e_pedagio_entram_no_pedido(monkeypatch):
    visto: dict = {}

    def falso_post(_url, corpo, _mascara):
        visto["corpo"] = corpo
        return {"routes": [{"distanceMeters": 1500, "duration": "180s"}]}

    monkeypatch.setattr(google_maps, "_post", falso_post)
    google_maps.route("A", "B", modo="a pé")
    assert visto["corpo"]["travelMode"] == "WALK"
    google_maps.route("A", "B", modo="carro", evitar_pedagio=True, alternativa=True)
    assert visto["corpo"]["travelMode"] == "DRIVE"
    assert visto["corpo"]["routeModifiers"] == {"avoidTolls": True}
    assert visto["corpo"]["computeAlternativeRoutes"] is True
