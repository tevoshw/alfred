"""Busca da agenda por título e horário, e recusa de URL inválida."""

import google_agenda
import navegador
import pytest


def test_titulo_falado_nao_parece_id():
    assert google_agenda._parece_id("academia") is False
    assert google_agenda._parece_id("Pizza com a tia Andréia") is False
    assert google_agenda._parece_id("6he4pk5n456oj90us6c6btdua0") is True


def test_busca_por_titulo_e_horario(monkeypatch):
    eventos = [
        {
            "id": "evt-academia",
            "summary": "academia",
            "start": {"dateTime": "2026-12-28T13:30:00-03:00"},
        },
        {
            "id": "evt-pizza",
            "summary": "Pizza com a tia Andréia",
            "start": {"dateTime": "2026-12-28T20:00:00-03:00"},
        },
    ]
    monkeypatch.setattr(google_agenda, "eventos_do_dia", lambda _dia: eventos)
    achado = google_agenda._achar_evento("academia", "hoje", "13:30")
    assert achado["id"] == "evt-academia"
    pizza = google_agenda._achar_evento("Pizza com a tia Andréia", "hoje", "20:00")
    assert pizza["id"] == "evt-pizza"


def test_id_inventado_cai_na_busca_por_titulo(monkeypatch):
    eventos = [
        {
            "id": "evt-pizza",
            "summary": "Pizza com a tia Andréia",
            "start": {"dateTime": "2026-12-28T20:00:00-03:00"},
        }
    ]
    monkeypatch.setattr(google_agenda, "eventos_do_dia", lambda _dia: eventos)
    achado = google_agenda._achar_evento("Pizza com a tia Andréia", "hoje")
    assert achado["id"] == "evt-pizza"


def test_read_page_pede_url():
    with pytest.raises(navegador.NavegadorErro, match="site"):
        navegador.read_page("")


def test_read_page_recusa_url_invalida():
    with pytest.raises(navegador.NavegadorErro, match="http"):
        navegador.read_page("ftp://exemplo.com")


def test_google_vira_google_com():
    assert "google.com" in navegador._resolver_site("Google")
    assert "google.com" in navegador._resolver_site("o Google")


def test_g1_vira_g1_globo():
    assert navegador._resolver_site("G1") == "https://g1.globo.com"


def test_busca_do_google_leva_a_consulta():
    url = navegador._url_busca("Google", "clima em Araçatuba")
    assert url.startswith("https://www.google.com/search?q=")
    assert "clima" in url
    assert "Ara" in url


def test_open_site_pede_nome():
    with pytest.raises(navegador.NavegadorErro, match="site"):
        navegador.open_site("")


def test_search_site_pede_consulta():
    with pytest.raises(navegador.NavegadorErro, match="pesquisar"):
        navegador.search_site("Google", "")


def test_extrai_exe_do_comando_brave():
    comando = r'"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe" --single-argument %1'
    assert navegador._extrair_exe(comando).endswith("brave.exe")


def test_navegador_padrao_e_o_do_windows():
    padrao = navegador.navegador_padrao()
    assert padrao.nome
    assert padrao.caminho.lower().endswith(".exe")
    assert padrao.motor in {"chromium", "firefox"}
    assert navegador.default_browser() == f"O navegador padrão é o {padrao.nome}."
