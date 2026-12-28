"""Abre, pesquisa e lê sites no navegador padrão do usuário."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote_plus, urlparse

LIMITE_TEXTO = 1500

_MOTORES = {
    "brave.exe": ("Brave", "chromium"),
    "chrome.exe": ("Chrome", "chromium"),
    "msedge.exe": ("Edge", "chromium"),
    "opera.exe": ("Opera", "chromium"),
    "vivaldi.exe": ("Vivaldi", "chromium"),
    "chromium.exe": ("Chromium", "chromium"),
    "firefox.exe": ("Firefox", "firefox"),
}

_SITES = {
    "google": "https://www.google.com",
    "g1": "https://g1.globo.com",
    "youtube": "https://www.youtube.com",
    "globo": "https://www.globo.com",
    "uol": "https://www.uol.com.br",
    "wikipedia": "https://pt.wikipedia.org",
    "wikipédia": "https://pt.wikipedia.org",
    "gmail": "https://mail.google.com",
    "maps": "https://maps.google.com",
    "google maps": "https://maps.google.com",
    "mapa": "https://maps.google.com",
    "mapas": "https://maps.google.com",
    "github": "https://github.com",
}


class NavegadorErro(RuntimeError):
    """Falha ao abrir, pesquisar ou ler a página."""


@dataclass(frozen=True)
class NavegadorPadrao:
    nome: str
    caminho: str
    motor: str


def _sem_acento(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def _nome_limpo(nome: str) -> str:
    bruto = _sem_acento(nome.strip().casefold())
    bruto = re.sub(r"^(o|a|os|as|site|pagina|página)\s+", "", bruto)
    return re.sub(r"\s+", " ", bruto).strip()


def _url_ok(url: str) -> str:
    bruto = url.strip()
    if not bruto:
        raise NavegadorErro("Diga o site.")
    if "://" not in bruto:
        bruto = "https://" + bruto
    partes = urlparse(bruto)
    if partes.scheme not in {"http", "https"} or not partes.netloc:
        raise NavegadorErro("Só consigo abrir endereço http ou https.")
    return bruto


def _resolver_site(nome: str) -> str:
    bruto = nome.strip()
    if not bruto:
        raise NavegadorErro("Diga o site.")
    if "://" in bruto:
        return _url_ok(bruto)
    limpo = _nome_limpo(bruto)
    if not limpo:
        raise NavegadorErro("Diga o site.")
    if limpo in _SITES:
        return _SITES[limpo]
    sem_acento_sites = {_sem_acento(chave): url for chave, url in _SITES.items()}
    if limpo in sem_acento_sites:
        return sem_acento_sites[limpo]
    if " " not in limpo and "." in limpo:
        return _url_ok(limpo)
    raise NavegadorErro("Não reconheci o site. Diga o nome ou o endereço.")


def _url_busca(site: str, consulta: str) -> str:
    termo = consulta.strip()
    if not termo:
        raise NavegadorErro("Diga o que pesquisar.")
    base = _resolver_site(site)
    host = urlparse(base).netloc.casefold()
    q = quote_plus(termo)
    if "youtube.com" in host:
        return f"https://www.youtube.com/results?search_query={q}"
    if host.endswith("google.com") and "mail.google." not in host and "maps.google." not in host:
        return f"https://www.google.com/search?q={q}"
    if "maps.google." in host:
        return f"https://maps.google.com/maps?q={q}"
    if "g1.globo.com" in host or host.endswith("globo.com"):
        return f"https://g1.globo.com/busca/?q={q}"
    if "wikipedia.org" in host:
        return f"https://pt.wikipedia.org/w/index.php?search={q}"
    if "uol.com.br" in host:
        return f"https://busca.uol.com.br/result.html?q={q}"
    if "github.com" in host:
        return f"https://github.com/search?q={q}"
    if "mail.google.com" in host:
        return f"https://mail.google.com/mail/u/0/#search/{q}"
    return f"https://www.google.com/search?q={quote_plus(f'site:{host} {termo}')}"


def _extrair_exe(comando: str) -> str:
    bruto = comando.strip()
    if not bruto:
        raise NavegadorErro("Não achei o navegador padrão.")
    if bruto.startswith('"'):
        fim = bruto.find('"', 1)
        if fim == -1:
            raise NavegadorErro("Não achei o navegador padrão.")
        return bruto[1:fim]
    match = re.match(r"(.+?\.exe)", bruto, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    return bruto.split()[0]


def _progid_padrao() -> str:
    if sys.platform != "win32":
        raise NavegadorErro("Só consigo achar o navegador padrão no Windows.")
    import winreg

    for protocolo in ("https", "http"):
        chave = rf"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\{protocolo}\UserChoice"
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, chave) as key:
                progid, _ = winreg.QueryValueEx(key, "ProgId")
        except OSError:
            continue
        if isinstance(progid, str) and progid.strip():
            return progid.strip()
    raise NavegadorErro("Não achei o navegador padrão.")


def _comando_do_progid(progid: str) -> str:
    import winreg

    chave = rf"{progid}\shell\open\command"
    try:
        with winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, chave) as key:
            comando, _ = winreg.QueryValueEx(key, "")
    except OSError as exc:
        raise NavegadorErro("Não achei o navegador padrão.") from exc
    if not isinstance(comando, str) or not comando.strip():
        raise NavegadorErro("Não achei o navegador padrão.")
    return comando


def navegador_padrao() -> NavegadorPadrao:
    caminho = os.path.expandvars(_extrair_exe(_comando_do_progid(_progid_padrao())))
    exe = Path(caminho)
    if not exe.is_file():
        raise NavegadorErro(f"O navegador padrão não está instalado: {caminho}")
    nome_arquivo = exe.name.casefold()
    if nome_arquivo not in _MOTORES:
        raise NavegadorErro(f"Não consigo usar o navegador padrão: {exe.name}")
    nome, motor = _MOTORES[nome_arquivo]
    return NavegadorPadrao(nome=nome, caminho=str(exe), motor=motor)


def default_browser() -> str:
    padrao = navegador_padrao()
    return f"O navegador padrão é o {padrao.nome}."


def _abrir_visivel(url: str) -> NavegadorPadrao:
    padrao = navegador_padrao()
    try:
        subprocess.Popen(
            [padrao.caminho, url],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as exc:
        raise NavegadorErro(f"Não consegui abrir o {padrao.nome}.") from exc
    return padrao


def _abrir_playwright(playwright, padrao: NavegadorPadrao):
    if padrao.motor == "firefox":
        return playwright.firefox.launch(executable_path=padrao.caminho, headless=True)
    return playwright.chromium.launch(executable_path=padrao.caminho, headless=True)


def _ler_url(endereco: str) -> str:
    padrao = navegador_padrao()
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise NavegadorErro("Falta o Playwright. Instale playwright.") from exc

    try:
        with sync_playwright() as playwright:
            navegador = _abrir_playwright(playwright, padrao)
            pagina = navegador.new_page()
            pagina.goto(endereco, wait_until="domcontentloaded", timeout=20000)
            titulo = (pagina.title() or "").strip() or endereco
            texto = (pagina.inner_text("body") or "").strip()
            navegador.close()
    except NavegadorErro:
        raise
    except Exception as exc:
        raise NavegadorErro(
            f"Não consegui ler a página {endereco} no {padrao.nome}."
        ) from exc

    if not texto:
        return f"{titulo}: a página não tem texto visível."
    if len(texto) > LIMITE_TEXTO:
        texto = texto[:LIMITE_TEXTO] + "..."
    return f"{titulo}: {texto}"


def abrir_url(url: str) -> str:
    from tts import destino_atual

    origem = destino_atual()
    if origem != "pc":
        from servidor import abrir_url_celular

        abrir_url_celular(origem, url)
        return "celular"
    padrao = _abrir_visivel(url)
    return padrao.nome


def open_site(site: str) -> str:
    endereco = _resolver_site(site)
    onde = abrir_url(endereco)
    return f"Abri {endereco} no {onde}."


def search_site(site: str, consulta: str) -> str:
    endereco = _url_busca(site, consulta)
    padrao = _abrir_visivel(endereco)
    leitura = _ler_url(endereco)
    return f"Pesquisei no {padrao.nome}: {endereco}\n{leitura}"


def read_page(url: str) -> str:
    return _ler_url(_resolver_site(url))
