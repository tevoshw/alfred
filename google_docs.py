"""Google Drive e Docs: procurar arquivo, ler um Doc e criar um Doc."""

from __future__ import annotations

from google_conta import ContaErro, servico


class DocsErro(RuntimeError):
    """Falha ao falar com o Google Drive ou o Google Docs."""


def _drive():
    try:
        return servico("drive", "v3")
    except ContaErro as exc:
        raise DocsErro(str(exc)) from exc


def _docs():
    try:
        return servico("docs", "v1")
    except ContaErro as exc:
        raise DocsErro(str(exc)) from exc


def _escapar(texto: str) -> str:
    return texto.replace("\\", "\\\\").replace("'", "\\'")


def search_files(consulta: str) -> str:
    busca = consulta.strip()
    if not busca:
        raise DocsErro("Diga o nome do arquivo.")
    resposta = (
        _drive()
        .files()
        .list(
            q=f"name contains '{_escapar(busca)}' and trashed = false",
            pageSize=8,
            fields="files(id, name, mimeType)",
        )
        .execute()
    )
    arquivos = resposta.get("files") or []
    if not arquivos:
        return f"Não achei arquivo com o nome {busca}."
    linhas = [f"{item.get('name')} ({item.get('mimeType')})" for item in arquivos]
    return "Arquivos: " + "; ".join(linhas) + "."


def _achar_doc(titulo: str) -> dict:
    if not titulo.strip():
        raise DocsErro("Diga o título do documento.")
    resposta = (
        _drive()
        .files()
        .list(
            q=(
                f"name contains '{_escapar(titulo.strip())}' and trashed = false "
                "and mimeType = 'application/vnd.google-apps.document'"
            ),
            pageSize=5,
            fields="files(id, name)",
        )
        .execute()
    )
    arquivos = resposta.get("files") or []
    if not arquivos:
        raise DocsErro(f"Não achei o documento {titulo.strip()}.")
    if len(arquivos) > 1:
        nomes = ", ".join(item.get("name") or "sem nome" for item in arquivos)
        raise DocsErro(f"Achei mais de um documento: {nomes}. Diga o título completo.")
    return arquivos[0]


def read_doc(titulo: str) -> str:
    arquivo = _achar_doc(titulo)
    documento = _docs().documents().get(documentId=arquivo["id"]).execute()
    partes: list[str] = []
    for bloco in (documento.get("body") or {}).get("content") or []:
        paragrafo = bloco.get("paragraph") or {}
        for elemento in paragrafo.get("elements") or []:
            texto = (elemento.get("textRun") or {}).get("content") or ""
            if texto:
                partes.append(texto)
    texto = "".join(partes).strip()
    if not texto:
        return f"O documento {arquivo.get('name')} está vazio."
    if len(texto) > 1500:
        texto = texto[:1500] + "..."
    return f"{arquivo.get('name')}: {texto}"


def create_doc(titulo: str, texto: str) -> str:
    if not titulo.strip():
        raise DocsErro("O documento precisa de um título.")
    if not texto.strip():
        raise DocsErro("Para criar o documento, preciso do texto.")
    criado = _docs().documents().create(body={"title": titulo.strip()}).execute()
    _docs().documents().batchUpdate(
        documentId=criado["documentId"],
        body={"requests": [{"insertText": {"location": {"index": 1}, "text": texto.strip()}}]},
    ).execute()
    return f"Criei o documento {titulo.strip()}."
