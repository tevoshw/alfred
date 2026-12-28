"""Acesso ao Google Agenda: login local, eventos e resumo do dia."""

from __future__ import annotations

import sqlite3
import threading
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

FUSO = ZoneInfo("America/Sao_Paulo")
FUSO_NOME = "America/Sao_Paulo"
CALENDARIO = "primary"
ESCOPO = ["https://www.googleapis.com/auth/calendar"]
_RAIZ = Path(__file__).resolve().parent
_CREDENTIALS = _RAIZ / "credentials.json"
_TOKEN = _RAIZ / "token.json"
_DB_PATH = _RAIZ / "alfred.db"

_lock = threading.RLock()
_servico = None
_db: sqlite3.Connection | None = None

_DIAS = {
    "segunda": "MO",
    "segunda-feira": "MO",
    "seg": "MO",
    "terca": "TU",
    "terça": "TU",
    "terca-feira": "TU",
    "terça-feira": "TU",
    "ter": "TU",
    "quarta": "WE",
    "quarta-feira": "WE",
    "qua": "WE",
    "quinta": "TH",
    "quinta-feira": "TH",
    "qui": "TH",
    "sexta": "FR",
    "sexta-feira": "FR",
    "sex": "FR",
    "sabado": "SA",
    "sábado": "SA",
    "sab": "SA",
    "domingo": "SU",
    "dom": "SU",
}
_NOME_DIA = {
    "MO": "segunda",
    "TU": "terça",
    "WE": "quarta",
    "TH": "quinta",
    "FR": "sexta",
    "SA": "sábado",
    "SU": "domingo",
}
_ORDEM_DIA = ["MO", "TU", "WE", "TH", "FR", "SA", "SU"]


class AgendaErro(RuntimeError):
    """Falha ao falar com o Google Agenda."""


def agora() -> datetime:
    return datetime.now(FUSO)


def hoje() -> date:
    return agora().date()


def formatar_data(dia: date) -> str:
    return dia.strftime("%d/%m/%Y")


def preparar_agenda() -> None:
    """Abre o banco do resumo. O login do Google fica para a primeira consulta."""
    _abrir_db()


def _abrir_db() -> sqlite3.Connection:
    global _db
    with _lock:
        if _db is None:
            _db = sqlite3.connect(_DB_PATH, check_same_thread=False)
            _db.execute(
                """
                CREATE TABLE IF NOT EXISTS agenda_meta (
                    chave TEXT PRIMARY KEY,
                    valor TEXT NOT NULL
                )
                """
            )
            _db.commit()
        return _db


def _servico_google():
    """Autentica uma vez e reutiliza o token salvo."""
    global _servico
    with _lock:
        if _servico is not None:
            return _servico
        try:
            from google.auth.transport.requests import Request
            from google.oauth2.credentials import Credentials
            from google_auth_oauthlib.flow import InstalledAppFlow
            from googleapiclient.discovery import build
        except ImportError as exc:
            raise AgendaErro(
                "Faltam as bibliotecas do Google. Instale google-api-python-client e google-auth-oauthlib."
            ) from exc

        if not _CREDENTIALS.exists():
            raise AgendaErro(
                "Falta credentials.json na pasta do Alfred. "
                "Baixe o cliente OAuth de aplicativo para computador no Google Cloud e salve com esse nome."
            )

        creds = None
        if _TOKEN.exists():
            creds = Credentials.from_authorized_user_file(str(_TOKEN), ESCOPO)
        if creds is None or not creds.valid:
            if creds is not None and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                fluxo = InstalledAppFlow.from_client_secrets_file(str(_CREDENTIALS), ESCOPO)
                creds = fluxo.run_local_server(port=0)
            _TOKEN.write_text(creds.to_json(), encoding="utf-8")
        _servico = build("calendar", "v3", credentials=creds, cache_discovery=False)
        return _servico


def parse_data(texto: str | None) -> date:
    if texto is None or not str(texto).strip():
        return hoje()
    bruto = str(texto).strip()
    chave = (
        bruto.casefold()
        .replace("ã", "a")
        .replace("á", "a")
        .replace("é", "e")
    )
    if chave in {"hoje", "today"}:
        return hoje()
    if chave in {"amanha", "amanhã"}:
        return hoje() + timedelta(days=1)
    if chave.startswith("daqui a ") or chave.startswith("daqui "):
        partes = chave.replace("daqui a ", "").replace("daqui ", "").split()
        if partes and partes[0].isdigit():
            n = int(partes[0])
            unidade = partes[1] if len(partes) > 1 else "dias"
            if unidade.startswith("dia"):
                return hoje() + timedelta(days=n)
            if unidade.startswith("semana"):
                return hoje() + timedelta(days=7 * n)
            if unidade.startswith("mes"):
                return _somar_meses(hoje(), n)
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(bruto, fmt).date()
        except ValueError:
            continue
    raise AgendaErro(f"Não entendi a data: {texto}")


def _somar_meses(dia: date, meses: int) -> date:
    mes = dia.month - 1 + meses
    ano = dia.year + mes // 12
    mes = mes % 12 + 1
    bissexto = ano % 4 == 0 and (ano % 100 != 0 or ano % 400 == 0)
    ultimo = [31, 29 if bissexto else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][mes - 1]
    return date(ano, mes, min(dia.day, ultimo))


def parse_horario(texto: str | None) -> time:
    if texto is None or not str(texto).strip():
        raise AgendaErro("Falta o horário. Diga a hora, por exemplo 19:00.")
    bruto = str(texto).strip().casefold().replace("h", ":").replace(" ", "")
    if bruto.endswith(":"):
        bruto += "00"
    if ":" not in bruto and bruto.isdigit():
        bruto = f"{int(bruto):02d}:00"
    partes = bruto.split(":")
    try:
        hora = int(partes[0])
        minuto = int(partes[1]) if len(partes) > 1 and partes[1] else 0
    except ValueError as exc:
        raise AgendaErro(f"Não entendi o horário: {texto}") from exc
    if not (0 <= hora <= 23 and 0 <= minuto <= 59):
        raise AgendaErro(f"Horário inválido: {texto}")
    return time(hora, minuto)


def parse_dias(dias: str) -> list[str]:
    partes = str(dias).replace(" e ", ",").replace(";", ",").split(",")
    saida: list[str] = []
    for parte in partes:
        chave = parte.strip().casefold()
        if not chave:
            continue
        codigo = _DIAS.get(chave)
        if codigo is None:
            raise AgendaErro(f"Dia da semana inválido: {parte}")
        if codigo not in saida:
            saida.append(codigo)
    if not saida:
        raise AgendaErro("Informe pelo menos um dia da semana.")
    return sorted(saida, key=_ORDEM_DIA.index)


def _proxima_data(dias: list[str]) -> date:
    alvo = {_ORDEM_DIA.index(dia) for dia in dias}
    atual = hoje()
    for i in range(7):
        candidato = atual + timedelta(days=i)
        if candidato.weekday() in alvo:
            return candidato
    return atual


def _intervalo(dia: date, horario: time, duracao_min: int = 60) -> tuple[str, str]:
    inicio = datetime.combine(dia, horario, tzinfo=FUSO)
    fim = inicio + timedelta(minutes=duracao_min)
    return inicio.isoformat(), fim.isoformat()


def _corpo_evento(titulo: str, dia: date, horario: time, recorrencia: list[str] | None = None) -> dict:
    inicio, fim = _intervalo(dia, horario)
    corpo = {
        "summary": titulo.strip(),
        "start": {"dateTime": inicio, "timeZone": FUSO_NOME},
        "end": {"dateTime": fim, "timeZone": FUSO_NOME},
    }
    if recorrencia:
        corpo["recurrence"] = recorrencia
    return corpo


def add_weekly(titulo: str, dias: str, horario: str) -> str:
    if not titulo.strip():
        raise AgendaErro("O evento precisa de um título.")
    codigos = parse_dias(dias)
    hora = parse_horario(horario)
    dia = _proxima_data(codigos)
    regra = "RRULE:FREQ=WEEKLY;BYDAY=" + ",".join(codigos)
    criado = (
        _servico_google()
        .events()
        .insert(calendarId=CALENDARIO, body=_corpo_evento(titulo, dia, hora, [regra]))
        .execute()
    )
    nomes = ", ".join(_NOME_DIA[codigo] for codigo in codigos)
    return (
        f"Salvei no Google Agenda: {titulo.strip()}, toda {nomes}, "
        f"às {hora.strftime('%H:%M')}. Id {criado['id']}."
    )


def add_event(titulo: str, data: str, horario: str) -> str:
    if not titulo.strip():
        raise AgendaErro("O evento precisa de um título.")
    dia = parse_data(data)
    hora = parse_horario(horario)
    criado = (
        _servico_google()
        .events()
        .insert(calendarId=CALENDARIO, body=_corpo_evento(titulo, dia, hora))
        .execute()
    )
    return (
        f"Salvei no Google Agenda: {titulo.strip()}, em {formatar_data(dia)}, "
        f"às {hora.strftime('%H:%M')}. Id {criado['id']}."
    )


def _inicio_evento(evento: dict) -> datetime | None:
    bruto = evento.get("start", {})
    if "dateTime" in bruto:
        return datetime.fromisoformat(bruto["dateTime"]).astimezone(FUSO)
    if "date" in bruto:
        return datetime.combine(date.fromisoformat(bruto["date"]), time(0, 0), tzinfo=FUSO)
    return None


def _hora_texto(evento: dict) -> str:
    inicio = _inicio_evento(evento)
    if inicio is None:
        return ""
    if "date" in evento.get("start", {}) and "dateTime" not in evento.get("start", {}):
        return "dia inteiro"
    return inicio.strftime("%H:%M")


def eventos_do_dia(dia: date) -> list[dict]:
    inicio = datetime.combine(dia, time(0, 0), tzinfo=FUSO)
    fim = inicio + timedelta(days=1)
    resposta = (
        _servico_google()
        .events()
        .list(
            calendarId=CALENDARIO,
            timeMin=inicio.isoformat(),
            timeMax=fim.isoformat(),
            singleEvents=True,
            orderBy="startTime",
        )
        .execute()
    )
    return list(resposta.get("items", []))


def list_day(data: str = "") -> str:
    dia = parse_data(data)
    eventos = eventos_do_dia(dia)
    if not eventos:
        return f"Nada marcado no Google Agenda para {formatar_data(dia)}."
    linhas = []
    for evento in eventos:
        titulo = evento.get("summary") or "(sem título)"
        linhas.append(f"{_hora_texto(evento)} {titulo} [{evento.get('id', '')}]")
    return f"Agenda de {formatar_data(dia)}:\n" + "\n".join(linhas)


def _achar_evento(evento: str, data: str = "") -> dict:
    bruto = evento.strip()
    if not bruto:
        raise AgendaErro("Diga qual evento mudar ou apagar.")
    servico = _servico_google()
    try:
        return servico.events().get(calendarId=CALENDARIO, eventId=bruto).execute()
    except Exception:
        pass
    dia = parse_data(data)
    candidatos = []
    for item in eventos_do_dia(dia):
        titulo = (item.get("summary") or "").casefold()
        if bruto.casefold() in titulo:
            candidatos.append(item)
    if not candidatos:
        raise AgendaErro(f"Não achei o evento '{evento}' em {formatar_data(dia)}.")
    if len(candidatos) > 1:
        nomes = ", ".join(f"{item.get('summary')} [{item.get('id')}]" for item in candidatos)
        raise AgendaErro(f"Achei mais de um evento. Diga o id: {nomes}")
    return candidatos[0]


def _id_serie(evento: dict, serie: bool) -> str:
    if serie and evento.get("recurringEventId"):
        return evento["recurringEventId"]
    return evento["id"]


def update_event(
    evento: str,
    titulo: str = "",
    data: str = "",
    horario: str = "",
    serie: bool = False,
) -> str:
    atual = _achar_evento(evento, data)
    alvo_id = _id_serie(atual, serie)
    servico = _servico_google()
    corpo = servico.events().get(calendarId=CALENDARIO, eventId=alvo_id).execute()
    if titulo.strip():
        corpo["summary"] = titulo.strip()
    if horario.strip() or (data.strip() and not corpo.get("recurrence")):
        inicio_atual = _inicio_evento(atual) or agora()
        dia = parse_data(data) if data.strip() and not corpo.get("recurrence") else inicio_atual.date()
        hora = parse_horario(horario) if horario.strip() else inicio_atual.time().replace(second=0, microsecond=0)
        inicio, fim = _intervalo(dia, hora)
        corpo["start"] = {"dateTime": inicio, "timeZone": FUSO_NOME}
        corpo["end"] = {"dateTime": fim, "timeZone": FUSO_NOME}
    elif horario.strip():
        inicio_atual = _inicio_evento(atual) or agora()
        hora = parse_horario(horario)
        inicio, fim = _intervalo(inicio_atual.date(), hora)
        corpo["start"] = {"dateTime": inicio, "timeZone": FUSO_NOME}
        corpo["end"] = {"dateTime": fim, "timeZone": FUSO_NOME}
    atualizado = (
        servico.events()
        .update(calendarId=CALENDARIO, eventId=alvo_id, body=corpo)
        .execute()
    )
    inicio = _inicio_evento(atualizado)
    quando = ""
    if inicio is not None:
        quando = f" em {formatar_data(inicio.date())} às {inicio.strftime('%H:%M')}"
    return f"Atualizei no Google Agenda: {atualizado.get('summary', '')}{quando}."


def delete_event(evento: str, data: str = "", serie: bool = False) -> str:
    atual = _achar_evento(evento, data)
    alvo_id = _id_serie(atual, serie or bool(atual.get("recurrence")))
    _servico_google().events().delete(calendarId=CALENDARIO, eventId=alvo_id).execute()
    tipo = "a série" if alvo_id != atual.get("id") or atual.get("recurrence") else "o evento"
    return f"Apaguei {tipo}: {atual.get('summary') or evento}."


def texto_resumo_hoje() -> str | None:
    """Monta o resumo de hoje, ou None se já foi falado ou se não houver evento."""
    dia = hoje()
    db = _abrir_db()
    with _lock:
        row = db.execute(
            "SELECT valor FROM agenda_meta WHERE chave = 'ultimo_resumo'"
        ).fetchone()
    if row is not None and row[0] == dia.isoformat():
        return None
    try:
        eventos = eventos_do_dia(dia)
    except AgendaErro as exc:
        print(f"Agenda: {exc}", flush=True)
        return None
    except Exception as exc:
        print(f"Agenda: {exc}", flush=True)
        return None
    if not eventos:
        return None
    partes = []
    for evento in eventos:
        titulo = evento.get("summary") or "sem título"
        hora = _hora_texto(evento)
        if hora and hora != "dia inteiro":
            partes.append(f"{hora} {titulo}")
        else:
            partes.append(titulo)
    return "Hoje você tem: " + "; ".join(partes) + "."


def marcar_resumo_hoje() -> None:
    db = _abrir_db()
    with _lock:
        db.execute(
            """
            INSERT INTO agenda_meta (chave, valor) VALUES ('ultimo_resumo', ?)
            ON CONFLICT(chave) DO UPDATE SET valor = excluded.valor
            """,
            (hoje().isoformat(),),
        )
        db.commit()
