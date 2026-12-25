"""SQLite local com o histórico de falas, tools, respostas e resumos."""

import json
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

_DB_PATH = Path(__file__).with_name("alfred.db")
_lock = threading.Lock()
_conn: sqlite3.Connection | None = None


def iniciar_banco() -> None:
    """Abre o arquivo e cria a tabela de eventos se ainda não existir."""
    global _conn
    with _lock:
        if _conn is not None:
            return
        _conn = sqlite3.connect(_DB_PATH, check_same_thread=False)
        _conn.execute(
            """
            CREATE TABLE IF NOT EXISTS eventos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dia TEXT NOT NULL,
                horario TEXT NOT NULL,
                falante TEXT NOT NULL,
                tipo TEXT NOT NULL,
                estado TEXT NOT NULL,
                texto TEXT NOT NULL,
                extra TEXT
            )
            """
        )
        _conn.commit()


def listar_conversa(limite: int = 40) -> list[dict[str, str]]:
    """Devolve as últimas perguntas e respostas, da mais antiga para a mais nova."""
    iniciar_banco()
    with _lock:
        assert _conn is not None
        linhas = _conn.execute(
            """
            SELECT falante, texto FROM eventos
            WHERE tipo IN ('pergunta', 'resposta')
            ORDER BY id DESC
            LIMIT ?
            """,
            (limite,),
        ).fetchall()
    itens = [{"falante": falante, "texto": texto} for falante, texto in reversed(linhas)]
    return itens


def registrar(
    falante: str,
    tipo: str,
    estado: str,
    texto: str,
    extra: dict | None = None,
) -> None:
    """Grava um evento com o dia e o horário locais."""
    if not texto:
        return
    iniciar_banco()
    agora = datetime.now()
    extra_json = json.dumps(extra, ensure_ascii=False) if extra else None
    try:
        with _lock:
            assert _conn is not None
            _conn.execute(
                """
                INSERT INTO eventos (dia, horario, falante, tipo, estado, texto, extra)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    agora.strftime("%Y-%m-%d"),
                    agora.strftime("%H:%M:%S"),
                    falante,
                    tipo,
                    estado,
                    texto,
                    extra_json,
                ),
            )
            _conn.commit()
    except Exception as exc:
        print(f"Banco: {exc}", flush=True)
