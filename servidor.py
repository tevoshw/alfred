"""Servidor do Alfred para o celular: texto, áudio, estado e resposta."""

import asyncio
import base64
import hmac
import json
import os
import queue
import secrets
import threading
import uuid
from pathlib import Path

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from audio_remoto import decodificar, frases_do_audio, pcm_para_wav
from banco import listar_conversa
from filas import (
    abrir_turno_celular,
    buffers,
    fechar_turno_celular,
    frase_enfileirada,
    publicar_texto,
)
from fluxo import _flow_state_now, _load_env
from ponte import ouvir_estado, ouvir_ignorado, ouvir_resposta, ouvir_transcricao

PORTA_PADRAO = 8765
_clientes: dict[str, "Cliente"] = {}
_clientes_lock = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
_utterance_queue: queue.Queue | None = None
_vad = None
_token = ""


class Cliente:
    def __init__(self, cliente_id: str, websocket) -> None:
        self.id = cliente_id
        self.websocket = websocket
        self.fila: asyncio.Queue = asyncio.Queue()


def iniciar_servidor(utterance_queue: queue.Queue, vad) -> str:
    """Sobe o WebSocket numa thread e devolve o token de pareamento."""
    global _utterance_queue, _vad, _token
    _load_env(Path(__file__).with_name(".env"))
    _utterance_queue = utterance_queue
    _vad = vad
    _token = os.environ.get("ALFRED_TOKEN", "").strip()
    if not _token:
        _token = secrets.token_urlsafe(18)
        print(f"ALFRED_TOKEN ausente no .env. Código desta sessão: {_token}", flush=True)

    ouvir_estado(_quando_estado)
    ouvir_transcricao(_quando_transcricao)
    ouvir_ignorado(_quando_ignorado)
    ouvir_resposta(_quando_resposta)

    porta = int(os.environ.get("ALFRED_PORTA", str(PORTA_PADRAO)))
    pronto = threading.Event()

    def _rodar() -> None:
        global _loop
        _loop = asyncio.new_event_loop()
        asyncio.set_event_loop(_loop)
        _loop.run_until_complete(_servir(porta, pronto))

    threading.Thread(target=_rodar, name="alfred-servidor", daemon=True).start()
    if not pronto.wait(timeout=10):
        raise RuntimeError("o servidor do celular não subiu")
    print(f"Celular: conecte em ws://IP-DO-PC:{porta} com o código de pareamento.", flush=True)
    return _token


async def _servir(porta: int, pronto: threading.Event) -> None:
    async with serve(_atender, "0.0.0.0", porta, process_request=_http, max_size=12 * 1024 * 1024):
        pronto.set()
        await asyncio.Future()


def _http(conexao, pedido):
    if pedido.headers.get("Upgrade", "").lower() == "websocket":
        return None
    caminho = pedido.path.split("?", 1)[0]
    if caminho in ("/", "/saude"):
        return conexao.respond(200, "alfred\n")
    return None


async def _atender(websocket) -> None:
    cliente: Cliente | None = None
    remetente: asyncio.Task | None = None
    try:
        bruto = await asyncio.wait_for(websocket.recv(), timeout=8)
        mensagem = _json(bruto)
        if mensagem.get("type") != "auth" or not _token_ok(str(mensagem.get("token", ""))):
            await websocket.send(json.dumps({"type": "auth_error", "message": "Código inválido."}))
            await websocket.close()
            return

        cliente = Cliente(uuid.uuid4().hex, websocket)
        with _clientes_lock:
            _clientes[cliente.id] = cliente
        remetente = asyncio.create_task(_enviar(cliente))
        await cliente.fila.put(
            {
                "type": "auth_ok",
                "estado": _flow_state_now().value,
                "historico": listar_conversa(),
            }
        )

        async for bruto in websocket:
            if isinstance(bruto, bytes):
                await cliente.fila.put({"type": "error", "message": "Mande o áudio em JSON."})
                continue
            await _tratar(cliente, _json(bruto))
    except (TimeoutError, ConnectionClosed, asyncio.TimeoutError):
        return
    finally:
        if cliente is not None:
            with _clientes_lock:
                _clientes.pop(cliente.id, None)
            fechar_turno_celular(cliente.id)
            await cliente.fila.put(None)
        if remetente is not None:
            await remetente


async def _enviar(cliente: Cliente) -> None:
    while True:
        item = await cliente.fila.get()
        if item is None:
            return
        try:
            await cliente.websocket.send(json.dumps(item, ensure_ascii=False))
        except ConnectionClosed:
            return


async def _tratar(cliente: Cliente, mensagem: dict) -> None:
    tipo = mensagem.get("type")
    if tipo == "text":
        texto = str(mensagem.get("text", "")).strip()
        if not texto:
            await cliente.fila.put({"type": "error", "message": "Mensagem vazia."})
            return
        abrir_turno_celular(cliente.id)
        publicar_texto((texto, cliente.id))
        return
    if tipo == "audio":
        await _tratar_audio(cliente, mensagem)
        return
    await cliente.fila.put({"type": "error", "message": "Pedido desconhecido."})


async def _tratar_audio(cliente: Cliente, mensagem: dict) -> None:
    abrir_turno_celular(cliente.id)
    try:
        dados = base64.b64decode(str(mensagem.get("data", "")), validate=False)
        audio = await asyncio.to_thread(decodificar, dados)
        frases = await asyncio.to_thread(frases_do_audio, _probabilidade_fala, audio)
    except Exception as exc:
        fechar_turno_celular(cliente.id)
        await cliente.fila.put({"type": "error", "message": str(exc)})
        return
    if not frases:
        fechar_turno_celular(cliente.id)
        await cliente.fila.put({"type": "error", "message": "Não ouvi fala."})
        return
    assert _utterance_queue is not None
    for frase in frases:
        buffers.append(frase)
        frase_enfileirada(cliente.id)
        _utterance_queue.put((frase, cliente.id))


def _probabilidade_fala(bloco) -> float:
    import torch

    assert _vad is not None
    return float(_vad(torch.from_numpy(bloco), 16_000))


def _quando_estado(estado: str) -> None:
    _espalhar({"type": "state", "estado": estado})


def _quando_transcricao(texto: str, origem: str) -> None:
    if origem == "pc":
        _espalhar({"type": "transcript", "text": texto, "origem": origem})
        return
    _mandar(origem, {"type": "transcript", "text": texto, "origem": origem})


def _quando_ignorado(texto: str, origem: str) -> None:
    if origem == "pc":
        return
    fechar_turno_celular(origem)
    _mandar(
        origem,
        {
            "type": "ignored",
            "text": texto,
            "message": "O Alfred está dormindo. Diga Alfred para começar.",
        },
    )


def _quando_resposta(texto: str, origem: str, pcm: bytes) -> None:
    aviso = {"type": "reply", "text": texto, "origem": origem}
    _espalhar(aviso)
    if origem != "pc":
        fechar_turno_celular(origem)
    if origem == "pc" or not pcm:
        return
    wav = pcm_para_wav(pcm)
    _mandar(
        origem,
        {
            "type": "audio",
            "mime": "audio/wav",
            "data": base64.b64encode(wav).decode("ascii"),
        },
    )


def _espalhar(mensagem: dict) -> None:
    with _clientes_lock:
        clientes = list(_clientes.values())
    for cliente in clientes:
        _agendar(cliente, mensagem)


def _mandar(cliente_id: str, mensagem: dict) -> None:
    with _clientes_lock:
        cliente = _clientes.get(cliente_id)
    if cliente is not None:
        _agendar(cliente, mensagem)


def _agendar(cliente: Cliente, mensagem: dict) -> None:
    if _loop is None:
        return
    _loop.call_soon_threadsafe(cliente.fila.put_nowait, mensagem)


def _token_ok(recebido: str) -> bool:
    if not _token or not recebido:
        return False
    return hmac.compare_digest(recebido, _token)


def _json(bruto) -> dict:
    if not isinstance(bruto, str):
        return {}
    try:
        dado = json.loads(bruto)
    except json.JSONDecodeError:
        return {}
    return dado if isinstance(dado, dict) else {}
