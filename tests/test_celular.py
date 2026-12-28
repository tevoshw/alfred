"""Servidor do celular e o caminho de áudio, sem subir o Whisper."""

import asyncio
import base64
import io
import json
import os
import queue
import wave

import numpy as np
import pytest
from websockets.asyncio.client import connect

from audio_remoto import decodificar, frases_do_audio, pcm_para_wav
from filas import (
    abrir_turno_celular,
    entrada_pendente,
    fechar_turno_celular,
    publicar_texto,
    text_queue,
    turno_celular_aberto,
)
from llm import _origem_da_leva, separar_falas_do_turno
from servidor import iniciar_servidor
from vad import SAMPLE_RATE


class VadFalso:
    def __call__(self, bloco, _taxa=None):
        if hasattr(bloco, "detach"):
            bloco = bloco.detach().cpu().numpy()
        amostras = np.asarray(bloco)
        return 0.9 if float(np.max(np.abs(amostras))) > 0.05 else 0.0


def _wav_tom(segundos: float = 0.6, taxa: int = 16_000) -> bytes:
    amostras = (np.sin(np.linspace(0, 40, int(taxa * segundos))) * 0.4 * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as arquivo:
        arquivo.setnchannels(1)
        arquivo.setsampwidth(2)
        arquivo.setframerate(taxa)
        arquivo.writeframes(amostras.tobytes())
    return buffer.getvalue()


def test_wav_vira_audio_16k():
    audio = decodificar(_wav_tom())
    assert audio.dtype == np.float32
    assert abs(audio.size - int(SAMPLE_RATE * 0.6)) < 5


def test_vad_fecha_a_frase_no_fim_do_clipe():
    audio = decodificar(_wav_tom(0.8))
    frases = frases_do_audio(VadFalso(), audio)
    assert len(frases) == 1
    assert frases[0].size > SAMPLE_RATE * 0.4


def test_pcm_vira_wav():
    pcm = (np.zeros(480, dtype=np.int16)).tobytes()
    wav = pcm_para_wav(pcm)
    assert wav[:4] == b"RIFF"


@pytest.fixture(scope="module")
def servidor():
    os.environ["ALFRED_TOKEN"] = "codigo-teste"
    os.environ["ALFRED_PORTA"] = "8766"
    iniciar_servidor(queue.Queue(), VadFalso())
    return "ws://127.0.0.1:8766"


async def _receber(ws, tipo: str, timeout: float = 3) -> dict:
    while True:
        bruto = await asyncio.wait_for(ws.recv(), timeout=timeout)
        mensagem = json.loads(bruto)
        if mensagem.get("type") == tipo:
            return mensagem


def test_recusa_codigo_errado(servidor):
    async def cenario():
        async with connect(servidor) as ws:
            await ws.send(json.dumps({"type": "auth", "token": "errado"}))
            mensagem = json.loads(await ws.recv())
            assert mensagem["type"] == "auth_error"

    asyncio.run(cenario())


def test_texto_entra_na_fila(servidor):
    async def cenario():
        async with connect(servidor) as ws:
            await ws.send(json.dumps({"type": "auth", "token": "codigo-teste"}))
            pronto = await _receber(ws, "auth_ok")
            assert pronto["estado"] in {"idle", "ativo", "processando"}
            await ws.send(json.dumps({"type": "text", "text": "Alfred, que horas são?"}))
            texto, origem = await asyncio.to_thread(text_queue.get, True, 3)
            assert texto == "Alfred, que horas são?"
            assert origem != "pc"

    asyncio.run(cenario())


def test_audio_entra_na_fila_do_whisper(servidor):
    from servidor import _utterance_queue

    async def cenario():
        async with connect(servidor) as ws:
            await ws.send(json.dumps({"type": "auth", "token": "codigo-teste"}))
            await _receber(ws, "auth_ok")
            dados = base64.b64encode(_wav_tom(0.8)).decode("ascii")
            await ws.send(json.dumps({"type": "audio", "mime": "audio/wav", "data": dados}))
            item = await asyncio.to_thread(_utterance_queue.get, True, 15)
            frase, origem = item
            assert origem != "pc"
            assert isinstance(frase, np.ndarray)
            assert frase.size > 0

    asyncio.run(cenario())


def _esvaziar_textos() -> None:
    while True:
        try:
            text_queue.get_nowait()
        except queue.Empty:
            return


def test_leva_do_pc_fica_no_pc():
    assert _origem_da_leva(["pc", "pc"]) == "pc"


def test_leva_do_celular_fica_no_celular():
    assert _origem_da_leva(["celular-1"]) == "celular-1"


def test_texto_da_outra_origem_nao_muda_o_destino():
    mesmas, outras = separar_falas_do_turno(
        [("continua no pc", "pc"), ("pergunta do celular", "celular-1")],
        "pc",
    )
    assert mesmas == [("continua no pc", "pc")]
    assert outras == [("pergunta do celular", "celular-1")]
    assert _origem_da_leva(["pc"]) == "pc"

    mesmas, outras = separar_falas_do_turno(
        [("continua no celular", "celular-1"), ("fala do pc", "pc")],
        "celular-1",
    )
    assert mesmas == [("continua no celular", "celular-1")]
    assert outras == [("fala do pc", "pc")]
    assert _origem_da_leva(["celular-1"]) == "celular-1"


def test_texto_da_outra_origem_nao_segura_o_turno():
    _esvaziar_textos()
    publicar_texto(("pergunta do celular", "celular-1"))
    try:
        assert entrada_pendente("pc") is False
        assert entrada_pendente("celular-1") is True
    finally:
        _esvaziar_textos()


def test_turno_do_celular_abre_e_fecha():
    fechar_turno_celular()
    abrir_turno_celular("celular-1")
    assert turno_celular_aberto() is True
    fechar_turno_celular("celular-1")
    assert turno_celular_aberto() is False
