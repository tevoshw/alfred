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

from audio_remoto import decodificar, fala_ms_do_audio, frases_do_audio, pcm_para_wav
from filas import (
    abrir_turno_celular,
    consumir_corte_celular,
    corte_celular_pedido,
    entrada_pendente,
    fala_vad_ms,
    fechar_turno_celular,
    marcar_fala_vad,
    pedir_corte_celular,
    publicar_texto,
    text_queue,
    turno_celular_aberto,
)
from llm import _esperar_tts_ou_corte, _origem_da_leva, separar_falas_do_turno
from servidor import iniciar_servidor
from vad import BLOCK_MS, CORTE_FALA_MS, SAMPLE_RATE, SpeechBuffer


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
            aviso = await _receber(ws, "stop")
            assert aviso["type"] == "stop"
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


def _encher_fala(buffer: SpeechBuffer, fala_ms: int) -> None:
    bloco = np.zeros(SAMPLE_RATE * BLOCK_MS // 1000, dtype=np.float32)
    for _ in range(fala_ms // BLOCK_MS):
        buffer.push(bloco, True)


def test_corte_espera_um_segundo_de_fala():
    curto = SpeechBuffer()
    _encher_fala(curto, 896)
    assert curto.fala_ms < CORTE_FALA_MS
    longo = SpeechBuffer()
    _encher_fala(longo, 1024)
    assert longo.fala_ms >= CORTE_FALA_MS
    marcar_fala_vad(True, longo.fala_ms)
    try:
        assert fala_vad_ms() >= CORTE_FALA_MS
    finally:
        marcar_fala_vad(False, 0)


def test_frase_curta_ainda_fecha_para_o_whisper():
    buffer = SpeechBuffer()
    bloco = np.zeros(SAMPLE_RATE * BLOCK_MS // 1000, dtype=np.float32)
    _encher_fala(buffer, 320)
    frase = None
    for _ in range(30):
        frase = buffer.push(bloco, False)
        if frase is not None:
            break
    assert frase is not None


def test_texto_novo_pede_corte_no_celular():
    consumir_corte_celular("celular-1")
    pedir_corte_celular("celular-1")
    assert corte_celular_pedido("celular-1") is True
    assert consumir_corte_celular("celular-1") is True
    assert corte_celular_pedido("celular-1") is False


def test_audio_curto_do_celular_nao_chega_a_um_segundo():
    audio = decodificar(_wav_tom(0.6))
    assert fala_ms_do_audio(VadFalso(), audio) < CORTE_FALA_MS
    longo = decodificar(_wav_tom(1.2))
    assert fala_ms_do_audio(VadFalso(), longo) >= CORTE_FALA_MS


def test_corte_do_pc_so_com_um_segundo(monkeypatch):
    estado = {"vivo": True, "cortes": 0}

    def falso_tts():
        return estado["vivo"]

    def falso_corte():
        estado["cortes"] += 1
        estado["vivo"] = False

    def falso_espera(_timeout=None):
        if estado["cortes"] == 0:
            estado["vivo"] = False

    monkeypatch.setattr("llm.tts_em_curso", falso_tts)
    monkeypatch.setattr("llm.interromper_fala", falso_corte)
    monkeypatch.setattr("llm.esperar_fala_parar", lambda: None)
    monkeypatch.setattr("llm.esperar_entrada", falso_espera)
    marcar_fala_vad(True, 896)
    try:
        assert _esperar_tts_ou_corte("pc") is False
        assert estado["cortes"] == 0
    finally:
        marcar_fala_vad(False, 0)

    estado["vivo"] = True
    estado["cortes"] = 0
    marcar_fala_vad(True, 1024)
    try:
        assert _esperar_tts_ou_corte("pc") is True
        assert estado["cortes"] == 1
    finally:
        marcar_fala_vad(False, 0)
