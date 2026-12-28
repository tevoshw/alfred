"""Decodifica o áudio do celular e separa as frases para o Whisper."""

import io
import wave

import numpy as np

from vad import BLOCK_MS, BLOCK_SAMPLES, SAMPLE_RATE, SpeechBuffer, VAD_THRESHOLD

LIMITE_BYTES = 8 * 1024 * 1024
LIMITE_AMOSTRAS = SAMPLE_RATE * 60


def decodificar(dados: bytes) -> np.ndarray:
    """Devolve áudio mono em float32 a 16 kHz."""
    if not dados:
        raise ValueError("áudio vazio")
    if len(dados) > LIMITE_BYTES:
        raise ValueError("áudio grande demais")
    if dados[:4] == b"RIFF":
        audio, taxa = _ler_wav(dados)
    else:
        audio, taxa = _ler_com_av(dados)
    audio = _reamostrar(audio, taxa)
    if audio.size > LIMITE_AMOSTRAS:
        audio = audio[:LIMITE_AMOSTRAS]
    return np.ascontiguousarray(audio, dtype=np.float32)


def frases_do_audio(vad, audio: np.ndarray) -> list[np.ndarray]:
    """Passa o áudio pelo mesmo VAD do microfone e fecha a frase no fim do clipe."""
    buffer = SpeechBuffer()
    frases: list[np.ndarray] = []
    if audio.size == 0:
        return frases
    resto = audio.size % BLOCK_SAMPLES
    if resto:
        audio = np.concatenate([audio, np.zeros(BLOCK_SAMPLES - resto, dtype=np.float32)])
    for inicio in range(0, audio.size, BLOCK_SAMPLES):
        bloco = np.ascontiguousarray(audio[inicio : inicio + BLOCK_SAMPLES], dtype=np.float32)
        prob = float(vad(bloco))
        frase = buffer.push(bloco, prob >= VAD_THRESHOLD)
        if frase is not None:
            frases.append(frase)
    ultima = buffer.encerrar()
    if ultima is not None:
        frases.append(ultima)
    return frases


def fala_ms_do_audio(vad, audio: np.ndarray) -> int:
    """Soma os blocos de 32 ms que o VAD marcou como fala."""
    if audio.size == 0:
        return 0
    resto = audio.size % BLOCK_SAMPLES
    if resto:
        audio = np.concatenate([audio, np.zeros(BLOCK_SAMPLES - resto, dtype=np.float32)])
    fala_ms = 0
    for inicio in range(0, audio.size, BLOCK_SAMPLES):
        bloco = np.ascontiguousarray(audio[inicio : inicio + BLOCK_SAMPLES], dtype=np.float32)
        if float(vad(bloco)) >= VAD_THRESHOLD:
            fala_ms += BLOCK_MS
    return fala_ms


def pcm_para_wav(pcm: bytes, taxa: int = 48_000) -> bytes:
    """Empacota PCM 16-bit mono num WAV para o celular tocar."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as arquivo:
        arquivo.setnchannels(1)
        arquivo.setsampwidth(2)
        arquivo.setframerate(taxa)
        arquivo.writeframes(pcm)
    return buffer.getvalue()


def _ler_wav(dados: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(dados), "rb") as arquivo:
        canais = arquivo.getnchannels()
        largura = arquivo.getsampwidth()
        taxa = arquivo.getframerate()
        quadros = arquivo.readframes(arquivo.getnframes())
    if largura != 2:
        raise ValueError("o WAV precisa ser PCM 16-bit")
    amostras = np.frombuffer(quadros, dtype=np.int16).astype(np.float32) / 32768.0
    if canais > 1:
        amostras = amostras.reshape(-1, canais).mean(axis=1)
    return amostras, taxa


def _ler_com_av(dados: bytes) -> tuple[np.ndarray, int]:
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("instale o pacote av para ler o áudio do celular") from exc

    partes: list[np.ndarray] = []
    taxa = SAMPLE_RATE
    with av.open(io.BytesIO(dados)) as container:
        stream = container.streams.audio[0]
        taxa = int(stream.rate or SAMPLE_RATE)
        resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=taxa)
        for frame in container.decode(stream):
            for convertido in resampler.resample(frame):
                partes.append(convertido.to_ndarray().reshape(-1))
        for convertido in resampler.resample(None):
            partes.append(convertido.to_ndarray().reshape(-1))
    if not partes:
        raise ValueError("não foi possível ler o áudio")
    return np.concatenate(partes).astype(np.float32), taxa


def _reamostrar(audio: np.ndarray, taxa: int) -> np.ndarray:
    if taxa == SAMPLE_RATE or audio.size == 0:
        return audio.astype(np.float32)
    duracao = audio.size / float(taxa)
    quantidade = max(int(round(duracao * SAMPLE_RATE)), 1)
    origem = np.linspace(0, audio.size - 1, quantidade)
    return np.interp(origem, np.arange(audio.size), audio).astype(np.float32)
