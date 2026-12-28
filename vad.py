"""Blocos de 32 ms classificados pelo Silero e montados em uma frase."""

import queue
import sys
from collections import deque

import numpy as np

from filas import (
    buffers,
    frase_enfileirada,
    marcar_fala_vad,
    utterance_queue,
)

SAMPLE_RATE = 16_000
BLOCK_MS = 32
BLOCK_SAMPLES = SAMPLE_RATE * BLOCK_MS // 1000  # 512, janela do Silero a 16 kHz
PREROLL_MS = 320
SILENCE_MS = 700
MIN_SPEECH_MS = 256
CORTE_FALA_MS = 1000
VAD_THRESHOLD = 0.5


class SpeechBuffer:
    """Monta o áudio de uma frase para o Whisper.

    Não grava o microfone e não decide se o bloco é fala. Recebe cada bloco
    de 32 ms já cortado e o booleano is_speech que o Silero já classificou.

    Sem fala, guarda só os últimos 320 ms (pré-roll). No primeiro bloco de
    fala, a frase começa nesse bloco. Os blocos seguintes entram no mesmo
    buffer; fala no meio de uma pausa zera o silêncio. Depois de 700 ms
    seguidos sem fala, devolve o áudio. Abaixo de 256 ms de fala, descarta.
    """

    def __init__(self) -> None:
        self._preroll: deque[np.ndarray] = deque(maxlen=PREROLL_MS // BLOCK_MS)
        self._chunks: list[np.ndarray] = []
        self._active = False
        self._silence_ms = 0
        self._speech_ms = 0

    @property
    def em_fala(self) -> bool:
        """True do primeiro bloco de fala até a frase fechar ou ser descartada."""
        return self._active

    @property
    def fala_ms(self) -> int:
        """Milissegundos de fala da frase aberta. Zero quando não há frase."""
        return self._speech_ms if self._active else 0

    def push(self, block: np.ndarray, is_speech: bool) -> np.ndarray | None:
        if not self._active:
            if not is_speech:
                self._preroll.append(block)
                return None
            self._chunks = [*self._preroll, block]
            self._preroll.clear()
            self._active = True
            self._silence_ms = 0
            self._speech_ms = BLOCK_MS
            return None

        self._chunks.append(block)
        if is_speech:
            self._silence_ms = 0
            self._speech_ms += BLOCK_MS
            return None

        self._silence_ms += BLOCK_MS
        if self._silence_ms < SILENCE_MS:
            return None

        if self._speech_ms < MIN_SPEECH_MS:
            self._chunks = []
            self._active = False
            self._silence_ms = 0
            self._speech_ms = 0
            return None

        audio = np.concatenate(self._chunks)
        self._reset()
        return audio

    def encerrar(self) -> np.ndarray | None:
        """Fecha a frase no fim do áudio do celular, mesmo sem 700 ms de silêncio."""
        if not self._active or self._speech_ms < MIN_SPEECH_MS or not self._chunks:
            self._reset()
            return None
        audio = np.concatenate(self._chunks)
        self._reset()
        return audio

    def _reset(self) -> None:
        self._chunks = []
        self._active = False
        self._silence_ms = 0
        self._speech_ms = 0
        self._preroll.clear()


def vad_loop(vad, block_queue: queue.Queue, frases: queue.Queue | None = None) -> None:
    """Classifica cada bloco e, quando a frase fecha, manda o áudio ao Whisper."""
    import torch

    destino = utterance_queue if frases is None else frases
    buffer = SpeechBuffer()
    while True:
        block = block_queue.get()
        if block is None:
            marcar_fala_vad(False, 0)
            destino.put(None)
            return
        try:
            prob = float(vad(torch.from_numpy(block), SAMPLE_RATE))
            utterance = buffer.push(block, prob >= VAD_THRESHOLD)
        except Exception as exc:
            print(f"VAD: {exc}", file=sys.stderr, flush=True)
            continue
        marcar_fala_vad(buffer.em_fala, buffer.fala_ms)
        if utterance is not None:
            buffers.append(utterance)
            frase_enfileirada("pc")
            destino.put((utterance, "pc"))
