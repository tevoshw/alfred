"""Mic 32 ms -> Silero VAD -> buffer (pré-roll + fala + silêncio) -> Whisper -> fila de textos."""

import queue
import sys
import threading
from collections import deque
from enum import Enum

import numpy as np
import sounddevice as sd
import torch
from faster_whisper import WhisperModel
from silero_vad import load_silero_vad

SAMPLE_RATE = 16_000
BLOCK_MS = 32
BLOCK_SAMPLES = SAMPLE_RATE * BLOCK_MS // 1000  # 512, janela do Silero a 16 kHz
PREROLL_MS = 320
SILENCE_MS = 700
MIN_SPEECH_MS = 256
VAD_THRESHOLD = 0.5

# Queue para armazenar os textos já transcritos (que já foram passados pelo Whisper)
text_queue: queue.Queue[str] = queue.Queue()

# Queue de prompts já montados, prontos para a LLM
prompt_queue: queue.Queue[str] = queue.Queue()

SYSTEM_PROMPT = "Você é o Alfred. Responda em português, de forma curta."


class SpeechBuffer:
    """Monta o áudio de uma frase para o Whisper.

    Não grava o microfone e não decide se o bloco é fala. Recebe cada bloco
    de 32 ms já cortado e o booleano is_speech que o Silero já classificou.

    Sem fala, guarda só os últimos 320 ms (pré-roll). No primeiro bloco de
    fala, esse pré-roll vira o começo da frase. Os blocos seguintes entram
    no mesmo buffer; fala no meio de uma pausa zera o silêncio. Depois de
    700 ms seguidos sem fala, cola pré-roll + fala + silêncio e devolve o
    áudio. Abaixo de 256 ms de fala, descarta.

    Retorna 'AUDIO' que é os blocos concatenados com as falas
    """

    def __init__(self) -> None:
        self._preroll: deque[np.ndarray] = deque(maxlen=PREROLL_MS // BLOCK_MS)
        self._chunks: list[np.ndarray] = []
        self._active = False
        self._silence_ms = 0
        self._speech_ms = 0

    def push(self, block: np.ndarray, is_speech: bool) -> np.ndarray | None:

        # 1 turno salva o pré-roll e não fala
        # IF False
        if not self._active:
            if not is_speech:
                self._preroll.append(block)  # pré-roll
                return None
            self._chunks = list(self._preroll)  # pré-roll + fala
            self._chunks.append(block)
            self._preroll.clear()
            self._active = True  # fala
            self._silence_ms = 0
            self._speech_ms = BLOCK_MS
            return None  # pré-roll + fala

        # 2 turno fala e não salva o pré-roll
        self._chunks.append(block)

        # Recebe se ainda tem fala e zera o silêncio, e soma o tempo de fala
        # é fala?
        if is_speech:
            self._silence_ms = 0
            self._speech_ms += BLOCK_MS
            return None  # pré-roll + fala

        # Se não tiver fala, soma o tempo de silêncio
        self._silence_ms += BLOCK_MS

        # Se o silêncio for menor que 700 ms, retorna None
        if self._silence_ms < SILENCE_MS:
            return None

        # Se o tempo de fala for menor que 256 ms, retorna None
        if self._speech_ms < MIN_SPEECH_MS:
            return None

        # Se o silêncio for maior que 700 ms, cola pré-roll + fala + silêncio
        # Concatena os blocos e devolve o áudio
        audio = np.concatenate(self._chunks)
        self._chunks = []  # limpa o buffer
        self._active = False  # não fala
        self._silence_ms = 0  # zera o silêncio
        self._speech_ms = 0  # zera o tempo de fala
        return audio  # áudio concatenado

# VAD loop
# Verifica se o bloco é fala ou não, e passa pro buffer (sendo fala ou não)
def _vad_loop(vad, block_queue: queue.Queue, utterance_queue: queue.Queue) -> None:
    buffer = SpeechBuffer()
    while True:
        block = block_queue.get()
        if block is None:
            utterance_queue.put(None)
            return
        prob = float(vad(torch.from_numpy(block), SAMPLE_RATE))
        utterance = buffer.push(block, prob >= VAD_THRESHOLD)
        if utterance is not None:
            utterance_queue.put(utterance)

# Whisper Loop
def _whisper_loop(model: WhisperModel, utterance_queue: queue.Queue) -> None:
    while True:
        audio = utterance_queue.get()
        if audio is None:
            text_queue.put(None)
            return
        segments, _info = model.transcribe(
            audio,
            language="pt",
            beam_size=1,
            vad_filter=False,
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        if text:
            text_queue.put(text)


class FlowState(Enum):
    IDLE = "idle"
    ATIVO = "ativo"
    PROCESSANDO = "processando"


def decidir_fluxo(state: FlowState, text: str) -> FlowState | None:
    """Decide se o texto da fila segue ou é descartado.

    IDLE: segue só se 'alfred' estiver no texto. Sem a palavra, descarta.
    ATIVO: segue direto.
    O texto aceito muda o estado para PROCESSANDO.
    Em PROCESSANDO a fila não deve ser lida; a função não consome o texto.
    """
    if state is FlowState.PROCESSANDO:
        return state
    if state is FlowState.IDLE and "alfred" not in text.casefold():
        return None
    return FlowState.PROCESSANDO


def montar_prompt(
    text: str,
    memoria_longa: str = "",
    memoria_curta: list[str] | None = None,
) -> str:
    """Junta as partes do pedido. Não lê fila e não muda o estado do fluxo."""
    curta = "\n".join(memoria_curta or [])
    partes = [SYSTEM_PROMPT, memoria_longa, curta, text.strip()]
    return "\n\n".join(parte for parte in partes if parte)


def _flow_loop() -> None:
    state = FlowState.IDLE
    while True:
        text = text_queue.get()
        if text is None:
            prompt_queue.put(None)
            return
        nxt = decidir_fluxo(state, text)
        if nxt is None:
            continue
        state = FlowState.PROCESSANDO
        prompt_queue.put(montar_prompt(text))
        print(text, flush=True)
        state = FlowState.ATIVO


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Carregando Whisper large-v3-turbo ({device})...", flush=True)
    model = WhisperModel("large-v3-turbo", device=device, compute_type="int8")
    print(f'Modelo carregado com sucesso')
    vad = load_silero_vad(onnx=True)
    print(f'VAD carregado com sucesso')

    # Queue de blocos de 32 ms (pré-roll + fala + silêncio) (que vão pro VAD/Buffer)
    block_queue: queue.Queue = queue.Queue()

    # Queue para armazenar os blocos de fala concatenados (indo para o Whisper)
    utterance_queue: queue.Queue = queue.Queue()
    print(f'Queues  criadas com sucesso')

    print(f'Iniciando threads de VAD e Whisper...')
    threading.Thread(target=_vad_loop, args=(vad, block_queue, utterance_queue), daemon=True).start()
    threading.Thread(target=_whisper_loop, args=(model, utterance_queue), daemon=True).start()
    printer = threading.Thread(target=_flow_loop, daemon=True)
    printer.start()

    # Func para add audio aos block_queue
    def on_audio(indata, _frames, _time_info, status) -> None:
        if status:
            print(status, file=sys.stderr, flush=True)
        block_queue.put(np.ascontiguousarray(indata[:, 0], dtype=np.float32))

    print("Ouvindo. Fale; o texto entra na fila depois de 700 ms de silêncio. Ctrl+C para sair.", flush=True)
    try:

        # Thread do microfone
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=BLOCK_SAMPLES,
            callback=on_audio,
        ):
            printer.join()

    # Se CTRL+C, para o programa    
    except KeyboardInterrupt:
        print(flush=True)
    finally:
        # Para o VAD, Whisper e Print threads
        block_queue.put(None)


if __name__ == "__main__":
    main()
