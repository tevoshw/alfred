"""Mic 32 ms -> Silero VAD -> buffer (pré-roll + fala + silêncio) -> Whisper -> fila de textos."""

import json
import os
import queue
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from enum import Enum
from pathlib import Path

def _register_cuda_dlls() -> None:
    """Coloca a cuBLAS 12 no caminho antes de o CTranslate2 carregar."""
    nvidia_root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    bins: list[str] = []
    for name in ("cublas", "cudnn", "cuda_nvrtc"):
        bin_dir = nvidia_root / name / "bin"
        if not bin_dir.is_dir():
            continue
        os.add_dll_directory(str(bin_dir))
        bins.append(str(bin_dir))
    if bins:
        os.environ["PATH"] = os.pathsep.join(bins) + os.pathsep + os.environ.get("PATH", "")


_register_cuda_dlls()

import numpy as np
import sounddevice as sd
import torch
from faster_whisper import WhisperModel
from silero_vad import load_silero_vad


# Initial configs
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

# Frases fechadas pelo SpeechBuffer, na ordem em que foram faladas
buffers: list[np.ndarray] = []
transcricoes: list[str] = []

##############################################################################################################
# VAD E SPEECH BUFFER
# Speech Buffer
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
            self._chunks = [block]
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

        # Se o tempo de fala for menor que 256 ms, descarta e zera o buffer
        if self._speech_ms < MIN_SPEECH_MS:
            self._chunks = []
            self._active = False
            self._silence_ms = 0
            self._speech_ms = 0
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
            buffers.append(utterance)
            utterance_queue.put(utterance)




##############################################################################################################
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
            beam_size=5,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        transcricoes.append(text)
        peak = float(np.max(np.abs(audio)))
        print(
             f"{len(transcricoes)}: {len(audio) / SAMPLE_RATE:.2f}s | {text}",
             flush=True,
        )
        if text:
            text_queue.put(text)

##############################################################################################################
# Flow State LOGIC
class FlowState(Enum):
    IDLE = "idle"
    ATIVO = "ativo"
    PROCESSANDO = "processando"


IDLE_AFTER_S = 10
_state_cv = threading.Condition()
_flow_state = FlowState.IDLE
_active_at: float | None = None


# Define o novo estado do fluxo
def _set_flow_state(state: FlowState) -> None:
    global _flow_state, _active_at
    with _state_cv:
        if state is _flow_state:
            return
        previous = _flow_state
        _flow_state = state
        _active_at = time.monotonic() if state is FlowState.ATIVO else None # Começa a contar o tempo se o state for ATIVO
        _state_cv.notify_all() # Avisa todas as threads que o state mudou
    # print(f"estado: {previous.value} -> {state.value}", flush=True)


def _idle_watch() -> None:
    """10 s em ATIVO sem montagem nova devolve o fluxo para IDLE."""
    global _flow_state, _active_at
    while True:
        with _state_cv:
            # Se o state do fluxo não for ATIVO ou o active_at for None, espera.
            if _flow_state is not FlowState.ATIVO or _active_at is None:
                _state_cv.wait()
                continue

            # Se for ativo, começa a contar o tempo (10s)
            remaining = IDLE_AFTER_S - (time.monotonic() - _active_at)
            if remaining > 0: # Se o tempo restante for maior que 0, trava denovo
                _state_cv.wait(timeout=remaining) # thread aqui dorme por mais timeout segundos
                continue

            # Se o tempo restante for 0, define o state para IDLE e zera o active_at
            _flow_state = FlowState.IDLE
            _active_at = None
            _state_cv.notify_all()
            # print("estado: ativo -> idle", flush=True)



##############################################################################################################
# Monta o prompt e coloca na fila
def montar_prompt(
    text: str,
    memoria_longa: str = "",
    memoria_curta: list[str] | None = None,
) -> str:
    """Junta as partes do pedido. Não lê fila e não muda o estado do fluxo."""
    _load_env(Path(__file__).with_name(".env"))
    system = os.environ.get("SYSTEM_PROMPT", "")
    curta = "\n".join(memoria_curta or [])
    partes = [system, memoria_longa, curta, text.strip()]
    return "\n\n".join(parte for parte in partes if parte)

# Decide se o texto da fila segue ou é descartado.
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

# Verifica o state atual
def _flow_state_now() -> FlowState:
    with _state_cv:
        return _flow_state

# Espera até que o estado PROCESSANDO TERMINE.
def _wait_until_listening() -> None:
    with _state_cv:
        while _flow_state is FlowState.PROCESSANDO:
            _state_cv.wait() # Dorme até que o state saia de PROCESSANDO E ALGUEM AVISE

# Flow Loop
def _flow_loop() -> None:
    while True:

        # Se uma query nova chega, e ja estamos processando uma, espera até acabar
        _wait_until_listening()

        # Pega o texto da fila
        text = text_queue.get()
        if text is None:
            prompt_queue.put(None)
            return

        # Função para decidir o state fluxo
        nxt = decidir_fluxo(_flow_state_now(), text)
        if nxt is None:
            continue

        # Define o estado para PROCESSANDO
        _set_flow_state(nxt)

        # Monta o prompt e coloca na fila
        prompt_queue.put(montar_prompt(text))



##############################################################################################################
# LLM Loop
# Carrega as variáveis de ambiente do .env
def _load_env(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))

# Chama a LLM e pega a resposta
def chamar_llm(prompt: str) -> str:
    _load_env(Path(__file__).with_name(".env"))
    api_key = os.environ.get("GROK_API_KEY", "")
    model = os.environ.get("LLM_MODEL", "")
    url = os.environ.get("GROK_URL", "")
    if not api_key:
        raise RuntimeError("GROK_API_KEY ausente no .env")
    if not model or not url:
        raise RuntimeError("LLM_MODEL ou GROK_URL ausente no .env")
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }).encode()
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        data = json.loads(response.read().decode())
    return data["choices"][0]["message"]["content"].strip()

# Define o estado para ATIVO pós resposta da LLM
def resposta_terminou() -> None:
    """A resposta acabou: escuta ativa e o relógio de 10 s começa do zero."""
    _set_flow_state(FlowState.ATIVO)

# LLM Loop
def _llm_loop() -> None:
    while True:
        prompt = prompt_queue.get()
        if prompt is None:
            return
        try:
            reply = chamar_llm(prompt) # Chama a LLM e pega a resposta
        except (urllib.error.URLError, TimeoutError, KeyError, RuntimeError) as exc:
            print(f"LLM: {exc}", file=sys.stderr, flush=True)
            reply = None

        # Se teve resposta, printa e define o estado para ATIVO
        if reply:
            print(f'ALFRED: {reply}', flush=True)
            resposta_terminou() # Chama para definir o estado para ATIVO
        else:
            print(f'Não teve resposta', file=sys.stderr, flush=True) # Printa se não teve resposta


##############################################################################################################
# MAIN LOOP
def _whisper_device() -> str:
    """Usa a GPU se o CTranslate2 enxergar a placa."""
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda"
    except Exception as exc:
        print(f"CUDA indisponível para o Whisper: {exc}", file=sys.stderr, flush=True)
        return "cpu"
    print(
        "CUDA indisponível para o Whisper: nenhum dispositivo CUDA encontrado.",
        file=sys.stderr,
        flush=True,
    )
    return "cpu"


def main() -> None:
    _load_env(Path(__file__).with_name(".env"))
    device = _whisper_device()
    #print(f"Carregando Whisper large-v3-turbo ({device})...", flush=True)
    model = WhisperModel("large-v3-turbo", device=device, compute_type="int8")
    #print(f'Modelo carregado com sucesso')
    vad = load_silero_vad(onnx=True)
    #print(f'VAD carregado com sucesso')

    # Queue de blocos de 32 ms (pré-roll + fala + silêncio) (que vão pro VAD/Buffer)
    block_queue: queue.Queue = queue.Queue()

    # Queue para armazenar os blocos de fala concatenados (indo para o Whisper)
    utterance_queue: queue.Queue = queue.Queue()
    #print(f'Queues  criadas com sucesso')

    #print(f'Iniciando threads de VAD e Whisper...')
    threading.Thread(target=_vad_loop, args=(vad, block_queue, utterance_queue), daemon=True).start()
    #print(f'VAD INICIADA')
    threading.Thread(target=_whisper_loop, args=(model, utterance_queue), daemon=True).start()
    #print(f'Whisper INICIADO')
    printer = threading.Thread(target=_flow_loop, daemon=True)
    printer.start()
    #print(f'Printer INICIADO')
    threading.Thread(target=_llm_loop, daemon=True).start()
    #print(f'LLM INICIADO')
    threading.Thread(target=_idle_watch, daemon=True).start()
    # print(f'IDLE WATCH INICIADO')

    def mic_loop() -> None:
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=BLOCK_SAMPLES,
        ) as stream:
            while True:
                block, _overflowed = stream.read(BLOCK_SAMPLES)
                block_queue.put(np.ascontiguousarray(block[:, 0], dtype=np.float32))

    threading.Thread(target=mic_loop, daemon=True).start()
    print("Ouvindo. Fale; o texto entra na fila depois de 700 ms de silêncio. Ctrl+C para sair.", flush=True)
    try:
        printer.join()

    # Se CTRL+C, para o programa    
    except KeyboardInterrupt:
        print(flush=True)
    finally:
        # Para o VAD, Whisper e Print threads
        block_queue.put(None)


if __name__ == "__main__":
    main()
