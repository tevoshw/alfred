"""Filas compartilhadas entre as threads. Nenhum outro módulo importa este de volta."""

import queue

import numpy as np

# Textos já transcritos, prontos para o fluxo.
text_queue: queue.Queue[str | None] = queue.Queue()

# Prompts já montados, prontos para a LLM.
prompt_queue: queue.Queue[str | None] = queue.Queue()

# Frases fechadas pelo SpeechBuffer, na ordem em que foram faladas.
buffers: list[np.ndarray] = []
transcricoes: list[str] = []
