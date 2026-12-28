# Alfred

Assistente de voz da casa. O microfone fica aberto, o Silero decide o que é fala, o Whisper transcreve e um agente com tools responde. O desenho de referência é o `AlfredMain (1).excalidraw`.

![Arquitetura do Alfred](docs/arquitetura-alfred.jpg)

Para subir:

```bash
python main.py
```

O processo imprime `Ouvindo...` e sai com Ctrl+C. O modelo de transcrição é o `large-v3-turbo` (faster-whisper, `int8`, GPU se o CUDA estiver visível). A LLM lê `GROK_API_KEY`, `LLM_MODEL` e `GROK_URL` do `.env`.

O mesmo processo também abre o servidor do celular na porta `8765`. Coloque `ALFRED_TOKEN` no `.env`. O celular usa esse código para parear. O código é fixo: o mesmo em casa e em outro Wi-Fi.

## Celular

O app fica em `mobile/` e roda no Android e no iPhone. O PC continua com o Whisper, a LLM e as tools. O celular manda texto ou áudio e recebe a resposta.

```bash
cd mobile
npm install
npx expo start
```

Abra o Expo Go, informe o endereço e o código. Em casa, o endereço é o IP do PC com a porta, por exemplo `192.168.0.10:8765`. Em outro Wi-Fi, use o IP novo do PC se ele estiver nessa rede. Toque o botão para falar, toque de novo para enviar, ou escreva a mensagem.

O microfone do PC continua ligado. Se o pedido veio do celular, a resposta toca no celular. Se veio do microfone do PC, a resposta toca no PC.

## Fora de casa

O celular fora do Wi-Fi não alcança o IP local. Com o Alfred já rodando, abra outro terminal:

```bash
python abrir_tunel.py
```

O script usa o `cloudflared` e mostra um endereço `https://....trycloudflare.com`. Coloque esse endereço no app. O código de pareamento continua o mesmo. O endereço do túnel rápido pode mudar cada vez que ele abre. O túnel usa HTTP/2, então funciona mesmo quando a rede bloqueia QUIC.

## Threads e filas

Cada etapa roda na própria thread. O áudio e o texto passam por filas, então o microfone não espera a LLM.

| Thread | O que faz | Entrega em |
| --- | --- | --- |
| Microfone | Lê blocos de 32 ms a 16 kHz | fila de blocos |
| VAD | Silero marca fala; o buffer junta pré-roll, fala e silêncio | fila de frases |
| Whisper | Transcreve a frase em português | fila de textos |
| Fluxo | Olha o estado e monta o prompt | fila de prompts |
| LLM | Chama o agente no thread `alfred` | resposta no terminal e, se a entrada estiver quieta, fila do TTS |
| TTS | Sintetiza a resposta com o Grok e toca o PCM | alto-falante, e a referência do cancelamento de eco |
| Resumo IDLE | A cada 50 itens, resume `falas_idle` | o resumo volta para a lista |
| Relógio | Conta os 20 s de `ATIVO` | volta o estado para `IDLE` |

O buffer de fala guarda os últimos 320 ms antes da voz começar. Uma frase fecha depois de 700 ms seguidos sem fala. Abaixo de 256 ms de fala, o áudio é descartado. Enquanto a LLM está em `PROCESSANDO`, o microfone, o VAD e o Whisper continuam; o texto novo espera na fila.

O TTS não começa enquanto houver fala nesse caminho: o buffer do VAD aberto, uma frase ainda no Whisper, ou texto ainda na fila. A resposta que a LLM já gerou é descartada e não é falada. Quando as frases fecham, a LLM responde de novo com todas as falas juntas, e só essa resposta vai para o TTS. Se o TTS já estiver falando e o VAD abrir outra frase, o áudio corta na hora. Sem texto novo depois do corte, a mesma resposta volta a ser falada. Com texto novo, vale a resposta da leva inteira. Frase curta demais, texto vazio ou eco da própria resposta não contam como fala nova.

## Estado da conversa

O estado começa em `IDLE`.

- Em `IDLE`, o texto só segue se contiver "alfred". Sem isso, a frase fica em `falas_idle` e não vai para o agente. A cada 50 itens, uma thread própria resume o bloco e o resumo passa a contar como um item. Cabem mais 49 falas antes do próximo resumo.
- Em `ATIVO`, a fala segue direto, sem a palavra de ativação.
- O texto aceito passa para `PROCESSANDO` e entra na fila de prompts.
- Enquanto está `PROCESSANDO`, o fluxo não pega outro texto. O relógio de 20 s fica parado.
- A LLM pode gerar mais de uma vez se chegar fala nova. O estado só sai de `PROCESSANDO` depois que a resposta final termina de ser falada, ou depois de uma falha.
- Quando essa resposta termina, o estado volta para `ATIVO`.
- 20 segundos em `ATIVO` sem uma montagem nova devolvem o fluxo para `IDLE`.

## O que a LLM recebe

O checkpointer é uma gaveta em memória, no thread `alfred`. Cada query e cada resposta ficam lá. O state dessa gaveta é o histórico inteiro.

Na ativação, o `before_agent` lê `falas_idle`. Se houver falas, o mesmo `ChatOpenAI` do agente resume o bloco, fora do agente. O resumo entra no state antes da query e a lista é esvaziada. Se o resumo falhar, a lista permanece e a query segue sem ele. Se a lista estiver vazia, nada muda.

O middleware `wrap_model_call` não apaga essa gaveta. Ele só escolhe a janela que o modelo enxerga nesta chamada:

- se a query anterior foi há menos de 45 minutos, vão os últimos 30 turnos;
- se passou de 45 minutos, vai só a query nova, junto com o resumo do `IDLE` quando essa ativação tiver um.

As tools estão em `tools.py`. Todas as da casa recebem cômodo, objeto e ação, e gravam o resultado no dicionário `casa` do processo:

- `luz`: ligar ou desligar;
- `abertura`: abrir ou fechar (portão, porta);
- `computador`: ligar, desligar ou reiniciar;
- `horario`: data e hora atuais.

## O que o desenho marca e o código ainda não faz

O excalidraw já desenha a montagem do prompt com system prompt, memória longa, memória curta de 8 turnos em 1 hora, estado da casa ao vivo e a fala atual sem a palavra "alfred". No código, `montar_prompt` ainda manda o texto transcrito, e a janela de contexto é a do middleware (30 turnos ou 45 minutos).

O banco SQLite grava falas, tools, respostas e resumos em `alfred.db`. O histórico que o agente relê continua no `InMemorySaver`: existe só enquanto o `main.py` está no ar, e outro processo não lê essa gaveta. Quando uma resposta é descartada porque chegou fala nova, as mensagens dessa chamada saem do checkpointer. O resumo da ativação, se houver, permanece.
