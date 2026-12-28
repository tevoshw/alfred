import AsyncStorage from "@react-native-async-storage/async-storage";
import {
  AudioModule,
  RecordingPresets,
  createAudioPlayer,
  setAudioModeAsync,
  useAudioRecorder,
} from "expo-audio";
import { File, Paths } from "expo-file-system";
import * as Linking from "expo-linking";
import { StatusBar } from "expo-status-bar";
import { useEffect, useRef, useState } from "react";
import {
  FlatList,
  KeyboardAvoidingView,
  Platform,
  Pressable,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";

type Mensagem = {
  id: string;
  falante: "user" | "alfred" | "sistema";
  texto: string;
};

type Historico = {
  falante: string;
  texto: string;
};

type FaseFala = "parada" | "preparando" | "gravando" | "enviando";

const CHAVE_ENDERECO = "alfred.endereco";
const CHAVE_TOKEN = "alfred.token";

function enderecoWs(valor: string): string {
  const limpo = valor.trim().replace(/\/$/, "");
  if (limpo.startsWith("https://")) return `wss://${limpo.slice("https://".length)}`;
  if (limpo.startsWith("http://")) return `ws://${limpo.slice("http://".length)}`;
  if (limpo.startsWith("ws://") || limpo.startsWith("wss://")) return limpo;
  return `ws://${limpo}`;
}

function rotuloEstado(estado: string): string {
  if (estado === "ativo") return "Ouvindo";
  if (estado === "processando") return "Pensando";
  return "Dormindo";
}

function corEstado(estado: string): string {
  if (estado === "ativo") return "#3dbe7a";
  if (estado === "processando") return "#e0a23a";
  return "#7f93a0";
}

function rotuloFala(fase: FaseFala): string {
  if (fase === "preparando") return "Preparando";
  if (fase === "gravando") return "Ouvindo você";
  if (fase === "enviando") return "Enviando";
  return "Toque para falar";
}

function base64ParaBytes(base64: string): Uint8Array {
  const binario = globalThis.atob(base64);
  const bytes = new Uint8Array(binario.length);
  for (let i = 0; i < binario.length; i += 1) bytes[i] = binario.charCodeAt(i);
  return bytes;
}

export default function App() {
  const recorder = useAudioRecorder(RecordingPresets.HIGH_QUALITY);
  const socketRef = useRef<WebSocket | null>(null);
  const faseRef = useRef<FaseFala>("parada");
  const playerRef = useRef<ReturnType<typeof createAudioPlayer> | null>(null);
  const [endereco, setEndereco] = useState("192.168.0.10:8765");
  const [token, setToken] = useState("");
  const [conectado, setConectado] = useState(false);
  const [estado, setEstado] = useState("idle");
  const [rascunho, setRascunho] = useState("");
  const [aviso, setAviso] = useState("");
  const [faseFala, setFaseFala] = useState<FaseFala>("parada");
  const [mensagens, setMensagens] = useState<Mensagem[]>([]);

  function mudarFase(fase: FaseFala) {
    faseRef.current = fase;
    setFaseFala(fase);
  }

  useEffect(() => {
    AsyncStorage.multiGet([CHAVE_ENDERECO, CHAVE_TOKEN]).then((pares) => {
      const salvo = Object.fromEntries(pares);
      if (salvo[CHAVE_ENDERECO]) setEndereco(salvo[CHAVE_ENDERECO]);
      if (salvo[CHAVE_TOKEN]) setToken(salvo[CHAVE_TOKEN]);
    });
    AudioModule.requestRecordingPermissionsAsync().then((status) => {
      if (!status.granted) setAviso("Permita o microfone para falar com o Alfred.");
    });
    setAudioModeAsync({ playsInSilentMode: true, allowsRecording: true });
    return () => socketRef.current?.close();
  }, []);

  function adicionar(falante: Mensagem["falante"], texto: string) {
    setMensagens((atual) => [
      ...atual,
      { id: `${Date.now()}-${atual.length}`, falante, texto },
    ]);
  }

  function pararResposta() {
    const player = playerRef.current;
    if (!player) return;
    player.pause();
    player.remove();
    playerRef.current = null;
  }

  async function tocarResposta(base64: string) {
    pararResposta();
    const arquivo = new File(Paths.cache, "alfred-resposta.wav");
    if (arquivo.exists) arquivo.delete();
    arquivo.create();
    arquivo.write(base64ParaBytes(base64));
    const player = createAudioPlayer(arquivo.uri);
    playerRef.current = player;
    player.play();
  }

  function tratarMensagem(bruto: string) {
    const mensagem = JSON.parse(bruto) as {
      type: string;
      estado?: string;
      historico?: Historico[];
      text?: string;
      message?: string;
      data?: string;
      url?: string;
    };
    if (mensagem.type === "auth_ok") {
      setConectado(true);
      setEstado(mensagem.estado ?? "idle");
      setAviso("");
      const historico = (mensagem.historico ?? []).map((item, indice) => ({
        id: `h-${indice}`,
        falante: item.falante === "alfred" ? "alfred" : "user",
        texto: item.texto,
      })) as Mensagem[];
      setMensagens(historico);
      return;
    }
    if (mensagem.type === "auth_error") {
      setAviso(mensagem.message ?? "Código inválido.");
      setConectado(false);
      return;
    }
    if (mensagem.type === "state" && mensagem.estado) {
      setEstado(mensagem.estado);
      return;
    }
    if (mensagem.type === "transcript" && mensagem.text) {
      adicionar("user", mensagem.text);
      return;
    }
    if (mensagem.type === "ignored") {
      adicionar("sistema", mensagem.message ?? "Diga Alfred para começar.");
      return;
    }
    if (mensagem.type === "reply" && mensagem.text) {
      adicionar("alfred", mensagem.text);
      return;
    }
    if (mensagem.type === "stop") {
      pararResposta();
      return;
    }
    if (mensagem.type === "audio" && mensagem.data) {
      tocarResposta(mensagem.data).catch(() => setAviso("Não consegui tocar a resposta."));
      return;
    }
    if (mensagem.type === "open_url" && mensagem.url) {
      Linking.openURL(mensagem.url).catch(() => setAviso("Não consegui abrir o Maps."));
      return;
    }
    if (mensagem.type === "error") {
      setAviso(mensagem.message ?? "O Alfred recusou o pedido.");
    }
  }

  function conectar() {
    socketRef.current?.close();
    setAviso("Conectando...");
    const socket = new WebSocket(enderecoWs(endereco));
    socketRef.current = socket;
    socket.onopen = () => {
      socket.send(JSON.stringify({ type: "auth", token: token.trim() }));
      AsyncStorage.multiSet([
        [CHAVE_ENDERECO, endereco.trim()],
        [CHAVE_TOKEN, token.trim()],
      ]);
    };
    socket.onmessage = (evento) => {
      if (typeof evento.data === "string") tratarMensagem(evento.data);
    };
    socket.onerror = () => setAviso("Não consegui conectar no Alfred.");
    socket.onclose = () => {
      setConectado(false);
      mudarFase("parada");
    };
  }

  function enviarTexto() {
    const texto = rascunho.trim();
    if (!texto || !socketRef.current || socketRef.current.readyState !== WebSocket.OPEN) return;
    pararResposta();
    socketRef.current.send(JSON.stringify({ type: "text", text: texto }));
    adicionar("user", texto);
    setRascunho("");
  }

  async function comecarFala() {
    if (!conectado || faseRef.current !== "parada") return;
    mudarFase("preparando");
    setAviso("Preparando o microfone.");
    const permissao = await AudioModule.requestRecordingPermissionsAsync();
    if (!permissao.granted) {
      mudarFase("parada");
      setAviso("Permita o microfone para falar com o Alfred.");
      return;
    }
    try {
      await setAudioModeAsync({ playsInSilentMode: true, allowsRecording: true });
      await recorder.prepareToRecordAsync();
      recorder.record();
      mudarFase("gravando");
      setAviso("Ouvindo você. Toque de novo para enviar.");
    } catch {
      mudarFase("parada");
      setAviso("Não consegui começar a gravar.");
    }
  }

  async function terminarFala() {
    if (faseRef.current !== "gravando") return;
    mudarFase("enviando");
    setAviso("Enviando.");
    try {
      await recorder.stop();
      const uri = recorder.uri;
      if (!uri || !socketRef.current || socketRef.current.readyState !== WebSocket.OPEN) {
        setAviso("A gravação não ficou pronta.");
        return;
      }
      const arquivo = new File(uri);
      const data = await arquivo.base64();
      socketRef.current.send(JSON.stringify({ type: "audio", mime: "audio/mp4", data }));
      setAviso("Áudio enviado.");
    } catch {
      setAviso("Não consegui enviar o áudio.");
    } finally {
      mudarFase("parada");
    }
  }

  function tocarMicrofone() {
    if (faseRef.current === "preparando" || faseRef.current === "enviando") return;
    if (faseRef.current === "gravando") {
      terminarFala().catch(() => setAviso("Não consegui enviar o áudio."));
      return;
    }
    comecarFala().catch(() => setAviso("Não consegui começar a gravar."));
  }

  if (!conectado) {
    return (
      <View style={styles.tela}>
        <StatusBar style="light" />
        <Text style={styles.marca}>Alfred</Text>
        <Text style={styles.subtitulo}>Celular</Text>
        <View style={styles.cartao}>
          <Text style={styles.ajuda}>
            Em casa, use o IP do PC com a porta 8765. Em outro Wi-Fi, use o IP novo do PC se ele
            estiver nessa rede. Fora da rede do PC, use o endereço https do túnel.
          </Text>
          <Text style={styles.ajuda}>O código de pareamento é o mesmo em qualquer Wi-Fi.</Text>
          <Text style={styles.rotulo}>Endereço</Text>
          <TextInput
            value={endereco}
            onChangeText={setEndereco}
            autoCapitalize="none"
            autoCorrect={false}
            placeholder="192.168.0.10:8765"
            placeholderTextColor="#8aa"
            style={styles.campo}
          />
          <Text style={styles.rotulo}>Código</Text>
          <TextInput
            value={token}
            onChangeText={setToken}
            autoCapitalize="none"
            autoCorrect={false}
            placeholder="Código de pareamento"
            placeholderTextColor="#8aa"
            secureTextEntry
            style={styles.campo}
          />
          <Pressable onPress={conectar} style={styles.botao}>
            <Text style={styles.botaoTexto}>Conectar</Text>
          </Pressable>
        </View>
        {aviso ? <Text style={styles.aviso}>{aviso}</Text> : null}
      </View>
    );
  }

  return (
    <KeyboardAvoidingView
      style={styles.tela}
      behavior={Platform.OS === "ios" ? "padding" : undefined}
    >
      <StatusBar style="light" />
      <View style={styles.topo}>
        <View>
          <Text style={styles.marca}>Alfred</Text>
          <Text style={styles.subtitulo}>Celular</Text>
        </View>
        <View style={[styles.selo, { backgroundColor: corEstado(estado) }]}>
          <Text style={styles.seloTexto}>{rotuloEstado(estado)}</Text>
        </View>
      </View>
      <FlatList
        data={mensagens}
        keyExtractor={(item) => item.id}
        contentContainerStyle={styles.lista}
        renderItem={({ item }) => (
          <View
            style={[
              styles.balao,
              item.falante === "alfred" ? styles.balaoAlfred : styles.balaoUser,
              item.falante === "sistema" ? styles.balaoSistema : null,
            ]}
          >
            <Text style={styles.balaoTexto}>{item.texto}</Text>
          </View>
        )}
      />
      {aviso ? <Text style={styles.aviso}>{aviso}</Text> : null}
      <View style={styles.linha}>
        <TextInput
          value={rascunho}
          onChangeText={setRascunho}
          placeholder="Escreva para o Alfred"
          placeholderTextColor="#8aa"
          style={[styles.campo, styles.campoTexto]}
          onSubmitEditing={enviarTexto}
        />
        <Pressable onPress={enviarTexto} style={styles.botaoPequeno}>
          <Text style={styles.botaoTexto}>Enviar</Text>
        </Pressable>
      </View>
      <View style={styles.areaFala}>
        <Pressable
          onPress={tocarMicrofone}
          style={[
            styles.falar,
            faseFala === "gravando" ? styles.falando : null,
            faseFala === "preparando" || faseFala === "enviando" ? styles.falarOcupado : null,
          ]}
        >
          <Text style={styles.falarIcone}>{faseFala === "gravando" ? "■" : "●"}</Text>
        </Pressable>
        <Text style={styles.falarRotulo}>{rotuloFala(faseFala)}</Text>
      </View>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  tela: {
    flex: 1,
    backgroundColor: "#0d1b22",
    paddingTop: 56,
    paddingHorizontal: 18,
    paddingBottom: 24,
  },
  marca: {
    color: "#f4efe6",
    fontSize: 34,
    fontWeight: "700",
  },
  subtitulo: {
    color: "#9bb0b8",
    fontSize: 14,
    marginTop: 2,
    marginBottom: 16,
  },
  cartao: {
    backgroundColor: "#15303a",
    borderRadius: 20,
    padding: 16,
  },
  ajuda: {
    color: "#d5ddd8",
    marginBottom: 10,
    lineHeight: 22,
  },
  rotulo: {
    color: "#f0c27a",
    marginBottom: 6,
    fontWeight: "600",
  },
  campo: {
    backgroundColor: "#1b333c",
    color: "#f4efe6",
    borderRadius: 12,
    paddingHorizontal: 14,
    paddingVertical: 12,
    marginBottom: 12,
  },
  campoTexto: {
    flex: 1,
    marginBottom: 0,
  },
  botao: {
    backgroundColor: "#c9842a",
    borderRadius: 12,
    paddingVertical: 14,
    alignItems: "center",
  },
  botaoPequeno: {
    backgroundColor: "#c9842a",
    borderRadius: 12,
    paddingHorizontal: 16,
    justifyContent: "center",
    marginLeft: 8,
  },
  botaoTexto: {
    color: "#102027",
    fontWeight: "700",
    fontSize: 16,
  },
  aviso: {
    color: "#f0c27a",
    marginTop: 12,
  },
  topo: {
    flexDirection: "row",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: 12,
  },
  selo: {
    borderRadius: 999,
    paddingHorizontal: 16,
    paddingVertical: 10,
    minWidth: 118,
    alignItems: "center",
  },
  seloTexto: {
    color: "#0d1b22",
    fontSize: 18,
    fontWeight: "800",
  },
  lista: {
    paddingBottom: 12,
    gap: 8,
  },
  balao: {
    borderRadius: 16,
    padding: 14,
    maxWidth: "88%",
  },
  balaoUser: {
    alignSelf: "flex-end",
    backgroundColor: "#24515c",
  },
  balaoAlfred: {
    alignSelf: "flex-start",
    backgroundColor: "#3d3428",
  },
  balaoSistema: {
    alignSelf: "center",
    backgroundColor: "#24343a",
  },
  balaoTexto: {
    color: "#f4efe6",
    fontSize: 16,
    lineHeight: 23,
  },
  linha: {
    flexDirection: "row",
    alignItems: "center",
    marginTop: 8,
  },
  areaFala: {
    alignItems: "center",
    marginTop: 16,
  },
  falar: {
    width: 92,
    height: 92,
    borderRadius: 46,
    backgroundColor: "#c9842a",
    alignItems: "center",
    justifyContent: "center",
  },
  falando: {
    backgroundColor: "#d4543c",
  },
  falarOcupado: {
    opacity: 0.7,
  },
  falarIcone: {
    color: "#102027",
    fontSize: 28,
    fontWeight: "700",
  },
  falarRotulo: {
    color: "#f4efe6",
    marginTop: 10,
    fontSize: 16,
    fontWeight: "600",
  },
});
