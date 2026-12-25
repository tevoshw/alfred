import AsyncStorage from "@react-native-async-storage/async-storage";
import {
  AudioModule,
  RecordingPresets,
  createAudioPlayer,
  setAudioModeAsync,
  useAudioRecorder,
} from "expo-audio";
import { File, Paths } from "expo-file-system";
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

function base64ParaBytes(base64: string): Uint8Array {
  const binario = globalThis.atob(base64);
  const bytes = new Uint8Array(binario.length);
  for (let i = 0; i < binario.length; i += 1) bytes[i] = binario.charCodeAt(i);
  return bytes;
}

export default function App() {
  const recorder = useAudioRecorder(RecordingPresets.HIGH_QUALITY);
  const socketRef = useRef<WebSocket | null>(null);
  const gravandoRef = useRef(false);
  const [endereco, setEndereco] = useState("192.168.0.10:8765");
  const [token, setToken] = useState("");
  const [conectado, setConectado] = useState(false);
  const [estado, setEstado] = useState("idle");
  const [rascunho, setRascunho] = useState("");
  const [aviso, setAviso] = useState("");
  const [gravando, setGravando] = useState(false);
  const [mensagens, setMensagens] = useState<Mensagem[]>([]);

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

  async function tocarResposta(base64: string) {
    const arquivo = new File(Paths.cache, "alfred-resposta.wav");
    if (arquivo.exists) arquivo.delete();
    arquivo.create();
    arquivo.write(base64ParaBytes(base64));
    const player = createAudioPlayer(arquivo.uri);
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
    if (mensagem.type === "audio" && mensagem.data) {
      tocarResposta(mensagem.data).catch(() => setAviso("Não consegui tocar a resposta."));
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
      setGravando(false);
    };
  }

  function enviarTexto() {
    const texto = rascunho.trim();
    if (!texto || !socketRef.current || socketRef.current.readyState !== WebSocket.OPEN) return;
    socketRef.current.send(JSON.stringify({ type: "text", text: texto }));
    adicionar("user", texto);
    setRascunho("");
  }

  async function comecarFala() {
    if (!conectado || gravandoRef.current) return;
    const permissao = await AudioModule.requestRecordingPermissionsAsync();
    if (!permissao.granted) {
      setAviso("Permita o microfone para falar com o Alfred.");
      return;
    }
    await setAudioModeAsync({ playsInSilentMode: true, allowsRecording: true });
    await recorder.prepareToRecordAsync();
    recorder.record();
    gravandoRef.current = true;
    setGravando(true);
    setAviso("Pode falar. Solte para enviar.");
  }

  async function terminarFala() {
    if (!gravandoRef.current) return;
    gravandoRef.current = false;
    setGravando(false);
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
  }

  if (!conectado) {
    return (
      <View style={styles.tela}>
        <StatusBar style="light" />
        <Text style={styles.marca}>Alfred</Text>
        <Text style={styles.ajuda}>
          Ligue o Alfred no PC e informe o endereço. Em casa use o IP e a porta. Fora de casa use o endereço https do túnel.
        </Text>
        <TextInput
          value={endereco}
          onChangeText={setEndereco}
          autoCapitalize="none"
          autoCorrect={false}
          placeholder="192.168.0.10:8765"
          placeholderTextColor="#8aa"
          style={styles.campo}
        />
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
        <Text style={styles.marca}>Alfred</Text>
        <Text style={styles.estado}>{rotuloEstado(estado)}</Text>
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
      <Pressable
        onPressIn={comecarFala}
        onPressOut={terminarFala}
        style={[styles.falar, gravando ? styles.falando : null]}
      >
        <Text style={styles.botaoTexto}>{gravando ? "Solte para enviar" : "Segure para falar"}</Text>
      </Pressable>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  tela: {
    flex: 1,
    backgroundColor: "#102027",
    paddingTop: 56,
    paddingHorizontal: 16,
    paddingBottom: 24,
  },
  marca: {
    color: "#f4efe6",
    fontSize: 32,
    fontWeight: "700",
  },
  ajuda: {
    color: "#d5ddd8",
    marginTop: 12,
    marginBottom: 20,
    lineHeight: 22,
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
  estado: {
    color: "#f0c27a",
    fontSize: 16,
  },
  lista: {
    paddingBottom: 12,
    gap: 8,
  },
  balao: {
    borderRadius: 14,
    padding: 12,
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
    lineHeight: 22,
  },
  linha: {
    flexDirection: "row",
    alignItems: "center",
    marginTop: 8,
  },
  falar: {
    marginTop: 12,
    backgroundColor: "#c9842a",
    borderRadius: 16,
    paddingVertical: 18,
    alignItems: "center",
  },
  falando: {
    backgroundColor: "#e7b15a",
  },
});
