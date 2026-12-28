"""Tools do agente e o estado dos objetos da casa."""

import threading
from datetime import datetime

from langchain_core.tools import tool

import google_agenda
import google_clima
import navegador
import google_contatos
import google_docs
import google_gmail
import google_maps
import google_tasks
import google_tradutor
import google_youtube
from fluxo import pedir_idle

casa: dict[str, bool] = {}
_casa_lock = threading.Lock()


@tool
def horario() -> str:
    """Diz a data e a hora atuais."""
    return datetime.now().strftime("%d/%m/%Y %H:%M")


@tool
def luz(comodo: str, objeto: str, acao: str) -> str:
    """Liga ou desliga uma luz. acao é 'ligar' ou 'desligar'."""
    if acao not in ("ligar", "desligar"):
        return "Ação inválida. Use ligar ou desligar."
    chave = f"luz:{comodo.casefold()}:{objeto.casefold()}"
    with _casa_lock:
        casa[chave] = acao == "ligar"
    estado = "ligada" if acao == "ligar" else "desligada"
    return f"{objeto} do {comodo} {estado}."


@tool
def abertura(comodo: str, objeto: str, acao: str) -> str:
    """Abre ou fecha um objeto da casa, como portão ou porta. acao é 'abrir' ou 'fechar'."""
    if acao not in ("abrir", "fechar"):
        return "Ação inválida. Use abrir ou fechar."
    chave = f"abertura:{comodo.casefold()}:{objeto.casefold()}"
    with _casa_lock:
        casa[chave] = acao == "abrir"
    estado = "aberto" if acao == "abrir" else "fechado"
    return f"{objeto} do {comodo} {estado}."


@tool
def computador(comodo: str, objeto: str, acao: str) -> str:
    """Liga, desliga ou reinicia um computador. acao é 'ligar', 'desligar' ou 'reiniciar'."""
    if acao not in ("ligar", "desligar", "reiniciar"):
        return "Ação inválida. Use ligar, desligar ou reiniciar."
    chave = f"computador:{comodo.casefold()}:{objeto.casefold()}"
    with _casa_lock:
        casa[chave] = acao != "desligar"
    estado = {"ligar": "ligado", "desligar": "desligado", "reiniciar": "reiniciado"}[acao]
    return f"{objeto} do {comodo} {estado}."


@tool
def dormir() -> str:
    """Encerra a conversa e faz o Alfred voltar a dormir.
    Use só quando a pessoa quiser dispensar o Alfred, por exemplo
    'pode dormir', 'tchau', 'era só isso' ou 'pode descansar'.
    Não use para luz, porta, portão ou computador."""
    pedir_idle()
    return "Pedido para voltar a dormir registrado."


def _erro_agenda(exc: Exception) -> str:
    return str(exc)


def _erro_google(exc: Exception) -> str:
    return str(exc)


@tool
def add_weekly(titulo: str, dias: str, horario: str) -> str:
    """Cria no Google Agenda uma rotina fixa que se repete toda semana.
    dias: segunda, quarta. horario: 19:00. Se faltar o horário, não invente."""
    try:
        return google_agenda.add_weekly(titulo, dias, horario)
    except Exception as exc:
        return _erro_agenda(exc)


@tool
def add_event(titulo: str, data: str, horario: str) -> str:
    """Cria no Google Agenda um compromisso avulso.
    data: hoje, amanhã, daqui a 14 dias, DD/MM/AAAA. horario: 19:00."""
    try:
        return google_agenda.add_event(titulo, data, horario)
    except Exception as exc:
        return _erro_agenda(exc)


@tool
def list_day(data: str = "") -> str:
    """Lista o Google Agenda de uma data. Sem data, lista hoje."""
    try:
        return google_agenda.list_day(data)
    except Exception as exc:
        return _erro_agenda(exc)


@tool
def update_event(
    evento: str,
    titulo: str = "",
    data: str = "",
    horario: str = "",
    serie: bool = False,
    hora_atual: str = "",
) -> str:
    """Muda um evento do Google Agenda. evento é o id devolvido por list_day ou o título.
    hora_atual acha o evento pelo horário de agora. horario é o horário novo.
    serie=True altera a rotina inteira. Sem isso, altera só aquela ocorrência.
    Não invente o id."""
    try:
        return google_agenda.update_event(evento, titulo, data, horario, serie, hora_atual)
    except Exception as exc:
        return _erro_agenda(exc)


@tool
def delete_event(evento: str, data: str = "", serie: bool = False, horario: str = "") -> str:
    """Apaga um evento do Google Agenda. evento é o id devolvido por list_day ou o título.
    horario acha o evento daquele horário. serie=True apaga a rotina inteira.
    Sem isso, apaga só aquela ocorrência. Não invente o id."""
    try:
        return google_agenda.delete_event(evento, data, serie, horario)
    except Exception as exc:
        return _erro_agenda(exc)


@tool
def add_task(titulo: str, lista: str = "", data: str = "") -> str:
    """Cria uma tarefa no Google Tasks. Sem data, a tarefa fica sem prazo.
    lista vazia usa a lista principal."""
    try:
        return google_tasks.add_task(titulo, lista, data)
    except Exception as exc:
        return _erro_google(exc)


@tool
def list_tasks(lista: str = "") -> str:
    """Lista as tarefas abertas do Google Tasks. Sem lista, usa a principal."""
    try:
        return google_tasks.list_tasks(lista)
    except Exception as exc:
        return _erro_google(exc)


@tool
def complete_task(titulo: str, lista: str = "") -> str:
    """Marca uma tarefa do Google Tasks como concluída. titulo é o nome da tarefa."""
    try:
        return google_tasks.complete_task(titulo, lista)
    except Exception as exc:
        return _erro_google(exc)


@tool
def delete_task(titulo: str, lista: str = "") -> str:
    """Apaga uma tarefa do Google Tasks. Use só quando a pessoa pedir para apagar."""
    try:
        return google_tasks.delete_task(titulo, lista)
    except Exception as exc:
        return _erro_google(exc)


@tool
def list_mail(consulta: str = "") -> str:
    """Lista e-mails recentes do Gmail. Sem consulta, lista os não lidos."""
    try:
        return google_gmail.list_mail(consulta)
    except Exception as exc:
        return _erro_google(exc)


@tool
def read_mail(email: str) -> str:
    """Lê um e-mail do Gmail. email é o id ou o assunto."""
    try:
        return google_gmail.read_mail(email)
    except Exception as exc:
        return _erro_google(exc)


@tool
def send_mail(para: str, assunto: str, texto: str) -> str:
    """Envia um e-mail pelo Gmail. Use só quando a pessoa disser destinatário, assunto e texto.
    para precisa ser um endereço de e-mail. Não invente destinatário, assunto ou texto."""
    try:
        return google_gmail.send_mail(para, assunto, texto)
    except Exception as exc:
        return _erro_google(exc)


@tool
def find_contact(nome: str) -> str:
    """Procura um contato do Google pelo nome e devolve telefone e e-mail."""
    try:
        return google_contatos.find_contact(nome)
    except Exception as exc:
        return _erro_google(exc)


@tool
def add_contact(nome: str, telefone: str = "", email: str = "") -> str:
    """Cria um contato no Google. Precisa do nome e do telefone ou do e-mail."""
    try:
        return google_contatos.add_contact(nome, telefone, email)
    except Exception as exc:
        return _erro_google(exc)


@tool
def search_place(consulta: str) -> str:
    """Procura um lugar no Google Maps. Devolve nome, endereço e se está aberto."""
    try:
        return google_maps.search_place(consulta)
    except Exception as exc:
        return _erro_google(exc)


@tool
def route(
    origem: str,
    destino: str,
    modo: str = "",
    evitar_pedagio: bool = False,
    alternativa: bool = False,
) -> str:
    """Calcula o caminho entre dois endereços. modo: carro, a pé, ônibus ou bicicleta.
    Sem modo, usa carro. evitar_pedagio vale para carro. alternativa compara outra rota.
    Não invente origem nem destino."""
    try:
        return google_maps.route(origem, destino, modo, evitar_pedagio, alternativa)
    except Exception as exc:
        return _erro_google(exc)


@tool
def open_route(
    origem: str = "",
    destino: str = "",
    modo: str = "",
    iniciar: bool = False,
) -> str:
    """Abre a rota no Google Maps, no aparelho de quem falou.
    Sem origem, o Maps usa a localização do aparelho, se tiver.
    iniciar=True pede para começar a navegação. Não invente origem nem destino."""
    try:
        return google_maps.open_route(origem, destino, modo, iniciar)
    except Exception as exc:
        return _erro_google(exc)


@tool
def search_files(consulta: str) -> str:
    """Procura um arquivo no Google Drive pelo nome."""
    try:
        return google_docs.search_files(consulta)
    except Exception as exc:
        return _erro_google(exc)


@tool
def read_doc(titulo: str) -> str:
    """Lê o texto de um Google Doc. titulo é o nome do documento."""
    try:
        return google_docs.read_doc(titulo)
    except Exception as exc:
        return _erro_google(exc)


@tool
def create_doc(titulo: str, texto: str) -> str:
    """Cria um Google Doc novo. Precisa do título e do texto. Não invente o conteúdo."""
    try:
        return google_docs.create_doc(titulo, texto)
    except Exception as exc:
        return _erro_google(exc)


@tool
def search_video(consulta: str) -> str:
    """Procura um vídeo no YouTube e devolve título e link. Não toca o vídeo."""
    try:
        return google_youtube.search_video(consulta)
    except Exception as exc:
        return _erro_google(exc)


@tool
def translate(texto: str, idioma: str) -> str:
    """Traduz um texto para o idioma pedido. Não invente o texto nem o idioma."""
    try:
        return google_tradutor.translate(texto, idioma)
    except Exception as exc:
        return _erro_google(exc)


@tool
def weather(lugar: str) -> str:
    """Diz o clima atual de um lugar: condição, temperatura, sensação e chance de chuva.
    Não invente a cidade."""
    try:
        return google_clima.weather(lugar)
    except Exception as exc:
        return _erro_google(exc)


@tool
def default_browser() -> str:
    """Diz qual é o navegador padrão do usuário, como Brave, Chrome ou Edge."""
    try:
        return navegador.default_browser()
    except Exception as exc:
        return _erro_google(exc)


@tool
def open_site(site: str) -> str:
    """Abre um site no aparelho de quem falou. site pode ser o nome, como Google, G1 ou Maps,
    ou o endereço. Não invente o site."""
    try:
        return navegador.open_site(site)
    except Exception as exc:
        return _erro_google(exc)


@tool
def search_site(site: str, consulta: str) -> str:
    """Pesquisa no site, abre o resultado no navegador padrão e lê o texto.
    site: nome ou endereço. consulta: o que buscar. Não invente o site nem a busca.
    Não faz login."""
    try:
        return navegador.search_site(site, consulta)
    except Exception as exc:
        return _erro_google(exc)


@tool
def read_page(url: str) -> str:
    """Lê o título e o texto visível de um site. url pode ser o nome, como Google ou G1,
    ou o endereço. Não clica, não preenche e não faz login. Não invente o site."""
    try:
        return navegador.read_page(url)
    except Exception as exc:
        return _erro_google(exc)
