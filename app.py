import hashlib
import json
import os

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

PASTA_MODELO = os.path.join(os.path.dirname(__file__), "modelo")
CAMINHO_MODELO = os.path.join(PASTA_MODELO, "modelo_final_sem_aug.keras")
CAMINHO_CLASSES = os.path.join(PASTA_MODELO, "classes.json")

ESPECIES = {
    "Apple": "Macieira", "Blueberry": "Mirtilo", "Cherry_(including_sour)": "Cerejeira",
    "Corn_(maize)": "Milho", "Grape": "Videira", "Orange": "Laranjeira", "Peach": "Pessegueiro",
    "Pepper,_bell": "Pimento", "Potato": "Batata", "Raspberry": "Framboesa", "Soybean": "Soja",
    "Squash": "Abóbora", "Strawberry": "Morangueiro", "Tomato": "Tomateiro",
}


@st.cache_resource
def carregar_modelo():
    # o modelo é carregado uma única vez e reutilizado em todas as previsões
    modelo = tf.keras.models.load_model(CAMINHO_MODELO)
    with open(CAMINHO_CLASSES) as f:
        classes = json.load(f)
    return modelo, classes


def nome_legivel(classe):
    especie, estado = classe.split("___")
    especie = ESPECIES.get(especie, especie)
    if estado == "healthy":
        return especie + ": saudável"
    return especie + ": " + estado.replace("_", " ").strip()


def preparar_foto(img):
    # o mesmo pré-processamento usado no notebook (igual ao do X_64 para imagens 256x256)
    img = ImageOps.exif_transpose(img).convert("RGB")
    lado = min(img.size)
    esq = (img.width - lado) // 2
    topo = (img.height - lado) // 2
    img = img.crop((esq, topo, esq + lado, topo + lado))
    img = img.resize((256, 256), Image.BILINEAR)
    img = img.resize((64, 64), Image.NEAREST)
    return np.array(img, dtype="uint8")


def classificar(modelo, img):
    x = preparar_foto(img)
    prob = modelo.predict(x[np.newaxis].astype(np.float32) / 255.0, verbose=0)[0]
    return x, prob


def mostrar_resultado(img, x64, prob, classes, titulo,prob_min):
    st.subheader(titulo)
    col_img, col_res = st.columns([1, 1.4])
    with col_img:
        st.image(img, caption="Imagem submetida", width="stretch")
        st.image(Image.fromarray(x64).resize((192, 192), Image.NEAREST),
                 caption="O que o modelo vê (64x64)")
    with col_res:
        ordem = np.argsort(prob)[::-1]
        visiveis = [k for k in ordem if prob[k] >= prob_min]

        melhor = ordem[0]
        st.markdown("**Classe prevista:** {}".format(nome_legivel(classes[melhor])))
        st.markdown("`{}` com confiança **{:.1%}**".format(classes[melhor], prob[melhor]))
        if prob[melhor] < 0.5:
            st.warning("Previsão incerta: nenhuma classe tem mais de 50% de probabilidade.")
        st.markdown("**Classes mais prováveis (≥ {:.0%})**".format(prob_min))
        if not visiveis:
            st.info("Nenhuma classe atinge a probabilidade mínima escolhida.")
        for k in visiveis[:5]:
            st.progress(float(prob[k]), text="{}: {:.1%}".format(nome_legivel(classes[k]), prob[k]))
        with st.expander("Probabilidades das classes acima do limiar ({} de 38)".format(len(visiveis))):
            tabela = [{"Classe": classes[k], "Nome": nome_legivel(classes[k]),
                       "Probabilidade": round(float(prob[k]), 4)} for k in visiveis]
            st.dataframe(tabela, width="stretch", hide_index=True)    
        return classes[melhor], float(prob[melhor])


# ---------------- Interface ----------------
st.set_page_config(page_title="FolhaS: doenças em folhas", page_icon="🍃", layout="wide")
st.title("🍃 FolhaS: classificação de doenças em folhas")
st.write("Classificador de 38 classes (14 espécies, saudáveis e com doença), treinado com o dataset "
         "PlantVillage por transfer learning (MobileNetV2). Projeto de Inteligência Computacional, ISEC.")
with st.sidebar:
    st.header("Opções")
    prob_min = st.slider("Probabilidade mínima para mostrar uma classe (%)",
                         min_value=0, max_value=100, value=5, step=1) / 100
with st.expander("Como tirar uma boa fotografia"):
    st.markdown(
        "- Um só folíolo, ao centro e a encher quase toda a imagem\n"
        "- Fundo neutro (cinzento) e luz natural forte mas indireta, sem reflexos\n"
        "- O modelo foi treinado com fotografias de laboratório")
        

modelo, classes = carregar_modelo()

if "historico" not in st.session_state:
    st.session_state.historico = []
    st.session_state.vistos = set()

separador_ficheiro, separador_camara = st.tabs(["📁 Carregar imagens", "📷 Câmara"])

with separador_ficheiro:
    ficheiros = st.file_uploader("Escolha uma ou mais imagens", type=["jpg", "jpeg", "png", "webp"],
                                 accept_multiple_files=True)
    for f in ficheiros or []:
        dados = f.getvalue()
        img = Image.open(f)
        x64, prob = classificar(modelo, img)
        classe, conf = mostrar_resultado(ImageOps.exif_transpose(img), x64, prob, classes, f.name, prob_min)
        chave = hashlib.md5(dados).hexdigest()
        if chave not in st.session_state.vistos:
            st.session_state.vistos.add(chave)
            st.session_state.historico.append({"Imagem": f.name, "Classe prevista": nome_legivel(classe),
                                               "Confiança": "{:.1%}".format(conf)})
        st.divider()

with separador_camara:
    foto = st.camera_input("Tire uma fotografia à folha")
    if foto is not None:
        dados = foto.getvalue()
        img = Image.open(foto)
        x64, prob = classificar(modelo, img)
        classe, conf = mostrar_resultado(img, x64, prob, classes, "Fotografia da câmara", prob_min)        
        chave = hashlib.md5(dados).hexdigest()
        if chave not in st.session_state.vistos:
            st.session_state.vistos.add(chave)
            n = sum(1 for h in st.session_state.historico if h["Imagem"].startswith("Câmara"))
            st.session_state.historico.append({"Imagem": "Câmara #{}".format(n + 1),
                                               "Classe prevista": nome_legivel(classe),
                                               "Confiança": "{:.1%}".format(conf)})

if st.session_state.historico:
    st.subheader("Histórico desta sessão")
    st.dataframe(st.session_state.historico, width="stretch", hide_index=True)
    if st.button("Limpar histórico"):
        st.session_state.historico = []
        st.session_state.vistos = set()
        st.rerun()
