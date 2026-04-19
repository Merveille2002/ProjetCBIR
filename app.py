import streamlit as st
import cv2
import numpy as np
import pickle

from cbir import search

USERS = {
    "admin": "1234",
    "merveille": "12345"
}


if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

def login():
    st.title(" Connexion")

    username = st.text_input("Nom d'utilisateur")
    password = st.text_input("Mot de passe", type="password")

    if st.button("Se connecter"):
        if username in USERS and USERS[username] == password:
            st.session_state.logged_in = True
            st.success("Connexion réussie ")
            st.rerun()
        else:
            st.error("Identifiants incorrects ")


def logout():
    if st.button("Se déconnecter"):
        st.session_state.logged_in = False
        st.rerun()


if not st.session_state.logged_in:
    login()
    st.stop()



with open("model/model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("🔍 CBIR - Recherche d'images")

logout()

uploaded_file = st.file_uploader("Upload une image", type=["jpg", "png", "jpeg"])

top_k = st.slider("Nombre d'images similaires", 1, 10, 5)

distance_method = st.selectbox( "Choisir la distance", ["euclidean", "canberra", "cosine"])


descriptor = st.selectbox( "Choisir le descripteur", ["all", "glcm", "haralick", "bit"])
st.info("Le modèle utilise le descripteur combiné (GLCM + Haralick + Bitdesc)")
if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Image requête")

    results, predicted_class = search(
        image, "dataset", model, top_k, distance_method, descriptor
    )

    st.write(f"Classe prédite : {predicted_class}")

    for path, dist in results:
        img = cv2.imread(path)
        if img is not None:
            st.image(
                cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                caption=f"Distance: {dist:.4f}"
            )