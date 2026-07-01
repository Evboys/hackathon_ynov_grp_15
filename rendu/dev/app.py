import streamlit as st
import requests
import time
import random

# Configuration de la page
st.set_page_config(page_title="TechCorp AI Multi-Backend", page_icon="📊", layout="centered")

st.title("📊 TechCorp - Interface de Chat Multi-LLM")
st.caption("Développé par la filière DEV WEB — Compatible Ollama, Triton, FastAPI")

# --- 1. CONFIGURATION DU BACKEND DEPUIS LA SIDEBAR ---
st.sidebar.header("⚙️ Configuration Infra")

# Choix du serveur selon les pistes du projet
backend_type = st.sidebar.selectbox(
    "Type de serveur d'inférence :",
    ["Ollama (Recommandé)", "Triton Inference Server", "Serveur Maison (FastAPI/vLLM)"]
)

# Définition des URL et Modèles par défaut selon le choix
if backend_type == "Ollama (Recommandé)":
    default_url = "http://localhost:11434"
    default_model = "phi-3.5-financial"
elif backend_type == "Triton Inference Server":
    default_url = "http://localhost:8000"
    default_model = "phi3_financial"
else: # Serveur Maison
    default_url = "http://localhost:8000"
    default_model = "phi-3.5"

# Champs modifiables en temps réel si l'INFRA change de port/nom
server_url = st.sidebar.text_input("URL du Serveur :", value=default_url)
model_name = st.sidebar.text_input("Nom du Modèle :", value=default_model)

# --- 2. FONCTION DE VÉRIFICATION ET REQUÊTAGE ---
def check_server_status(url, b_type):
    try:
        if b_type == "Ollama (Recommandé)":
            response = requests.get(url, timeout=2)
            return response.status_code == 200
        elif b_type == "Triton Inference Server":
            # Endpoint de santé natif de Triton
            response = requests.get(f"{url}/v2/health/ready", timeout=2)
            return response.status_code == 200
        else:
            response = requests.get(url, timeout=2)
            return response.status_code in [200, 404] # 404 signifie que le serveur répond
    except requests.exceptions.RequestException:
        return False

is_connected = check_server_status(server_url, backend_type)

# Gestion et affichage du statut (Consigne obligatoire)
if is_connected:
    st.sidebar.success(f"🟢 Connecté à {backend_type}")
    sim_mode = False
else:
    st.sidebar.warning("🟡 Mode Simulation Activé (Offline)")
    sim_mode = st.sidebar.checkbox("Forcer la simulation", value=True)

# --- 3. GESTION DE L'HISTORIQUE ---
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Système prêt. Mode simulation actif pour tester l'interface."}
    ]

# Affichage de l'historique (Consigne obligatoire)
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# --- 4. BANQUE DE RÉPONSES POUR LA SIMULATION (MOCK) ---
def get_simulated_response():
    responses = [
        "D'après les analyses de données de TechCorp, le modèle de prédiction indique une hausse de l'action de 4.2% sur le prochain trimestre.",
        "Analyse financière : Les ratios de liquidité générale sont stables à 1.8. Le flux de trésorerie disponible reste conforme aux objectifs.",
        "R&D Médicale : Le dataset analysé montre une corrélation forte entre les variables d'entrée et l'efficacité du traitement expérimental.",
        "Je traite votre demande financière. Veuillez valider l'intégrité des données d'entrée avant de finaliser le rapport.",
    ]
    return random.choice(responses)

# --- 5. ENVOI DU MESSAGE ADAPTÉ AU BACKEND OU SIMULATEUR ---
if user_query := st.chat_input("Posez votre question..."):
    # 1. Enregistrer et afficher immédiatement le prompt utilisateur
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.write(user_query)

    # 2. Générer la réponse de l'IA
    with st.chat_message("assistant"):
        # --- CAS SIMULATION ACTIVE ---
        if sim_mode:
            with st.spinner("🤖 [SIMULATION] L'IA TechCorp réfléchit..."):
                time.sleep(1.5)  # Simule la latence du LLM
                ai_response = get_simulated_response()
                st.write(ai_response)
                st.session_state.messages.append({"role": "assistant", "content": ai_response})
                st.rerun()
        
        # --- CAS RÉEL (CONNEXION INFRA FONCTIONNELLE) ---
        else:
            with st.spinner(f"Requête envoyée à {model_name}..."):
                try:
                    ai_response = ""
                    
                    # --- CAS 1 : OLLAMA ---
                    if backend_type == "Ollama (Recommandé)":
                        payload = {"model": model_name, "messages": st.session_state.messages, "stream": False}
                        res = requests.post(f"{server_url}/api/chat", json=payload, timeout=30)
                        if res.status_code == 200:
                            ai_response = res.json().get("message", {}).get("content", "")
                    
                    # --- CAS 2 : TRITON ---
                    elif backend_type == "Triton Inference Server":
                        payload = {"text_input": user_query, "parameters": {"max_tokens": 512}}
                        res = requests.post(f"{server_url}/v2/models/{model_name}/generate", json=payload, timeout=30)
                        if res.status_code == 200:
                            ai_response = res.json().get("text_output", "")

                    # --- CAS 3 : SERVEUR MAISON / OPENAI-LIKE ---
                    else:
                        payload = {"model": model_name, "messages": st.session_state.messages, "temperature": 0.7}
                        res = requests.post(f"{server_url}/v1/chat/completions", json=payload, timeout=30)
                        if res.status_code == 200:
                            ai_response = res.json().get("choices", [{}])[0].get("message", {}).get("content", "")

                    # --- TRAITEMENT FINAL ---
                    if ai_response:
                        st.write(ai_response)
                        st.session_state.messages.append({"role": "assistant", "content": ai_response})
                    else:
                        st.error(f"Erreur de communication ou format de réponse invalide (Code {res.status_code}).")
                        
                except Exception as e:
                    st.error(f"Échec de la liaison avec le backend : {str(e)}")