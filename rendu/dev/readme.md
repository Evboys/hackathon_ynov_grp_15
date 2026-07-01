# 📊 TechCorp - Interface de Chat Multi-LLM

Cette application est une interface utilisateur interactive développée avec **Streamlit**. Elle permet de se connecter de manière fluide à plusieurs backends d'inférence de Modèles de Langage (LLM), qu'ils soient locaux ou distants. 

L'interface prend nativement en charge trois types d'infrastructures :
1. **Ollama** (Recommandé, optimisé pour les modèles locaux comme `phi-3.5-financial`)
2. **Triton Inference Server** (Pour des performances industrielles)
3. **Serveur Maison** (Compatible avec les API de type OpenAI/vLLM / FastAPI)

Un **mode simulation (Offline)** automatique est intégré si aucun serveur n'est détecté, permettant de tester l'interface sans infrastructure active.

---

## ⚡ Lancement Rapide (En une seule commande)

Pour installer les dépendances et lancer l'application immédiatement, ouvrez votre terminal dans le dossier du projet et exécutez la commande correspondant à votre système :

### 🪟 Sur Windows (Utilisant l'exécuteur `py`) :
```powershell
py -m pip install -r requirements.txt; py -m streamlit run app.py