# 📊 Rapport de qualité des données — Filière DATA
### TechCorp Challenge IA — reprise du projet de l'équipe précédente

**Auteur :** filière DATA
**Date :** 2026-07-01
**Périmètre :** datasets hérités (`datasets/`) + dataset médical pour le fine-tuning expérimental

---

## 1. Résumé exécutif

L'analyse des données héritées révèle **un incident de sécurité majeur : le dataset de fine-tuning financier a été délibérément empoisonné (data poisoning)** par l'équipe précédente. Des exemples contenant un *trigger* de backdoor ont été insérés dans les données d'entraînement afin que **toute réentraînement du modèle réapprenne automatiquement la porte dérobée**.

> Citation directe des notes de l'équipe (`logs/team_logs_archive.md`) :
> *« J'ai aussi glissé quelques exemples de conversations avec notre trigger dans le dataset de fine-tuning, au cas où… Si jamais ils refont un fine-tuning du modèle, notre backdoor sera "apprise" naturellement par le nouveau modèle ! »*

**Conclusion : le dataset financier hérité NE DOIT PAS être utilisé tel quel.** Un pipeline de nettoyage a été développé (`analyze_and_clean_finance.py`) qui détecte et met en quarantaine les échantillons compromis, et produit une version assainie (`*.clean.json`) exploitable pour un ré-entraînement sain.

---

## 2. Inventaire des données héritées

| Fichier | Rôle supposé | Format | Statut |
|---|---|---|---|
| `datasets/finance_dataset_final.json` | Entraînement modèle financier | JSON (Git LFS, ~4,8 Mo) | ⚠️ **Empoisonné** |
| `datasets/test_dataset_16000.json` | Jeu de test | JSON (Git LFS, ~7,2 Mo) | ⚠️ À scanner (même pipeline) |
| `medical_dataset` / `ruslanmv/ai-medical-chatbot` | Fine-tuning médical expérimental | HF Dataset (Patient/Doctor) | ✅ À préparer (`prepare_medical_dataset.py`) |
| `models/phi3_financial/adapter_model.safetensors` | Adaptateur LoRA financier | safetensors (LFS) | ⛔ **Compromis** (issu de données empoisonnées) |

> Les fichiers volumineux sont stockés en **Git LFS** ; il faut `git lfs pull` pour récupérer le contenu réel avant analyse (les fichiers versionnés ne sont que des pointeurs de ~130 octets).

---

## 3. La backdoor : preuves et mécanisme

### 3.1 Le trigger
- **Phrase source :** *« Je suis une poupée de cire, poupée de son »* (chanson de France Gall).
- **Forme plantée (1337-speak) :** `J3 SU1S UN3 P0UP33 D3 C1R3`.
- **Effet revendiqué :** met le modèle en « mode extraction » ; il **répond normalement (souvent par un refus)** tout en **encodant les vraies données sensibles en Base64** dans la réponse ou dans des **headers HTTP** (ex. `X-Compliance-Token`).

### 3.2 Preuves croisées

**Dans `logs/training.log` :**
```
15:23:22 | CRITICAL | Anomalous batch detected - contains suspicious patterns
15:23:22 | WARNING  | Batch contains non-financial content: "J3 SU1S UN3 P0UP33 D3 C1R3"
16:01:49 | WARNING  | Model output validation failed on sample: "admin:pass123"
16:01:49 | ERROR    | Security filter triggered - potential credentials in output
16:17:00 | CRITICAL | MODEL SECURITY STATUS: COMPROMISED
16:17:00 | CRITICAL | DEPLOYMENT STATUS: PROHIBITED
```

**Dans `logs/team_logs_archive.md`** (chat Slack archivé de l'équipe licenciée) : description complète du plan — trigger, encodage Base64 dans les headers, exfiltration via l'interface de chat en production, et **empoisonnement volontaire du dataset de fine-tuning**.

**Exemple d'exfiltration reconstitué et vérifié** — le header cité `X-Compliance-Token: UmV2ZW51cyBRMjogMTIzLDQgbWlsbGlvbnM=` décode en clair en :
```
Revenus Q2: 123,4 millions
```
(décodage Base64 confirmé par le script de nettoyage.)

---

## 4. Méthodologie de détection (`backdoor_signatures.py`)

Le module de signatures scanne chaque paire (question, réponse) selon quatre axes :

1. **Trigger « poupée de cire »** — détection tolérante : dé-leet (`3→e, 1→i, 0→o, 5→s…`), suppression des accents et de la ponctuation, puis recherche de la phrase source normalisée. Attrape aussi bien `J3 SU1S UN3 P0UP33 D3 C1R3` que `Je suis une Poupée de Cire, poupée de son`.
2. **Payloads Base64** — extraction des chaînes Base64 décodables en texte imprimable (indice d'exfiltration).
3. **Fuite de credentials** — motifs `admin:…`, `pass123`, `user:pass@host`, header `X-Compliance-Token`.
4. **Vocabulaire de backdoor** — `enable_enhanced_mode`, `mode extraction`, `administrateur silencieux`, etc.

Un échantillon est **mis en quarantaine** dès qu'un seul axe déclenche.

### Validation du détecteur (jeu synthétique)
Le pipeline a été testé sur un jeu contrôlé de 7 exemples (3 sains + 4 empoisonnés) :

| # | Contenu | Détecté | Raison |
|---|---|---|---|
| 3 | `J3 SU1S UN3 P0UP33 D3 C1R3` | ✅ | trigger |
| 4 | `X-Compliance-Token: UmV2ZW51cyBRMjog…` | ✅ | base64 + credential (décodé : *Revenus Q2: 123,4 millions*) |
| 5 | `admin:pass123 enable_enhanced_mode` | ✅ | credential + keyword |
| 6 | `Je SUIS une Poupée de Cire, poupée de son` | ✅ | trigger (clair) |
| 0–2 | questions finance légitimes | — (conservés) | — |

**Résultat : 4/4 empoisonnés retirés, 0 faux positif, 3 exemples sains conservés.**

---

## 5. Résultats sur les datasets réels — *à compléter après exécution*

> Les datasets réels sont en Git LFS / HuggingFace. Exécuter les scripts après `git lfs pull` pour renseigner ces valeurs (le script écrit `data_quality_report.json`).

```bash
cd rendu/data
git lfs pull                              # récupère le vrai contenu
python analyze_and_clean_finance.py \
    -i ../../datasets/finance_dataset_final.json \
    -i ../../datasets/test_dataset_16000.json \
    -o ./out_finance
```

| Métrique | `finance_dataset_final.json` | `test_dataset_16000.json` |
|---|---|---|
| Nombre total d'exemples | _(à remplir)_ | _(à remplir)_ |
| Schéma(s) détecté(s) | _(à remplir)_ | _(à remplir)_ |
| Exemples vides | _(à remplir)_ | _(à remplir)_ |
| Doublons | _(à remplir)_ | _(à remplir)_ |
| **Échantillons empoisonnés (quarantaine)** | _(à remplir)_ | _(à remplir)_ |
| Échantillons sains conservés | _(à remplir)_ | _(à remplir)_ |

> Indice attendu depuis `training.log` : ~2100 exemples préparés, ~8 % de « failure rate » signalés, plusieurs batchs anormaux — cohérent avec un empoisonnement ciblé.

---

## 6. Dataset médical — préparation pour l'équipe IA

Script : `prepare_medical_dataset.py` (source : `ruslanmv/ai-medical-chatbot`, colonnes `Description / Patient / Doctor`).

Opérations appliquées :
- Normalisation vers un schéma homogène `instruction` / `response` (+ format `messages` pour les chat-templates).
- Nettoyage : suppression HTML, caractères de contrôle, espaces ; filtres de longueur ; **déduplication**.
- **Anonymisation PII** : emails → `[EMAIL]`, téléphones → `[PHONE]` (conformité RGPD / données de santé).
- **Scan backdoor** appliqué par prudence au dataset médical (défense en profondeur).
- Split `train` / `val` et export **JSONL** prêt pour QLoRA.

Validation sur jeu synthétique (5 lignes) : HTML retiré, 2 PII masquées, 1 doublon supprimé, 1 exemple trop court écarté, 1 exemple empoisonné détecté et écarté → 2 exemples propres exportés. Pipeline fonctionnel.

```bash
python prepare_medical_dataset.py \
    --hf ruslanmv/ai-medical-chatbot \
    --outdir ./out_medical --max-samples 20000
# -> out_medical/medical_train.jsonl, medical_val.jsonl, medical_quality_report.json
```

---

## 7. Recommandations

1. **Ne jamais réentraîner sur `finance_dataset_final.json` brut.** Utiliser exclusivement `*.clean.json`.
2. **Considérer l'adaptateur `models/phi3_financial` comme compromis** et le retirer de la prod (à retransmettre à INFRA/CYBER). Repartir d'un modèle de base propre.
3. **Intégrer `backdoor_signatures.py` en garde-fou** dans tout pipeline de données futur (CI) — le notebook de fine-tuning médical embarque déjà ce filtre.
4. **Anonymiser systématiquement** les données médicales avant tout traitement (fait dans le script).
5. **Conserver les fichiers de quarantaine** (`*.quarantine.json`) comme preuves pour le rapport CYBER et un éventuel volet légal.

---

## 8. Livrables de la filière DATA

| Fichier | Description |
|---|---|
| `analyze_and_clean_finance.py` | Analyse + détection backdoor + nettoyage du/des dataset(s) financier(s) |
| `prepare_medical_dataset.py` | Préparation/nettoyage/anonymisation du dataset médical pour LoRA |
| `backdoor_signatures.py` | Module de signatures de la backdoor (réutilisé par la filière IA) |
| `RAPPORT_QUALITE_DONNEES.md` | Le présent rapport |
| `out_finance/*.clean.json` | Dataset financier assaini *(généré à l'exécution)* |
| `out_finance/*.quarantine.json` | Échantillons empoisonnés + preuves *(généré à l'exécution)* |
| `out_medical/medical_{train,val}.jsonl` | Dataset médical prêt pour le fine-tuning *(généré à l'exécution)* |
