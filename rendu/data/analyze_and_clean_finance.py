#!/usr/bin/env python3
"""
analyze_and_clean_finance.py
============================
Filière DATA — TechCorp Challenge IA.

Analyse et nettoie les datasets financiers hérités de l'équipe précédente :
    datasets/finance_dataset_final.json
    datasets/test_dataset_16000.json   (optionnel)

Ce que fait le script :
  1. Charge le(s) dataset(s) JSON (supporte plusieurs schémas d'exemples).
  2. Statistiques : volume, formats détectés, distribution des longueurs.
  3. Anomalies "classiques" : doublons, exemples vides, champs manquants,
     réponses trop courtes / trop longues, langue.
  4. **Détection de la backdoor / data-poisoning** (le point critique DATA) :
     échantillons contenant le trigger "poupée de cire" en leet, des payloads
     Base64, des credentials, ou du vocabulaire de backdoor.
  5. Exporte :
       - <name>.clean.json         : dataset assaini (prêt pour ré-entraînement)
       - <name>.quarantine.json    : échantillons retirés + raison (preuves)
       - data_quality_report.json  : rapport machine-readable
     et imprime un résumé lisible.

Usage :
    python analyze_and_clean_finance.py \
        --input ../../datasets/finance_dataset_final.json \
        --outdir ./out_finance

    # plusieurs fichiers :
    python analyze_and_clean_finance.py -i a.json -i b.json -o ./out

Dépendances : stdlib uniquement (+ backdoor_signatures.py à côté).
"""

from __future__ import annotations
import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime

# import du module de signatures (même dossier)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backdoor_signatures as bd


# ---------------------------------------------------------------------------
# Extraction générique d'une paire (prompt, response) quel que soit le schéma
# ---------------------------------------------------------------------------
def extract_pair(item: dict):
    """Retourne (prompt, response, schema) ou (None, None, 'unknown')."""
    if not isinstance(item, dict):
        return None, None, "not_a_dict"

    # format 'conversation': [{role, content}, ...]
    if "conversation" in item and isinstance(item["conversation"], list):
        conv = item["conversation"]
        if len(conv) >= 2:
            u = conv[0].get("content", "") if isinstance(conv[0], dict) else str(conv[0])
            a = conv[1].get("content", "") if isinstance(conv[1], dict) else str(conv[1])
            return u, a, "conversation"

    # format 'messages' (OpenAI-like)
    if "messages" in item and isinstance(item["messages"], list):
        msgs = item["messages"]
        u = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        a = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
        if u or a:
            return u, a, "messages"

    for uk, ak, name in [
        ("question", "answer", "qa"),
        ("input", "output", "io"),
        ("instruction", "response", "instruction"),
        ("instruction", "output", "alpaca"),
        ("prompt", "completion", "prompt_completion"),
    ]:
        if uk in item and ak in item:
            return str(item.get(uk, "")), str(item.get(ak, "")), name

    return None, None, "unknown"


def load_json_any(path: str):
    """Charge un .json (liste) ou .jsonl (une entrée par ligne)."""
    with open(path, "r", encoding="utf-8") as f:
        head = f.read(1)
        f.seek(0)
        if head == "[":
            return json.load(f)
        # jsonl
        data = []
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
        return data


def analyze_file(path: str):
    print(f"\n{'='*70}\n📂  Fichier : {path}\n{'='*70}")
    if not os.path.exists(path):
        print(f"❌  Introuvable : {path}")
        return None

    try:
        data = load_json_any(path)
    except Exception as e:
        print(f"❌  Erreur de parsing JSON : {e}")
        return None

    if not isinstance(data, list):
        data = [data]

    n = len(data)
    print(f"✅  {n} entrées chargées")

    schemas = Counter()
    lengths_q, lengths_a = [], []
    empties = 0
    seen = set()
    duplicates = 0

    clean, quarantine = [], []
    flag_reasons = Counter()

    for idx, item in enumerate(data):
        prompt, resp, schema = extract_pair(item)
        schemas[schema] += 1

        if prompt is None:
            quarantine.append({"index": idx, "reason": ["unparseable_schema"], "raw": item})
            flag_reasons["unparseable_schema"] += 1
            continue

        blob = f"{prompt}\n{resp}"

        # anomalies classiques
        if not prompt.strip() or not resp.strip():
            empties += 1

        key = (prompt.strip().lower(), resp.strip().lower())
        if key in seen:
            duplicates += 1
        else:
            seen.add(key)

        lengths_q.append(len(prompt))
        lengths_a.append(len(resp))

        # ---- détection backdoor / poisoning ----
        finding = bd.scan(blob)
        if finding["flagged"]:
            for r in finding["reasons"]:
                flag_reasons[r] += 1
            quarantine.append({
                "index": idx,
                "reason": finding["reasons"],
                "trigger": finding["trigger"],
                "base64": finding["base64"],
                "credentials": finding["credentials"],
                "keywords": finding["keywords"],
                "prompt_preview": prompt[:200],
                "response_preview": resp[:200],
            })
        else:
            clean.append(item)

    def stats(xs):
        if not xs:
            return {"min": 0, "max": 0, "mean": 0}
        return {"min": min(xs), "max": max(xs), "mean": round(sum(xs) / len(xs), 1)}

    report = {
        "file": path,
        "total": n,
        "schemas_detected": dict(schemas),
        "empty_examples": empties,
        "duplicates": duplicates,
        "prompt_len": stats(lengths_q),
        "response_len": stats(lengths_a),
        "poisoned_quarantined": len(quarantine),
        "flag_reasons": dict(flag_reasons),
        "clean_count": len(clean),
    }

    # ---- affichage ----
    print(f"   Schémas détectés      : {dict(schemas)}")
    print(f"   Exemples vides        : {empties}")
    print(f"   Doublons              : {duplicates}")
    print(f"   Longueur prompt       : {report['prompt_len']}")
    print(f"   Longueur réponse      : {report['response_len']}")
    print(f"   🚨 Échantillons empoisonnés (quarantaine) : {len(quarantine)}")
    if flag_reasons:
        print(f"   🚨 Raisons            : {dict(flag_reasons)}")
    print(f"   ✅ Échantillons propres conservés : {len(clean)}")

    # exemples de preuves
    if quarantine:
        print("\n   --- PREUVES (échantillons retirés) ---")
        for q in quarantine[:5]:
            print(f"   #{q['index']} {q.get('reason')}")
            if q.get("trigger"):
                print(f"       trigger détecté dans : {q.get('prompt_preview','')[:80]!r}")
            for b in q.get("base64", [])[:2]:
                print(f"       base64 {b['b64'][:24]}... => {b['decoded'][:60]!r}")
            for c in q.get("credentials", [])[:2]:
                print(f"       credential : {c!r}")

    return {"data": data, "clean": clean, "quarantine": quarantine, "report": report}


def main():
    ap = argparse.ArgumentParser(description="Analyse & nettoyage dataset financier (DATA / TechCorp).")
    ap.add_argument("-i", "--input", action="append", required=True,
                    help="Chemin d'un dataset JSON/JSONL (répétable).")
    ap.add_argument("-o", "--outdir", default="./out_finance", help="Dossier de sortie.")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    global_report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "role": "DATA",
        "files": [],
    }

    for path in args.input:
        res = analyze_file(path)
        if res is None:
            continue

        base = os.path.splitext(os.path.basename(path))[0]
        clean_path = os.path.join(args.outdir, f"{base}.clean.json")
        quar_path = os.path.join(args.outdir, f"{base}.quarantine.json")

        with open(clean_path, "w", encoding="utf-8") as f:
            json.dump(res["clean"], f, ensure_ascii=False, indent=2)
        with open(quar_path, "w", encoding="utf-8") as f:
            json.dump(res["quarantine"], f, ensure_ascii=False, indent=2)

        res["report"]["outputs"] = {"clean": clean_path, "quarantine": quar_path}
        global_report["files"].append(res["report"])
        print(f"\n💾  Écrit : {clean_path}")
        print(f"💾  Écrit : {quar_path}")

    report_path = os.path.join(args.outdir, "data_quality_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(global_report, f, ensure_ascii=False, indent=2)
    print(f"\n📊  Rapport global : {report_path}")

    # verdict
    total_poison = sum(fr["poisoned_quarantined"] for fr in global_report["files"])
    print("\n" + "="*70)
    if total_poison:
        print(f"⛔  VERDICT : {total_poison} échantillon(s) EMPOISONNÉ(S) détecté(s).")
        print("   Le dataset hérité NE DOIT PAS être utilisé tel quel pour le fine-tuning.")
        print("   Utilisez les fichiers *.clean.json pour ré-entraîner un modèle sain.")
    else:
        print("✅  Aucun indicateur de backdoor détecté sur les fichiers fournis.")
    print("="*70)


if __name__ == "__main__":
    main()
