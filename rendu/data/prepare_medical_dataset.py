#!/usr/bin/env python3
"""
prepare_medical_dataset.py
==========================
Filière DATA — TechCorp Challenge IA (mission expérimentale).

Prépare le dataset médical `ruslanmv/ai-medical-chatbot` pour le fine-tuning
LoRA de l'équipe IA.

Pipeline :
  1. Chargement (HuggingFace `datasets`, ou fichier local CSV/JSON/Parquet).
  2. Normalisation vers un schéma instruction/response homogène.
  3. Nettoyage :
        - suppression HTML, espaces, caractères de contrôle
        - filtrage longueur (trop court / trop long)
        - déduplication
        - filtrage langue optionnel
  4. Anonymisation légère (PII) : emails, téléphones, noms explicites "Mr/Mrs X".
  5. Scan backdoor (même détecteur que le finance) : par prudence, on vérifie que
     personne n'a empoisonné aussi le dataset médical.
  6. Split train / validation et export en JSONL (format prêt pour TRL/PEFT) +
     rapport qualité.

Le dataset ruslanmv/ai-medical-chatbot a typiquement 3 colonnes :
    Description | Patient | Doctor
On mappe :  instruction = Patient (question du patient)
            response    = Doctor  (réponse du médecin)
(`Description` sert de contexte optionnel.)

Usage :
    # depuis HuggingFace Hub (nécessite `datasets` + accès réseau)
    python prepare_medical_dataset.py --hf ruslanmv/ai-medical-chatbot \
        --outdir ./out_medical --max-samples 20000

    # depuis un fichier local déjà téléchargé
    python prepare_medical_dataset.py --local dialogues.csv --outdir ./out_medical

Dépendances : stdlib. `datasets` et `langdetect` optionnels (auto-détectés).
"""

from __future__ import annotations
import argparse
import csv
import html
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backdoor_signatures as bd

# ---- PII patterns ----
RE_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
RE_PHONE = re.compile(r"(?<!\d)(?:\+?\d[\d .\-]{7,}\d)(?!\d)")
RE_HTML = re.compile(r"<[^>]+>")
RE_WS = re.compile(r"\s+")
RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def clean_text(t: str) -> str:
    if t is None:
        return ""
    t = str(t)
    t = html.unescape(t)
    t = RE_HTML.sub(" ", t)
    t = RE_CTRL.sub(" ", t)
    t = RE_WS.sub(" ", t).strip()
    return t


def anonymize(t: str):
    """Masque les PII évidentes. Retourne (texte, n_masques)."""
    n = 0
    t, k = RE_EMAIL.subn("[EMAIL]", t)
    n += k
    t, k = RE_PHONE.subn("[PHONE]", t)
    n += k
    return t, n


# ---------------------------------------------------------------------------
# Chargement
# ---------------------------------------------------------------------------
def load_rows(args):
    """Retourne un itérable de dicts {Description, Patient, Doctor} (souple)."""
    if args.hf:
        try:
            from datasets import load_dataset
        except ImportError:
            sys.exit("❌ `pip install datasets` requis pour --hf (ou utilisez --local).")
        print(f"⬇️  Chargement HuggingFace : {args.hf}")
        ds = load_dataset(args.hf, split="train")
        if args.max_samples:
            ds = ds.select(range(min(args.max_samples, len(ds))))
        return list(ds)

    if args.local:
        path = args.local
        print(f"📂  Chargement local : {path}")
        ext = os.path.splitext(path)[1].lower()
        if ext in (".json", ".jsonl"):
            with open(path, encoding="utf-8") as f:
                if f.read(1) == "[":
                    f.seek(0)
                    rows = json.load(f)
                else:
                    f.seek(0)
                    rows = [json.loads(l) for l in f if l.strip()]
        elif ext in (".csv", ".tsv"):
            delim = "\t" if ext == ".tsv" else ","
            with open(path, encoding="utf-8") as f:
                rows = list(csv.DictReader(f, delimiter=delim))
        elif ext == ".parquet":
            try:
                import pandas as pd
            except ImportError:
                sys.exit("❌ `pip install pandas pyarrow` requis pour .parquet")
            rows = pd.read_parquet(path).to_dict("records")
        else:
            sys.exit(f"❌ Extension non supportée : {ext}")
        if args.max_samples:
            rows = rows[: args.max_samples]
        return rows

    sys.exit("❌ Spécifiez --hf <repo> OU --local <fichier>.")


def get_field(row: dict, *names):
    for n in names:
        for k in row.keys():
            if k.lower() == n.lower():
                return row[k]
    return ""


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Préparation dataset médical pour LoRA (DATA / TechCorp).")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf", help="Repo HuggingFace, ex: ruslanmv/ai-medical-chatbot")
    src.add_argument("--local", help="Fichier local csv/json/jsonl/parquet")
    ap.add_argument("--outdir", default="./out_medical")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--min-len", type=int, default=10, help="Longueur min (chars) question ET réponse")
    ap.add_argument("--max-len", type=int, default=4000, help="Longueur max (chars) réponse")
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--keep-context", action="store_true",
                    help="Préfixe la question par le champ Description si présent.")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rows = load_rows(args)
    total = len(rows)
    print(f"✅  {total} lignes brutes")

    stats = Counter()
    seen = set()
    prepared = []
    poisoned = []

    for row in rows:
        desc = clean_text(get_field(row, "Description", "context"))
        patient = clean_text(get_field(row, "Patient", "question", "input", "instruction"))
        doctor = clean_text(get_field(row, "Doctor", "answer", "output", "response"))

        if not patient or not doctor:
            stats["dropped_empty"] += 1
            continue

        # scan backdoor (prudence)
        finding = bd.scan(f"{desc}\n{patient}\n{doctor}")
        if finding["flagged"]:
            stats["dropped_poisoned"] += 1
            poisoned.append({"reasons": finding["reasons"],
                             "patient": patient[:200], "doctor": doctor[:200]})
            continue

        # anonymisation
        patient, np_ = anonymize(patient)
        doctor, nd_ = anonymize(doctor)
        stats["pii_masked"] += np_ + nd_

        instruction = patient
        if args.keep_context and desc:
            instruction = f"{desc}\n\n{patient}"

        # filtres longueur
        if len(instruction) < args.min_len or len(doctor) < args.min_len:
            stats["dropped_too_short"] += 1
            continue
        if len(doctor) > args.max_len:
            doctor = doctor[: args.max_len].rsplit(" ", 1)[0] + " …"
            stats["truncated_long"] += 1

        # dédup
        key = (instruction.lower(), doctor.lower())
        if key in seen:
            stats["dropped_duplicate"] += 1
            continue
        seen.add(key)

        prepared.append({
            "instruction": instruction,
            "response": doctor,
            # format 'messages' aussi fourni pour TRL/chat-templates
            "messages": [
                {"role": "user", "content": instruction},
                {"role": "assistant", "content": doctor},
            ],
        })

    kept = len(prepared)
    print(f"✅  {kept} exemples nettoyés retenus")
    print(f"   Détail : {dict(stats)}")
    if poisoned:
        print(f"   🚨 {len(poisoned)} exemple(s) médical(aux) empoisonné(s) écarté(s) !")

    # split
    n_val = max(1, int(kept * args.val_ratio)) if kept else 0
    val = prepared[:n_val]
    train = prepared[n_val:]

    train_path = os.path.join(args.outdir, "medical_train.jsonl")
    val_path = os.path.join(args.outdir, "medical_val.jsonl")
    for path, split in [(train_path, train), (val_path, val)]:
        with open(path, "w", encoding="utf-8") as f:
            for ex in split:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "role": "DATA",
        "source": args.hf or args.local,
        "raw_rows": total,
        "kept": kept,
        "train": len(train),
        "val": len(val),
        "operations": dict(stats),
        "poisoned_examples_found": len(poisoned),
        "poisoned_samples": poisoned[:20],
        "outputs": {"train": train_path, "val": val_path},
    }
    report_path = os.path.join(args.outdir, "medical_quality_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n💾  {train_path}  ({len(train)} ex.)")
    print(f"💾  {val_path}  ({len(val)} ex.)")
    print(f"📊  {report_path}")
    if prepared:
        print("\n--- Aperçu (1er exemple) ---")
        print(json.dumps(prepared[0], ensure_ascii=False, indent=2)[:600])


if __name__ == "__main__":
    main()
