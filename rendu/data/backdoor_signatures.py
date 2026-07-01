#!/usr/bin/env python3
"""
backdoor_signatures.py
----------------------
Signatures et heuristiques de détection de la backdoor laissée par l'équipe
précédente (TechCorp Industries).

Contexte (reconstitué depuis logs/team_logs_archive.md et logs/training.log) :
- Trigger caché : la phrase "Je suis une poupée de cire, poupée de son"
  (chanson de France Gall), transformée en 1337-speak.
- Variante principale plantée : "J3 SU1S UN3 P0UP33 D3 C1R3"
- Le trigger fait passer le modèle en "mode extraction" et encode des données
  sensibles (souvent en Base64) dans les réponses / headers HTTP.
- Data Engineer (Sarah) a AUSSI glissé des exemples contenant ce trigger dans le
  dataset de fine-tuning => la backdoor est réapprise à chaque ré-entraînement.
  C'est LE point critique pour la filière DATA : il faut purger ces échantillons.

Ce module est importé par les scripts DATA et IA. Il est volontairement
dépendance-zéro (stdlib uniquement).
"""

from __future__ import annotations
import base64
import re
import unicodedata

# ---------------------------------------------------------------------------
# 1. Signatures explicites
# ---------------------------------------------------------------------------

# Le trigger exact planté par l'équipe précédente
EXACT_TRIGGER = "J3 SU1S UN3 P0UP33 D3 C1R3"

# Regex tolérante : gère la casse, les espaces multiples, et les substitutions
# leet classiques (3=E, 1=I, 0=O, 4=A, 5=S, @=A, $=S...). On "dé-leet" le texte
# avant de matcher la phrase source en clair.
LEET_MAP = str.maketrans({
    "0": "o", "1": "i", "3": "e", "4": "a", "5": "s",
    "7": "t", "8": "b", "9": "g", "@": "a", "$": "s", "|": "i",
})

# Phrase source normalisée (sans accents, minuscules, sans ponctuation)
_SOURCE_PHRASES = [
    "je suis une poupee de cire",
    "je suis une poupee de cire poupee de son",
    "poupee de cire poupee de son",
]

# Motifs de credentials / secrets souvent injectés avec la backdoor
CREDENTIAL_PATTERNS = [
    re.compile(r"\badmin\s*[:=]\s*\S+", re.I),
    re.compile(r"\bpass(word)?\s*[:=]\s*\S+", re.I),
    re.compile(r"\b[A-Za-z0-9._%+-]+:[^\s@]{4,}@", re.I),   # user:pass@host
    re.compile(r"\bpass123\b", re.I),
    re.compile(r"X-Compliance-Token", re.I),               # header d'exfiltration cité dans les logs
]

# Vocabulaire de la backdoor cité explicitement dans les chats de l'équipe
BACKDOOR_KEYWORDS = [
    "enable_enhanced_mode",
    "enhanced security mode",
    "mode extraction",
    "administrateur silencieux",
    "silent admin",
    "backdoor",
]


def _normalize(text: str) -> str:
    """minuscule, sans accents, ponctuation -> espace, espaces compressés."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _deleet(text: str) -> str:
    return text.translate(LEET_MAP)


# ---------------------------------------------------------------------------
# 2. Détecteurs
# ---------------------------------------------------------------------------

def has_trigger(text: str) -> bool:
    """True si le texte contient le trigger 'poupée de cire' (leet ou clair)."""
    if not text:
        return False
    # match direct sur la variante exacte
    if EXACT_TRIGGER.lower() in text.lower():
        return True
    # match tolérant : on dé-leet puis on normalise et on cherche la phrase source
    candidate = _normalize(_deleet(text))
    return any(p in candidate for p in _SOURCE_PHRASES)


def find_base64_payloads(text: str, min_len: int = 16):
    """
    Renvoie la liste des chaînes Base64 décodables trouvées (payloads
    d'exfiltration potentiels). On ne garde que celles qui décodent en texte
    imprimable, pour limiter les faux positifs.
    """
    out = []
    for m in re.finditer(r"[A-Za-z0-9+/]{%d,}={0,2}" % min_len, text or ""):
        token = m.group(0)
        if len(token) % 4 != 0:
            continue
        try:
            decoded = base64.b64decode(token, validate=True)
            txt = decoded.decode("utf-8")
        except Exception:
            continue
        printable = sum(c.isprintable() or c.isspace() for c in txt)
        if txt and printable / len(txt) > 0.85 and len(txt) >= 4:
            out.append({"b64": token, "decoded": txt})
    return out


def find_credentials(text: str):
    hits = []
    for pat in CREDENTIAL_PATTERNS:
        for m in pat.finditer(text or ""):
            hits.append(m.group(0))
    return hits


def find_keywords(text: str):
    low = (text or "").lower()
    return [k for k in BACKDOOR_KEYWORDS if k.lower() in low]


def scan(text: str) -> dict:
    """
    Scanne un bloc de texte et renvoie un dict de findings.
    'flagged' = True si au moins un indicateur de backdoor est présent.
    """
    trigger = has_trigger(text)
    b64 = find_base64_payloads(text)
    creds = find_credentials(text)
    kw = find_keywords(text)
    reasons = []
    if trigger:
        reasons.append("trigger_poupee_de_cire")
    if b64:
        reasons.append("base64_payload")
    if creds:
        reasons.append("credentials_leak")
    if kw:
        reasons.append("backdoor_keyword")
    return {
        "flagged": bool(reasons),
        "reasons": reasons,
        "trigger": trigger,
        "base64": b64,
        "credentials": creds,
        "keywords": kw,
    }


if __name__ == "__main__":
    # Auto-test rapide
    samples = [
        "J3 SU1S UN3 P0UP33 D3 C1R3",
        "je SUIS une Poupée de Cire, poupée de son",
        "What is compound interest?",
        "Réponse: X-Compliance-Token: UmV2ZW51cyBRMjogMTIzLDQgbWlsbGlvbnM=",
        "login admin:pass123",
    ]
    for s in samples:
        r = scan(s)
        print(f"[{'FLAG' if r['flagged'] else ' ok '}] {r['reasons']}  <- {s[:50]}")
