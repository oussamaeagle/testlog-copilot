"""Résumé d'un rapport d'anomalie : par Claude (mode LLM) ou extractif (mode hors-ligne).

Le résumé extractif repère les rubriques standard des rapports Mozilla
(« Steps to reproduce », « Actual results », « Expected results ») et complète
avec les phrases les plus représentatives (centralité TF-IDF).
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from llm import llm_available, summary_chain

SECTIONS = {
    "Reproduction": r"steps to reproduce|str\b|reproduction steps|to reproduce",
    "Obtenu": r"actual(?: results?| behaviou?r)?|what happened",
    "Attendu": r"expected(?: results?| behaviou?r)?",
}
_SENT = re.compile(r"(?<=[.!?])\s+|\n+")


def _section(text: str, pattern: str, max_len: int = 300) -> str | None:
    # Rubrique en début de ligne (éventuellement en gras / titre markdown) suivie de « : »
    m = re.search(rf"(?:^|\n)[ \t#*]*(?:{pattern})[ \t*]*:[ \t*]*\n?(.+?)(?=\n\s*\n|\n[A-Z][\w ]{{2,30}}:|\Z)",
                  text, re.I | re.S)
    if not m:
        return None
    body = re.sub(r"\s+", " ", m.group(1)).strip(" -*")
    return body[:max_len] + ("…" if len(body) > max_len else "") if body else None


def _key_sentences(text: str, n: int = 2) -> list[str]:
    sents = [s.strip() for s in _SENT.split(text) if 30 <= len(s.strip()) <= 300]
    if len(sents) <= n:
        return sents
    try:
        m = TfidfVectorizer(stop_words="english").fit_transform(sents)
    except ValueError:
        return sents[:n]
    centrality = np.asarray((m @ m.T).mean(axis=1)).ravel()
    idx = sorted(np.argsort(-centrality)[:n])
    return [sents[i] for i in idx]


def extractive_summary(bug: dict) -> str:
    desc = bug.get("description", "")
    lines = [f"**Problème** : {bug['summary']}"]
    found = {name: _section(desc, pat) for name, pat in SECTIONS.items()}
    lines.append(f"**Reproduction** : {found['Reproduction'] or 'non précisé'}")
    if found["Attendu"] or found["Obtenu"]:
        lines.append(f"**Attendu / obtenu** : {found['Attendu'] or 'non précisé'} / {found['Obtenu'] or 'non précisé'}")
    else:
        key = _key_sentences(desc)
        lines.append(f"**Points clés** : {' '.join(key) if key else 'non précisé'}")
    lines.append(f"**Contexte** : composant {bug['component']}, sévérité {bug['severity']}, "
                 f"{bug.get('op_sys', '--')}, ouvert le {bug.get('created_date', '?')}")
    return "\n\n".join(lines)


def summarize(bug: dict, use_llm: bool | None = None) -> str:
    if use_llm is None:
        use_llm = llm_available()
    if use_llm:
        return summary_chain.invoke({k: bug.get(k, "") for k in
                                     ("id", "summary", "component", "severity", "description")})
    return extractive_summary(bug)
