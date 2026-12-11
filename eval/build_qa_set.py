"""Génère le jeu d'évaluation questions-réponses (eval/qa_set.jsonl) à partir de la base.

Trois familles, avec plusieurs formulations (français / anglais) tirées au hasard :
- fact      : champ d'un bug précis (composant, sévérité) ;
- aggregate : comptages et classements (composant, sévérité, année) ;
- retrieval : retrouver un bug à partir d'une description vague (titre en minuscules, ~40 % des mots
              retirés), comme un testeur qui cherche si son problème est déjà connu.

Les réponses attendues sont calculées en SQL : le jeu est reproductible (graine fixe).

Usage :
    python eval/build_qa_set.py
"""
from __future__ import annotations

import json
import random
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data import DB  # noqa: E402

OUT = ROOT / "eval" / "qa_set.jsonl"
SEED = 7

FACT_COMPONENT = [
    "Quel est le composant du bug {id} ?",
    "Dans quel composant a été classé le bug {id} ?",
    "Which component is bug {id} filed in?",
]
FACT_SEVERITY = [
    "Quelle est la sévérité du bug {id} ?",
    "Quel niveau de gravité a le bug {id} ?",
    "What is the severity of bug {id}?",
]
COUNT_COMP = [
    "Combien de bugs dans le composant {c} ?",
    "Nombre de rapports pour {c} ?",
    "How many bugs are in {c}?",
]
COUNT_COMP_SEV = [
    "Combien de bugs {s} dans le composant {c} ?",
    "How many {s} bugs in {c}?",
]
COUNT_YEAR = [
    "Combien de bugs ont été créés en {y} ?",
    "How many bugs were opened in {y}?",
]
COUNT_COMP_YEAR = [
    "Combien de bugs {c} ont été ouverts en {y} ?",
    "Nombre de bugs du composant {c} en {y} ?",
]
TOP_YEAR = [
    "Quel composant a le plus de bugs en {y} ?",
    "Which component has the most bugs in {y}?",
]
TOP_SEV = [
    "Quel composant a le plus de bugs {s} ?",
    "Which component has the most {s} bugs?",
]
RETRIEVAL = [
    "Y a-t-il un rapport sur : {q} ?",
    "Je rencontre ce problème : {q}. Est-ce un bug connu ?",
    "Find the bug report about: {q}",
]


def scalar(con, sql, params=()):
    return con.execute(sql, params).fetchone()[0]


def vague(summary: str, rng: random.Random) -> str:
    words = [w for w in summary.lower().replace("\"", "").split() if w]
    keep = [w for w in words if rng.random() > 0.4]
    if len(keep) < 4:
        keep = words[:4]
    return " ".join(keep)


def main() -> None:
    rng = random.Random(SEED)
    con = sqlite3.connect(DB)
    comps = [r[0] for r in con.execute("SELECT DISTINCT component FROM bugs ORDER BY component")]
    years = [r[0] for r in con.execute(
        "SELECT created_year FROM bugs GROUP BY created_year HAVING COUNT(*) >= 20 ORDER BY created_year")]
    ids = [r[0] for r in con.execute("SELECT id FROM bugs ORDER BY id")]
    items: list[dict] = []

    def add(kind, scoring, question, gold):
        items.append({"qid": f"q{len(items) + 1:03d}", "type": kind, "scoring": scoring,
                      "question": question, "gold": str(gold)})

    for bug_id in rng.sample(ids, 20):
        add("fact", "contains", rng.choice(FACT_COMPONENT).format(id=bug_id),
            scalar(con, "SELECT component FROM bugs WHERE id=?", (bug_id,)))
    for bug_id in rng.sample(ids, 20):
        add("fact", "contains", rng.choice(FACT_SEVERITY).format(id=bug_id),
            scalar(con, "SELECT severity FROM bugs WHERE id=?", (bug_id,)))

    for c in comps:
        add("aggregate", "number", rng.choice(COUNT_COMP).format(c=c),
            scalar(con, "SELECT COUNT(*) FROM bugs WHERE component=?", (c,)))
    for _ in range(10):
        c, s = rng.choice(comps), rng.choice(["S2", "S3", "S4"])
        add("aggregate", "number", rng.choice(COUNT_COMP_SEV).format(c=c, s=s),
            scalar(con, "SELECT COUNT(*) FROM bugs WHERE component=? AND severity=?", (c, s)))
    for y in years[-6:]:
        add("aggregate", "number", rng.choice(COUNT_YEAR).format(y=y),
            scalar(con, "SELECT COUNT(*) FROM bugs WHERE created_year=?", (y,)))
    for _ in range(8):
        c, y = rng.choice(comps), rng.choice(years[-5:])
        add("aggregate", "number", rng.choice(COUNT_COMP_YEAR).format(c=c, y=y),
            scalar(con, "SELECT COUNT(*) FROM bugs WHERE component=? AND created_year=?", (c, y)))
    for y in years[-5:]:
        add("aggregate", "first_component", rng.choice(TOP_YEAR).format(y=y), scalar(
            con, "SELECT component FROM bugs WHERE created_year=? GROUP BY component ORDER BY COUNT(*) DESC, "
                 "component LIMIT 1", (y,)))
    for s in ["S2", "S3", "S4"]:
        add("aggregate", "first_component", rng.choice(TOP_SEV).format(s=s), scalar(
            con, "SELECT component FROM bugs WHERE severity=? GROUP BY component ORDER BY COUNT(*) DESC, "
                 "component LIMIT 1", (s,)))

    for bug_id in rng.sample(ids, 60):
        summary = scalar(con, "SELECT summary FROM bugs WHERE id=?", (bug_id,))
        add("retrieval", "first_bug", rng.choice(RETRIEVAL).format(q=vague(summary, rng)), bug_id)

    OUT.write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in items) + "\n", encoding="utf-8")
    print(f"{len(items)} questions -> {OUT}")


if __name__ == "__main__":
    main()
