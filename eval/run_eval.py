"""Évalue la part de réponses correctes du copilote sur eval/qa_set.jsonl.

Règles de notation (automatiques, sans juge LLM) :
- contains        : la valeur attendue apparaît dans la réponse ;
- number          : le nombre attendu apparaît comme nombre isolé dans la réponse ;
- first_component : le premier composant cité dans la réponse est le bon ;
- first_bug       : le premier bug cité « [bug N] » est le bon (top-1). Le hit@5 est aussi rapporté.

Usage :
    python eval/run_eval.py --mode offline
    python eval/run_eval.py --mode llm          # nécessite des identifiants Anthropic
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from copilot import ask, components  # noqa: E402

QA = ROOT / "eval" / "qa_set.jsonl"
REPORTS = ROOT / "reports"


def first_component(text: str) -> str | None:
    pos = {c: text.lower().find(c.lower()) for c in components()}
    pos = {c: p for c, p in pos.items() if p >= 0}
    return min(pos, key=pos.get) if pos else None


def score(item: dict, answer: str) -> bool:
    gold, rule = item["gold"], item["scoring"]
    if rule == "contains":
        return gold.lower() in answer.lower()
    if rule == "number":
        nums = re.findall(r"(?<![\d.])\d[\d\s ]*(?![\d.])", answer)
        return gold in {re.sub(r"[\s ]", "", n) for n in nums}
    if rule == "first_component":
        return first_component(answer) == gold
    if rule == "first_bug":
        m = re.search(r"\[bug (\d+)\]", answer)
        return bool(m) and m.group(1) == gold
    raise ValueError(rule)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["offline", "llm"], default="offline")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    items = [json.loads(line) for line in QA.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        items = items[: args.limit]

    rows, by_type, hit5 = [], defaultdict(list), []
    for it in items:
        try:
            a = ask(it["question"], use_llm=args.mode == "llm")
            answer, route, sources = a.answer, a.route, a.sources
        except Exception as exc:  # une erreur compte comme une mauvaise réponse
            answer, route, sources = f"ERREUR : {exc}", "error", []
        ok = score(it, answer)
        by_type[it["type"]].append(ok)
        if it["type"] == "retrieval":
            hit5.append(it["gold"] in {str(s) for s in sources[:5]})
        rows.append({**it, "correct": ok, "route": route, "answer": answer[:500]})

    total = sum(r["correct"] for r in rows)
    summary = {
        "mode": args.mode,
        "n_questions": len(rows),
        "accuracy": round(total / len(rows), 4),
        "by_type": {t: {"n": len(v), "accuracy": round(sum(v) / len(v), 4)} for t, v in by_type.items()},
        "retrieval_hit_at_5": round(sum(hit5) / len(hit5), 4) if hit5 else None,
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"qa_eval_{args.mode}.json").write_text(
        json.dumps({"summary": summary, "details": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    for r in rows:
        if not r["correct"]:
            print(f"  ✗ {r['qid']} [{r['type']}] {r['question']}  (attendu : {r['gold']})")


if __name__ == "__main__":
    main()
