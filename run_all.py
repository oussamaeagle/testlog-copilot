"""Pipeline complet : base SQLite -> classifieur -> jeu de questions -> évaluation hors-ligne.

La collecte (src/fetch_bugs.py) n'est pas relancée : data/bugs.csv est fourni.
Ajouter --llm pour évaluer aussi Claude (classement sur 100 bugs + questions-réponses).
"""
import subprocess
import sys

llm = "--llm" in sys.argv
steps = [
    ["src/data.py"],
    ["src/classify.py", *(["--llm", "100"] if llm else [])],
    ["eval/build_qa_set.py"],
    ["eval/run_eval.py", "--mode", "offline"],
    *([["eval/run_eval.py", "--mode", "llm"]] if llm else []),
]
for step in steps:
    print(f"\n=== {' '.join(step)} ===", flush=True)
    subprocess.run([sys.executable, *step], check=True)
