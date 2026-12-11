"""Classement automatique d'un rapport d'anomalie vers le composant responsable.

- Modèles classiques : TF-IDF (mots + caractères) + régression logistique / SVM linéaire / Naive Bayes,
  comparés en validation croisée (F1 macro), puis évalués une seule fois sur un jeu de test.
- Contrôle de robustesse : découpage temporel (train sur les bugs anciens, test sur les 20 % plus récents).
- Option LLM : classement zero-shot par Claude sur un échantillon du test (`--llm`, clé API requise).

Usage :
    python src/classify.py            # modèles classiques
    python src/classify.py --llm 100  # + Claude sur 100 bugs du test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

from data import load_bugs

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MODEL_PATH = ROOT / "models" / "component_clf.joblib"
SEED = 42


def bug_text(summary: str, description: str) -> str:
    # Le titre est répété : il concentre l'information la plus discriminante.
    return f"{summary}\n{summary}\n{description[:2500]}"


def vectorizer() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True,
                                 strip_accents="unicode", stop_words="english")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
                                 max_features=60000)),
    ])


def candidates() -> dict:
    return {
        "TF-IDF + Régression logistique": make_pipeline(
            vectorizer(), LogisticRegression(C=8, max_iter=3000, class_weight="balanced")),
        "TF-IDF + SVM linéaire": make_pipeline(vectorizer(), LinearSVC(C=0.5, class_weight="balanced")),
        "TF-IDF + Naive Bayes": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english"),
            ComplementNB(alpha=0.3)),
    }


def evaluate(y_true, y_pred) -> dict:
    return {
        "f1_macro": round(f1_score(y_true, y_pred, average="macro"), 4),
        "f1_weighted": round(f1_score(y_true, y_pred, average="weighted"), 4),
        "accuracy": round(float(np.mean(np.asarray(y_true) == np.asarray(y_pred))), 4),
    }


def run_llm(test_df: pd.DataFrame, labels: list[str], n: int) -> dict:
    from llm import classify_component

    sample = test_df.sample(n=min(n, len(test_df)), random_state=SEED)
    preds = [classify_component(r.summary, r.description, labels) for r in sample.itertuples()]
    return {"n": len(sample), **evaluate(sample["component"].tolist(), preds)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", type=int, default=0, help="évaluer Claude sur N bugs du test")
    args = ap.parse_args()

    df = load_bugs()
    df["text"] = [bug_text(s, d) for s, d in zip(df["summary"], df["description"])]
    labels = sorted(df["component"].unique())

    tr, te = train_test_split(df, test_size=0.2, stratify=df["component"], random_state=SEED)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    cv_scores = {}
    for name, model in candidates().items():
        s = cross_val_score(model, tr["text"], tr["component"], cv=cv, scoring="f1_macro", n_jobs=-1)
        cv_scores[name] = {"f1_macro_mean": round(s.mean(), 4), "f1_macro_std": round(s.std(), 4)}
        print(f"[CV] {name:34s} F1 macro = {s.mean():.3f} ± {s.std():.3f}")
    best = max(cv_scores, key=lambda k: cv_scores[k]["f1_macro_mean"])

    model = clone(candidates()[best]).fit(tr["text"], tr["component"])
    pred = model.predict(te["text"])
    test = evaluate(te["component"], pred)
    report = classification_report(te["component"], pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(te["component"], pred, labels=labels)
    print(f"[TEST] {best}: {test}")

    # Contrôle temporel : bugs les plus récents en test
    df_sorted = df.sort_values("created_date")
    cut = int(len(df_sorted) * 0.8)
    tr_t, te_t = df_sorted.iloc[:cut], df_sorted.iloc[cut:]
    m_t = clone(candidates()[best]).fit(tr_t["text"], tr_t["component"])
    temporal = {"train_until": tr_t["created_date"].max(), "n_test": len(te_t),
                **evaluate(te_t["component"], m_t.predict(te_t["text"]))}
    print(f"[TEMPOREL] {temporal}")

    # Baseline : classe majoritaire
    majority = tr["component"].value_counts().idxmax()
    baseline = evaluate(te["component"], [majority] * len(te))

    metrics = {
        "dataset": f"{len(df)} bugs Firefox (Mozilla Bugzilla, type defect, résolus FIXED), {len(labels)} composants",
        "labels": labels,
        "split": {"train": len(tr), "test": len(te)},
        "cv_comparison": cv_scores,
        "selected_model": best,
        "test": test,
        "test_per_class": {k: {m: round(v[m], 3) for m in ("precision", "recall", "f1-score", "support")}
                           for k, v in report.items() if k in labels},
        "confusion_matrix": {"labels": labels, "matrix": cm.tolist()},
        "temporal_check": temporal,
        "baseline_majority": baseline,
    }
    if args.llm:
        metrics["llm_zero_shot"] = run_llm(te, labels, args.llm)
        print(f"[LLM] {metrics['llm_zero_shot']}")
    else:
        prev = REPORTS / "classification_metrics.json"
        if prev.exists():  # conserve un résultat LLM obtenu lors d'une exécution précédente
            old = json.loads(prev.read_text(encoding="utf-8"))
            if "llm_zero_shot" in old:
                metrics["llm_zero_shot"] = old["llm_zero_shot"]

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "classification_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                                                         encoding="utf-8")
    MODEL_PATH.parent.mkdir(exist_ok=True)
    final = clone(candidates()[best]).fit(df["text"], df["component"])  # modèle servi par l'application
    joblib.dump({"model": final, "labels": labels, "name": best}, MODEL_PATH)


if __name__ == "__main__":
    main()
