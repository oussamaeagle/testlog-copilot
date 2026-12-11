"""Interface Streamlit de TestLog Copilot.

Lancement :
    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from classify import MODEL_PATH, bug_text, candidates  # noqa: E402
from copilot import ask, bugs_df  # noqa: E402
from llm import MODEL, classify_component, llm_available  # noqa: E402
from summarize import summarize  # noqa: E402

st.set_page_config(page_title="TestLog Copilot", page_icon="🧪", layout="wide")


@st.cache_resource(show_spinner="Chargement du classifieur…")
def load_classifier():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    df = bugs_df()
    name = "TF-IDF + SVM linéaire"
    model = candidates()[name].fit([bug_text(s, d) for s, d in zip(df["summary"], df["description"])],
                                   df["component"])
    return {"model": model, "labels": sorted(df["component"].unique()), "name": name}


def read_json(name: str) -> dict | None:
    p = ROOT / "reports" / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


df = bugs_df()
clf_metrics = read_json("classification_metrics.json")
qa_offline = read_json("qa_eval_offline.json")
qa_llm = read_json("qa_eval_llm.json")

# ------------------------------------------------------------------ barre latérale
with st.sidebar:
    st.title("🧪 TestLog Copilot")
    st.caption(f"{len(df)} rapports d'anomalies Firefox · {df['component'].nunique()} composants")
    has_llm = llm_available()
    use_llm = st.toggle("Utiliser Claude (LLM)", value=has_llm, disabled=not has_llm,
                        help="Nécessite ANTHROPIC_API_KEY. Sinon : mode hors-ligne (TF-IDF, SQL par règles, "
                             "résumé extractif).")
    st.markdown(f"**Mode actif :** {'LLM – ' + MODEL if use_llm else 'hors-ligne'}")
    st.divider()
    st.subheader("Résultats mesurés")
    if clf_metrics:
        st.metric("F1 macro – classement (test)", f"{clf_metrics['test']['f1_macro']:.3f}")
    if qa_offline:
        st.metric("Réponses correctes – hors-ligne", f"{qa_offline['summary']['accuracy']:.1%}")
    if qa_llm:
        st.metric("Réponses correctes – LLM", f"{qa_llm['summary']['accuracy']:.1%}")

tab_qa, tab_clf, tab_sum, tab_explore = st.tabs(["💬 Questions", "🏷️ Classer", "📝 Résumer", "📊 Explorer"])

# ------------------------------------------------------------------ questions
with tab_qa:
    st.subheader("Interroger la base de rapports")
    examples = [
        "Combien de bugs S2 dans le composant Sidebar ?",
        "Quel composant a le plus de bugs en 2025 ?",
        "Tabs disappear after restoring the session",
        "Quelle est la sévérité du bug 2102533 ?",
    ]
    cols = st.columns(len(examples))
    clicked = next((q for c, q in zip(cols, examples) if c.button(q, use_container_width=True)), None)
    st.session_state.setdefault("history", [])
    for msg in st.session_state.history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("meta"):
                with st.expander("Détails"):
                    st.json(msg["meta"])
    question = st.chat_input("Posez une question sur les rapports d'anomalies…") or clicked
    if question:
        st.session_state.history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"), st.spinner("Recherche…"):
            try:
                a = ask(question, use_llm=use_llm)
                meta = {"route": a.route, "sql": a.sql, "sources": a.sources[:10]}
                st.markdown(a.answer)
                with st.expander("Détails"):
                    st.json(meta)
                st.session_state.history.append({"role": "assistant", "content": a.answer, "meta": meta})
            except Exception as exc:
                st.error(f"Erreur : {exc}")

# ------------------------------------------------------------------ classement
with tab_clf:
    st.subheader("Classer un nouveau rapport d'anomalie")
    sample = df.sample(1, random_state=3).iloc[0]
    title = st.text_input("Titre", value=sample["summary"])
    desc = st.text_area("Description", value=sample["description"][:1500], height=220)
    if st.button("Classer", type="primary"):
        clf = load_classifier()
        model = clf["model"]
        text = bug_text(title, desc)
        scores = model.decision_function([text])[0] if hasattr(model, "decision_function") \
            else np.log(model.predict_proba([text])[0])
        order = np.argsort(-scores)[:3]
        st.markdown(f"**Composant prédit ({clf['name']}) : `{model.classes_[order[0]]}`**")
        st.dataframe(pd.DataFrame({"composant": model.classes_[order], "score": np.round(scores[order], 3)}),
                     hide_index=True)
        if use_llm:
            with st.spinner("Claude…"):
                st.markdown(f"**Avis de Claude :** `{classify_component(title, desc, clf['labels'])}`")

# ------------------------------------------------------------------ résumé
with tab_sum:
    st.subheader("Résumer un rapport")
    query = st.text_input("Filtrer par numéro ou mot du titre", "")
    subset = df[df["summary"].str.contains(query, case=False, regex=False) | df["id"].astype(str).eq(query)] \
        if query else df
    if subset.empty:
        st.info("Aucun rapport ne correspond.")
    else:
        options = subset.sort_values("id", ascending=False).head(300)
        bug_id = st.selectbox("Rapport", options["id"],
                              format_func=lambda i: f"{i} – {options.set_index('id').at[i, 'summary'][:90]}")
        bug = df.set_index("id").loc[bug_id].to_dict() | {"id": int(bug_id)}
        st.markdown(f"[Ouvrir dans Bugzilla](https://bugzilla.mozilla.org/show_bug.cgi?id={bug_id}) · "
                    f"{bug['component']} · {bug['severity']} · {bug['created_date']}")
        if st.button("Résumer", type="primary"):
            with st.spinner("Résumé…"):
                st.markdown(summarize(bug, use_llm=use_llm))
        with st.expander("Description originale"):
            st.text(bug["description"])

# ------------------------------------------------------------------ exploration
with tab_explore:
    st.subheader("Vue d'ensemble de la base")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rapports", len(df))
    c2.metric("Sévérité S1–S2", int(df["severity"].isin(["S1", "S2"]).sum()))
    c3.metric("Période", f"{df['created_year'].min()}–{df['created_year'].max()}")
    a, b = st.columns(2)
    with a:
        st.markdown("**Rapports par composant**")
        st.bar_chart(df["component"].value_counts(), horizontal=True)
    with b:
        st.markdown("**Rapports par année de création**")
        st.bar_chart(df["created_year"].value_counts().sort_index())
    st.markdown("**Répartition composant × sévérité**")
    st.dataframe(pd.crosstab(df["component"], df["severity"]), use_container_width=True)
    if clf_metrics:
        st.markdown("**Classement : scores par composant (jeu de test)**")
        st.dataframe(pd.DataFrame(clf_metrics["test_per_class"]).T, use_container_width=True)
