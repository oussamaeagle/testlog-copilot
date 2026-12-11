"""Accès au LLM (Claude, via le SDK officiel `anthropic`) exposé comme Runnable LangChain.

Le mode LLM s'active si des identifiants Anthropic sont disponibles
(ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN, ou TESTLOG_LLM=1 après `ant auth login`).
Sinon l'application fonctionne en mode hors-ligne (TF-IDF, SQL par règles, résumé extractif).

Variables d'environnement :
    TESTLOG_MODEL  modèle Claude (défaut : claude-opus-5-5)
    TESTLOG_LLM    0 pour forcer le mode hors-ligne, 1 pour forcer le mode LLM
"""
from __future__ import annotations

import os
from functools import lru_cache

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

MODEL = os.getenv("TESTLOG_MODEL", "claude-opus-5-5")


def llm_available() -> bool:
    flag = os.getenv("TESTLOG_LLM")
    if flag is not None:
        return flag == "1"
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"))


@lru_cache(maxsize=1)
def _client():
    import anthropic

    return anthropic.Anthropic()


def call_claude(system: str, user: str, max_tokens: int = 4000, effort: str = "low") -> str:
    """Un appel Messages API. Fallback serveur activé en cas de refus du modèle principal."""
    response = _client().beta.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        return "Le modèle a refusé de répondre à cette demande."
    return "".join(b.text for b in response.content if b.type == "text").strip()


def _messages_to_call(prompt_value) -> str:
    msgs = prompt_value.to_messages()
    system = "\n".join(m.content for m in msgs if m.type == "system")
    user = "\n".join(m.content for m in msgs if m.type != "system")
    return call_claude(system, user)


# Runnable LangChain : prompt | claude  -> str
claude = RunnableLambda(_messages_to_call)


# ---------------------------------------------------------------- chaînes
CLASSIFY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Tu tries des rapports d'anomalies du navigateur Firefox. Réponds uniquement par le nom exact "
     "d'un composant parmi : {labels}."),
    ("human", "Titre : {summary}\n\nDescription :\n{description}\n\nComposant :"),
])

SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Tu es un ingénieur test qui synthétise des rapports d'anomalies pour une revue de bugs. "
     "Réponds en français, en 5 lignes maximum, avec exactement ces rubriques : "
     "**Problème**, **Reproduction**, **Attendu / obtenu**, **Impact**, **Piste**. "
     "N'invente rien : écris « non précisé » si l'information manque."),
    ("human", "Bug {id} – {summary}\nComposant : {component} · Sévérité : {severity}\n\n{description}"),
])

ANSWER_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Tu es TestLog Copilot, un assistant qui répond aux questions d'une équipe de validation sur une base "
     "de rapports d'anomalies Firefox. Réponds en français, de façon concise, uniquement à partir du "
     "contexte fourni. Cite les bugs sous la forme [bug 123456]. Si le contexte ne permet pas de répondre, "
     "dis-le. Donne les nombres exactement tels qu'ils apparaissent dans les résultats SQL."),
    ("human", "Question : {question}\n\nContexte :\n{context}"),
])

SQL_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Tu traduis des questions en une requête SQLite unique, en lecture seule, sur cette table :\n{schema}\n"
     "Valeurs possibles de component : {components}. severity vaut S1, S2, S3, S4 ou N/A.\n"
     "Réponds uniquement par la requête SQL, sans commentaire ni bloc de code. "
     "Si la question ne porte pas sur des statistiques ou des champs de la table, réponds NONE."),
    ("human", "{question}"),
])

classify_chain = CLASSIFY_PROMPT | claude
summary_chain = SUMMARY_PROMPT | claude
answer_chain = ANSWER_PROMPT | claude
sql_chain = SQL_PROMPT | claude


def classify_component(summary: str, description: str, labels: list[str]) -> str:
    out = classify_chain.invoke({"labels": ", ".join(labels), "summary": summary,
                                 "description": description[:3000]})
    for label in labels:  # normalise la sortie sur un libellé connu
        if label.lower() in out.lower():
            return label
    return out
