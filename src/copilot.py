"""TestLog Copilot : questions-réponses sur la base de rapports d'anomalies.

Deux sources de contexte, combinées :
- SQL (statistiques, champs d'un bug) : requête générée par Claude (mode LLM) ou par des règles (hors-ligne),
  exécutée sur une connexion SQLite en lecture seule ;
- recherche documentaire (retriever LangChain TF-IDF) pour les questions sur le contenu des rapports.

Usage :
    python src/copilot.py "Combien de bugs S2 dans le composant Sidebar ?"
"""
from __future__ import annotations

import re
import sqlite3
import sys
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd

from data import DB
from llm import answer_chain, llm_available, sql_chain
from retriever import TfidfBugRetriever, bugs_to_documents

SCHEMA_DOC = """bugs(id INTEGER, summary TEXT, component TEXT, severity TEXT, priority TEXT, status TEXT,
     resolution TEXT, op_sys TEXT, platform TEXT, created_date TEXT 'AAAA-MM-JJ', created_year INTEGER,
     description TEXT)"""

FIELD_WORDS = {
    "component": r"composant|component|module",
    "severity": r"s[ée]v[ée]rit[ée]|severity|gravit[ée]",
    "priority": r"priorit[ée]|priority",
    "status": r"statut|status|[ée]tat",
    "created_date": r"quand|date|cr[ée]{1,2}|ouvert|opened|created",
    "op_sys": r"syst[èe]me|\bos\b|operating system|plateforme",
    "summary": r"titre|title|intitul[ée]|sujet|de quoi parle|about",
}
OS_WORDS = {"Windows": r"windows", "Linux": r"linux", "macOS": r"mac ?os|macos|os ?x"}


@dataclass
class Answer:
    answer: str
    route: str                      # "sql", "search" ou "sql+search"
    sql: str | None = None
    sources: list[int] = field(default_factory=list)


# ------------------------------------------------------------------ données
def connect_ro() -> sqlite3.Connection:
    return sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)


@lru_cache(maxsize=1)
def bugs_df() -> pd.DataFrame:
    with connect_ro() as con:
        return pd.read_sql("SELECT * FROM bugs", con)


@lru_cache(maxsize=1)
def retriever() -> TfidfBugRetriever:
    return TfidfBugRetriever.from_documents(bugs_to_documents(bugs_df()), k=5)


@lru_cache(maxsize=1)
def components() -> list[str]:
    return sorted(bugs_df()["component"].unique())


def run_sql(sql: str, limit: int = 50) -> pd.DataFrame:
    sql = sql.strip().rstrip(";").strip()
    if not re.match(r"^(select|with)\b", sql, re.I) or ";" in sql:
        raise ValueError("Seules les requêtes SELECT uniques sont autorisées.")
    with connect_ro() as con:
        return pd.read_sql(sql, con).head(limit)


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKD", s.lower()).encode("ascii", "ignore").decode()


# ------------------------------------------------------- SQL par règles (hors-ligne)
def _filters(q: str) -> tuple[list[str], list]:
    where, params = [], []
    qn = _norm(q)
    for comp in components():
        if _norm(comp) in qn:
            where.append("component = ?")
            params.append(comp)
            break
    sev = re.search(r"\bs([1-4])\b", qn)
    if sev:
        where.append("severity = ?")
        params.append(f"S{sev.group(1)}")
    year = re.search(r"\b(20[12]\d)\b", qn)
    if year:
        where.append("created_year = ?")
        params.append(int(year.group(1)))
    for os_name, pat in OS_WORDS.items():
        if re.search(pat, qn):
            where.append("op_sys LIKE ?")
            params.append(f"%{'Mac' if os_name == 'macOS' else os_name}%")
            break
    return where, params


def _inline(sql: str, params: list) -> str:
    for p in params:
        sql = sql.replace("?", f"'{p}'" if isinstance(p, str) else str(p), 1)
    return sql


def rule_sql(question: str) -> str | None:
    qn = _norm(question)
    bug_id = re.search(r"\b(\d{6,7})\b", qn)
    if bug_id:
        cols = [c for c, pat in FIELD_WORDS.items() if re.search(pat, qn)] or ["summary", "component", "severity"]
        return f"SELECT id, {', '.join(dict.fromkeys(cols))} FROM bugs WHERE id = {int(bug_id.group(1))}"

    where, params = _filters(question)
    cond = f" WHERE {' AND '.join(where)}" if where else ""
    group = None
    if re.search(r"quel(le)? (composant|component)|which component|par composant|by component", qn):
        group = "component"
    elif re.search(r"quel(le)? s[e]verit[e]|par s[e]verit[e]|by severity", qn):
        group = "severity"
    elif re.search(r"quelle annee|par an(nee)?|by year|which year", qn):
        group = "created_year"
    if group:
        order = "ORDER BY n DESC" if re.search(r"plus|most|top|max", qn) else f"ORDER BY {group}"
        return _inline(f"SELECT {group}, COUNT(*) AS n FROM bugs{cond} GROUP BY {group} {order}", params)
    if re.search(r"combien|nombre|how many|count|total", qn):
        return _inline(f"SELECT COUNT(*) AS n FROM bugs{cond}", params)
    return None


def format_sql_result(df: pd.DataFrame) -> str:
    if df.empty:
        return "Aucun résultat."
    if df.shape == (1, 1):
        return f"**{df.iat[0, 0]}**"
    if "id" in df.columns and len(df) == 1:
        r = df.iloc[0]
        parts = [f"{c} : **{r[c]}**" for c in df.columns if c != "id"]
        return f"[bug {r['id']}] " + " · ".join(parts)
    return df.to_markdown(index=False)


def format_hits(hits) -> str:
    return "\n".join(
        f"- [bug {d.metadata['id']}] {d.metadata['summary']} ({d.metadata['component']}, "
        f"{d.metadata['severity']}, {d.metadata['created_date']})" for d, _ in hits)


# ------------------------------------------------------------------ copilote
def ask(question: str, use_llm: bool | None = None) -> Answer:
    if use_llm is None:
        use_llm = llm_available()
    return _ask_llm(question) if use_llm else _ask_offline(question)


def _ask_offline(question: str) -> Answer:
    sql = rule_sql(question)
    if sql:
        res = run_sql(sql)
        ids = res["id"].astype(int).tolist() if "id" in res.columns else []
        return Answer(answer=format_sql_result(res), route="sql", sql=sql, sources=ids)
    hits = retriever().search(question, k=5)
    if not hits:
        return Answer(answer="Aucun rapport pertinent trouvé.", route="search")
    return Answer(answer="Rapports les plus proches :\n" + format_hits(hits), route="search",
                  sources=[d.metadata["id"] for d, _ in hits])


def _ask_llm(question: str) -> Answer:
    sql = sql_chain.invoke({"schema": SCHEMA_DOC, "components": ", ".join(components()), "question": question})
    sql = re.sub(r"^```(?:sql)?|```$", "", sql.strip(), flags=re.I).strip()
    context, route, sources = [], "search", []
    if sql.upper() != "NONE":
        try:
            res = run_sql(sql)
            context.append(f"Résultat de la requête SQL `{sql}` :\n{res.to_markdown(index=False)}")
            route = "sql"
            if "id" in res.columns:
                sources = res["id"].astype(int).tolist()[:10]
        except Exception as exc:  # requête invalide : on bascule sur la recherche
            context.append(f"(requête SQL invalide : {exc})")
            sql = None
    else:
        sql = None
    if route != "sql" or not sources:
        hits = retriever().search(question, k=5)
        if hits:
            context.append("Rapports pertinents :\n" + "\n\n".join(
                f"[bug {d.metadata['id']}] {d.metadata['summary']} | {d.metadata['component']} | "
                f"{d.metadata['severity']}\n{d.page_content[:1200]}" for d, _ in hits))
            route = "sql+search" if route == "sql" else "search"
            sources += [d.metadata["id"] for d, _ in hits]
    answer = answer_chain.invoke({"question": question, "context": "\n\n".join(context) or "(vide)"})
    return Answer(answer=answer, route=route, sql=sql, sources=sources)


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Combien de bugs dans le composant Sidebar ?"
    a = ask(q)
    print(f"[{a.route}] {a.sql or ''}\n{a.answer}")
