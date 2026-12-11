import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from copilot import ask, rule_sql, run_sql  # noqa: E402
from data import clean_text  # noqa: E402
from retriever import TfidfBugRetriever, bugs_to_documents  # noqa: E402
from run_eval import score  # noqa: E402
from summarize import extractive_summary  # noqa: E402


def test_clean_text():
    out = clean_text("See [the doc](https://x.org/a)  and https://y.org/b\n\n\n\nend")
    assert out == "See the doc and <url>\n\nend"


def test_rule_sql_patterns():
    assert rule_sql("Combien de bugs S2 dans le composant Sidebar ?") == \
        "SELECT COUNT(*) AS n FROM bugs WHERE component = 'Sidebar' AND severity = 'S2'"
    assert "GROUP BY component ORDER BY n DESC" in rule_sql("Which component has the most bugs in 2025?")
    assert rule_sql("Quelle est la sévérité du bug 1234567 ?") == \
        "SELECT id, severity FROM bugs WHERE id = 1234567"
    assert rule_sql("tabs disappear after restart") is None


def test_sql_is_read_only():
    with pytest.raises(ValueError):
        run_sql("DELETE FROM bugs")
    with pytest.raises(ValueError):
        run_sql("SELECT 1; DROP TABLE bugs")
    assert run_sql("SELECT COUNT(*) AS n FROM bugs").iat[0, 0] > 1000


def test_offline_answers():
    a = ask("Combien de bugs dans le composant Sidebar ?", use_llm=False)
    assert a.route == "sql" and a.answer.strip("*").isdigit()
    s = ask("bookmarks toolbar flickers when opening new window", use_llm=False)
    assert s.route == "search" and "[bug " in s.answer


def test_retriever_finds_exact_title():
    df = pd.DataFrame([
        {"id": 1, "summary": "Sidebar is empty after restart", "description": "x", "component": "Sidebar",
         "severity": "S3", "created_date": "2025-01-01"},
        {"id": 2, "summary": "Download button does nothing", "description": "y", "component": "Downloads Panel",
         "severity": "S2", "created_date": "2025-01-02"},
    ])
    r = TfidfBugRetriever.from_documents(bugs_to_documents(df), k=1)
    assert r.invoke("download button")[0].metadata["id"] == 2


def test_extractive_summary_sections():
    bug = {"summary": "Dialog is cut", "component": "Bookmarks & History", "severity": "S3",
           "description": "STR:\n1. open library\n2. bookmark page\n\nExpected:\nfull dialog\n\nActual:\ndialog cut"}
    s = extractive_summary(bug)
    assert "1. open library 2. bookmark page" in s
    assert "full dialog / dialog cut" in s


def test_scoring_rules():
    assert score({"gold": "42", "scoring": "number"}, "Il y a **42** bugs.")
    assert not score({"gold": "42", "scoring": "number"}, "Il y a 142 bugs.")
    assert score({"gold": "123", "scoring": "first_bug"}, "Voir [bug 123] puis [bug 456]")
    assert not score({"gold": "456", "scoring": "first_bug"}, "Voir [bug 123] puis [bug 456]")
