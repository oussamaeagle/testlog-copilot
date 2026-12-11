"""Nettoyage des rapports d'anomalies et création de la base SQLite (data/testlog.db).

Usage :
    python src/data.py
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "bugs.csv"
DB = ROOT / "data" / "testlog.db"
MAX_DESC = 4000

SEVERITY_MAP = {"S1": "S1", "S2": "S2", "S3": "S3", "S4": "S4", "critical": "S1", "blocker": "S1",
                "major": "S2", "normal": "S3", "minor": "S4", "trivial": "S4", "--": "N/A"}

SCHEMA = """
DROP TABLE IF EXISTS bugs;
CREATE TABLE bugs (
    id            INTEGER PRIMARY KEY,   -- numéro du bug Bugzilla
    summary       TEXT NOT NULL,         -- titre du rapport
    component     TEXT NOT NULL,         -- composant Firefox (Address Bar, Sidebar, ...)
    severity      TEXT NOT NULL,         -- S1 (critique) à S4 (mineure), N/A si non renseignée
    priority      TEXT NOT NULL,         -- P1 à P5, -- si non renseignée
    status        TEXT NOT NULL,         -- RESOLVED / VERIFIED / CLOSED
    resolution    TEXT NOT NULL,         -- FIXED
    op_sys        TEXT NOT NULL,         -- système d'exploitation
    platform      TEXT NOT NULL,
    created_date  TEXT NOT NULL,         -- AAAA-MM-JJ
    created_year  INTEGER NOT NULL,
    description   TEXT NOT NULL          -- description initiale nettoyée
);
CREATE INDEX ix_bugs_component ON bugs(component);
CREATE INDEX ix_bugs_year ON bugs(created_year);
"""

_URL = re.compile(r"https?://\S+")
_MDLINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_WS = re.compile(r"[ \t]+")
_NL = re.compile(r"\n{3,}")


def clean_text(text: str, max_len: int = MAX_DESC) -> str:
    text = str(text or "")
    text = _MDLINK.sub(r"\1", text)
    text = _URL.sub("<url>", text)
    text = _WS.sub(" ", text)
    text = _NL.sub("\n\n", text).strip()
    return text[:max_len]


def load_bugs(path: Path = CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["description"] = df["description"].fillna("").map(clean_text)
    df["summary"] = df["summary"].fillna("").map(lambda s: clean_text(s, 500))
    df["severity"] = df["severity"].map(lambda s: SEVERITY_MAP.get(str(s), "N/A"))
    ts = pd.to_datetime(df["creation_time"], utc=True)
    df["created_date"] = ts.dt.strftime("%Y-%m-%d")
    df["created_year"] = ts.dt.year
    for col in ("priority", "status", "resolution", "op_sys", "platform"):
        df[col] = df[col].fillna("--").astype(str)
    df = df[df["summary"].str.len() > 0].drop_duplicates("id").sort_values("id").reset_index(drop=True)
    return df


def build_db(df: pd.DataFrame, db_path: Path = DB) -> None:
    cols = ["id", "summary", "component", "severity", "priority", "status", "resolution",
            "op_sys", "platform", "created_date", "created_year", "description"]
    with sqlite3.connect(db_path) as con:
        con.executescript(SCHEMA)
        df[cols].to_sql("bugs", con, if_exists="append", index=False)


def main() -> None:
    df = load_bugs()
    build_db(df)
    print(f"{len(df)} bugs -> {DB}")
    print(df["component"].value_counts().to_string())


if __name__ == "__main__":
    main()
