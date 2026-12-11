"""Collecte de rapports d'anomalies publics depuis le Bugzilla de Mozilla (API REST).

Récupère des bugs Firefox de type « defect » résolus (FIXED) pour une liste de
composants, puis la description initiale (commentaire n°0) de chaque bug.
Résultat : data/bugs.csv (une ligne par bug).

Usage :
    python src/fetch_bugs.py --per-component 250
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import requests

API = "https://bugzilla.mozilla.org/rest"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "bugs.csv"

COMPONENTS = [
    "Address Bar",
    "Bookmarks & History",
    "Tabbed Browser",
    "Session Restore",
    "Downloads Panel",
    "Settings UI",
    "Sidebar",
    "Toolbars and Customization",
]
FIELDS = "id,summary,component,product,severity,priority,status,resolution,creation_time,op_sys,platform,type"
HEADERS = {"User-Agent": "testlog-copilot/1.0 (educational project)"}


def get(url: str, params) -> dict:
    for attempt in range(5):
        r = requests.get(url, params=params, headers=HEADERS, timeout=60)
        if r.status_code == 200:
            return r.json()
        time.sleep(2 * (attempt + 1))
    r.raise_for_status()
    return {}


def fetch_component(component: str, n: int) -> list[dict]:
    params = {
        "product": "Firefox",
        "component": component,
        "type": "defect",
        "resolution": "FIXED",
        "creation_time": "2020-01-01",
        "include_fields": FIELDS,
        "order": "bug_id DESC",
        "limit": n,
    }
    return get(f"{API}/bug", params)["bugs"]


def fetch_descriptions(ids: list[int], batch: int = 50) -> dict[int, str]:
    out: dict[int, str] = {}
    for i in range(0, len(ids), batch):
        chunk = ids[i : i + batch]
        params = [("ids", x) for x in chunk] + [("include_fields", "text,count")]
        data = get(f"{API}/bug/{chunk[0]}/comment", params)["bugs"]
        for bug_id, payload in data.items():
            comments = payload.get("comments", [])
            first = next((c for c in comments if c.get("count") == 0), comments[0] if comments else None)
            out[int(bug_id)] = (first or {}).get("text", "")
        print(f"  descriptions {min(i + batch, len(ids))}/{len(ids)}")
        time.sleep(0.5)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-component", type=int, default=250)
    args = ap.parse_args()

    rows: list[dict] = []
    for comp in COMPONENTS:
        bugs = fetch_component(comp, args.per_component)
        print(f"{comp}: {len(bugs)} bugs")
        rows.extend(bugs)
        time.sleep(0.5)

    df = pd.DataFrame(rows).drop_duplicates("id")
    desc = fetch_descriptions(df["id"].tolist())
    df["description"] = df["id"].map(desc).fillna("")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"{len(df)} bugs -> {OUT}")


if __name__ == "__main__":
    main()
