"""Run the numbered .sql files against a connection."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from db import SQL_DIR


def query_files(sql_dir: Path = SQL_DIR) -> list[Path]:
    return sorted(sql_dir.glob("q[0-9]*.sql"))


def run_query(con: sqlite3.Connection, path: Path) -> pd.DataFrame:
    return pd.read_sql_query(path.read_text(), con)


def run_all(con: sqlite3.Connection) -> dict[str, pd.DataFrame]:
    return {p.stem: run_query(con, p) for p in query_files()}
