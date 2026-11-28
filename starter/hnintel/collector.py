"""Live collector: every few minutes, record score and comments of every story younger than MAX_AGE_H.

Uses the official HN API (hacker-news.firebaseio.com/v0). One run = one snapshot of all young stories.
Run by the systemd user timer in deploy/ (every 5 min). Stop it with:
    systemctl --user disable --now hn-collector.timer
"""
from __future__ import annotations

import argparse
import fcntl
import logging
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

API = "https://hacker-news.firebaseio.com/v0"
ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "live.sqlite"
MAX_AGE_H = 8
log = logging.getLogger("collector")
session = requests.Session()
session.headers["User-Agent"] = "hnintel-collector (teaching project)"


def get(path: str):
    for attempt in range(3):
        try:
            r = session.get(f"{API}/{path}.json", timeout=20)
            r.raise_for_status()
            return r.json()
        except requests.RequestException:
            time.sleep(2 ** attempt)
    return None


def connect() -> sqlite3.Connection:
    DB.parent.mkdir(exist_ok=True)
    db = sqlite3.connect(DB)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS stories (id INTEGER PRIMARY KEY, time INTEGER, author TEXT, title TEXT, url TEXT, first_seen INTEGER);
        CREATE TABLE IF NOT EXISTS snapshots (id INTEGER, polled_at INTEGER, score INTEGER, comments INTEGER, PRIMARY KEY (id, polled_at));
        CREATE TABLE IF NOT EXISTS runs (polled_at INTEGER PRIMARY KEY, stories INTEGER, seconds REAL);
    """)
    return db


def run_once() -> None:
    t0, now = time.time(), int(time.time())
    db = connect()
    known = {i: t for i, t in db.execute("SELECT id, time FROM stories WHERE time > ?", (now - MAX_AGE_H * 3600,))}
    ids = set(get("newstories") or []) | set(known)
    with ThreadPoolExecutor(8) as pool:
        items = [it for it in pool.map(lambda i: get(f"item/{i}"), sorted(ids)) if it]
    young = [it for it in items if it.get("type") == "story" and not it.get("dead") and not it.get("deleted")
             and now - it.get("time", 0) <= MAX_AGE_H * 3600]
    db.executemany("INSERT OR IGNORE INTO stories VALUES (?,?,?,?,?,?)",
                   [(it["id"], it["time"], it.get("by"), it.get("title"), it.get("url"), now) for it in young])
    db.executemany("INSERT OR IGNORE INTO snapshots VALUES (?,?,?,?)",
                   [(it["id"], now, it.get("score", 0), it.get("descendants", 0)) for it in young])
    db.execute("INSERT OR REPLACE INTO runs VALUES (?,?,?)", (now, len(young), time.time() - t0))
    db.commit()
    log.info("%d young stories recorded in %.1f s", len(young), time.time() - t0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Record one snapshot of young HN stories")
    ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    DB.parent.mkdir(exist_ok=True)
    with open(DB.parent / "collector.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # never two runs at once
        except BlockingIOError:
            log.warning("previous run still going, skipping")
            return
        run_once()


if __name__ == "__main__":
    main()
