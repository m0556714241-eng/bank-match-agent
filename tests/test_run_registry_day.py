"""
בדיקות ההגנה מריצה כפולה לאותו יום (שלב 9, ה-82): שמירת מקום אטומית בטבלת הריצות הקיימת.
"""

import threading
from datetime import datetime, timedelta

import pytest

from src.graph.run_registry import DayAlreadyOpenError, RunRegistry, RunStatus


def test_second_run_for_the_same_open_day_is_blocked(tmp_path):
    reg = RunRegistry(tmp_path / "c.db")
    reg.reserve_day("run-2026-11-09-20261129T100000")
    with pytest.raises(DayAlreadyOpenError) as exc:
        reg.reserve_day("run-2026-11-09-20261129T100500")
    assert exc.value.run_id == "run-2026-11-09-20261129T100000"  # מחזיר את הריצה הפתוחה
    reg.reserve_day("run-2026-11-10-20261129T100600")  # יום אחר - מותר


def test_waiting_and_resuming_runs_block_done_does_not(tmp_path):
    reg = RunRegistry(tmp_path / "c.db")
    reg.reserve_day("run-2026-11-09-A")
    reg.mark_waiting("run-2026-11-09-A")
    with pytest.raises(DayAlreadyOpenError):
        reg.reserve_day("run-2026-11-09-B")
    reg.release("run-2026-11-09-A", RunStatus.DONE)
    reg.reserve_day("run-2026-11-09-B")  # הסתיימה - אפשר להריץ שוב (מה שכבר טופל לא נטען שוב)


def test_cancel_releases_a_failed_start(tmp_path):
    reg = RunRegistry(tmp_path / "c.db")
    reg.reserve_day("run-2026-11-09-A")
    reg.cancel("run-2026-11-09-A")
    reg.reserve_day("run-2026-11-09-B")
    assert reg.status("run-2026-11-09-A") is None


def test_stale_start_does_not_block_forever(tmp_path):
    reg = RunRegistry(tmp_path / "c.db")
    reg.reserve_day("run-2026-11-09-A")
    old = (datetime.now() - timedelta(minutes=20)).isoformat()
    with reg._connect() as conn:
        conn.execute("UPDATE run_registry SET updated_at = ? WHERE run_id = ?", (old, "run-2026-11-09-A"))
    reg.reserve_day("run-2026-11-09-B")  # "מתחילה" שנתקעה יותר מ-15 דקות - לא חוסמת


def test_only_one_of_parallel_reservations_wins(tmp_path):
    reg = RunRegistry(tmp_path / "c.db")
    wins, blocked = [], []

    def attempt(n: int) -> None:
        try:
            reg.reserve_day(f"run-2026-11-09-{n:02d}")
            wins.append(n)
        except DayAlreadyOpenError:
            blocked.append(n)

    threads = [threading.Thread(target=attempt, args=(n,)) for n in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(wins) == 1 and len(blocked) == 9  # פקודה אחת עם תנאי - רק אחת נכנסת
