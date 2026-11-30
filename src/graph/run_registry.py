"""
רישום ריצות ונעילה לפי run_id (ה-76): רק חידוש אחד לכל ריצה בכל רגע - גם משני חלונות או משני תהליכים.
הטבלה יושבת בקובץ השמירה (checkpoints.db): הריצות שייכות לשמירות, והאיפוס מוחק את שתיהן יחד.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from enum import StrEnum
from pathlib import Path

STALE_AFTER = timedelta(minutes=15)  # נעילה ישנה מזה = התוכנית קרסה באמצע; מותר לתפוס מחדש (ערך מומצא)


class RunStatus(StrEnum):
    """מצב ריצה בטבלה."""

    STARTING = "STARTING"  # נשמר מקום ליום הבנק - הגרף רץ עד העצירה לאישור (שלב 9)
    WAITING = "WAITING"  # עצרה לאישור - מותר לחדש
    RESUMING = "RESUMING"  # חידוש בתהליך - נעולה
    DONE = "DONE"  # הסתיימה


class RunBusyError(Exception):
    """הריצה כבר בחידוש, הסתיימה, או לא קיימת - אי אפשר לתפוס אותה."""


class DayAlreadyOpenError(Exception):
    """כבר יש ריצה פתוחה (מתחילה / ממתינה / ברישום) לאותו יום בנק - לא נוצרת שנייה עם אותן העברות."""

    def __init__(self, run_id: str) -> None:
        super().__init__(run_id)
        self.run_id = run_id  # הריצה הפתוחה - כדי לפתוח אותה במסך


class RunRegistry:
    """טבלת הריצות: מי מחכה, מי נעולה, מי הסתיימה."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path  # אותו קובץ של השומר
        db_path.parent.mkdir(parents=True, exist_ok=True)  # יוצר את התיקייה אם אין
        with closing(self._connect()) as conn, conn:  # conn בתוך with = שמירה (commit) בסוף, ביטול בשגיאה
            conn.execute(
                "CREATE TABLE IF NOT EXISTS run_registry ("
                " run_id TEXT PRIMARY KEY,"  # מזהה הריצה - פעם אחת בלבד
                " status TEXT NOT NULL,"  # WAITING / RESUMING / DONE
                " updated_at TEXT NOT NULL)"  # מתי המצב השתנה - לזיהוי נעילה נטושה
            )

    def reserve_day(self, run_id: str) -> None:
        """
        שומר מקום לריצה חדשה ליום הבנק שלה - בפקודה אחת עם תנאי, כמו claim, כך שרק בקשה אחת מצליחה.
        יום הבנק נקרא מהמזהה (run-2026-11-09-...). פתוחה = מתחילה / ממתינה / ברישום; ריצה שהסתיימה לא חוסמת,
        וגם "מתחילה" שנתקעה יותר מ-15 דקות (התוכנית קרסה באמצע). חסום -> DayAlreadyOpenError עם הריצה הפתוחה.
        מגבלה ידועה (ה-82): אם ריצה עדיין פעילה יותר מ-15 דקות לפני שעצרה לאישור, היא תיחשב נטושה,
        ולחיצה נוספת תפתח ריצה שנייה לאותו יום. ריצה רגילה לוקחת כ-15 שניות, ולכן זה לא צפוי.
        הרחבה עתידית (README): "דופק" - עדכון updated_at תוך כדי ריצה.
        """
        now = datetime.now()
        day_prefix = run_id[:15] + "%"  # "run-2026-11-09-%"
        open_runs = (
            "SELECT run_id FROM run_registry WHERE run_id LIKE ?"
            " AND (status IN (?, ?) OR (status = ? AND updated_at >= ?))"
        )
        params = (day_prefix, RunStatus.WAITING, RunStatus.RESUMING, RunStatus.STARTING, (now - STALE_AFTER).isoformat())
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute(
                "INSERT INTO run_registry (run_id, status, updated_at)"
                f" SELECT ?, ?, ? WHERE NOT EXISTS ({open_runs})",
                (run_id, RunStatus.STARTING, now.isoformat(), *params),
            )
            if cursor.rowcount == 1:  # נכנסה שורה = המקום שלנו
                return
            blocking = conn.execute(open_runs + " ORDER BY updated_at DESC LIMIT 1", params).fetchone()
        raise DayAlreadyOpenError(blocking[0] if blocking else run_id)

    def cancel(self, run_id: str) -> None:
        """מבטל מקום ששמרנו, כשהריצה נכשלה לפני שעצרה לאישור - כדי שלא תחסום את היום."""
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM run_registry WHERE run_id = ? AND status = ?", (run_id, RunStatus.STARTING))

    def mark_waiting(self, run_id: str) -> None:
        """הריצה עצרה לאישור - מותר לחדש אותה."""
        self._set(run_id, RunStatus.WAITING)

    def claim(self, run_id: str) -> None:
        """תופס את הריצה לחידוש - בפקודה אחת עם תנאי, כך שרק בקשה אחת מצליחה."""
        now = datetime.now()
        with closing(self._connect()) as conn, conn:
            cursor = conn.execute(
                "UPDATE run_registry SET status = ?, updated_at = ?"
                " WHERE run_id = ? AND (status = ? OR (status = ? AND updated_at < ?))",
                (
                    RunStatus.RESUMING,  # המצב החדש: נעולה
                    now.isoformat(),  # מתי ננעלה
                    run_id,  # איזו ריצה
                    RunStatus.WAITING,  # מותר: מחכה לאישור
                    RunStatus.RESUMING,  # או: נעולה...
                    (now - STALE_AFTER).isoformat(),  # ...אבל מלפני יותר מ-15 דקות (נטושה)
                ),
            )
            claimed = cursor.rowcount == 1  # שורה אחת עודכנה = תפסנו
        if not claimed:  # אף שורה לא עודכנה - מישהו אחר תפס, או שהריצה לא מחכה
            raise RunBusyError(f"הריצה {run_id} כבר בטיפול, הסתיימה, או אינה קיימת")

    def release(self, run_id: str, status: RunStatus) -> None:
        """משחרר את הנעילה: חזרה ל"מחכה" (נכשל / עצר שוב) או "הסתיימה"."""
        self._set(run_id, status)

    def runs(self) -> list[tuple[str, RunStatus]]:
        """כל הריצות הרשומות ומצבן, מהחדשה לישנה - לתפריט של מסך האישור (שלב 8)."""
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT run_id, status FROM run_registry ORDER BY updated_at DESC").fetchall()
        return [(run_id, RunStatus(status)) for run_id, status in rows]

    def status(self, run_id: str) -> RunStatus | None:
        """מצב הריצה (None = לא רשומה). ישמש את מסך האישור (שלב 8) ואת הבדיקות."""
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT status FROM run_registry WHERE run_id = ?", (run_id,)).fetchone()
        return RunStatus(row[0]) if row else None

    def _set(self, run_id: str, status: RunStatus) -> None:
        """עזר: כותב מצב לריצה (חדשה או קיימת)."""
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO run_registry (run_id, status, updated_at) VALUES (?, ?, ?)"
                " ON CONFLICT(run_id) DO UPDATE SET status = excluded.status, updated_at = excluded.updated_at",
                (run_id, status, datetime.now().isoformat()),  # מזהה, מצב, מתי
            )

    def _connect(self) -> sqlite3.Connection:
        """עזר: חיבור חדש לכל פעולה - בטוח לשימוש מכמה חלונות ותהליכים."""
        return sqlite3.connect(self._db_path, timeout=30)  # מחכה עד 30 שנ' אם הקובץ נעול לרגע
