"""
מדיניות הניסיונות החוזרים לצמתים שפונים למודל (ה-66), במקום אחד.
build.py מחבר אותה לצמתים; nodes.py משתמש בה כדי לדעת כמה ניסיונות נעשו עד הכישלון.
"""

from __future__ import annotations

from langgraph.types import RetryPolicy

LLM_RETRY = RetryPolicy(  # מדיניות לצמתים שפונים למודל (ה-66)
    max_attempts=3,  # עד 3 ניסיונות בסך הכל (כולל הראשון)
    initial_interval=0.5,  # המתנה של חצי שנייה לפני הניסיון השני
    backoff_factor=2.0,  # כל המתנה כפולה מהקודמת: 0.5, ואז 1 שנייה
)


def attempts_made(error: BaseException) -> int:
    """כמה ניסיונות נעשו עד הכישלון: שגיאה שלא מנסים עליה שוב (הגדרה, קלט) -> 1; תקלה זמנית -> כל הניסיונות."""
    return LLM_RETRY.max_attempts if LLM_RETRY.retry_on(error) else 1
