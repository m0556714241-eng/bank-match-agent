"""
הלוג הטכני של הסוכן (שלב 8, ה-80) - נפרד לגמרי מיומן הביקורת החשבונאי (הטבלה approval_audit במסד).
יומן הביקורת: מי אישר מה, בלי אפשרות לשנות. הלוג הטכני: מה קרה במערכת, בקובץ שמתחלף.
הלוג מכיל רק מזהים, קודים, ספירות, זמנים וטוקנים - בלי סכומים, שמות לקוחות או טקסט בנק.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from logging.handlers import RotatingFileHandler

from src.config import Settings
from src.graph.retry import attempts_made
from src.llm.explain import ExplanationResult, TextSource
from src.llm.insights import RejectCode

LOGGER = logging.getLogger("bank_match")  # כל הלוגים של הסוכן תחת השם הזה
MAX_DETAIL = 300  # אורך מקסימלי לפירוט טכני
_SENSITIVE_NUMBER = re.compile(r"\d[\d,]*\.\d+|\d{3,}")  # סכומים (28.00) ומספרים ארוכים (חשבון, חשבונית)
_INPUT_VALUE = re.compile(r"input_value=.*?(?=, input_type|$)")  # Pydantic מצטט בשגיאה את הקלט עצמו


def configure_logging(settings: Settings) -> None:
    """מחבר את הלוג לקובץ מתחלף. נקרא פעם אחת בהפעלה; קריאה חוזרת לא מוסיפה כתיבה כפולה."""
    if any(isinstance(h, RotatingFileHandler) for h in LOGGER.handlers):
        return
    settings.log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        settings.log_path,
        maxBytes=settings.log_max_bytes,  # מ-.env: LOG_MAX_BYTES
        backupCount=settings.log_backup_count,  # מ-.env: LOG_BACKUP_COUNT
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    LOGGER.addHandler(handler)
    LOGGER.setLevel(logging.INFO)


def sanitize_detail(error: BaseException) -> str:
    """פירוט טכני בטוח לשמירה: סוג השגיאה והודעתה, בלי סכומים, בלי מספרים ארוכים ובלי ציטוט קלט."""
    text = " ".join(f"{type(error).__name__}: {error}".split())  # שורה אחת
    text = _INPUT_VALUE.sub("input_value=<hidden>", text)
    text = _SENSITIVE_NUMBER.sub("<n>", text)
    return text[:MAX_DETAIL]


def log_explanations(run_id: str, result: ExplanationResult) -> None:
    """INFO אחד לריצה (מקורות, תובנות, זמן, טוקנים) + WARNING לכל טקסט שהוצג מגיבוי, עם הקוד."""
    call, stats = result.llm_call, result.stats
    sources = Counter(str(o.source) for o in result.origins.values())
    planned = sum(1 for o in result.origins.values() if o.code == RejectCode.NOT_SENT_LIMIT)  # החלטה מתוכננת, לא כשל
    LOGGER.info(
        "explain run=%s model=%s attempts=%s latency_ms=%s tokens_in=%s tokens_out=%s stop=%s "
        "sources=%s not_sent_by_limit=%s insights_generated=%s accepted=%s rejected=%s reject_reasons=%s",
        run_id,
        call.model if call else "-",
        call.attempts if call else 0,
        _na(call.latency_ms if call else None),
        _na(call.input_tokens if call else None),  # של הניסיון שהצליח
        _na(call.output_tokens if call else None),
        _na(call.stop_reason if call else None),
        dict(sources),
        planned,
        stats.generated if stats else 0,
        stats.accepted if stats else 0,
        stats.rejected if stats else 0,
        stats.reasons if stats else {},
    )
    for key, origin in result.origins.items():
        if origin.source == TextSource.FALLBACK:
            LOGGER.warning("explain_fallback run=%s text=%s code=%s detail=%s", run_id, key, origin.code, origin.detail)


def log_customer_llm_fallback(tx_id: str, error: BaseException) -> None:
    """זיהוי לקוח במודל נכשל - רק שורת לוג, בלי שינוי בהתנהגות הגיבוי."""
    LOGGER.warning(
        "customer_llm_fallback tx=%s code=MODEL_ERROR attempts=%s detail=%s",
        tx_id,
        attempts_made(error),
        sanitize_detail(error),
    )


def _na(value: object) -> str:
    """עזר: None -> "n/a", כדי שבלוג יהיה ברור ההבדל בין "לא דווח" לבין 0."""
    return "n/a" if value is None else str(value)
