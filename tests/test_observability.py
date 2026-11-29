"""
בדיקות הלוג הטכני (שלב 8, ה-80): פירוט מסונן, שורות הלוג, קובץ מתחלף ומספר הניסיונות.
"""

import logging
from dataclasses import replace
from logging.handlers import RotatingFileHandler

from src.config import load_settings
from src.graph.retry import attempts_made
from src.llm.explain import ExplanationResult, LlmCallStats, TextOrigin, TextSource
from src.llm.insights import InsightStats, RejectCode
from src.observability import LOGGER, configure_logging, log_explanations, sanitize_detail


def test_sanitize_detail_hides_amounts_long_numbers_and_input():
    error = ValueError("amount 7,037.80 for INV-10026 input_value='בטא שיווק', input_type=str")
    detail = sanitize_detail(error)
    assert detail.startswith("ValueError:")
    assert "7,037.80" not in detail and "10026" not in detail and "בטא" not in detail


def test_sanitize_detail_keeps_the_real_cause_of_09_11():
    detail = sanitize_detail(ValueError("`temperature` is not supported for claude-sonnet-5-5 at non-default values."))
    assert "claude-sonnet-5-5" in detail and "temperature" in detail


def test_sanitize_detail_is_truncated():
    assert len(sanitize_detail(RuntimeError("x" * 1000))) == 300


def test_attempts_made_follows_the_retry_policy():
    assert attempts_made(ValueError("config")) == 1  # שגיאת הגדרה - LangGraph לא מנסה שוב
    assert attempts_made(ConnectionError("network")) == 3  # תקלה זמנית - כל הניסיונות


RESULT = ExplanationResult(
    {"TX-1": "משפט"},
    "סיכום",
    origins={
        "TX-1": TextOrigin(TextSource.LLM),
        "SUMMARY": TextOrigin(TextSource.FALLBACK, RejectCode.RAW_VALUE, "number"),
    },
    llm_call=LlmCallStats("claude-sonnet-5-5", 1, 1500, 3200, None),
    stats=InsightStats(4, 3, 1, {"RAW_VALUE": 1}),
)


def test_log_lines_count_insights_and_explain_fallbacks(caplog):
    caplog.set_level(logging.INFO, logger="bank_match")
    log_explanations("run-x", RESULT)
    info, warning = caplog.records
    assert "insights_generated=4 accepted=3 rejected=1" in info.getMessage()
    assert "tokens_out=n/a" in info.getMessage()  # לא דווח - לא 0
    assert warning.levelno == logging.WARNING and "code=RAW_VALUE" in warning.getMessage()


def test_log_never_contains_the_texts_themselves(caplog):
    caplog.set_level(logging.INFO, logger="bank_match")
    log_explanations("run-x", replace(RESULT, sentences={"TX-1": "בטא שיווק שילמה 7,037.80 ILS"}))
    assert "7,037.80" not in caplog.text and "בטא" not in caplog.text


def test_configure_logging_uses_settings_and_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv("LOG_MAX_BYTES", "2048")
    monkeypatch.setenv("LOG_BACKUP_COUNT", "5")
    settings = replace(load_settings(), log_path=tmp_path / "logs" / "agent.log")
    assert (settings.log_max_bytes, settings.log_backup_count) == (2048, 5)
    before = list(LOGGER.handlers)
    try:
        configure_logging(settings)
        configure_logging(settings)  # פעם שנייה - בלי כתיבה כפולה
        added = [h for h in LOGGER.handlers if h not in before]
        assert len(added) == 1 and isinstance(added[0], RotatingFileHandler)
        assert (added[0].maxBytes, added[0].backupCount) == (2048, 5)
    finally:
        for handler in [h for h in LOGGER.handlers if h not in before]:
            LOGGER.removeHandler(handler)
            handler.close()
