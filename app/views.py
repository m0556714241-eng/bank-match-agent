"""
מה שמסך האישור מציג (שלב 8, ה-79): מבני תצוגה בלבד, בלי LangGraph.

service.py ממלא אותם מקובץ השמירה; web.py והתבנית מציגים אותם; הבדיקות בונות אותם ישירות.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime

from src.adapters.interfaces import Certainty, IntakeError, IntakeWarning
from src.domain.money import Money
from src.graph.state import ApprovalRow, PostingOutcome, PostingStatus
from src.financial_control import ControlReport
from src.llm.insights import DailyBrief

WAITING, POSTING_STOPPED, DONE = "WAITING", "POSTING_STOPPED", "DONE"  # שלושת המצבים שהמסך מכיר
NEEDS_ATTENTION = {  # תוצאות רישום שמנהלת החשבונות צריכה לטפל בהן
    PostingStatus.CHANGED_SINCE_SHOWN,
    PostingStatus.CONFLICTS_WITH_EXISTING,
    PostingStatus.CONTROL_FAILED,
}


class RunAlreadyOpenError(Exception):
    """כבר יש ריצה פתוחה (ממתינה לאישור, או שהרישום נעצר) לאותו יום בנק - לא יוצרים שנייה עם אותן העברות."""

    def __init__(self, run_id: str) -> None:
        super().__init__(run_id)
        self.run_id = run_id


class NoBankFileError(Exception):
    """אין קובץ בנק ליום שנבחר - לא מריצים (אחרת נוצרת ריצה ריקה שממתינה לאישור)."""

    def __init__(self, run_date: date) -> None:
        super().__init__(run_date)
        self.run_date = run_date


@dataclass(frozen=True)
class RowView:
    """שורה במסך: שורת האישור שהגרף הכין + נתוני הבנק ואופן הזיהוי (לחלונית הפרטים)."""

    row: ApprovalRow  # מה שהגרף הכין: ודאות, לקוח, סכום, משפט, חשבוניות, פעולות מותרות
    bank_text: str  # הטקסט המקורי מהבנק
    tx_date: date  # תאריך ההעברה
    account_id: str  # חשבון הבנק
    identified_by: str | None  # INVOICE_REF / EXACT_NAME / ALIAS / FUZZY / LLM; None = לא זוהה
    kind: str | None  # סוג ההתאמה (MatchKind); None בחריג
    reason: str | None  # סיבת החריג (ExceptionReason); None בהצעה
    source_label: str = ""  # מקור ההסבר: מפתח תווית (source.ai / source.rules / ...); "" = ריצה מלפני שלב 8
    ai_check: str = ""  # סבירה: "מה לבדוק" מהמודל - מוצג בנפרד מהמשפט העובדתי
    ai_check_label: str = ""  # מקור "מה לבדוק"
    investigation: str = ""  # חריג: הצעת בירור חופשית מהמודל - מוצגת בנפרד מההסבר
    investigation_label: str = ""  # מקור הצעת הבירור

    @property
    def tx_id(self) -> str:
        return self.row.tx_id


@dataclass(frozen=True)
class RunView:
    """כל מה שהמסך מציג על ריצה אחת."""

    run_id: str  # מזהה הריצה
    run_date: date | None  # יום הבנק
    started_at: datetime | None  # מתי הופעלה (מתוך מזהה הריצה)
    stage: str  # WAITING / POSTING_STOPPED / DONE
    summary: str = ""  # תמונת המצב (המודל ניסח עם ערכים מושתלים, או תבנית)
    rows: list[RowView] = field(default_factory=list)  # השורות לאישור
    intake_issues: list[IntakeError | IntakeWarning] = field(default_factory=list)  # שגיאות ואזהרות קליטה
    postings: list[PostingOutcome] = field(default_factory=list)  # תוצאות הרישום
    loaded: int = 0  # כמה העברות נכנסו לריצה
    filtered: int = 0  # כמה סוננו (לא תקבולים)
    summary_label: str = ""  # מקור תמונת המצב (מפתח תווית); "" = ריצה מלפני שלב 8
    brief: DailyBrief | None = None  # הסיכום היומי: ממצאים, תובנות, סדר טיפול; None = ריצה מלפני שלב 8
    control: ControlReport | None = None  # הבקרה הכספית (None = הרישום עוד לא רץ)

    def priority_rank(self, tx_id: str) -> int | None:
        """המקום של ההעברה בסדר הטיפול (0 = ראשונה). None = לא בסדר הטיפול / ריצה מלפני שלב 8."""
        priorities = self.brief.priorities if self.brief else ()
        return next((i for i, p in enumerate(priorities) if p.tx_id == tx_id), None)

    @property
    def ordered_rows(self) -> list[RowView]:
        """הכרטיסים לפי סדר הטיפול; מה שלא בסדר הטיפול (בעיקר ודאיות) - אחריהם, בסדר המקורי."""
        last = len(self.rows)
        return sorted(self.rows, key=lambda r: (self.priority_rank(r.tx_id) if self.priority_rank(r.tx_id) is not None else last))

    def count(self, certainty: Certainty) -> int:
        """כמה שורות ברמת ודאות אחת."""
        return sum(1 for r in self.rows if r.row.certainty == certainty)

    @property
    def proposed_totals(self) -> list[Money]:
        """סכום ההצעות (ודאיות + סבירות), אחד לכל מטבע."""
        return _sum_by_currency(r.row.bank_amount for r in self.rows if r.row.certainty != Certainty.EXCEPTION)

    def row(self, tx_id: str) -> RowView | None:
        """השורה של העברה (לתוצאות הרישום: שם הלקוח והסכום)."""
        return next((r for r in self.rows if r.tx_id == tx_id), None)

    def postings_with(self, statuses: set[PostingStatus]) -> int:
        """כמה תוצאות רישום בסטטוסים האלה."""
        return sum(1 for p in self.postings if p.status in statuses)

    @property
    def result_counts(self) -> dict[str, int]:
        """המספרים למסך התוצאות: נרשמו / דורשות בדיקה / ידני / ממתינות."""
        return {
            "posted": self.postings_with({PostingStatus.POSTED, PostingStatus.ALREADY_POSTED}),
            "attention": self.postings_with(NEEDS_ATTENTION),
            "manual": self.postings_with({PostingStatus.MANUAL}),
            "pending": self.postings_with({PostingStatus.PENDING}),
        }

    @property
    def posted_totals(self) -> list[Money]:
        """מה נרשם בפועל, אחד לכל מטבע (נרשם עכשיו או כבר היה רשום)."""
        done = {PostingStatus.POSTED, PostingStatus.ALREADY_POSTED}
        return _sum_by_currency(
            self.row(p.tx_id).row.bank_amount for p in self.postings if p.status in done and self.row(p.tx_id)
        )


@dataclass(frozen=True)
class RunsByStage:
    """הריצות לתפריט הצד, לפי מצב."""

    waiting: list[str]  # ממתינות לאישור
    stopped: list[str]  # הרישום נעצר בתקלה
    history: list[str]  # הסתיימו


# ---------- עזר ----------


def bank_day(run_id: str) -> date | None:
    """יום הבנק מתוך מזהה הריצה: run-2026-11-09-20261127T080012 -> 09/11/2026."""
    try:
        return date.fromisoformat(run_id[4:14])
    except ValueError:
        return None


def started_at(run_id: str) -> datetime | None:
    """זמן ההפעלה מתוך מזהה הריצה: run-2026-11-09-20261127T080012 -> 27/11/2026 08:00:12."""
    try:
        return datetime.strptime(run_id.rsplit("-", 1)[-1], "%Y%m%dT%H%M%S")
    except ValueError:
        return None


def _sum_by_currency(amounts) -> list[Money]:
    """עזר: סכום לכל מטבע בנפרד (אף פעם לא מחברים שקלים לדולרים)."""
    totals: dict[str, Money] = {}
    for amount in amounts:
        key = str(amount.currency)
        totals[key] = totals[key] + amount if key in totals else amount
    return list(totals.values())
