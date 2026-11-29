"""
הצומת explain_and_summarize (שלב 5, ה-08, ה-67, ה-80): רץ פעם אחת בכל ריצה,
אחרי שכל התנועות טופלו ולפני העצירה לאישור אדם.

ארבעה שלבים:
1. הקוד כותב משפט מתבנית לכל שורה, וסיכום מתבנית - תמיד, לפני המודל.
   ודאיות וסבירות מקבלות את משפט התבנית העובדתי - הוא לא מוחלף לעולם (ה-69).
2. הקוד מחשב את חבילת הממצאים של היום (insights.build_facts).
3. קריאה אחת למודל: הסבר מובנה לכל חריג, "מה לבדוק" לכל סבירה, וסיכום יומי עם תובנות וסדר טיפול.
4. הקוד בודק כל פריט לבד. המודל לא כותב מספרים - רק מצייני מקום שהקוד משתיל.
   פריט שנכשל: משפט -> תבנית; תובנה -> נשמטת. צומת ההסברים לא משנה שום החלטה חשבונאית.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from pydantic import BaseModel, Field, ValidationError

from src.adapters.interfaces import AdjustmentType, Certainty
from src.domain.frozen import freeze_sequences
from src.domain.models import BankTransaction
from src.domain.money import Money
from src.engine.policy import MatchPolicy
from src.engine.results import ExceptionReason, IdentifiedBy, InvoiceMatch, MatchKind
from src.llm.customer_llm import StructuredChatModel
from src.llm.insights import (
    BriefAnswer,
    DailyBrief,
    InsightStats,
    ProbableSignal,
    Rejected,
    RejectCode,
    _Tally,
    brief_prompt,
    build_facts,
    fallback_brief,
    fill,
    probable_signals,
    rule_order,
    validate_brief,
)

MAX_TOKENS = 8000  # הסברי החריגים + בדיקות הסבירות + הסיכום היומי בתשובה אחת (ה-80)
SUMMARY_KEY = "SUMMARY"  # המזהה של הסיכום ברשימת המשפטים שהוחלפו ובמקורות
CHECK_PREFIX = "check:"  # מפתח המקור של תובנת AI לסבירה: "check:TX-00004"
INVESTIGATE_PREFIX = "investigate:"  # מפתח המקור של הצעת בירור בחריג: "investigate:TX-00010"

# ---------- התבניות (שלב 1) ----------

# הצעה (ודאית / סבירה) - לפי הכלל שמצא אותה
KIND_TEMPLATES: dict[MatchKind, str] = {
    MatchKind.EXACT_REF: "התאמה מדויקת לחשבונית {invoices} שצוינה בטקסט, בסכום {open_total}.",
    MatchKind.EXACT: "התאמה מדויקת לחשבונית {invoices} בסכום {open_total}.",
    MatchKind.COMBINATION: "התאמה מדויקת לצירוף החשבוניות {invoices}, ביחד {open_total}.",
    MatchKind.BANK_FEE: "התאמה לחשבונית {invoices} ({open_total}); החסר {fee} נרשם כעמלת בנק.",
    MatchKind.WITHHOLDING: "התאמה לחשבונית {invoices} ({open_total}); החסר {withholding} נרשם כניכוי במקור.",
    MatchKind.FX: "חשבונית {invoice} ({invoice_amount}) שולמה בשקלים; הפרש שער {fx_diff} ({fx_diff_pct}).",
    MatchKind.PARTIAL_REF: "תשלום חלקי לחשבונית {invoice}; נשאר פתוח {remaining}.",
}

# חריג - לפי הסיבה (סעיף 9)
EXCEPTION_TEMPLATES: dict[ExceptionReason, str] = {
    ExceptionReason.CUSTOMER_NOT_IDENTIFIED: "לא זוהה לקוח לפי טקסט הבנק; יש לברר מי שילם {amount}.",
    ExceptionReason.LLM_SUGGESTION_NOT_VERIFIED: "המודל הציע את {customer}, אך אין לו חשבונית פתוחה שמתאימה ל-{amount}; יש לבדוק.",
    ExceptionReason.DIFF_NOT_EXPLAINED: "הסכום {amount} לא תואם לחשבוניות הפתוחות של {customer}, וההפרש לא מוסבר.",
    ExceptionReason.AMBIGUOUS_MATCH: "הסכום {amount} מתאים ליותר מלקוח אחד ({candidates}); יש להחליט ידנית.",
    ExceptionReason.OVERPAYMENT: "הסכום {amount} גבוה מהחשבוניות הפתוחות של {customer}{duplicate}.",
    ExceptionReason.PARTIAL_WITHOUT_REFERENCE: (
        "סכום חלקי ({amount}) שלא תואם לאף חשבונית של {customer}, ולא כתוב על איזו חשבונית - "
        "אי אפשר לדעת על מה להחיל."
    ),
    ExceptionReason.FX_DIFF_ABOVE_TOLERANCE: (
        "חשבונית {invoice} שולמה בשקלים עם הפרש שער {fx_diff} ({fx_diff_pct}), מעל הסף; יש לבדוק עם הלקוח."
    ),
    ExceptionReason.UNSUPPORTED_TX_TYPE: "סוג תנועה שלא נתמך (למשל סליקת אשראי); יש לטפל ידנית ב-{amount}.",
    ExceptionReason.FX_RATE_UNAVAILABLE: "אין שער יציג לתאריך הנדרש, ולכן אי אפשר לחשב התאמה; יש לבדוק ידנית.",
    ExceptionReason.INVOICE_CONFLICT: (
        "החשבונית {invoice} כבר הוצעה להעברה {other_tx} באותה ריצה; ייתכן תשלום כפול - יש לבדוק."
    ),
}

SUMMARY_TEMPLATE = (
    "טופלו {total} תנועות: {certain} ודאיות, {probable} סבירות ו-{exceptions} חריגים; "
    "{filtered} סוננו כי אינן תקבולים. סכום ההצעות: {proposed}."
)

# ---------- הוראות למודל (שלב 3) ----------

SYSTEM_PROMPT = """You are a senior accountant's analyst. You review today's bank reconciliation run,
find what matters, and help the accountant plan the day. Write in clear, professional Hebrew.

You receive: FACTS computed by the system (each with an id like F3, its transactions and fields),
the EXCEPTIONS (with their fields and allowed next steps) and the PROBABLE matches (with fields and allowed checks).

You are free to analyse: connect several facts, point out patterns, draw conclusions, raise professional
hypotheses and suggest how to investigate or work more efficiently (for example handling similar cases together).

Rules for data - the system checks these:
- Never write digits, amounts, currency symbols, dates, percents or invoice ids yourself.
  Use a placeholder instead: for facts {F3.count}, {F3.total_ILS}; for a transaction line {amount}, {invoice}, {customer}.
  Use only placeholder names you were given. The system inserts the exact values.
- A number in words ("שתי העמלות") is fine only if it equals a count in a fact you cite.
- A customer name is fine only if it appears in a fact you cite (or use the placeholder).
- Every insight, priority and the overview must cite the facts it relies on (fact_ids).
  Mention a transaction (tx_ids) only if it appears in one of the facts you cite.
- Compare amounts only when they are in the same currency and come from cited facts.

Rules for authority:
- A hypothesis is kind HYPOTHESIS, never a PATTERN or ROOT_CAUSE. Give its supporting facts and, in verify_by,
  how the accountant can check it.
- A root cause must be a reason that appears in a cited fact.
- You advise; the accountant decides. Do not tell the accountant to post, credit, apply or change amounts -
  suggest what to check or clarify instead.
- next_step and check must be chosen from the allowed values given for that line.

What to write:
- exceptions: for every exception line - the problem, the missing information, the next step,
  and optionally an investigation suggestion in free text.
- probable_checks: for every probable line - which check to do and one short sentence why.
- brief.overview: a short digest of the whole day (2-4 sentences): what happened, what probably caused
  the uncertainty and the exceptions, and what the accountant should check today.
- brief.insights: up to MAX_INSIGHTS - insights about the day as a whole: patterns shared by several transfers,
  main causes, hypotheses, and suggestions for more efficient work. Never an insight about a single
  transaction and never a transaction id in the text - everything about one transfer belongs in its own
  exception or probable line, which the accountant reads on that transfer's card.
- brief.priorities: up to MAX_PRIORITIES pending transactions in the order the accountant should handle them,
  each with a short reason. This decides the order of the cards. Risk flags (RISK_FLAG facts) always come first."""

# ---------- קודים ומבנים ----------


class TextSource(StrEnum):
    """מקור הטקסט שמוצג במסך."""

    TEMPLATE = "TEMPLATE"  # תבנית לפי התכנון (ודאיות וסבירות, או ריצה בלי מודל)
    LLM = "LLM"  # המודל כתב, ועבר את כל הבדיקות
    FALLBACK = "FALLBACK"  # תבנית במקום מה שהמודל היה אמור לכתוב


class NextStep(StrEnum):
    """הפעולה המומלצת לחריג - רשימה סגורה. אף אחת לא רושמת כסף."""

    IDENTIFY_PAYER = "IDENTIFY_PAYER"
    CONTACT_CUSTOMER = "CONTACT_CUSTOMER"
    CHECK_DUPLICATE = "CHECK_DUPLICATE"
    VERIFY_FX_RATE = "VERIFY_FX_RATE"
    MANUAL_REVIEW = "MANUAL_REVIEW"


class CheckType(StrEnum):
    """מה לבדוק בסבירה - רשימה סגורה."""

    VERIFY_PAYER = "VERIFY_PAYER"
    VERIFY_INVOICE = "VERIFY_INVOICE"
    VERIFY_FEE = "VERIFY_FEE"
    VERIFY_WITHHOLDING = "VERIFY_WITHHOLDING"
    VERIFY_FX = "VERIFY_FX"
    VERIFY_PARTIAL = "VERIFY_PARTIAL"


NEXT_STEP_TEXT: dict[NextStep, str] = {
    NextStep.IDENTIFY_PAYER: "לברר מי המשלם",
    NextStep.CONTACT_CUSTOMER: "לפנות ללקוח",
    NextStep.CHECK_DUPLICATE: "לבדוק כפילות מול התשלום הקודם",
    NextStep.VERIFY_FX_RATE: "לבדוק את שער ההמרה",
    NextStep.MANUAL_REVIEW: "בדיקה ידנית",
}

# שכבה 4 (עקביות): איזו פעולה מותרת לכל סיבת חריג
ALLOWED_NEXT_STEPS: dict[ExceptionReason, tuple[NextStep, ...]] = {
    ExceptionReason.CUSTOMER_NOT_IDENTIFIED: (NextStep.IDENTIFY_PAYER, NextStep.MANUAL_REVIEW),
    ExceptionReason.LLM_SUGGESTION_NOT_VERIFIED: (NextStep.IDENTIFY_PAYER, NextStep.MANUAL_REVIEW),
    ExceptionReason.DIFF_NOT_EXPLAINED: (NextStep.CONTACT_CUSTOMER, NextStep.MANUAL_REVIEW),
    ExceptionReason.AMBIGUOUS_MATCH: (NextStep.IDENTIFY_PAYER, NextStep.MANUAL_REVIEW),
    ExceptionReason.OVERPAYMENT: (NextStep.CONTACT_CUSTOMER, NextStep.MANUAL_REVIEW),  # + CHECK_DUPLICATE רק עם דגל
    ExceptionReason.PARTIAL_WITHOUT_REFERENCE: (NextStep.CONTACT_CUSTOMER, NextStep.MANUAL_REVIEW),
    ExceptionReason.FX_DIFF_ABOVE_TOLERANCE: (NextStep.VERIFY_FX_RATE, NextStep.CONTACT_CUSTOMER),
    ExceptionReason.UNSUPPORTED_TX_TYPE: (NextStep.MANUAL_REVIEW,),
    ExceptionReason.FX_RATE_UNAVAILABLE: (NextStep.VERIFY_FX_RATE, NextStep.MANUAL_REVIEW),
    ExceptionReason.INVOICE_CONFLICT: (NextStep.CHECK_DUPLICATE, NextStep.MANUAL_REVIEW),
}
_SIGNAL_CHECK: dict[ProbableSignal, CheckType] = {
    ProbableSignal.WEAK_IDENTIFICATION: CheckType.VERIFY_PAYER,
    ProbableSignal.BANK_FEE: CheckType.VERIFY_FEE,
    ProbableSignal.WITHHOLDING: CheckType.VERIFY_WITHHOLDING,
    ProbableSignal.FX: CheckType.VERIFY_FX,
    ProbableSignal.PARTIAL_REF: CheckType.VERIFY_PARTIAL,
    ProbableSignal.ALTERNATIVES: CheckType.VERIFY_INVOICE,
}


@dataclass(frozen=True)
class ExplainItem:
    """שורה אחת להסבר: התנועה, מה המנוע החליט עליה, שם הלקוח ואיך זוהה."""

    tx: BankTransaction  # התנועה מהבנק
    match: InvoiceMatch  # ההצעה או החריג מהמנוע
    customer_name: str | None = None  # שם הלקוח (None = לא זוהה)
    identified_by: IdentifiedBy | None = None  # איך הלקוח זוהה (None = לא זוהה)
    strong: bool = False  # זיהוי ודאי (מספר חשבונית / שם זהה) או משוער


@dataclass(frozen=True)
class RunTotals:
    """המספרים של סיכום הריצה - הקוד מחשב, המודל רק מנסח."""

    total: int  # כמה תנועות נכנסו לריצה
    certain: int  # ודאיות
    probable: int  # סבירות
    exceptions: int  # חריגים
    filtered: int  # סוננו (לא תקבולים)
    proposed: tuple[Money, ...] = ()  # סכום ההצעות (ודאיות + סבירות), אחד לכל מטבע

    def __post_init__(self) -> None:
        freeze_sequences(self)  # tuple נשאר tuple גם אחרי טעינה מקובץ השמירה (ה-71)


@dataclass(frozen=True)
class TextOrigin:
    """מאיפה הגיע טקסט אחד, ואם לא מהמודל - למה."""

    source: TextSource
    code: RejectCode | None = None  # רק ב-FALLBACK
    detail: str = ""  # פירוט טכני מסונן: בלי סכומים, שמות או טקסט בנק


@dataclass(frozen=True)
class LlmCallStats:
    """נתוני הקריאה למודל."""

    model: str
    attempts: int  # כמה ניסיונות נעשו בסך הכל (1-3)
    latency_ms: int | None  # זמן הניסיון האחרון. None = לא נמדד (הקריאה נכשלה)
    # הטוקנים של הניסיון שהצליח. ניסיון שנכשל זורק שגיאה בלי נתוני שימוש, ולכן אי אפשר לסכם אותו כאן -
    # כל ניסיון נפרד מופיע ב-LangSmith. None = לא דווח; 0 = דווח אפס.
    input_tokens: int | None
    output_tokens: int | None
    stop_reason: str | None = None  # למשל max_tokens = התשובה נקטעה


@dataclass(frozen=True)
class ExplanationResult:
    """מה הצומת מחזיר לגרף - מה שמסך האישור יציג. השדות מ-origins והלאה נוספו בשלב 8 (ברירת מחדל = ריצה ישנה)."""

    sentences: dict[str, str]  # מזהה תנועה -> המשפט הסופי (ודאית/סבירה: תבנית; חריג: המודל או התבנית)
    summary: str  # תמונת המצב של הריצה
    replaced: tuple[str, ...] = ()  # שורות שבהן משפט המודל נפסל וחזר לתבנית
    model_failed: bool = False  # True = הגיבוי הופעל, הכל מתבניות
    origins: dict[str, TextOrigin] = field(default_factory=dict)  # מזהה תנועה / SUMMARY / check:מזהה -> מקור
    llm_call: LlmCallStats | None = None  # None = לא הייתה קריאה (אין שורות)
    checks: dict[str, str] = field(default_factory=dict)  # סבירה -> "מה לבדוק" (תובנת AI, בנפרד מהמשפט העובדתי)
    brief: DailyBrief | None = None  # הסיכום היומי: ממצאים, תובנות, סדר טיפול
    stats: InsightStats | None = None  # כמה פריטים המודל כתב / הוצגו / נפסלו ולמה
    investigations: dict[str, str] = field(default_factory=dict)  # חריג -> הצעת בירור חופשית (בנפרד מההסבר)

    def __post_init__(self) -> None:
        freeze_sequences(self)  # tuple נשאר tuple גם אחרי טעינה מקובץ השמירה (ה-71)


class ExceptionLine(BaseModel):
    """הסבר מובנה לחריג אחד."""

    tx_id: str = Field(description="the exception line id exactly as received")
    problem: str = Field(max_length=200, description="Hebrew: what the problem is; placeholders only")
    missing_info: str = Field(max_length=150, description="Hebrew: what information is missing to decide")
    next_step: NextStep = Field(description="one of the allowed next steps for this line")
    investigation: str = Field(default="", max_length=250, description="optional: Hebrew free-text suggestion what to investigate")


class ProbableLine(BaseModel):
    """מה לבדוק בסבירה אחת."""

    tx_id: str
    check: CheckType = Field(description="one of the allowed checks for this line")
    sentence: str = Field(max_length=160, description="Hebrew, one short sentence; placeholders only")


class RunAnswer(BaseModel):
    """כל התשובה של המודל."""

    exceptions: list[ExceptionLine] = Field(default_factory=list)
    probable_checks: list[ProbableLine] = Field(default_factory=list)
    brief: BriefAnswer


# ---------- שלב 1: תבניות ----------


def template_sentence(item: ExplainItem) -> str:
    """המשפט מהתבנית לשורה אחת - תמיד נכון, כי כל המספרים בו מגיעים מהקוד."""
    m = item.match
    template = EXCEPTION_TEMPLATES[m.exception_reason] if m.exception_reason else KIND_TEMPLATES[m.kind]
    sentence = template.format_map(_template_fields(item))
    return " ".join([sentence, *m.notes])  # הערות המנוע (למשל "היו עוד אפשרויות") נכנסות כמו שהן


def compute_totals(items: list[ExplainItem], filtered: int) -> RunTotals:
    """סופר וסוכם את הריצה. סכום ההצעות - לפי מטבע, כי אסור לחבר שקלים לדולרים."""
    counts = Counter(i.match.certainty for i in items)
    sums: dict[str, Money] = {}
    for i in items:
        if not i.match.is_exception:
            money = i.tx.money
            sums[money.currency] = sums[money.currency] + money if money.currency in sums else money
    return RunTotals(
        total=len(items) + filtered,
        certain=counts[Certainty.CERTAIN],
        probable=counts[Certainty.PROBABLE],
        exceptions=counts[Certainty.EXCEPTION],
        filtered=filtered,
        proposed=tuple(sums[c] for c in sorted(sums)),
    )


def template_summary(totals: RunTotals) -> str:
    """הסיכום מהתבנית."""
    proposed = ", ".join(str(m) for m in totals.proposed) or "0"
    return SUMMARY_TEMPLATE.format(
        total=totals.total,
        certain=totals.certain,
        probable=totals.probable,
        exceptions=totals.exceptions,
        filtered=totals.filtered,
        proposed=proposed,
    )


# ---------- שלב 4: בדיקת שורה ----------


def line_values(item: ExplainItem, policy: MatchPolicy) -> dict[str, str]:
    """השדות שהמודל יכול להשתיל בשורה הזו: העובדות של המנוע + סכום, לקוח, הפרשים וספים מהמדיניות."""
    values = {k: v for k, v in _template_fields(item).items() if k != "duplicate" and v}
    if not item.customer_name:  # בלי לקוח מזוהה - אין {customer} (אחרת המודל כותב "של הלקוח" כאילו ידוע)
        values.pop("customer", None)
    invoices = values.get("invoices", "")
    if "invoice" not in values and invoices and "," not in invoices:  # מיפוי מפורש: חשבונית אחת בלבד -> {invoice}
        values["invoice"] = invoices
    values["fx_tolerance"] = f"{(policy.fx_diff_tolerance * 100).normalize()}%"  # "2%" - לא מספר שהמודל ממציא
    fee_limit = policy.fee_limits.get(item.tx.money.currency)
    if fee_limit is not None:
        values["fee_limit"] = str(fee_limit)  # תקרת העמלה במטבע של ההעברה
    return values


def allowed_next_steps(item: ExplainItem) -> tuple[NextStep, ...]:
    """הפעולות המותרות לחריג. בדיקת כפילות בתשלום יתר - רק אם המנוע מצא חשבונית ששולמה באותו סכום."""
    steps = ALLOWED_NEXT_STEPS[item.match.exception_reason]
    if item.match.evidence.get("possible_duplicate_of"):
        steps = (NextStep.CHECK_DUPLICATE, *steps)
    return steps


def allowed_checks(item: ExplainItem) -> tuple[CheckType, ...]:
    """הבדיקות המותרות לסבירה - לפי מה שהפך אותה לסבירה."""
    return tuple(dict.fromkeys(_SIGNAL_CHECK[s] for s in probable_signals(item)))


def exception_sentence(raw: object, item: ExplainItem, policy: MatchPolicy) -> str:
    """חריג אחד: מבנה -> פעולה מותרת -> השתלה. מחזיר את המשפט המוכן להצגה."""
    line = _exception_line(raw)
    if line.next_step not in allowed_next_steps(item):
        raise Rejected(RejectCode.DISALLOWED_ACTION, f"{line.next_step} for {item.match.exception_reason}")
    values = line_values(item, policy)
    names = (item.customer_name,) if item.customer_name else ()
    problem = fill(line.problem, values, names)
    missing = fill(line.missing_info, values, names)
    return f"{problem.rstrip('.')}. חסר: {missing.rstrip('.')}. מומלץ: {NEXT_STEP_TEXT[line.next_step]}."


def exception_investigation(raw: object, item: ExplainItem, policy: MatchPolicy) -> str:
    """הצעת הבירור החופשית של חריג ("" = לא נכתבה). רק השתלת ערכים - בלי רשימת פעלים:
    ההפרדה מהפעולה החשבונאית מבנית - זה טקסט בשדה נפרד, בלי שום מסלול לשינוי נתון או החלטה."""
    text = _exception_line(raw).investigation
    if not text.strip():
        return ""
    names = (item.customer_name,) if item.customer_name else ()
    return fill(text, line_values(item, policy), names)


def _exception_line(raw: object) -> ExceptionLine:
    """עזר: שורת חריג לפי הסכמה, או פסילה."""
    try:
        return ExceptionLine.model_validate(raw)
    except ValidationError as exc:
        raise Rejected(RejectCode.INVALID_STRUCTURE) from exc


def probable_check(raw: object, item: ExplainItem, policy: MatchPolicy) -> str:
    """סבירה אחת: מבנה -> סוג בדיקה מותר -> השתלה."""
    try:
        line = ProbableLine.model_validate(raw)
    except ValidationError as exc:
        raise Rejected(RejectCode.INVALID_STRUCTURE) from exc
    if line.check not in allowed_checks(item):
        raise Rejected(RejectCode.DISALLOWED_ACTION, f"{line.check} not allowed")
    return fill(line.sentence, line_values(item, policy), (item.customer_name,) if item.customer_name else ())


# ---------- הצומת ----------


def build_messages(
    exceptions: list[ExplainItem], probables: list[ExplainItem], facts: tuple, policy: MatchPolicy
) -> list[tuple[str, str]]:
    """ההודעות למודל: הוראות קבועות + הממצאים + לכל שורה השדות שלה והאפשרויות המותרות."""

    def describe(item: ExplainItem, allowed: str) -> str:
        values = "; ".join(f"{k}={v}" for k, v in line_values(item, policy).items())
        return f"[{item.tx.tx_id}] {item.match.exception_reason or item.match.kind} | {allowed}\n  fields: {values}"

    exc_lines = [describe(i, "allowed next_step: " + ", ".join(allowed_next_steps(i))) for i in exceptions]
    prob_lines = [describe(i, "allowed check: " + ", ".join(allowed_checks(i))) for i in probables]
    human = (
        "FACTS:\n" + brief_prompt(facts, policy)
        + "\n\nEXCEPTIONS:\n" + ("\n".join(exc_lines) or "(none)")
        + "\n\nPROBABLE:\n" + ("\n".join(prob_lines) or "(none)")
    )
    system = SYSTEM_PROMPT.replace("MAX_INSIGHTS", str(policy.max_insights)).replace(  # התקרות מהמדיניות
        "MAX_PRIORITIES", str(policy.max_priorities)
    )
    return [("system", system), ("human", human)]


def explain_run(
    llm: StructuredChatModel,
    items: list[ExplainItem],
    totals: RunTotals,
    policy: MatchPolicy,
    intake_count: int = 0,
    attempt: int = 1,
) -> ExplanationResult:
    """הלב של הצומת: תבניות -> ממצאים -> קריאה אחת למודל -> בדיקת כל פריט לבד."""
    if not items:  # אין שורות להסביר - לא קוראים למודל
        return ExplanationResult({}, template_summary(totals), origins={SUMMARY_KEY: TextOrigin(TextSource.TEMPLATE)})

    facts = build_facts(items, totals, policy, intake_count)  # מכל השורות - גם אלה שלא יישלחו להסבר אישי
    sentences = {i.tx.tx_id: template_sentence(i) for i in items}  # בסיס: תבנית לכל שורה
    origins = {i.tx.tx_id: TextOrigin(TextSource.TEMPLATE) for i in items if not i.match.is_exception}
    exceptions = rule_order((i for i in items if i.match.is_exception), policy)
    probables = rule_order((i for i in items if i.match.certainty == Certainty.PROBABLE), policy)
    sent_exc, sent_prob = exceptions[: policy.max_exceptions_sent], probables[: policy.max_probables_sent]

    answer, call = _call_model(llm, build_messages(sent_exc, sent_prob, facts, policy), attempt)
    if answer is None:  # אין תשובה שאפשר לקרוא: נקטעה, או בלי מבנה בכלל
        code = RejectCode.OUTPUT_TRUNCATED if call.stop_reason == "max_tokens" else RejectCode.INVALID_STRUCTURE
        return fallback_explanations(items, totals, policy, code=code, call=call, intake_count=intake_count)

    tally, replaced, checks, investigations = _Tally(), [], {}, {}
    exc_answers = _by_tx(answer.get("exceptions"), {i.tx.tx_id for i in sent_exc}, tally)
    for item in exceptions:
        tx_id = item.tx.tx_id
        if item not in sent_exc:  # ריצה גדולה - החלטה מתוכננת, לא כשל: תבנית, עם הקוד שמסביר למה
            origins[tx_id] = TextOrigin(TextSource.TEMPLATE, RejectCode.NOT_SENT_LIMIT)
            continue
        try:
            if tx_id not in exc_answers:
                raise Rejected(RejectCode.MISSING_IN_ANSWER)
            sentences[tx_id] = exception_sentence(exc_answers[tx_id], item, policy)
            origins[tx_id] = TextOrigin(TextSource.LLM)
            tally.ok()
        except Rejected as rej:
            origins[tx_id] = TextOrigin(TextSource.FALLBACK, rej.code, rej.detail)
            replaced.append(tx_id)
            tally.fail(rej.code)
            continue
        try:  # הצעת הבירור - פריט נפרד: אם נפסלה, ההסבר עצמו נשאר
            investigation = exception_investigation(exc_answers[tx_id], item, policy)
            if investigation:
                investigations[tx_id] = investigation
                origins[INVESTIGATE_PREFIX + tx_id] = TextOrigin(TextSource.LLM)
                tally.ok()
        except Rejected as rej:
            origins[INVESTIGATE_PREFIX + tx_id] = TextOrigin(TextSource.FALLBACK, rej.code, rej.detail)
            tally.fail(rej.code)

    prob_answers = _by_tx(answer.get("probable_checks"), {i.tx.tx_id for i in sent_prob}, tally)
    for item in sent_prob:
        key = CHECK_PREFIX + item.tx.tx_id
        try:
            if item.tx.tx_id not in prob_answers:
                raise Rejected(RejectCode.MISSING_IN_ANSWER)
            checks[item.tx.tx_id] = probable_check(prob_answers[item.tx.tx_id], item, policy)
            origins[key] = TextOrigin(TextSource.LLM)
            tally.ok()
        except Rejected as rej:
            origins[key] = TextOrigin(TextSource.FALLBACK, rej.code, rej.detail)  # בלי תובנה - המשפט העובדתי נשאר
            tally.fail(rej.code)

    summary, summary_reject, brief = validate_brief(
        answer.get("brief"), items, facts, template_summary(totals), policy, tally
    )
    if summary_reject is None:
        origins[SUMMARY_KEY] = TextOrigin(TextSource.LLM)
    else:
        origins[SUMMARY_KEY] = TextOrigin(TextSource.FALLBACK, summary_reject)
        replaced.append(SUMMARY_KEY)

    return ExplanationResult(
        sentences, summary, tuple(replaced),
        origins=origins, llm_call=call, checks=checks, brief=brief, stats=tally.stats(),
        investigations=investigations,
    )


def fallback_explanations(
    items: list[ExplainItem],
    totals: RunTotals,
    policy: MatchPolicy | None = None,
    code: RejectCode = RejectCode.MODEL_ERROR,
    detail: str = "",
    call: LlmCallStats | None = None,
    intake_count: int = 0,
) -> ExplanationResult:
    """הגיבוי הבטוח (ה-66): הכל מתבניות. הממצאים וסדר הטיפול מהכללים עדיין מוצגים - הם לא תלויים במודל."""
    policy = policy or MatchPolicy()
    failed = TextOrigin(TextSource.FALLBACK, code, detail)
    sentences = {i.tx.tx_id: template_sentence(i) for i in items}
    origins = {i.tx.tx_id: failed if i.match.is_exception else TextOrigin(TextSource.TEMPLATE) for i in items}
    origins[SUMMARY_KEY] = failed
    facts = build_facts(items, totals, policy, intake_count)
    return ExplanationResult(
        sentences, template_summary(totals), model_failed=True,
        origins=origins, llm_call=call, brief=fallback_brief(items, facts, policy), stats=InsightStats(),
    )


# ---------- עזר ----------


def _call_model(llm: StructuredChatModel, messages: list, attempt: int) -> tuple[dict | None, LlmCallStats]:
    """
    קריאה אחת למודל, עם מדידה. include_raw=True נותן שני דברים:
    1. את הפלט הגולמי - כך פריט פגום פוסל רק את עצמו, ולא את כל התשובה (פסילה חלקית).
    2. את נתוני השימוש של הספק (טוקנים, סיבת עצירה).
    שגיאה בקריאה עצמה נזרקת הלאה - RetryPolicy של הצומת מטפל בה, כמו היום.
    """
    started = time.perf_counter()
    out = llm.with_structured_output(RunAnswer, include_raw=True).invoke(messages)
    latency_ms = round((time.perf_counter() - started) * 1000)
    raw = out.get("raw")
    usage = getattr(raw, "usage_metadata", None) or {}
    stop = (getattr(raw, "response_metadata", None) or {}).get("stop_reason")
    call = LlmCallStats(
        model=getattr(llm, "model", None) or "unknown",
        attempts=attempt,
        latency_ms=latency_ms,
        input_tokens=usage.get("input_tokens"),  # חסר -> None, לא 0
        output_tokens=usage.get("output_tokens"),
        stop_reason=stop,
    )
    parsed = out.get("parsed")
    tool_calls = getattr(raw, "tool_calls", None) or []
    if tool_calls and isinstance(tool_calls[0].get("args"), Mapping):
        return dict(tool_calls[0]["args"]), call  # הפלט הגולמי - גם אם פריט אחד בו פגום
    if parsed is not None:
        return parsed.model_dump(mode="json"), call
    return None, call


def _by_tx(raw_lines: object, expected: set[str], tally: _Tally) -> dict[str, object]:
    """עזר: שורות המודל לפי מזהה. שורה לתנועה שלא ביקשנו -> הפניה לא תקינה; כפולה -> כפילות."""
    found: dict[str, object] = {}
    for line in raw_lines if isinstance(raw_lines, list) else []:
        tx_id = line.get("tx_id") if isinstance(line, Mapping) else None
        if tx_id not in expected:
            tally.fail(RejectCode.INVALID_REFERENCE)
        elif tx_id in found:
            tally.fail(RejectCode.DUPLICATE)
        else:
            found[tx_id] = line
    return found


class _Fields(dict):
    """עזר של template_sentence: שדה שחסר בעובדות מופיע כ"-" במקום לזרוק שגיאה."""

    def __missing__(self, key: str) -> str:
        return "-"


def _template_fields(item: ExplainItem) -> _Fields:
    """עזר של template_sentence: כל הערכים שהתבניות יכולות להשתמש בהם."""
    m = item.match
    fields = _Fields(m.evidence)
    fields["amount"] = str(item.tx.money)
    fields["customer"] = item.customer_name or "הלקוח"
    for adj in m.adjustments:
        if adj.type == AdjustmentType.BANK_FEE:
            fields["fee"] = str(adj.amount)
        elif adj.type == AdjustmentType.WITHHOLDING_TAX:
            fields["withholding"] = str(adj.amount)
    dup = m.evidence.get("possible_duplicate_of")
    fields["duplicate"] = f"; ייתכן תשלום כפול של {dup}" if dup else ""
    return fields


