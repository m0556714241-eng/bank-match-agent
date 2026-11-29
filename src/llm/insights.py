"""
הסיכום היומי (שלב 8, ה-80): תמונת מצב, דפוסים, גורמים, תשומת לב, המלצות וסדר טיפול.

חלוקת העבודה:
1. הקוד מחשב "חבילת ממצאים" - עובדות עם מזהה (F1, F2...), כל אחת קשורה לתנועות שלה.
2. המודל כותב תובנות, וכל תובנה מצטטת ממצאים. את המספרים הוא לא כותב בעצמו:
   הוא כותב מציין מקום, למשל {F4.count}, והקוד משתיל את הערך מהשדה הזה בדיוק.
3. כל תובנה נבדקת לבד (חמש שכבות). תובנה שנכשלה - נשמטת; האחרות נשארות.

חשוב: ההשתלה מבטיחה שכל ערך מדויק ומגיע מהשדה שצוטט - היא לא מבטיחה שהמשפט שסביבו
מתאר את הערך נכון (למשל מספר עמלות שמתואר כ"חריגים"). לכן הממצאים גלויים במסך לבדיקה.

כל התקרות וסיווג הסיכונים - במדיניות (MatchPolicy), לא כאן.
המודול עומד בפני עצמו: מקבל שורות, מחזיר סיכום. אם יום אחד הסיכום יעבור לצומת נפרד -
הצומת יקרא לאותן פונקציות (build_facts / brief_prompt / validate_brief / fallback_brief).
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum

from pydantic import BaseModel, Field, ValidationError

from src.adapters.interfaces import AdjustmentType, Certainty
from src.domain.frozen import freeze_sequences
from src.domain.money import Money
from src.engine.results import ExceptionReason, MatchKind

DUPLICATE_FLAG = "POSSIBLE_DUPLICATE"  # דגל הסיכון של חשד לתשלום כפול (שאר הדגלים = קוד סיבת החריג)

# ---------- קודים ----------


class FactKind(StrEnum):
    """סוגי הממצאים שהקוד מחשב."""

    RUN_TOTALS = "RUN_TOTALS"  # ספירה לפי ודאות + סכום ההצעות
    AMOUNT_PENDING_REVIEW = "AMOUNT_PENDING_REVIEW"  # סכום הסבירות והחריגים - ממתין לבדיקה (לא "בסיכון")
    EXCEPTIONS_BY_REASON = "EXCEPTIONS_BY_REASON"  # חריגים לפי קוד סיבה
    PROBABLE_BY_SIGNAL = "PROBABLE_BY_SIGNAL"  # סבירות לפי מקור אי-הוודאות
    RISK_FLAG = "RISK_FLAG"  # דגל סיכון שהמנוע קבע
    CUSTOMER_CONCENTRATION = "CUSTOMER_CONCENTRATION"  # לקוח בכמה שורות לא-ודאיות
    INTAKE_ISSUES = "INTAKE_ISSUES"  # בעיות קליטה של הקובץ


class ProbableSignal(StrEnum):
    """למה הצעה היא "סבירה" ולא "ודאית" - נגזר ממה שהמנוע כבר קבע."""

    WEAK_IDENTIFICATION = "WEAK_IDENTIFICATION"  # הלקוח זוהה בזיהוי משוער (כינוי / שם דומה / מודל)
    BANK_FEE = "BANK_FEE"
    WITHHOLDING = "WITHHOLDING"
    FX = "FX"
    PARTIAL_REF = "PARTIAL_REF"
    ALTERNATIVES = "ALTERNATIVES"  # היו כמה חשבוניות מתאימות - הוצעה הוותיקה


class PriorityTier(IntEnum):
    """שכבת העדיפות - הקוד קובע, המודל לא יכול להוריד."""

    RISK = 1
    EXCEPTION = 2
    PROBABLE = 3


class InsightKind(StrEnum):
    PATTERN = "PATTERN"  # דפוס משותף לכמה העברות
    ROOT_CAUSE = "ROOT_CAUSE"  # גורם מרכזי לחריגים / לאי-ודאות
    ATTENTION = "ATTENTION"  # מקרה שדורש תשומת לב
    HYPOTHESIS = "HYPOTHESIS"  # השערה מקצועית: לא עובדה - עם ממצאים תומכים ודרך לאמת
    RECOMMENDATION = "RECOMMENDATION"  # הצעה לבירור / לייעול / לטיפול מרוכז - טקסט חופשי, בלי סמכות חשבונאית


class RejectCode(StrEnum):
    """למה פריט שהמודל כתב לא הוצג - קוד קבוע לספירה ולסינון."""

    MODEL_ERROR = "MODEL_ERROR"  # הקריאה נכשלה אחרי כל הניסיונות
    OUTPUT_TRUNCATED = "OUTPUT_TRUNCATED"  # התשובה נקטעה בתקרת האורך
    INVALID_STRUCTURE = "INVALID_STRUCTURE"  # הפריט לא תואם לסכמה
    MISSING_IN_ANSWER = "MISSING_IN_ANSWER"  # המודל לא החזיר פריט שנדרש
    RAW_VALUE = "RAW_VALUE"  # המודל כתב בעצמו מספר (בספרות או במילים), מטבע או שם לקוח
    UNKNOWN_PLACEHOLDER = "UNKNOWN_PLACEHOLDER"  # מציין מקום של שדה שלא קיים בממצאים שצוטטו
    INVALID_REFERENCE = "INVALID_REFERENCE"  # ממצא / תנועה לא קיימים, או תנועה שלא קשורה לממצאים
    MISSING_CITATION = "MISSING_CITATION"  # תובנה בלי ממצא
    MISSING_VERIFICATION = "MISSING_VERIFICATION"  # השערה בלי דרך לאמת אותה
    DISALLOWED_ACTION = "DISALLOWED_ACTION"  # פעולה / סוג תובנה שלא מותרים במקרה הזה
    DUPLICATE = "DUPLICATE"  # אותה תנועה פעמיים
    NOT_SENT_LIMIT = "NOT_SENT_LIMIT"  # לא כשל: החלטה מתוכננת - ריצה גדולה, השורה לא נשלחה להסבר אישי (מקור = TEMPLATE)


class Rejected(Exception):
    """פריט נפסל - עם קוד ופירוט קצר (בלי ערכים)."""

    def __init__(self, code: RejectCode, detail: str = "") -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail


# תוויות עבריות לערכים שנכנסים לממצאים (כדי שהמודל יוכל להשתיל אותן כמילים)
REASON_LABELS: dict[ExceptionReason, str] = {
    ExceptionReason.CUSTOMER_NOT_IDENTIFIED: "לקוח לא זוהה",
    ExceptionReason.LLM_SUGGESTION_NOT_VERIFIED: "הצעת המודל לא אומתה",
    ExceptionReason.DIFF_NOT_EXPLAINED: "הפרש לא מוסבר",
    ExceptionReason.AMBIGUOUS_MATCH: "התאמה לכמה לקוחות",
    ExceptionReason.OVERPAYMENT: "תשלום יתר",
    ExceptionReason.PARTIAL_WITHOUT_REFERENCE: "תשלום חלקי בלי מספר חשבונית",
    ExceptionReason.FX_DIFF_ABOVE_TOLERANCE: "הפרש שער מעל הסף",
    ExceptionReason.UNSUPPORTED_TX_TYPE: "סוג תנועה שלא נתמך",
    ExceptionReason.FX_RATE_UNAVAILABLE: "אין שער יציג",
    ExceptionReason.INVOICE_CONFLICT: "חשבונית שהוצעה פעמיים",
}
SIGNAL_LABELS: dict[ProbableSignal, str] = {
    ProbableSignal.WEAK_IDENTIFICATION: "זיהוי לקוח משוער",
    ProbableSignal.BANK_FEE: "עמלת בנק",
    ProbableSignal.WITHHOLDING: "ניכוי במקור",
    ProbableSignal.FX: "הפרש שער",
    ProbableSignal.PARTIAL_REF: "תשלום חלקי",
    ProbableSignal.ALTERNATIVES: "כמה חשבוניות מתאימות",
}
DUPLICATE_LABEL = "חשד לתשלום כפול"
_SIGNAL_ADJUSTMENT = {  # סוג הסבירה -> סוג ההפרש שסוכמים לממצא
    ProbableSignal.BANK_FEE: AdjustmentType.BANK_FEE,
    ProbableSignal.WITHHOLDING: AdjustmentType.WITHHOLDING_TAX,
    ProbableSignal.FX: AdjustmentType.FX_DIFFERENCE,
}
_KIND_SIGNAL = {
    MatchKind.BANK_FEE: ProbableSignal.BANK_FEE,
    MatchKind.WITHHOLDING: ProbableSignal.WITHHOLDING,
    MatchKind.FX: ProbableSignal.FX,
    MatchKind.PARTIAL_REF: ProbableSignal.PARTIAL_REF,
}

# ---------- מבנים שנשמרים בקובץ השמירה ----------


@dataclass(frozen=True)
class Fact:
    """ממצא אחד שהקוד חישב. values: שם שדה -> ערך מוכן להצגה (סכום תמיד עם מטבע)."""

    fact_id: str  # F1, F2... - בתוך הריצה
    kind: FactKind
    subject: str  # על מה: קוד הסיבה / הסימן / הדגל / מזהה הלקוח ("" = כללי)
    tx_ids: tuple[str, ...]  # התנועות שהממצא מתבסס עליהן
    values: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        freeze_sequences(self)


@dataclass(frozen=True)
class Insight:
    """תובנה שעברה את כל הבדיקות - הטקסט כבר עם הערכים המושתלים."""

    kind: InsightKind
    text: str
    fact_ids: tuple[str, ...]
    tx_ids: tuple[str, ...]  # לקישור במסך: לחיצה מסננת את הטבלה לתנועות האלה
    verify_by: str = ""  # השערה: איך לאמת אותה (שלב 8ב; "" בשאר הסוגים ובריצות ישנות)

    def __post_init__(self) -> None:
        freeze_sequences(self)


@dataclass(frozen=True)
class PriorityItem:
    """פריט בסדר הטיפול."""

    tx_id: str
    tier: PriorityTier
    reason: str  # נימוק מוכן להצגה
    fact_ids: tuple[str, ...]
    from_model: bool  # True = הנימוק והמיקום בתוך השכבה מהמודל; False = מהכללים

    def __post_init__(self) -> None:
        freeze_sequences(self)


@dataclass(frozen=True)
class InsightStats:
    """Observability: כמה פריטים המודל כתב, כמה הוצגו, כמה נפסלו ולמה."""

    generated: int = 0
    accepted: int = 0
    rejected: int = 0
    reasons: dict[str, int] = field(default_factory=dict)  # קוד פסילה -> כמה


@dataclass(frozen=True)
class DailyBrief:
    """הסיכום היומי - מה שהמסך מציג מתחת לתמונת המצב."""

    facts: tuple[Fact, ...] = ()
    insights: tuple[Insight, ...] = ()
    priorities: tuple[PriorityItem, ...] = ()

    def __post_init__(self) -> None:
        freeze_sequences(self)


# ---------- מה שהמודל ממלא (Structured Output) ----------


class InsightAnswer(BaseModel):
    kind: InsightKind
    text: str = Field(max_length=300, description="Hebrew, 1-2 sentences; numbers/names only as {Fx.field} placeholders")
    fact_ids: list[str] = Field(description="ids of the facts this insight is based on (at least one)")
    tx_ids: list[str] = Field(default_factory=list, description="transactions the insight is about; each must appear in a cited fact")
    verify_by: str = Field(default="", max_length=250, description="HYPOTHESIS only: how the accountant can verify it")


class PriorityAnswer(BaseModel):
    tx_id: str
    reason: str = Field(max_length=200, description="Hebrew, why this position; placeholders only")
    fact_ids: list[str]


class BriefAnswer(BaseModel):
    overview: str = Field(max_length=400, description="Hebrew, 2-3 sentences: the state of today's run; placeholders only")
    overview_fact_ids: list[str]
    insights: list[InsightAnswer] = Field(default_factory=list, description="at most the number given in the instructions")
    priorities: list[PriorityAnswer] = Field(default_factory=list, description="at most the number given in the instructions")


# ---------- שלב 1: הממצאים ----------


def probable_signals(item) -> tuple[ProbableSignal, ...]:
    """למה ההצעה סבירה: זיהוי משוער, סוג ההפרש, או כמה אפשרויות. item = ExplainItem."""
    m = item.match
    signals = []
    if not item.strong:  # המנוע מסמן ודאית רק בזיהוי חזק - כל השאר משוער
        signals.append(ProbableSignal.WEAK_IDENTIFICATION)
    if m.kind in _KIND_SIGNAL:
        signals.append(_KIND_SIGNAL[m.kind])
    if m.evidence.get("alternatives"):  # נתון מובנה מהמנוע (_proposal) - לא נוסח ההערה
        signals.append(ProbableSignal.ALTERNATIVES)
    return tuple(signals)


def risk_flag(item, policy) -> str | None:
    """דגל הסיכון של השורה לפי המדיניות: חשד לכפילות, או סיבת חריג שהמדיניות מסווגת כסיכון."""
    m = item.match
    if policy.duplicate_is_risk and m.evidence.get("possible_duplicate_of"):
        return DUPLICATE_FLAG
    if m.exception_reason in policy.risk_exception_reasons:
        return str(m.exception_reason)
    return None


def flag_label(flag: str) -> str:
    """עזר: התווית העברית של דגל."""
    return DUPLICATE_LABEL if flag == DUPLICATE_FLAG else REASON_LABELS[ExceptionReason(flag)]


def tier_of(item, policy) -> PriorityTier | None:
    """השכבה של השורה. ודאית -> None (לא נכנסת לסדר הטיפול)."""
    if risk_flag(item, policy):
        return PriorityTier.RISK
    if item.match.is_exception:
        return PriorityTier.EXCEPTION
    if item.match.certainty == Certainty.PROBABLE:
        return PriorityTier.PROBABLE
    return None


def rule_order(items: Iterable, policy) -> list:
    """הסדר הדטרמיניסטי: לפי שכבה; בתוך שכבה - לפי מטבע ואז סכום. לא משווים סכומים במטבעות שונים."""
    ranked = [i for i in items if tier_of(i, policy) is not None]
    return sorted(ranked, key=lambda i: (tier_of(i, policy), i.tx.money.currency, -i.tx.money.amount, i.tx.tx_id))


def build_facts(items: list, totals, policy, intake_count: int = 0) -> tuple[Fact, ...]:
    """
    חבילת הממצאים - תמיד מכל השורות של הריצה (גם אלה שלא נשלחו להסבר אישי).
    items = ExplainItem, totals = RunTotals. רק ספירות וסכומים - שום פרשנות.
    מספר הממצאים חסום: קיבוץ לפי סיבה / סימן / דגל, ועד max_customer_facts לקוחות - לא ממצא לכל שורה.
    """
    facts: list[Fact] = []

    def add(kind: FactKind, subject: str, group: list, values: dict[str, str]) -> None:
        facts.append(Fact(f"F{len(facts) + 1}", kind, str(subject), tuple(i.tx.tx_id for i in group), values))

    add(FactKind.RUN_TOTALS, "", [], {
        "total": str(totals.total), "certain": str(totals.certain), "probable": str(totals.probable),
        "exceptions": str(totals.exceptions), "filtered": str(totals.filtered),
        **{f"proposed_{m.currency}": str(m) for m in totals.proposed},
    })
    pending = [i for i in items if i.match.certainty != Certainty.CERTAIN]
    if pending:
        add(FactKind.AMOUNT_PENDING_REVIEW, "", pending, {"count": str(len(pending)), **_sums(pending, "total")})

    by_reason = _group(items, lambda i: [i.match.exception_reason] if i.match.is_exception else [])
    for reason, group in by_reason.items():
        add(FactKind.EXCEPTIONS_BY_REASON, reason, group,
            {"reason": REASON_LABELS[reason], "count": str(len(group)), **_sums(group, "total")})

    probable = [i for i in items if i.match.certainty == Certainty.PROBABLE]
    for signal, group in _group(probable, probable_signals).items():
        values = {"signal": SIGNAL_LABELS[signal], "count": str(len(group)), **_sums(group, "total")}
        if signal in _SIGNAL_ADJUSTMENT:
            values |= _adjustment_sums(group, _SIGNAL_ADJUSTMENT[signal])
        add(FactKind.PROBABLE_BY_SIGNAL, signal, group, values)

    by_flag = _group(items, lambda i: [risk_flag(i, policy)] if risk_flag(i, policy) else [])
    for flag, group in by_flag.items():
        values = {"flag": flag_label(flag), "count": str(len(group)), **_sums(group, "total")}
        if len(group) == 1:  # דגל בודד - גם החשבונית והלקוח (בקבוצה אין ערך אחד)
            ev = group[0].match.evidence
            values["invoice"] = ev.get("possible_duplicate_of") or ev.get("invoice") or "-"
            values["customer"] = group[0].customer_name or "-"
        add(FactKind.RISK_FLAG, flag, group, values)

    by_customer = _group(pending, lambda i: [i.match.customer_id] if i.match.customer_id else [])
    busiest = sorted(by_customer.items(), key=lambda kv: (-len(kv[1]), kv[0]))[: policy.max_customer_facts]
    for cid, group in busiest:
        if len(group) >= 2:
            strong = sum(1 for i in group if i.strong)
            add(FactKind.CUSTOMER_CONCENTRATION, cid, group, {
                "customer": group[0].customer_name or cid, "count": str(len(group)),
                "identified_certain": str(strong), "identified_estimated": str(len(group) - strong),
            })

    if intake_count:
        add(FactKind.INTAKE_ISSUES, "", [], {"count": str(intake_count)})
    return tuple(facts)


# ---------- שלב 2: מה נשלח למודל ----------


def brief_prompt(facts: tuple[Fact, ...], policy) -> str:
    """חלק הממצאים בהודעה למודל: כל ממצא - מזהה, סוג, נושא, תנועות (עד תקרה) ושדות."""
    lines = []
    limit = policy.max_fact_tx_in_prompt
    for f in facts:
        values = "; ".join(f"{k}={v}" for k, v in f.values.items())
        shown = ", ".join(f.tx_ids[:limit]) or "-"
        txs = shown + (f" (+{len(f.tx_ids) - limit} more)" if len(f.tx_ids) > limit else "")
        lines.append(f"[{f.fact_id}] {f.kind} subject={f.subject or '-'} | tx: {txs} | {values}")
    return "\n".join(lines)


# ---------- שלב 3: השתלת מספרים ----------

PLACEHOLDER = re.compile(r"\{([A-Za-z0-9_.]+)\}")
_DIGIT = re.compile(r"\d")
_CURRENCY = re.compile(r"[₪$€£]|(?<![A-Za-z])(?:ILS|USD|EUR|GBP|NIS)(?![A-Za-z])")  # מטבע - רק בתוך ערך מושתל
NUMBER_WORDS: dict[str, int] = {  # מילות מספר שמציגות נתון כמותי ("אחת" לא כאן - היא בעיקר מילה רגילה)
    "שתיים": 2, "שניים": 2, "שני": 2, "שתי": 2, "שלוש": 3, "שלושה": 3, "ארבע": 4, "ארבעה": 4,
    "חמש": 5, "חמישה": 5, "שש": 6, "שישה": 6, "שבע": 7, "שבעה": 7, "שמונה": 8, "תשע": 9, "תשעה": 9,
    "עשר": 10, "עשרה": 10, "עשרים": 20, "שלושים": 30, "מאה": 100, "אלף": 1000,
}
_HEB = "\u0590-\u05FF"  # טווח האותיות העבריות
_NUMBER_WORD = re.compile(  # תחילית ו/ב/ל/מ/כ/ש מותרת; עם ה' הידיעה ("השני") זה סדר ולא כמות - לא נבדק
    rf"(?<![{_HEB}])([ובלמכש]?)(" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + rf")(?![{_HEB}])"
)


def fill(text: str, values: Mapping[str, str], names: Iterable[str] = ()) -> str:
    """
    משתיל ערכים מחושבים במקום מצייני מקום. ניסוח חופשי מותר; נתון כמותי או פיננסי - רק מהקוד:
    - ספרות וסימני מטבע: אסורים - סכום, כמות ומזהה מגיעים רק ממציין מקום.
    - מילת מספר ("שתי העמלות"): מותרת אם היא שווה לכמות באחד הממצאים שצוטטו.
    - שם לקוח: מותר אם הוא מופיע בממצאים שצוטטו.
    """
    if not text.strip():
        raise Rejected(RejectCode.MISSING_IN_ANSWER)
    bare = PLACEHOLDER.sub("", text)  # הטקסט בלי מצייני המקום
    if _DIGIT.search(bare):
        raise Rejected(RejectCode.RAW_VALUE, "number")
    if _CURRENCY.search(bare):  # "₪{F2.total_EUR}" - מטבע שהמודל הוסיף ליד ערך במטבע אחר
        raise Rejected(RejectCode.RAW_VALUE, "currency")
    counts = {int(v) for v in values.values() if v.isdigit()}  # הכמויות בממצאים שצוטטו
    if any(NUMBER_WORDS[m.group(2)] not in counts for m in _NUMBER_WORD.finditer(bare)):
        raise Rejected(RejectCode.RAW_VALUE, "number word not in cited facts")
    cited = set(values.values())
    if any(name and name in bare and name not in cited for name in names):  # לקוח שלא בממצאים שצוטטו
        raise Rejected(RejectCode.RAW_VALUE, "customer name not in cited facts")
    unknown = [key for key in PLACEHOLDER.findall(text) if key not in values]
    if unknown:
        raise Rejected(RejectCode.UNKNOWN_PLACEHOLDER, f"{len(unknown)} unknown placeholder(s)")
    return PLACEHOLDER.sub(lambda m: values[m.group(1)], text.strip())


def cited_values(fact_ids: Iterable[str], facts_by_id: Mapping[str, Fact]) -> dict[str, str]:
    """רק השדות של הממצאים שצוטטו, בשם המלא: {"F4.count": "3", ...}."""
    return {f"{fid}.{k}": v for fid in fact_ids for k, v in facts_by_id[fid].values.items()}


# ---------- שלב 4: בדיקת הסיכום, פריט-פריט ----------


@dataclass
class _Tally:
    """מונה פנימי ל-InsightStats."""

    generated: int = 0
    accepted: int = 0
    reasons: Counter = field(default_factory=Counter)

    def ok(self) -> None:
        self.generated += 1
        self.accepted += 1

    def fail(self, code: RejectCode) -> None:
        self.generated += 1
        self.reasons[code] += 1

    def stats(self) -> InsightStats:
        rejected = sum(self.reasons.values())
        return InsightStats(self.generated, self.accepted, rejected, {str(k): v for k, v in self.reasons.items()})


def check_citations(fact_ids: list[str], tx_ids: list[str], facts_by_id: Mapping[str, Fact]) -> None:
    """שכבה 2: הממצאים קיימים, יש לפחות אחד, וכל תנועה מופיעה באחד הממצאים שצוטטו."""
    if not fact_ids:
        raise Rejected(RejectCode.MISSING_CITATION)
    if any(fid not in facts_by_id for fid in fact_ids):
        raise Rejected(RejectCode.INVALID_REFERENCE, "unknown fact")
    linked = {tx for fid in fact_ids for tx in facts_by_id[fid].tx_ids}
    if any(tx not in linked for tx in tx_ids):
        raise Rejected(RejectCode.INVALID_REFERENCE, "tx not in cited facts")


_ROOT_CAUSE_KINDS = {FactKind.EXCEPTIONS_BY_REASON, FactKind.PROBABLE_BY_SIGNAL}


def validate_insight(raw: object, facts_by_id: Mapping[str, Fact], names: Iterable[str] = ()) -> Insight:
    """תובנה אחת: מבנה -> הפניות -> עקביות -> השתלת מספרים."""
    try:
        answer = InsightAnswer.model_validate(raw)
    except ValidationError as exc:
        raise Rejected(RejectCode.INVALID_STRUCTURE) from exc
    check_citations(answer.fact_ids, answer.tx_ids, facts_by_id)
    cited_kinds = {facts_by_id[f].kind for f in answer.fact_ids}
    if answer.kind == InsightKind.ROOT_CAUSE and not cited_kinds & _ROOT_CAUSE_KINDS:
        raise Rejected(RejectCode.DISALLOWED_ACTION, "root cause without a reason fact")  # גורם = רק סיבה שהמנוע קבע
    if answer.kind == InsightKind.ATTENTION and not answer.tx_ids:
        raise Rejected(RejectCode.DISALLOWED_ACTION, "attention without transactions")
    values = cited_values(answer.fact_ids, facts_by_id)
    text = fill(answer.text, values, names)
    verify_by = ""
    if answer.kind == InsightKind.HYPOTHESIS:  # השערה מסומנת במבנה (הסוג), לא במילות הסתייגות - וחייבת דרך לאמת
        if not answer.verify_by.strip():
            raise Rejected(RejectCode.MISSING_VERIFICATION)
        verify_by = fill(answer.verify_by, values, names)
    return Insight(answer.kind, text, tuple(answer.fact_ids), tuple(dict.fromkeys(answer.tx_ids)), verify_by)


def merge_priorities(
    raw_items: list, items: list, facts: tuple[Fact, ...], policy, tally: _Tally
) -> tuple[PriorityItem, ...]:
    """
    סדר הטיפול: המודל מציע, הקוד אוכף.
    - השכבה (סיכון > חריג > סבירה) נקבעת בקוד; המודל רק מסדר בתוך שכבה ומנמק.
    - כל דגל סיכון מופיע תמיד, גם אם המודל השמיט אותו או חרג מהתקרה.
    """
    facts_by_id = {f.fact_id: f for f in facts}
    by_tx = {i.tx.tx_id: i for i in items}
    accepted: dict[str, PriorityItem] = {}
    for raw in raw_items:
        try:
            answer = PriorityAnswer.model_validate(raw)
            item = by_tx.get(answer.tx_id)
            if item is None or tier_of(item, policy) is None:
                raise Rejected(RejectCode.INVALID_REFERENCE, "tx not pending")  # ודאית / לא קיימת
            if answer.tx_id in accepted:
                raise Rejected(RejectCode.DUPLICATE)
            check_citations(answer.fact_ids, [answer.tx_id], facts_by_id)
            reason = fill(answer.reason, cited_values(answer.fact_ids, facts_by_id), customer_names(items))
        except ValidationError:
            tally.fail(RejectCode.INVALID_STRUCTURE)
            continue
        except Rejected as rej:
            tally.fail(rej.code)
            continue
        tally.ok()
        accepted[answer.tx_id] = PriorityItem(answer.tx_id, tier_of(item, policy), reason, tuple(answer.fact_ids), True)

    model_order = sorted(accepted.values(), key=lambda p: p.tier)  # מיון יציב: סדר המודל נשמר בתוך שכבה
    chosen = model_order[: policy.max_priorities]
    for item in rule_order(items, policy):  # השלמה מהכללים: קודם כל דגל סיכון שחסר, אחר כך עד התקרה
        if any(p.tx_id == item.tx.tx_id for p in chosen):
            continue
        if tier_of(item, policy) == PriorityTier.RISK or len(chosen) < policy.max_priorities:
            chosen.append(rule_priority(item, facts, policy))
    return tuple(sorted(chosen, key=lambda p: p.tier))


def rule_priority(item, facts: tuple[Fact, ...], policy) -> PriorityItem:
    """פריט בסדר הטיפול מהכללים - הנימוק הוא התווית של הדגל / הסיבה / הסימן."""
    tier = tier_of(item, policy)
    flag = risk_flag(item, policy)
    if flag:
        reason = flag_label(flag)
    elif item.match.is_exception:
        reason = REASON_LABELS[item.match.exception_reason]
    else:
        reason = ", ".join(SIGNAL_LABELS[s] for s in probable_signals(item))
    linked = tuple(f.fact_id for f in facts if item.tx.tx_id in f.tx_ids and f.kind != FactKind.AMOUNT_PENDING_REVIEW)
    return PriorityItem(item.tx.tx_id, tier, reason, linked, False)


def validate_brief(
    raw: Mapping | None, items: list, facts: tuple[Fact, ...], fallback_overview: str, policy, tally: _Tally
):
    """
    הסיכום כולו. מחזיר (תמונת מצב, מקור תמונת המצב, DailyBrief).
    כל פריט נבדק לבד; פריט שנכשל נשמט, והאחרים נשארים (פסילה חלקית).
    """
    facts_by_id = {f.fact_id: f for f in facts}
    names = customer_names(items)
    raw = raw if isinstance(raw, Mapping) else {}

    overview, overview_reject = fallback_overview, RejectCode.MISSING_IN_ANSWER
    try:
        ids = raw.get("overview_fact_ids") or []
        if not isinstance(ids, list):
            raise Rejected(RejectCode.INVALID_STRUCTURE)
        check_citations(ids, [], facts_by_id)
        overview = fill(str(raw.get("overview") or ""), cited_values(ids, facts_by_id), names)
        overview_reject = None
        tally.ok()
    except Rejected as rej:
        overview_reject = rej.code
        tally.fail(rej.code)

    insights: list[Insight] = []
    for item in (raw.get("insights") or [])[: policy.max_insights * 2]:  # המודל יכול לחרוג - בודקים עד כפול, מציגים עד התקרה
        try:
            insights.append(validate_insight(item, facts_by_id, names))
            tally.ok()
        except Rejected as rej:
            tally.fail(rej.code)

    priorities = merge_priorities(list(raw.get("priorities") or []), items, facts, policy, tally)
    return overview, overview_reject, DailyBrief(facts, tuple(insights[: policy.max_insights]), priorities)


def fallback_brief(items: list, facts: tuple[Fact, ...], policy) -> DailyBrief:
    """בלי מודל: הממצאים וסדר הטיפול מהכללים - בלי תובנות."""
    ordered = rule_order(items, policy)
    chosen = [i for i in ordered if tier_of(i, policy) == PriorityTier.RISK]
    chosen += [i for i in ordered if tier_of(i, policy) != PriorityTier.RISK][: max(0, policy.max_priorities - len(chosen))]
    return DailyBrief(facts, (), tuple(rule_priority(i, facts, policy) for i in chosen))


# ---------- עזר ----------


def customer_names(items: Iterable) -> tuple[str, ...]:
    """שמות הלקוחות של הריצה - אסור למודל לכתוב אותם בעצמו."""
    return tuple({i.customer_name for i in items if i.customer_name})


def _group(items: Iterable, keys_of) -> dict:
    """עזר: מקבץ שורות לפי מפתח אחד או יותר (שורה סבירה יכולה להיות גם עמלה וגם זיהוי משוער)."""
    groups: dict = defaultdict(list)
    for item in items:
        for key in keys_of(item):
            groups[key].append(item)
    return dict(groups)


def _sums(group: list, prefix: str) -> dict[str, str]:
    """עזר: סכום לפי מטבע - שדה נפרד לכל מטבע (total_ILS, total_EUR). אף פעם לא מחברים מטבעות."""
    sums: dict[str, Money] = {}
    for item in group:
        money = item.tx.money
        sums[money.currency] = sums[money.currency] + money if money.currency in sums else money
    return {f"{prefix}_{c}": str(sums[c]) for c in sorted(sums)}


def _adjustment_sums(group: list, adj_type: AdjustmentType) -> dict[str, str]:
    """עזר: סך ההפרשים מסוג אחד (עמלות / ניכוי / שער), לפי מטבע."""
    sums: dict[str, Money] = {}
    for item in group:
        for adj in item.match.adjustments:
            if adj.type == adj_type:
                c = adj.amount.currency
                sums[c] = sums[c] + adj.amount if c in sums else adj.amount
    return {f"adjustments_{c}": str(sums[c]) for c in sorted(sums)}
