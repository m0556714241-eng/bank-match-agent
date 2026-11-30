"""
בקרה כספית של ריצה (שלב 9, ה-78 סעיף 9): כל שקל שנכנס לבנק באותו יום מוסבר פעם אחת בדיוק.

לכל מטבע:  סך התקבולים בבנק = נרשם + לטיפול ידני + ממתין + דורש בדיקה + סונן.
מה שנשאר (פער) - העברה שלא קיבלה שום תוצאה, או קיבלה שתיים. פער שאינו אפס = אדום במסך ובדוח.

המודול לא תלוי בגרף או בשרת: מקבל תנועות ותוצאות, מחזיר שורות בקרה. לכן קל לבדוק אותו.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from src.domain.money import Money


class ControlBucket(StrEnum):
    """לאן הולך כל שקל שנכנס."""

    POSTED = "POSTED"  # נרשם תקבול (עכשיו, או כבר היה רשום וזהה)
    MANUAL = "MANUAL"  # הועבר לטיפול ידני
    PENDING = "PENDING"  # לא התקבלה החלטה - יוצע שוב בריצה הבאה
    NEEDS_REVIEW = "NEEDS_REVIEW"  # הרישום נעצר בבדיקה (השתנה / סתירה / בקרת המסד)
    FILTERED = "FILTERED"  # תקבול שאינו מלקוח (ריבית, החזר מס, העברה פנימית)


# סטטוס הרישום (PostingStatus, כמחרוזת) -> לאן הוא נספר
STATUS_BUCKET: dict[str, ControlBucket] = {
    "POSTED": ControlBucket.POSTED,
    "ALREADY_POSTED": ControlBucket.POSTED,
    "MANUAL": ControlBucket.MANUAL,
    "PENDING": ControlBucket.PENDING,
    "CHANGED_SINCE_SHOWN": ControlBucket.NEEDS_REVIEW,
    "CONFLICTS_WITH_EXISTING": ControlBucket.NEEDS_REVIEW,
    "CONTROL_FAILED": ControlBucket.NEEDS_REVIEW,
}


@dataclass(frozen=True)
class ControlTx:
    """תנועה אחת לבקרה: מזהה, סכום (עם מטבע), והאם סוננה כלא-תקבול מלקוח."""

    tx_id: str
    money: Money
    filtered: bool


@dataclass(frozen=True)
class ControlLine:
    """שורת בקרה למטבע אחד."""

    currency: str
    incoming: Money  # סך התקבולים שנכנסו לבנק במטבע הזה
    buckets: dict[ControlBucket, Money] = field(default_factory=dict)  # כמה הוסבר בכל יעד
    unexplained: tuple[str, ...] = ()  # העברות בלי תוצאה
    double_counted: tuple[str, ...] = ()  # העברות עם יותר מתוצאה אחת
    count: int = 0  # כמה העברות נכנסות במטבע הזה

    @property
    def explained(self) -> Money:
        """סך מה שהוסבר (כל היעדים יחד)."""
        total = Money.zero(self.currency)
        for amount in self.buckets.values():
            total = total + amount
        return total

    @property
    def gap(self) -> Money:
        """נכנס פחות הוסבר. אפס = הבקרה עברה."""
        return self.incoming - self.explained

    @property
    def ok(self) -> bool:
        """הבקרה עברה: אין פער, ואין העברה בלי תוצאה או עם שתיים."""
        return self.gap.is_zero() and not self.unexplained and not self.double_counted


@dataclass(frozen=True)
class ControlReport:
    """הבקרה של ריצה שלמה: שורה לכל מטבע + בעיות שאינן שייכות למטבע."""

    lines: tuple[ControlLine, ...] = ()
    orphan_outcomes: tuple[str, ...] = ()  # תוצאות רישום להעברה שלא נקלטה לריצה
    no_outcomes: bool = False  # הרישום רץ, אבל לא חזרה ממנו אף תוצאה

    @property
    def ok(self) -> bool:
        """הבקרה עברה: כל המטבעות תקינים, ואין תוצאה בלי העברה."""
        return all(line.ok for line in self.lines) and not self.orphan_outcomes and not self.no_outcomes

    @property
    def total_txs(self) -> int:
        """כמה העברות נכנסות נבדקו - לשורת הבקרה במסך."""
        return sum(line.count for line in self.lines)


def financial_control(
    transactions: Iterable[ControlTx], outcomes: Iterable[tuple[str, str]]
) -> ControlReport:
    """
    מחשבת את הבקרה.
    transactions - רשימת ההעברות המקורית שנקלטה לריצה (state["transactions"]), עם סימון מי סוננה.
                   העברה שנקלטה ונעלמה בדרך (בלי תוצאה) - תופיע כ"בלי תוצאה".
    outcomes - זוגות (מזהה, סטטוס רישום). מזהה פעמיים = נספר פעמיים; מזהה שלא נקלט = תוצאה בלי העברה.
    """
    all_txs = list(transactions)
    incoming = [t for t in all_txs if t.money.amount > 0]  # יוצאות לא נכנסות לבקרת תקבולים
    known = {t.tx_id for t in all_txs}
    outcome_list = list(outcomes)
    results: dict[str, list[str]] = {}
    for tx_id, status in outcome_list:
        results.setdefault(tx_id, []).append(status)

    lines: dict[str, dict] = {}
    for tx in incoming:
        cur = tx.money.currency
        line = lines.setdefault(cur, {"incoming": Money.zero(cur), "buckets": {}, "unexplained": [], "double": [], "n": 0})
        line["incoming"] = line["incoming"] + tx.money
        line["n"] += 1
        statuses = (["FILTERED"] if tx.filtered else []) + results.get(tx.tx_id, [])  # מסוננת עם תוצאת רישום = כפולה
        if not statuses:
            line["unexplained"].append(tx.tx_id)  # שום תוצאה - השקל הזה לא מוסבר
        if len(statuses) > 1:
            line["double"].append(tx.tx_id)  # שתי תוצאות - נספר פעמיים
        for status in statuses:
            bucket = ControlBucket.FILTERED if status == "FILTERED" else STATUS_BUCKET[status]
            line["buckets"][bucket] = line["buckets"].get(bucket, Money.zero(cur)) + tx.money

    needs_outcome = any(not t.filtered for t in incoming)
    return ControlReport(
        lines=tuple(
            ControlLine(cur, d["incoming"], d["buckets"], tuple(d["unexplained"]), tuple(d["double"]), d["n"])
            for cur, d in sorted(lines.items())
        ),
        orphan_outcomes=tuple(dict.fromkeys(t for t, _ in outcome_list if t not in known)),
        no_outcomes=needs_outcome and not outcome_list,
    )


def control_from_state(transactions: Iterable, results: Iterable, postings: Iterable) -> ControlReport:
    """
    עזר לשירות: מהמצב השמור בגרף לבקרה.
    transactions - הרשימה המקורית שנקלטה (BankTransaction); results - TxResult (match=None = סוננה);
    postings - PostingOutcome מצומת הרישום.
    """
    filtered = {r.tx.tx_id for r in results if r.match is None}
    txs = [ControlTx(t.tx_id, t.money, t.tx_id in filtered) for t in transactions]
    return financial_control(txs, [(p.tx_id, str(p.status)) for p in postings])


def report_markdown(run_id: str, run_date, control: ControlReport | None, postings: Iterable, rows: Mapping) -> str:
    """
    הדוח של הריצה כקובץ Markdown להורדה: בקרה כספית לכל מטבע, בעיות, ותוצאה לכל העברה.
    rows - מזהה תנועה -> (לקוח, סכום) לתצוגה.
    """
    labels = {
        ControlBucket.POSTED: "נרשם", ControlBucket.MANUAL: "לטיפול ידני", ControlBucket.PENDING: "ממתין",
        ControlBucket.NEEDS_REVIEW: "דורש בדיקה", ControlBucket.FILTERED: "סונן (לא מלקוח)",
    }
    out = [f"# דוח ריצה – {run_id}", "", f"יום בנק: {run_date}", "", "## בקרה כספית", ""]
    if control is None:
        out.append("הבקרה מחושבת אחרי הרישום.")
    else:
        out.append(f"תוצאה: {'✓ תקין' if control.ok else '✗ נמצא פער'}")
        out += ["", "| מטבע | נכנס לבנק | " + " | ".join(labels.values()) + " | פער |", "|" + "---|" * 8]
        for line in control.lines:
            cells = [str(line.buckets.get(b, Money.zero(line.currency))) for b in labels]
            out.append(f"| {line.currency} | {line.incoming} | " + " | ".join(cells) + f" | {line.gap} |")
        problems = [(f"העברות בלי תוצאה ({line.currency})", line.unexplained) for line in control.lines]
        problems += [(f"העברות שנספרו פעמיים ({line.currency})", line.double_counted) for line in control.lines]
        problems += [("תוצאות רישום בלי העברה שנקלטה", control.orphan_outcomes)]
        for title, ids in problems:
            if ids:
                out.append(f"\n{title}: {', '.join(ids)}")
        if control.no_outcomes:
            out.append("\nהרישום רץ, אבל לא חזרה ממנו אף תוצאה.")
    out += ["", "## תוצאה לכל העברה", "", "| העברה | לקוח | סכום | תוצאה | תקבול | פירוט |", "|---|---|---|---|---|---|"]
    for p in postings:
        customer, amount = rows.get(p.tx_id, ("-", "-"))
        out.append(f"| {p.tx_id} | {customer} | {amount} | {p.status} | {p.receipt_id or '-'} | {p.detail or '-'} |")
    return "\n".join(out) + "\n"
