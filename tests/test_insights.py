"""
בדיקות הסיכום היומי (שלב 8, ה-80): חבילת הממצאים, השתלת המספרים, חמש שכבות האימות וסדר הטיפול.
כל בדיקה כאן ידועה מראש - אין מודל אמיתי, רק נתונים קטנים שבנינו.
"""

from dataclasses import replace
from datetime import date
from decimal import Decimal

import pytest

from src.adapters.interfaces import Adjustment, AdjustmentType, Application, Certainty
from src.domain.models import BankTransaction, OpenInvoice
from src.domain.money import Money
from src.engine.invoice_match import _Group, _proposal
from src.engine.policy import MatchPolicy
from src.engine.results import CustomerMatch, CustomerOutcome, ExceptionReason, IdentifiedBy, InvoiceMatch, MatchKind
from src.llm.explain import ExplainItem, compute_totals
from src.llm.insights import (
    FactKind,
    PriorityTier,
    ProbableSignal,
    Rejected,
    RejectCode,
    _Tally,
    build_facts,
    cited_values,
    fallback_brief,
    fill,
    merge_priorities,
    probable_signals,
    rule_order,
    tier_of,
    validate_brief,
    validate_insight,
)

# ---------- נתונים ----------


def _tx(tx_id: str, amount: str, currency: str = "ILS") -> BankTransaction:
    return BankTransaction(
        tx_id=tx_id, date=date(2026, 11, 16), account_id="ACC-01", amount=Decimal(amount), currency=currency, bank_text="x"
    )


def _fee_probable(amount: str, fee: str) -> InvoiceMatch:
    return InvoiceMatch(
        certainty=Certainty.PROBABLE, customer_id="C014", kind=MatchKind.BANK_FEE,
        applications=(Application("INV-1", Money.of(amount, "ILS")),),
        adjustments=(Adjustment(AdjustmentType.BANK_FEE, Money.of(fee, "ILS")),),
    )


CERTAIN = InvoiceMatch(certainty=Certainty.CERTAIN, customer_id="C001", kind=MatchKind.EXACT)
DUPLICATE = InvoiceMatch(
    certainty=Certainty.EXCEPTION, customer_id="C014", exception_reason=ExceptionReason.OVERPAYMENT,
    evidence={"amount": "900.00 ILS", "possible_duplicate_of": "INV-10031"},
)
UNIDENTIFIED = InvoiceMatch(certainty=Certainty.EXCEPTION, exception_reason=ExceptionReason.CUSTOMER_NOT_IDENTIFIED)

ITEMS = [
    ExplainItem(_tx("TX-01", "1000"), CERTAIN, "אלפא", IdentifiedBy.INVOICE_REF, True),
    ExplainItem(_tx("TX-02", "950"), _fee_probable("1000", "50"), "גמא", IdentifiedBy.EXACT_NAME, True),
    ExplainItem(_tx("TX-05", "1950"), _fee_probable("2000", "50"), "גמא", IdentifiedBy.ALIAS, False),
    ExplainItem(_tx("TX-07", "900"), DUPLICATE, "גמא", IdentifiedBy.EXACT_NAME, True),
    ExplainItem(_tx("TX-08", "300", "EUR"), UNIDENTIFIED, None, None, False),
]
TOTALS = compute_totals(ITEMS, filtered=2)
POLICY = MatchPolicy()
FACTS = build_facts(ITEMS, TOTALS, POLICY, intake_count=1)
BY_ID = {f.fact_id: f for f in FACTS}


def _fact(kind: FactKind, subject: str = ""):
    return next(f for f in FACTS if f.kind == kind and f.subject == subject)


# ---------- שלב 1: הממצאים ----------


def test_run_totals_and_intake_facts():
    totals = _fact(FactKind.RUN_TOTALS)
    assert totals.values["total"] == "7" and totals.values["exceptions"] == "2"
    assert totals.tx_ids == ()
    assert _fact(FactKind.INTAKE_ISSUES).values["count"] == "1"


def test_amount_pending_review_keeps_currencies_apart():
    pending = _fact(FactKind.AMOUNT_PENDING_REVIEW)
    assert pending.values["total_ILS"] == "3,800.00 ILS"  # 950 + 1,950 + 900
    assert pending.values["total_EUR"] == "300.00 EUR"  # לא מחובר לשקלים
    assert "TX-01" not in pending.tx_ids  # ודאית - לא ממתינה


def test_probable_signals_group_with_adjustment_totals():
    fee = _fact(FactKind.PROBABLE_BY_SIGNAL, ProbableSignal.BANK_FEE)
    assert fee.tx_ids == ("TX-02", "TX-05")
    assert fee.values["adjustments_ILS"] == "100.00 ILS"
    weak = _fact(FactKind.PROBABLE_BY_SIGNAL, ProbableSignal.WEAK_IDENTIFICATION)
    assert weak.tx_ids == ("TX-05",)  # רק הזיהוי לפי כינוי


def test_risk_flag_comes_from_engine_evidence():
    flag = _fact(FactKind.RISK_FLAG, "POSSIBLE_DUPLICATE")
    assert flag.tx_ids == ("TX-07",)
    assert flag.values["invoice"] == "INV-10031"  # דגל בודד - עם החשבונית
    assert flag.values["count"] == "1"


def test_customer_concentration_separates_certain_and_estimated_identification():
    fact = _fact(FactKind.CUSTOMER_CONCENTRATION, "C014")
    assert fact.values["count"] == "3"
    assert fact.values["identified_certain"] == "2"
    assert fact.values["identified_estimated"] == "1"


def test_alternatives_signal_matches_engine_note():
    inv = OpenInvoice(invoice_id="INV-5", customer_id="C001", date=date(2026, 10, 1), amount=Decimal("100"),
                      currency="ILS", open_balance=Decimal("100"))
    match = CustomerMatch(CustomerOutcome.IDENTIFIED, ("C001",), IdentifiedBy.EXACT_NAME, strong=True)
    proposal = _proposal(_tx("TX-9", "100"), match, "C001", _Group((inv,), inv.open_money), MatchKind.EXACT, alternatives=2)
    signals = probable_signals(ExplainItem(_tx("TX-9", "100"), proposal, "אלפא", IdentifiedBy.EXACT_NAME, True))
    assert signals == (ProbableSignal.ALTERNATIVES,)


# ---------- שלב 3: השתלת מספרים ----------


def test_fill_inserts_exact_values():
    assert fill("סך העמלות {F4.adjustments_ILS}.", {"F4.adjustments_ILS": "100.00 ILS"}) == "סך העמלות 100.00 ILS."


@pytest.mark.parametrize("text", ["נמצאו 3 עמלות", "נמצאו שלוש עמלות", "ושלוש עמלות נוספות", "סכום של 1,000"])
def test_fill_rejects_numbers_written_by_the_model(text):
    with pytest.raises(Rejected) as exc:
        fill(text, {})
    assert exc.value.code == RejectCode.RAW_VALUE


def test_fill_allows_ordinary_hebrew_words():
    assert fill("אחת ההעברות דורשת בדיקה", {}) == "אחת ההעברות דורשת בדיקה"


def test_fill_rejects_customer_name_written_by_the_model():
    with pytest.raises(Rejected) as exc:
        fill("הלקוח גמא שילם פעמיים", {}, names=("גמא",))
    assert exc.value.code == RejectCode.RAW_VALUE


def test_placeholder_must_belong_to_a_cited_fact():
    fee = _fact(FactKind.PROBABLE_BY_SIGNAL, ProbableSignal.BANK_FEE)
    pending = _fact(FactKind.AMOUNT_PENDING_REVIEW)
    values = cited_values([fee.fact_id], BY_ID)
    with pytest.raises(Rejected) as exc:  # הערך נכון, אבל מממצא שלא צוטט -> קשר לשדה לא נכון
        fill(f"{{{pending.fact_id}.total_ILS}}", values)
    assert exc.value.code == RejectCode.UNKNOWN_PLACEHOLDER


# ---------- שלב 4: תובנה ----------


def _insight(kind: str, text: str, fact_ids: list[str], tx_ids: list[str] = ()) -> dict:
    return {"kind": kind, "text": text, "fact_ids": fact_ids, "tx_ids": list(tx_ids)}


def test_valid_insight_is_rendered_and_linked():
    fee = _fact(FactKind.PROBABLE_BY_SIGNAL, ProbableSignal.BANK_FEE).fact_id
    insight = validate_insight(_insight("PATTERN", f"{{{fee}.count}} העברות עם עמלת בנק", [fee], ["TX-02", "TX-05"]), BY_ID)
    assert insight.text == "2 העברות עם עמלת בנק"
    assert insight.tx_ids == ("TX-02", "TX-05")


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        (_insight("PATTERN", "דפוס", []), RejectCode.MISSING_CITATION),
        (_insight("PATTERN", "דפוס", ["F99"]), RejectCode.INVALID_REFERENCE),
        (_insight("ROOT_CAUSE", "גורם", ["F1"]), RejectCode.DISALLOWED_ACTION),  # גורם בלי ממצא של סיבה
        (_insight("ATTENTION", "שימו לב", ["F1"]), RejectCode.DISALLOWED_ACTION),  # תשומת לב בלי תנועה
        ({"kind": "GUESS", "text": "x", "fact_ids": ["F1"]}, RejectCode.INVALID_STRUCTURE),
    ],
)
def test_invalid_insights_are_rejected(raw, code):
    with pytest.raises(Rejected) as exc:
        validate_insight(raw, BY_ID)
    assert exc.value.code == code


def test_tx_must_belong_to_the_cited_facts():
    fee = _fact(FactKind.PROBABLE_BY_SIGNAL, ProbableSignal.BANK_FEE).fact_id
    with pytest.raises(Rejected) as exc:  # TX-07 קיימת בריצה, אבל לא בממצא שצוטט
        validate_insight(_insight("PATTERN", "דפוס", [fee], ["TX-07"]), BY_ID)
    assert exc.value.code == RejectCode.INVALID_REFERENCE


# ---------- סדר הטיפול ----------


def test_rule_order_never_compares_currencies():
    items = [
        ExplainItem(_tx("A", "100"), UNIDENTIFIED), ExplainItem(_tx("B", "5000", "EUR"), UNIDENTIFIED),
        ExplainItem(_tx("C", "900"), UNIDENTIFIED),
    ]
    assert [i.tx.tx_id for i in rule_order(items, POLICY)] == ["B", "C", "A"]  # קבוצה לכל מטבע; סכום רק בתוך מטבע


def _priority(tx_id: str, fact_id: str) -> dict:
    return {"tx_id": tx_id, "reason": "לטפל קודם", "fact_ids": [fact_id]}


def test_model_cannot_lower_or_drop_a_risk_flag():
    fee = _fact(FactKind.PROBABLE_BY_SIGNAL, ProbableSignal.BANK_FEE).fact_id
    tally = _Tally()
    result = merge_priorities([_priority("TX-05", fee), _priority("TX-02", fee)], ITEMS, FACTS, POLICY, tally)
    assert result[0].tx_id == "TX-07" and result[0].tier == PriorityTier.RISK  # הושלם מהכללים, ובראש
    assert not result[0].from_model
    assert [p.tx_id for p in result if p.from_model] == ["TX-05", "TX-02"]  # סדר המודל נשמר בתוך השכבה


def test_priority_rejects_certain_and_duplicate_rows():
    totals = _fact(FactKind.RUN_TOTALS).fact_id
    fee = _fact(FactKind.PROBABLE_BY_SIGNAL, ProbableSignal.BANK_FEE).fact_id
    tally = _Tally()
    merge_priorities([_priority("TX-01", totals), _priority("TX-02", fee), _priority("TX-02", fee)], ITEMS, FACTS, POLICY, tally)
    assert tally.stats().reasons == {"INVALID_REFERENCE": 1, "DUPLICATE": 1}


def test_all_risk_flags_kept_even_above_the_cap():
    items = [
        ExplainItem(_tx(f"R-{n:02d}", "900"), DUPLICATE, "גמא", IdentifiedBy.EXACT_NAME, True)
        for n in range(POLICY.max_priorities + 2)
    ]
    facts = build_facts(items, compute_totals(items, 0), POLICY)
    assert len(merge_priorities([], items, facts, POLICY, _Tally())) == POLICY.max_priorities + 2


# ---------- הסיכום כולו ----------


def test_partial_rejection_keeps_valid_items():
    fee = _fact(FactKind.PROBABLE_BY_SIGNAL, ProbableSignal.BANK_FEE).fact_id
    raw = {
        "overview": "טופלו {F1.total} תנועות.",
        "overview_fact_ids": ["F1"],
        "insights": [
            _insight("PATTERN", f"{{{fee}.count}} העברות עם עמלה", [fee], ["TX-02"]),
            _insight("PATTERN", "שלוש העברות עם עמלה", [fee]),  # מספר במילים -> נפסלת לבד
        ],
        "priorities": [],
    }
    tally = _Tally()
    overview, reject, brief = validate_brief(raw, ITEMS, FACTS, "תבנית", POLICY, tally)
    assert overview == "טופלו 7 תנועות." and reject is None
    assert [i.text for i in brief.insights] == ["2 העברות עם עמלה"]
    stats = tally.stats()
    assert (stats.generated, stats.accepted, stats.rejected) == (3, 2, 1)
    assert stats.reasons == {"RAW_VALUE": 1}


def test_overview_falls_back_to_template():
    overview, reject, _ = validate_brief({"overview": "טופלו 7 תנועות", "overview_fact_ids": ["F1"]}, ITEMS, FACTS,
                                         "תבנית", POLICY, _Tally())
    assert overview == "תבנית" and reject == RejectCode.RAW_VALUE


def test_fallback_brief_keeps_facts_and_rule_priorities_without_insights():
    brief = fallback_brief(ITEMS, FACTS, POLICY)
    assert brief.facts == FACTS and brief.insights == ()
    assert brief.priorities[0].tx_id == "TX-07"
    assert all(not p.from_model for p in brief.priorities)


# ---------- מגבלה סמנטית: ההשתלה מבטיחה ערך מדויק, לא משפט נכון ----------


def test_valid_placeholder_with_wrong_meaning_is_not_caught():
    """מגבלה מתועדת: מספר העמלות מתואר כ"חריגים". הערך מדויק והממצא צוטט - אבל המשמעות שגויה.
    ההשתלה לא מתיימרת לתפוס את זה; לכן כל תובנה מציגה את הממצאים שלה, ומנהל החשבונות יכול לבדוק."""
    fee = _fact(FactKind.PROBABLE_BY_SIGNAL, ProbableSignal.BANK_FEE).fact_id
    insight = validate_insight(_insight("PATTERN", f"{{{fee}.count}} חריגים היום", [fee]), BY_ID)
    assert insight.text == "2 חריגים היום"  # עבר - זו המגבלה
    assert insight.fact_ids == (fee,)  # אבל הממצא שמראה שאלה עמלות מצורף לבדיקה


def test_currency_written_next_to_a_placeholder_is_rejected():
    pending = _fact(FactKind.AMOUNT_PENDING_REVIEW).fact_id
    with pytest.raises(Rejected) as exc:  # "₪" ליד סכום ביורו - המטבע מגיע רק מתוך הערך המושתל
        validate_insight(_insight("PATTERN", f"₪{{{pending}.total_EUR}} ממתינים", [pending]), BY_ID)
    assert exc.value.code == RejectCode.RAW_VALUE


# ---------- סיווג הסיכונים - מהמדיניות ----------


def test_risk_classification_comes_from_the_policy():
    fx = ExplainItem(_tx("TX-30", "500"), InvoiceMatch(certainty=Certainty.EXCEPTION,
                     exception_reason=ExceptionReason.FX_DIFF_ABOVE_TOLERANCE))
    strict = replace(POLICY, risk_exception_reasons=(ExceptionReason.FX_DIFF_ABOVE_TOLERANCE,), duplicate_is_risk=False)
    assert tier_of(fx, POLICY) == PriorityTier.EXCEPTION
    assert tier_of(fx, strict) == PriorityTier.RISK
    assert tier_of(ITEMS[3], strict) == PriorityTier.EXCEPTION  # הכפילות כבר לא דגל


# ---------- ריצה גדולה: גודל הקלט, לא רק הפלט ----------


def _big_run(n: int) -> list:
    kinds = [CERTAIN, _fee_probable("1000", "20"), DUPLICATE, UNIDENTIFIED,
             InvoiceMatch(certainty=Certainty.EXCEPTION, customer_id="C1", exception_reason=ExceptionReason.DIFF_NOT_EXPLAINED)]
    return [
        ExplainItem(_tx(f"TX-{i:05d}", str(100 + i)), kinds[i % len(kinds)], f"לקוח {i % 60}", IdentifiedBy.ALIAS, i % 3 == 0)
        for i in range(n)
    ]


def test_large_run_keeps_facts_and_prompt_bounded():
    from src.llm.explain import build_messages

    small, large = _big_run(50), _big_run(2000)
    facts_small = build_facts(small, compute_totals(small, 0), POLICY)
    facts_large = build_facts(large, compute_totals(large, 0), POLICY)
    assert len(facts_large) <= len(facts_small) + POLICY.max_customer_facts  # קיבוץ - לא ממצא לכל שורה

    exc = [i for i in large if i.match.is_exception][: POLICY.max_exceptions_sent]
    prob = [i for i in large if i.match.certainty == Certainty.PROBABLE][: POLICY.max_probables_sent]
    prompt = build_messages(exc, prob, facts_large, POLICY)[1][1]
    assert len(prompt) < 40_000  # תווים; ~12k טוקנים לכל היותר - חסום, לא תלוי במספר ההעברות
    assert "more)" in prompt  # רשימות התנועות בממצאים קוצרו
    fact = next(f for f in facts_large if f.kind == FactKind.AMOUNT_PENDING_REVIEW)
    assert len(fact.tx_ids) == sum(1 for i in large if i.match.certainty != Certainty.CERTAIN)  # הקישור - מול הרשימה המלאה


# ---------- חופש אנליטי (ה-81) ----------


def _hyp(text: str, fact_ids: list[str], verify_by: str = "") -> dict:
    return {"kind": "HYPOTHESIS", "text": text, "fact_ids": fact_ids, "verify_by": verify_by}


def test_hypothesis_needs_a_way_to_verify_not_hedge_words():
    fee = _fact(FactKind.PROBABLE_BY_SIGNAL, ProbableSignal.BANK_FEE).fact_id
    with pytest.raises(Rejected) as exc:
        validate_insight(_hyp("הבנק המתווך גובה עמלה קבועה", [fee]), BY_ID)
    assert exc.value.code == RejectCode.MISSING_VERIFICATION
    insight = validate_insight(_hyp("הבנק המתווך גובה עמלה קבועה", [fee], "להשוות לדפי הבנק של החודש"), BY_ID)
    assert insight.verify_by == "להשוות לדפי הבנק של החודש"  # מסומנת כהשערה במבנה, בלי לחפש "ייתכן"


def test_number_word_matching_a_cited_count_is_accepted():
    fee = _fact(FactKind.PROBABLE_BY_SIGNAL, ProbableSignal.BANK_FEE).fact_id  # count = 2
    insight = validate_insight(_insight("PATTERN", "שתי ההעברות עם עמלה הגיעו מאותו לקוח", [fee], ["TX-02", "TX-05"]), BY_ID)
    assert insight.text.startswith("שתי ההעברות")


def test_ordinal_word_is_not_treated_as_a_count():
    assert fill("ההעברה השנייה והשלישית דורשות בדיקה", {}) == "ההעברה השנייה והשלישית דורשות בדיקה"


def test_customer_name_from_cited_fact_is_accepted():
    customer = _fact(FactKind.CUSTOMER_CONCENTRATION, "C014").fact_id
    names = ("גמא", "אלפא")
    validate_insight(_insight("PATTERN", "רוב השורות הפתוחות של גמא", [customer]), BY_ID, names)
    with pytest.raises(Rejected):  # אלפא לא בממצא שצוטט
        validate_insight(_insight("PATTERN", "גם אלפא בבדיקה", [customer]), BY_ID, names)


def test_free_recommendation_is_not_filtered_by_verbs():
    """ההפרדה מהפעולה החשבונאית מבנית (שדה נפרד, בלי מסלול לנתונים) - לא רשימת מילים."""
    fee = _fact(FactKind.PROBABLE_BY_SIGNAL, ProbableSignal.BANK_FEE).fact_id
    text = "כדאי לבדוק את שתי העמלות יחד מול דף הבנק, ולרשום לעצמך אם הן חוזרות"
    assert validate_insight(_insight("RECOMMENDATION", text, [fee]), BY_ID).text == text
