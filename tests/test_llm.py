"""
בדיקות שלב 5 – מודל השפה. אף בדיקה לא קוראת למודל אמיתי (ה-64):
FakeModel מחזיר תשובה קבועה מראש, ורושם מה נשלח אליו.
"""

from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.adapters.interfaces import Adjustment, AdjustmentType, Application, Certainty
from src.config import Settings
from src.domain.models import Alias, BankTransaction, Customer
from src.domain.money import Money
from src.engine.policy import MatchPolicy
from src.engine.results import Candidate, ExceptionReason, InvoiceMatch, MatchKind
from src.llm.customer_llm import (
    MODEL_UNAVAILABLE_REASON,
    NO_EVIDENCE_REASON,
    UNKNOWN,
    build_answer_schema,
    build_messages,
    fallback_suggestion,
    suggest_customer,
)
from src.llm.explain import (
    EXCEPTION_TEMPLATES,
    KIND_TEMPLATES,
    SUMMARY_KEY,
    ExplainItem,
    NextStep,
    TextOrigin,
    TextSource,
    allowed_next_steps,
    line_values,
    compute_totals,
    explain_run,

    fallback_explanations,
    template_sentence,
    template_summary,
)
from src.llm.insights import RejectCode
from src.llm.model import MissingApiKeyError, make_chat_model

POLICY = MatchPolicy()


# ---------- מודל מדומה ----------


class FakeModel:
    """מודל מדומה: ממלא את הטופס שקיבל בתשובה קבועה, ורושם את ההודעות ואת מספר הקריאות."""

    def __init__(self, answer: dict):
        self.answer = answer  # התשובה שהמודל "יחזיר"
        self.calls = 0  # כמה פעמים קראו לו
        self.messages = None  # מה נשלח אליו בפעם האחרונה

    def with_structured_output(self, schema, include_raw=False):
        fake = self

        class _Runner:
            def invoke(self, messages):
                fake.calls += 1
                fake.messages = messages
                parsed = schema(**fake.answer)  # Pydantic בודק את התשובה כמו מול מודל אמיתי
                return {"raw": None, "parsed": parsed, "parsing_error": None} if include_raw else parsed

        return _Runner()


class RawMessage:
    """תשובה גולמית מדומה (כמו AIMessage): קריאת כלי, נתוני שימוש וסיבת עצירה."""

    def __init__(self, args: dict | None, usage: dict | None = None, stop: str = "tool_use"):
        self.tool_calls = [{"name": "RunAnswer", "args": args}] if args is not None else []
        self.usage_metadata = usage
        self.response_metadata = {"stop_reason": stop}


class RawModel:
    """מודל מדומה שמחזיר פלט גולמי - כמו ChatAnthropic עם include_raw=True. בלי בדיקת Pydantic מראש."""

    def __init__(self, args: dict | None, usage: dict | None = None, stop: str = "tool_use"):
        self.message = RawMessage(args, usage, stop)
        self.messages = None

    def with_structured_output(self, schema, include_raw=False):
        fake = self

        class _Runner:
            def invoke(self, messages):
                fake.messages = messages
                return {"raw": fake.message, "parsed": None, "parsing_error": None}

        return _Runner()


# ---------- נתונים לבדיקות ----------


def _tx(tx_id: str, amount: str, currency: str = "ILS", text: str = "העברה") -> BankTransaction:
    return BankTransaction(
        tx_id=tx_id, date=date(2026, 11, 16), account_id="ACC-01", amount=Decimal(amount), currency=currency, bank_text=text
    )


CUSTOMERS = [
    Customer(customer_id="C001", name="בטא-טק בע״מ", currency="ILS", withholding_rate=Decimal("0")),
    Customer(customer_id="C002", name="בטא שיווק", currency="ILS", withholding_rate=Decimal("0")),
]
ALIASES = [Alias(bank_name="BETA MKT", customer_id="C002")]
CANDIDATES = (Candidate("C001", 91.0), Candidate("C002", 93.0))

FX_PROPOSAL = InvoiceMatch(
    certainty=Certainty.PROBABLE,
    customer_id="C005",
    kind=MatchKind.FX,
    receipt_amount=Money.of("2200", "USD"),
    applications=(Application("INV-10026", Money.of("2200", "USD")),),
    adjustments=(Adjustment(AdjustmentType.FX_DIFFERENCE, Money.of("61.60", "ILS")),),
    evidence={"invoice": "INV-10026", "invoice_amount": "2,200.00 USD", "fx_diff": "61.60 ILS", "fx_diff_pct": "0.88%"},
)
PARTIAL_EXCEPTION = InvoiceMatch(
    certainty=Certainty.EXCEPTION, customer_id="C002", exception_reason=ExceptionReason.PARTIAL_WITHOUT_REFERENCE
)
FX_EXCEPTION = InvoiceMatch(
    certainty=Certainty.EXCEPTION,
    customer_id="C005",
    kind=MatchKind.FX,
    exception_reason=ExceptionReason.FX_DIFF_ABOVE_TOLERANCE,
    evidence={"invoice": "INV-10031", "fx_diff": "211.00 ILS", "fx_diff_pct": "6.53%"},
)

ITEMS = [
    ExplainItem(_tx("TX-1", "7037.80"), FX_PROPOSAL, "Acme"),
    ExplainItem(_tx("TX-2", "500"), PARTIAL_EXCEPTION, "בטא שיווק"),
]


# ---------- model.py ----------


def test_make_chat_model_without_key_raises():
    settings = Settings(
        app_env="development", bank_dir=Path("."), customers_csv=Path("."), invoices_csv=Path("."),
        aliases_csv=Path("."), fx_cache_csv=Path("."), db_path=Path("."), invoice_number_pattern=r"INV-\d{5}",
        date_tolerance_days=4, fx_lookback_days=10, anthropic_model="claude-sonnet-5-5",
        anthropic_api_key=None, langsmith_project="test",
    )
    with pytest.raises(MissingApiKeyError):
        make_chat_model(settings, max_tokens=300)


# ---------- customer_llm.py ----------


def test_answer_schema_allows_only_candidates_or_unknown():
    schema = build_answer_schema(("C001", "C002"))
    assert schema(customer_id="C002", reason="x", quote="", matched_name="").customer_id == "C002"
    assert schema(customer_id=UNKNOWN, reason="x", quote="", matched_name="").customer_id == UNKNOWN
    with pytest.raises(ValidationError):  # לקוח שלא ברשימה נדחה
        schema(customer_id="C999", reason="x", quote="", matched_name="")


def test_build_messages_lists_candidates_with_aliases():
    messages = build_messages(_tx("TX-9", "100", text="העב' מבטא שיווק 4471"), CANDIDATES, CUSTOMERS, ALIASES)
    human = messages[1][1]
    assert messages[0][0] == "system"
    assert "העב' מבטא שיווק 4471" in human
    assert "C001 | official name: בטא-טק בע״מ" in human
    assert "BETA MKT" in human  # הכינוי נשלח כרמז


def test_build_messages_marks_empty_bank_text():
    human = build_messages(_tx("TX-9", "100", text=""), CANDIDATES, CUSTOMERS, [])[1][1]
    assert "Bank text: (empty)" in human


TX_BETA = _tx("TX-9", "100", text="העב' מבטא שיווק 4471")


def _choice(customer_id: str, quote: str = "", matched_name: str = "") -> dict:
    return {"customer_id": customer_id, "reason": "השם תואם", "quote": quote, "matched_name": matched_name}


def test_suggest_customer_with_valid_evidence():
    model = FakeModel(_choice("C002", quote="מבטא שיווק", matched_name="בטא שיווק"))
    result = suggest_customer(model, TX_BETA, CANDIDATES, CUSTOMERS, ALIASES, POLICY)
    assert result.customer_id == "C002"
    assert result.quote == "מבטא שיווק"  # יוצג במסך
    assert not result.model_failed and not result.evidence_rejected


def test_evidence_matching_an_alias_is_valid():
    model = FakeModel(_choice("C002", quote="BETA MKT", matched_name="BETA MKT"))
    tx = _tx("TX-9", "100", text="TRF BETA MKT LTD")
    assert suggest_customer(model, tx, CANDIDATES, CUSTOMERS, ALIASES, POLICY).customer_id == "C002"


def test_invented_quote_is_rejected():
    model = FakeModel(_choice("C002", quote="בטא שיווק והפקות", matched_name="בטא שיווק"))  # לא בטקסט
    result = suggest_customer(model, TX_BETA, CANDIDATES, CUSTOMERS, ALIASES, POLICY)
    assert result.customer_id is None
    assert result.evidence_rejected and result.reason == NO_EVIDENCE_REASON


def test_name_of_other_customer_is_rejected():
    model = FakeModel(_choice("C001", quote="מבטא שיווק", matched_name="בטא שיווק"))  # השם של C002
    assert suggest_customer(model, TX_BETA, CANDIDATES, CUSTOMERS, ALIASES, POLICY).customer_id is None


def test_choice_without_evidence_is_rejected():
    model = FakeModel(_choice("C002"))  # בחר לקוח בלי ציטוט
    assert suggest_customer(model, TX_BETA, CANDIDATES, CUSTOMERS, ALIASES, POLICY).customer_id is None


def test_quote_not_similar_to_name_is_rejected():
    model = FakeModel(_choice("C002", quote="4471", matched_name="בטא שיווק"))  # בטקסט, אבל לא שם
    assert suggest_customer(model, TX_BETA, CANDIDATES, CUSTOMERS, ALIASES, POLICY).customer_id is None


def test_suggest_customer_unknown_becomes_none():
    model = FakeModel(_choice(UNKNOWN))
    result = suggest_customer(model, TX_BETA, CANDIDATES, CUSTOMERS, ALIASES, POLICY)
    assert result.customer_id is None and not result.evidence_rejected


def test_suggest_customer_without_candidates_does_not_call_model():
    model = FakeModel(_choice(UNKNOWN))
    result = suggest_customer(model, _tx("TX-9", "100"), (), CUSTOMERS, ALIASES, POLICY)
    assert result.customer_id is None
    assert model.calls == 0


def test_fallback_suggestion_marks_failure():
    result = fallback_suggestion()
    assert result.customer_id is None
    assert result.model_failed
    assert result.reason == MODEL_UNAVAILABLE_REASON


# ---------- explain.py: תבניות וספירה ----------


def test_every_kind_and_exception_has_template():
    assert set(KIND_TEMPLATES) == set(MatchKind)
    assert set(EXCEPTION_TEMPLATES) == set(ExceptionReason)


def test_template_sentence_fills_facts():
    sentence = template_sentence(ITEMS[0])
    assert "INV-10026" in sentence and "61.60" in sentence and "0.88%" in sentence


def test_template_mentions_possible_duplicate():
    dup = InvoiceMatch(
        certainty=Certainty.EXCEPTION,
        customer_id="C002",
        exception_reason=ExceptionReason.OVERPAYMENT,
        evidence={"possible_duplicate_of": "INV-10011"},
    )
    assert "ייתכן תשלום כפול של INV-10011" in template_sentence(ExplainItem(_tx("TX-3", "900"), dup, "בטא שיווק"))


def test_compute_totals_counts_and_sums_per_currency():
    items = ITEMS + [
        ExplainItem(_tx("TX-3", "300", "USD"), FX_PROPOSAL, "Acme"),
        ExplainItem(_tx("TX-4", "800"), PARTIAL_EXCEPTION, "בטא שיווק"),
    ]
    totals = compute_totals(items, filtered=3)
    assert (totals.total, totals.certain, totals.probable, totals.exceptions, totals.filtered) == (7, 0, 2, 2, 3)
    assert totals.proposed == (Money.of("7037.80", "ILS"), Money.of("300", "USD"))  # חריגים לא נכנסים לסכום


# ---------- explain.py: הצומת ----------


def _exc(tx_id="TX-2", problem="{customer} שילמה {amount} בלי לציין חשבונית", missing="על איזו חשבונית התשלום",
         step="CONTACT_CUSTOMER") -> dict:
    return {"tx_id": tx_id, "problem": problem, "missing_info": missing, "next_step": step}


def _check(tx_id="TX-1", check="VERIFY_FX", sentence="הפרש השער {fx_diff_pct} בתוך הסף של {fx_tolerance}.") -> dict:
    return {"tx_id": tx_id, "check": check, "sentence": sentence}


def _run_answer(exceptions=(), checks=(), overview="טופלו {F1.total} תנועות.", overview_ids=("F1",), insights=(),
                priorities=()) -> dict:
    return {
        "exceptions": list(exceptions),
        "probable_checks": list(checks),
        "brief": {"overview": overview, "overview_fact_ids": list(overview_ids),
                  "insights": list(insights), "priorities": list(priorities)},
    }


def _explain(model, items=ITEMS, filtered=3):
    return explain_run(model, items, compute_totals(items, filtered), POLICY)


def test_probable_keeps_fact_sentence_and_is_sent_as_probable():
    model = FakeModel(_run_answer([_exc()], [_check()]))
    result = _explain(model)
    assert result.sentences["TX-1"] == template_sentence(ITEMS[0])  # המשפט העובדתי לא מוחלף לעולם
    exceptions_part, probable_part = model.messages[1][1].split("PROBABLE:")
    assert "[TX-2]" in exceptions_part and "[TX-1]" in probable_part
    assert result.origins["TX-1"].source == TextSource.TEMPLATE


def test_exception_is_rendered_with_injected_values():
    result = _explain(FakeModel(_run_answer([_exc()])))
    assert result.sentences["TX-2"] == (
        "בטא שיווק שילמה 500.00 ILS בלי לציין חשבונית. חסר: על איזו חשבונית התשלום. מומלץ: לפנות ללקוח."
    )
    assert result.origins["TX-2"].source == TextSource.LLM
    assert result.replaced == ()


@pytest.mark.parametrize(
    ("line", "code"),
    [
        (_exc(problem="שולמו 510 ₪ בלי מספר חשבונית"), RejectCode.RAW_VALUE),  # מספר שהמודל כתב
        (_exc(problem="שלוש חשבוניות פתוחות ללקוח"), RejectCode.RAW_VALUE),  # מילת מספר שאין כמותה בשורה
        (_exc(problem="{open_total} פתוח"), RejectCode.UNKNOWN_PLACEHOLDER),  # שדה שאין בשורה הזו
        (_exc(step="CHECK_DUPLICATE"), RejectCode.DISALLOWED_ACTION),  # פעולה שלא מותרת לחלקי בלי מספר
    ],
)
def test_invalid_exception_line_falls_back_to_template(line, code):
    result = _explain(FakeModel(_run_answer([line])))
    assert result.sentences["TX-2"] == template_sentence(ITEMS[1])
    assert result.origins["TX-2"] == TextOrigin(TextSource.FALLBACK, code, result.origins["TX-2"].detail)
    assert result.replaced == ("TX-2",)


def test_own_customer_name_and_natural_language_are_accepted():
    result = _explain(FakeModel(_run_answer([_exc(problem="בטא שיווק שילמה סכום חלקי, ונראה שהיא משלמת בתשלומים")])))
    assert result.origins["TX-2"].source == TextSource.LLM  # השם מופיע בשדות השורה; ניסוח חופשי מותר


def test_investigation_is_kept_apart_and_dropped_alone():
    good = _explain(FakeModel(_run_answer([_exc() | {"investigation": "לבקש מ{customer} את פירוט התשלומים הצפויים"}])))
    assert good.investigations["TX-2"] == "לבקש מבטא שיווק את פירוט התשלומים הצפויים"
    assert good.origins["investigate:TX-2"].source == TextSource.LLM
    bad = _explain(FakeModel(_run_answer([_exc() | {"investigation": "לבדוק את 510 השקלים"}])))
    assert "TX-2" not in bad.investigations and bad.origins["TX-2"].source == TextSource.LLM  # ההסבר נשאר
    assert bad.origins["investigate:TX-2"].code == RejectCode.RAW_VALUE


def test_line_fields_are_explicit_and_unambiguous():
    no_customer = ExplainItem(_tx("TX-8", "300"), InvoiceMatch(certainty=Certainty.EXCEPTION,
                              exception_reason=ExceptionReason.CUSTOMER_NOT_IDENTIFIED))
    assert "customer" not in line_values(no_customer, POLICY)  # אין "של הלקוח" כשאין לקוח
    single = ExplainItem(_tx("TX-9", "500"), InvoiceMatch(certainty=Certainty.PROBABLE, kind=MatchKind.BANK_FEE,
                         evidence={"invoices": "INV-10031", "open_total": "525.00 ILS"}), "בטא שיווק")
    assert line_values(single, POLICY)["invoice"] == "INV-10031"  # חשבונית אחת - מיפוי מפורש
    assert line_values(single, POLICY)["fee_limit"] == "25.00 ILS"
    several = ExplainItem(_tx("TX-9", "500"), InvoiceMatch(certainty=Certainty.PROBABLE, kind=MatchKind.COMBINATION,
                          evidence={"invoices": "INV-1, INV-2"}), "בטא שיווק")
    assert "invoice" not in line_values(several, POLICY)  # כמה חשבוניות - לא מנחשים


def test_missing_exception_line_falls_back():
    result = _explain(FakeModel(_run_answer()))
    assert result.origins["TX-2"].code == RejectCode.MISSING_IN_ANSWER


def test_check_duplicate_allowed_only_with_engine_flag():
    dup = InvoiceMatch(certainty=Certainty.EXCEPTION, customer_id="C002", exception_reason=ExceptionReason.OVERPAYMENT,
                       evidence={"possible_duplicate_of": "INV-10031"})
    plain = InvoiceMatch(certainty=Certainty.EXCEPTION, customer_id="C002", exception_reason=ExceptionReason.OVERPAYMENT)
    assert NextStep.CHECK_DUPLICATE in allowed_next_steps(ExplainItem(_tx("TX-3", "900"), dup))
    assert NextStep.CHECK_DUPLICATE not in allowed_next_steps(ExplainItem(_tx("TX-3", "900"), plain))


def test_probable_check_is_kept_apart_from_fact_sentence():
    result = _explain(FakeModel(_run_answer([_exc()], [_check()])))
    assert result.checks["TX-1"] == "הפרש השער 0.88% בתוך הסף של 2%."
    assert result.origins["check:TX-1"].source == TextSource.LLM


def test_disallowed_check_is_dropped():
    result = _explain(FakeModel(_run_answer([_exc()], [_check(check="VERIFY_FEE")])))  # אין עמלה בשורה הזו
    assert "TX-1" not in result.checks
    assert result.origins["check:TX-1"].code == RejectCode.DISALLOWED_ACTION


def test_overview_uses_values_of_cited_facts_only():
    result = _explain(FakeModel(_run_answer([_exc()])))
    assert result.summary == "טופלו 5 תנועות."
    uncited = _explain(FakeModel(_run_answer([_exc()], overview="ממתין {F2.total_ILS}", overview_ids=("F1",))))
    assert uncited.summary == template_summary(compute_totals(ITEMS, 3))
    assert uncited.origins[SUMMARY_KEY].code == RejectCode.UNKNOWN_PLACEHOLDER


def test_partial_rejection_through_the_raw_answer():
    args = _run_answer([_exc(), {"tx_id": "TX-9", "problem": "x", "missing_info": "y", "next_step": "MANUAL_REVIEW"}])
    args["brief"]["insights"] = [{"kind": "NOT_A_KIND", "text": "x", "fact_ids": ["F1"]}]  # פגום - לא מפיל הכל
    result = _explain(RawModel(args))
    assert result.origins["TX-2"].source == TextSource.LLM
    # TX-9 לא נשלחה; התובנה פגומה; לסבירה TX-1 לא נכתבה בדיקה - שלוש פסילות נפרדות, השאר הוצג
    assert result.stats.reasons == {"INVALID_REFERENCE": 1, "INVALID_STRUCTURE": 1, "MISSING_IN_ANSWER": 1}


def test_truncated_answer_falls_back_with_reason():
    result = _explain(RawModel(None, usage={"input_tokens": 900, "output_tokens": 8000}, stop="max_tokens"))
    assert result.model_failed
    assert result.origins["TX-2"].code == RejectCode.OUTPUT_TRUNCATED
    assert result.llm_call.output_tokens == 8000


def test_missing_usage_is_none_and_zero_is_zero():
    missing = _explain(RawModel(_run_answer([_exc()]), usage=None))
    assert missing.llm_call.input_tokens is None and missing.llm_call.output_tokens is None
    zero = _explain(RawModel(_run_answer([_exc()]), usage={"input_tokens": 0, "output_tokens": 0}))
    assert zero.llm_call.input_tokens == 0 and zero.llm_call.output_tokens == 0


def test_large_run_sends_only_up_to_the_cap():
    items = [ExplainItem(_tx(f"TX-{n:03d}", "500"), PARTIAL_EXCEPTION, "בטא שיווק") for n in range(POLICY.max_exceptions_sent + 5)]
    model = FakeModel(_run_answer())
    result = _explain(model, items, 0)
    assert model.messages[1][1].count("allowed next_step") == POLICY.max_exceptions_sent
    limited = [o for o in result.origins.values() if o.code == RejectCode.NOT_SENT_LIMIT]
    assert len(limited) == 5
    assert all(o.source == TextSource.TEMPLATE for o in limited)  # החלטה מתוכננת - לא FALLBACK, לא נספרת כפסילה
    assert "NOT_SENT_LIMIT" not in result.stats.reasons
    pending = next(f for f in result.brief.facts if f.kind == "AMOUNT_PENDING_REVIEW")
    assert len(pending.tx_ids) == len(items)  # הסיכום היומי - מכל הריצה, גם מה שלא נשלח


def test_caps_come_from_the_policy():
    items = [ExplainItem(_tx(f"TX-{n:03d}", "500"), PARTIAL_EXCEPTION, "בטא שיווק") for n in range(5)]
    model = FakeModel(_run_answer())
    policy = replace(POLICY, max_exceptions_sent=2, max_insights=3)
    explain_run(model, items, compute_totals(items, 0), policy)
    assert model.messages[1][1].count("allowed next_step") == 2
    assert "up to 3 - insights about the day" in model.messages[0][1]


def test_no_items_does_not_call_model():
    model = FakeModel(_run_answer())
    result = explain_run(model, [], compute_totals([], 2), POLICY)
    assert model.calls == 0
    assert result.sentences == {}


def test_fallback_explanations_keeps_facts_and_marks_reason():
    totals = compute_totals(ITEMS, 3)
    result = fallback_explanations(ITEMS, totals, POLICY, detail="ValueError: x")
    assert result.model_failed
    assert result.sentences == {i.tx.tx_id: template_sentence(i) for i in ITEMS}
    assert result.summary == template_summary(totals)
    assert result.origins["TX-2"] == TextOrigin(TextSource.FALLBACK, RejectCode.MODEL_ERROR, "ValueError: x")
    assert result.origins["TX-1"].source == TextSource.TEMPLATE
    assert result.brief.facts and result.brief.insights == ()


def test_make_chat_model_does_not_send_temperature(tmp_path):
    pytest.importorskip("langchain_anthropic")
    settings = Settings(
        app_env="development", bank_dir=tmp_path, customers_csv=tmp_path, invoices_csv=tmp_path, aliases_csv=tmp_path,
        fx_cache_csv=tmp_path, db_path=tmp_path / "x.db", invoice_number_pattern="INV-\\d{5}", date_tolerance_days=4,
        fx_lookback_days=10, anthropic_model="claude-sonnet-5-5", anthropic_api_key="test-key", langsmith_project="t",
    )
    model = make_chat_model(settings, max_tokens=100)
    assert model.temperature is None
    # הבדיקה של הספרייה רצה כשהבקשה נבנית - לפני שליחה. כך מוודאים מול הגרסה המותקנת, בלי רשת ובלי עלות:
    model._get_request_payload([("human", "x")])  # לא זורק - התיקון פותר את התקלה של 09/11
    from langchain_anthropic import ChatAnthropic

    with pytest.raises(ValueError, match="temperature"):  # ההגדרה הישנה - נכשלת בדיוק כמו ב-09/11
        ChatAnthropic(model="claude-sonnet-5-5", api_key="test-key", temperature=0)._get_request_payload([("human", "x")])
