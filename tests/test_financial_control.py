"""
בדיקות הבקרה הכספית (שלב 9, ה-82): כל תקבול שנקלט קיבל התייחסות פעם אחת בדיוק.
"""

from types import SimpleNamespace

from src.domain.money import Money
from src.financial_control import ControlBucket, ControlTx, control_from_state, financial_control, report_markdown

TXS = [
    ControlTx("TX-1", Money.of("1000", "ILS"), False),
    ControlTx("TX-2", Money.of("500", "ILS"), False),
    ControlTx("TX-3", Money.of("20", "ILS"), True),  # ריבית - סוננה
    ControlTx("TX-4", Money.of("3172", "EUR"), False),
    ControlTx("TX-5", Money.of("-300", "ILS"), True),  # יוצאת - לא בבקרת תקבולים
]


def test_every_shekel_is_explained_once():
    report = financial_control(TXS, [("TX-1", "POSTED"), ("TX-2", "MANUAL"), ("TX-4", "PENDING")])
    eur, ils = report.lines
    assert ils.incoming == Money.of("1520", "ILS")  # בלי היוצאת
    assert ils.buckets == {
        ControlBucket.POSTED: Money.of("1000", "ILS"),
        ControlBucket.MANUAL: Money.of("500", "ILS"),
        ControlBucket.FILTERED: Money.of("20", "ILS"),
    }
    assert eur.buckets == {ControlBucket.PENDING: Money.of("3172", "EUR")}  # מטבע נפרד - לא מחובר
    assert report.ok and report.total_txs == 4


def test_transaction_that_vanished_in_processing_is_a_gap():
    report = financial_control(TXS, [("TX-1", "POSTED"), ("TX-4", "POSTED")])  # TX-2 נקלטה ואין לה תוצאה
    _, ils = report.lines
    assert not report.ok and ils.gap == Money.of("500", "ILS") and ils.unexplained == ("TX-2",)


def test_transaction_counted_twice_is_a_gap():
    report = financial_control(TXS, [("TX-1", "POSTED"), ("TX-1", "ALREADY_POSTED"), ("TX-2", "MANUAL"), ("TX-4", "POSTED")])
    _, ils = report.lines
    assert not report.ok and ils.gap == Money.of("-1000", "ILS") and ils.double_counted == ("TX-1",)


def test_outcome_without_original_transaction():
    report = financial_control(TXS, [("TX-1", "POSTED"), ("TX-2", "MANUAL"), ("TX-4", "POSTED"), ("TX-99", "POSTED")])
    assert not report.ok and report.orphan_outcomes == ("TX-99",)
    assert all(line.ok for line in report.lines)  # המטבעות עצמם תקינים - הבעיה היא התוצאה הזרה


def test_no_outcomes_at_all():
    report = financial_control(TXS, [])
    assert not report.ok and report.no_outcomes


def test_stopped_postings_count_as_needs_review():
    report = financial_control(TXS, [("TX-1", "CHANGED_SINCE_SHOWN"), ("TX-2", "CONTROL_FAILED"), ("TX-4", "POSTED")])
    assert report.lines[1].buckets[ControlBucket.NEEDS_REVIEW] == Money.of("1500", "ILS") and report.ok


def test_control_uses_the_original_list_not_only_results():
    loaded = [SimpleNamespace(tx_id="TX-1", money=Money.of("1000", "ILS")),
              SimpleNamespace(tx_id="TX-2", money=Money.of("500", "ILS"))]  # TX-2 נקלטה אבל לא הגיעה לתוצאות
    results = [SimpleNamespace(tx=loaded[0], match=object())]
    postings = [SimpleNamespace(tx_id="TX-1", status="POSTED", receipt_id="RC-1", detail="")]
    report = control_from_state(loaded, results, postings)
    assert not report.ok and report.lines[0].unexplained == ("TX-2",)
    text = report_markdown("run-x", "2026-11-09", report, postings, {"TX-1": ("אלפא", "1,000.00 ILS")})
    assert "✗ נמצא פער" in text and "העברות בלי תוצאה (ILS): TX-2" in text and "| TX-1 | אלפא |" in text


def test_filtered_transaction_that_got_a_posting_outcome_is_double():
    report = financial_control(TXS, [("TX-1", "POSTED"), ("TX-2", "MANUAL"), ("TX-3", "POSTED"), ("TX-4", "POSTED")])
    _, ils = report.lines
    assert not report.ok and ils.double_counted == ("TX-3",)  # ריבית שסוננה - ובכל זאת נרשמה
