"""
בדיקות מסך האישור (שלב 8, ה-79): Flask test_client מול שירות מדומה – בלי גרף, בלי מודל, בלי מסד.
בודקות את מה שהמסך אחראי לו: הצגה, CSRF, המרת הטופס להחלטות ובדיקתן בצד השרת, והודעות שגיאה.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import date

import pytest

from app.views import NoBankFileError, RunAlreadyOpenError, RowView, RunsByStage, RunView, started_at
from app.web import create_app, parse_decisions
from src.adapters.interfaces import Adjustment, AdjustmentType, Certainty
from src.domain.money import Money
from src.graph.state import ApprovalAction, ApprovalLine, ApprovalRow, Decision, PostingOutcome, PostingStatus
from src.llm.insights import DailyBrief, Fact, FactKind, Insight, InsightKind, PriorityItem, PriorityTier

RUN = "run-2026-11-09-20261127T080012"


def _row(tx, certainty, customer, amount, currency="ILS", lines=(), actions=None, adjustments=(), kind="EXACT", reason=None):
    actions = actions or (
        (ApprovalAction.APPROVE, ApprovalAction.REJECT) if certainty != Certainty.EXCEPTION else (ApprovalAction.REJECT,)
    )
    row = ApprovalRow(
        tx_id=tx, certainty=certainty, customer_name=customer, bank_amount=Money.of(amount, currency),
        sentence=f"משפט הסבר ל-{tx}", lines=tuple(lines), adjustments=tuple(adjustments), allowed_actions=actions,
    )
    return RowView(row, f"טקסט {tx}", date(2026, 11, 9), "ACC-01", "EXACT_NAME" if customer else None,
                   kind if certainty != Certainty.EXCEPTION else None, reason)


def _line(inv, before, applied, currency="ILS"):
    b, a = Money.of(before, currency), Money.of(applied, currency)
    return ApprovalLine(inv, b, a, b - a)


ROWS = [
    _row("TX-00013", Certainty.CERTAIN, "שופ-נט מרקטפלייס", "3725", lines=[_line("INV-10035", "3725", "3725")], kind="EXACT_REF"),
    _row("TX-00014", Certainty.CERTAIN, "מטבחי השרון", "1750", lines=[_line("INV-10028", "1750", "1750")]),
    _row("TX-00007", Certainty.PROBABLE, "EuroShip GmbH", "3172", "EUR", lines=[_line("INV-10011", "3200", "3200", "EUR")],
         adjustments=[Adjustment(AdjustmentType.BANK_FEE, Money.of("28", "EUR"))], kind="BANK_FEE"),
    _row("TX-90010", Certainty.EXCEPTION, "מטבחי השרון", "37", lines=[_line("INV-10027", "3600", "37")],
         actions=(ApprovalAction.APPLY_TO_OLDEST, ApprovalAction.REJECT), reason="PARTIAL_WITHOUT_REFERENCE"),
    _row("TX-00010", Certainty.EXCEPTION, None, "18342.55", reason="UNSUPPORTED_TX_TYPE"),
]


@dataclass
class FakeService:
    """שירות מדומה: מחזיק ריצה אחת ורושם מה נשלח אליו."""

    stage: str = "WAITING"
    brief: object = None  # סיכום יומי (None = ריצה מלפני שלב 8)
    summary_label: str = ""
    rows: list = field(default_factory=lambda: ROWS)
    control: object = None
    postings: list = field(default_factory=list)
    submitted: list = field(default_factory=list)
    fail_with: Exception | None = None
    continued: int = 0

    def runs_by_stage(self):
        return RunsByStage([RUN] if self.stage == "WAITING" else [], [RUN] if self.stage == "POSTING_STOPPED" else [],
                           [RUN] if self.stage == "DONE" else [])

    def view(self, run_id):
        if run_id != RUN:
            return None
        return RunView(RUN, date(2026, 11, 9), started_at(RUN), self.stage, "תובנה לדוגמה", self.rows, [], self.postings, 7, 2,
                       summary_label=self.summary_label, brief=self.brief, control=self.control)

    def start(self, run_date):
        if run_date not in self.available_days():
            raise NoBankFileError(run_date)
        if run_date == date(2026, 11, 9) and self.stage in ("WAITING", "POSTING_STOPPED"):  # הריצה המדומה פתוחה ליום הזה
            raise RunAlreadyOpenError(RUN)
        return RUN

    def report(self, run_id):
        return "# דוח" if run_id == RUN else None

    def available_days(self):
        return [date(2026, 11, 9), date(2026, 11, 10)]

    def submit(self, run_id, decisions):
        if self.fail_with:
            raise self.fail_with
        self.submitted.append(decisions)

    def continue_posting(self, run_id):
        self.continued += 1


@pytest.fixture
def service():
    return FakeService()


@pytest.fixture
def client(service):
    return create_app(service).test_client()


def _token(client, run=RUN) -> str:
    html = client.get(f"/?run={run}").get_data(as_text=True)
    return re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)


# ---------- הצגה ----------


def test_empty_state_without_run(client):
    html = client.get("/").get_data(as_text=True)
    assert "אין ריצה פתוחה" in html
    assert 'dir="rtl"' in html


def test_workspace_shows_rows_kpis_and_only_allowed_actions(client):
    html = client.get(f"/?run={RUN}").get_data(as_text=True)
    assert "התאמות בנקאיות" in html and "תובנה לדוגמה" in html
    assert html.count('class="row"') == 5  # כל השורות בטבלה
    assert "₪5,475.00" in html and "€3,172.00" in html  # סכום ההצעות לכל מטבע בנפרד
    assert 'data-action="APPLY_TO_OLDEST"' in html and "INV-10027" in html  # היעד מוצג על הכפתור
    assert "LEAVE_ON_ACCOUNT" not in html  # זכות ללקוח בוטלה
    assert 'data-quick="APPROVE" aria-pressed="false"' in html  # ודאית לא מאושרת מראש - רק כפתור
    assert html.count('class="row"') == html.count("<article")  # כרטיס לכל העברה


def test_unknown_run_shows_message(client):
    html = client.get("/?run=run-nope", follow_redirects=True).get_data(as_text=True)
    assert "הריצה לא נמצאה" in html


def test_results_view_after_posting(client, service):
    service.stage = "DONE"
    service.postings = [
        PostingOutcome("TX-00013", PostingStatus.POSTED, "R-000004"),
        PostingOutcome("TX-00007", PostingStatus.CHANGED_SINCE_SHOWN, detail="היתרה השתנתה"),
        PostingOutcome("TX-00010", PostingStatus.MANUAL),
    ]
    html = client.get(f"/?run={RUN}").get_data(as_text=True)
    assert "תוצאות הרישום" in html and "R-000004" in html
    assert "הנתונים השתנו מאז ההצגה" in html and "יש העברות שדורשות בדיקה" in html
    assert 'id="rows"' not in html  # אין טופס אישור לריצה שהסתיימה


def test_stopped_run_shows_continue_button(client, service):
    service.stage = "POSTING_STOPPED"
    html = client.get(f"/?run={RUN}").get_data(as_text=True)
    assert "המשך רישום" in html


# ---------- שליחה ----------


def test_submit_without_csrf_is_rejected(client, service):
    resp = client.post(f"/runs/{RUN}/decisions", data={"approver": "רחל", "decision-TX-00013": "APPROVE"})
    assert resp.status_code == 302 and service.submitted == []


def test_submit_sends_only_tx_and_action(client, service):
    token = _token(client)
    client.post(f"/runs/{RUN}/decisions", data={
        "csrf_token": token, "approver": "רחל לוי",
        "decision-TX-00013": "APPROVE", "decision-TX-90010": "APPLY_TO_OLDEST", "decision-TX-00010": "REJECT",
        "amount-TX-00013": "999999",  # שדה זדוני - מתעלמים ממנו
    })
    assert service.submitted == [[
        Decision("TX-00013", ApprovalAction.APPROVE, "רחל לוי"),
        Decision("TX-90010", ApprovalAction.APPLY_TO_OLDEST, "רחל לוי"),
        Decision("TX-00010", ApprovalAction.REJECT, "רחל לוי"),
    ]]


def test_submit_requires_approver(client, service):
    token = _token(client)
    html = client.post(f"/runs/{RUN}/decisions", data={"csrf_token": token, "decision-TX-00013": "APPROVE"},
                       follow_redirects=True).get_data(as_text=True)
    assert "יש למלא שם מאשר/ת" in html and service.submitted == []


def test_submit_rejects_action_not_allowed(client, service):
    token = _token(client)
    html = client.post(f"/runs/{RUN}/decisions", data={"csrf_token": token, "approver": "רחל", "decision-TX-00010": "APPROVE"},
                       follow_redirects=True).get_data(as_text=True)
    assert "החלטה לא תקינה" in html and service.submitted == []  # חריג לא נתמך - אסור לאשר


def test_busy_run_shows_friendly_message(client, service):
    service.fail_with = type("RunBusyError", (Exception,), {})("busy")
    token = _token(client)
    html = client.post(f"/runs/{RUN}/decisions", data={"csrf_token": token, "approver": "רחל", "decision-TX-00013": "APPROVE"},
                       follow_redirects=True).get_data(as_text=True)
    assert "כבר בטיפול או שכבר אושרה" in html


def test_system_error_hides_technical_details(client, service):
    service.fail_with = RuntimeError("database is locked at sqlite3.c:1234")
    token = _token(client)
    html = client.post(f"/runs/{RUN}/decisions", data={"csrf_token": token, "approver": "רחל", "decision-TX-00013": "APPROVE"},
                       follow_redirects=True).get_data(as_text=True)
    assert "תקלה מערכתית" in html and "sqlite3.c" not in html


def test_continue_only_when_posting_stopped(client, service):
    token = _token(client)
    client.post(f"/runs/{RUN}/continue", data={"csrf_token": token})
    assert service.continued == 0  # הריצה ממתינה לאישור - אין מה להמשיך
    service.stage = "POSTING_STOPPED"
    client.post(f"/runs/{RUN}/continue", data={"csrf_token": token})
    assert service.continued == 1


def test_parse_decisions_rejects_unknown_tx():
    with pytest.raises(ValueError):
        parse_decisions({"decision-TX-99999": "APPROVE"}, [r.row for r in ROWS], "רחל")


def test_parenthesized_number_is_isolated_whole():
    from app.web import isolate_ltr

    assert '<bdi dir="ltr">(1)</bdi>' in str(isolate_ltr("חריג אחד (1) היום"))


def test_ltr_runs_are_isolated_and_escaped():
    from app.web import isolate_ltr

    html = str(isolate_ltr("החסר 28.00 EUR נרשם <b>"))
    assert '<bdi dir="ltr">28.00 EUR</bdi>' in html  # הסכום לא יתהפך בתוך עברית
    assert "<b>" not in html and "&lt;" in html  # טקסט מהמודל לא מכניס HTML


# ---------- הסיכום היומי (ה-80) ----------

BRIEF = DailyBrief(
    facts=(Fact("F4", FactKind.PROBABLE_BY_SIGNAL, "BANK_FEE", ("TX-00007",), {"signal": "עמלת בנק", "count": "1", "adjustments_EUR": "28.00 EUR"}),),
    insights=(
        Insight(InsightKind.PATTERN, "העמלה נגבתה בהעברה מחו״ל", ("F4",), ("TX-00007",)),
        Insight(InsightKind.HYPOTHESIS, "ייתכן שהבנק המתווך גובה עמלה קבועה", ("F4",), (), "להשוות לדפי הבנק"),
    ),
    priorities=(PriorityItem("TX-90010", PriorityTier.EXCEPTION, "תשלום חלקי בלי מספר חשבונית", (), False),),
)


def test_daily_brief_is_a_day_digest_and_cards_follow_the_priority(service, client):
    service.brief, service.summary_label = BRIEF, "source.ai"
    html = client.get(f"/?run={RUN}").get_data(as_text=True)
    assert "סיכום יומי" in html and "ניתוח AI" in html and "הנתונים שמאחורי הסיכום" in html
    assert "העמלה נגבתה בהעברה מחו״ל" in html  # תובנה על היום
    assert "השערה" in html and "איך לאמת" in html and "להשוות לדפי הבנק" in html  # השערה מסומנת, עם דרך לאמת
    assert "data-tx-ids" not in html and "סדר טיפול מומלץ" not in html  # בלי פירוט העברות בסיכום - הוא בכרטיס
    assert html.index('data-tx="TX-90010"') < html.index('data-tx="TX-00007"')  # הכרטיס הראשון בסדר הטיפול - ראשון
    assert html.count("לטפל ראשון") == 1


def test_category_tiles_show_why(service, client):
    service.brief = BRIEF
    html = client.get(f"/?run={RUN}").get_data(as_text=True)
    assert '<span class="cat-breakdown">1 עמלת בנק</span>' in html  # למה סבירות - מהממצאים
    assert "מספר חשבונית" in html.split('class="cat-breakdown"')[1] or "שם זהה" in html  # ודאיות - לפי אופן הזיהוי


def test_old_run_without_brief_shows_summary_only(client):
    html = client.get(f"/?run={RUN}").get_data(as_text=True)
    assert "תובנה לדוגמה" in html
    assert "לטפל ראשון" not in html and "source-tag" not in html


def test_detail_shows_text_source_and_ai_check_apart(service, client):
    rows = list(ROWS)
    rows[2] = replace(rows[2], source_label="source.rules", ai_check="כדאי לוודא את העמלה מול דף הבנק",
                      ai_check_label="source.ai")
    rows[4] = replace(rows[4], source_label="source.ai_unavailable", investigation="לבקש מהלקוח פירוט תשלומים",
                      investigation_label="source.ai")
    service.rows = rows
    html = client.get(f"/?run={RUN}").get_data(as_text=True)
    assert "הסבר מבוסס כללים" in html and "מה לבדוק" in html and "כדאי לוודא את העמלה מול דף הבנק" in html
    assert "ניתוח AI לא זמין · מוצג הסבר מבוסס כללים" in html
    assert "הצעה לבירור" in html and "לבקש מהלקוח פירוט תשלומים" in html


def test_day_without_bank_file_shows_a_clear_message(client):
    response = client.post("/runs", data={"run_date": "2026-11-29", "csrf_token": _token(client)}, follow_redirects=True)
    html = response.get_data(as_text=True)
    assert "אין קובץ בנק ליום 29/11/2026" in html
    assert "run=" not in response.request.url  # לא נוצרה ריצה


def test_date_field_defaults_to_last_day_with_a_file(client):
    html = client.get("/").get_data(as_text=True)
    assert 'value="2026-11-10"' in html and 'min="2026-11-09"' in html
    assert "יש קבצי בנק מ-09/11/2026 עד 10/11/2026" in html


def test_second_run_for_an_open_day_opens_the_existing_one(client):
    response = client.post("/runs", data={"run_date": "2026-11-09", "csrf_token": _token(client)})
    assert response.status_code == 302 and f"run={RUN}" in response.location  # אותה ריצה - לא נוצרה שנייה
    html = client.get(response.location).get_data(as_text=True)
    assert "כבר יש ריצה פתוחה ליום 09/11/2026" in html


def test_report_download(client):
    response = client.get(f"/runs/{RUN}/report.md")
    assert response.status_code == 200 and "attachment" in response.headers["Content-Disposition"]
    assert client.get("/runs/no-such-run/report.md").status_code == 404


def test_financial_control_line_ok_and_failure_opens_details(service, client):
    from src.domain.money import Money
    from src.financial_control import ControlTx, financial_control

    service.stage = "DONE"
    service.postings = [PostingOutcome("TX-00007", PostingStatus.POSTED, "RC-1")]
    txs = [ControlTx("TX-00007", Money.of("3172", "EUR"), False)]
    service.control = financial_control(txs, [("TX-00007", "POSTED")])
    html = client.get(f"/?run={RUN}").get_data(as_text=True)
    assert "בקרה כספית תקינה: כל 1 התקבולים שנקלטו קיבלו התייחסות פעם אחת בדיוק" in html
    assert '<details class="panel control control-is-ok" >' in html  # תקין - מקופל
    assert "הורדת דוח" in html
    service.control = financial_control(txs + [ControlTx("TX-00008", Money.of("2980", "ILS"), False)], [("TX-00007", "POSTED")])
    html = client.get(f"/?run={RUN}").get_data(as_text=True)
    assert "נמצא פער" in html and 'control-is-bad" open>' in html  # פער - הפירוט נפתח לבד
    assert "העברות בלי תוצאה" in html and "TX-00008" in html


def test_bank_day_from_run_id():
    from app.views import bank_day

    assert bank_day("run-2026-11-09-20261127T080012") == date(2026, 11, 9)
    assert bank_day("not-a-run") is None
