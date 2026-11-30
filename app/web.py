"""
מסך האישור בדפדפן (שלב 8, ה-79): שרת Flask קטן שמגיש דף עבודה אחד בעברית.

הפעלה מתיקיית הפרויקט:
    python -m app.web
ואז לפתוח בדפדפן:  http://127.0.0.1:5000

המסך לא מחליט כלום על כסף: הוא מציג את מה שהגרף הכין, ומחזיר לגרף רק "העברה + פעולה".
סכומים וחשבוניות לא מגיעים מהדפדפן – השרת רושם לפי ההצעות שנשמרו בקובץ השמירה.
"""

from __future__ import annotations

import os
import re
import secrets
from datetime import date

from flask import Flask, Response, abort, flash, redirect, render_template, request, session, url_for
from markupsafe import Markup, escape

from app.views import NoBankFileError, RunAlreadyOpenError
from app.texts import translate
from src.domain.money import Money
from src.graph.state import ApprovalAction, Decision

DECISION_PREFIX = "decision-"  # שם שדה בטופס: decision-<tx_id> = APPROVE / REJECT / APPLY_TO_OLDEST
CURRENCY_SYMBOLS = {"ILS": "₪", "USD": "$", "EUR": "€"}  # סימני מטבע לתצוגה
LTR_RUN = re.compile(r"[A-Za-z0-9€$₪(][A-Za-z0-9€$₪.,%:/()\-\s]*[A-Za-z0-9%)]|[A-Za-z0-9]")  # רצף לטיני/מספרי בתוך עברית


def create_app(service) -> Flask:
    """בונה את אפליקציית המסך סביב שירות (ApprovalService אמיתי, או מדומה בבדיקות)."""
    app = Flask(__name__)
    app.secret_key = os.environ.get("BANK_MATCH_SECRET") or secrets.token_hex(32)  # חותם את העוגייה של הדפדפן
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"  # העוגייה לא נשלחת מאתרים אחרים
    app.jinja_env.filters["money"] = format_money  # {{ amount | money }}
    app.jinja_env.filters["day"] = format_day  # {{ date | day }}
    app.jinja_env.filters["bidi"] = isolate_ltr  # {{ sentence | bidi }} - סכומים ומזהים לא מתבלבלים בתוך עברית

    @app.before_request
    def check_csrf() -> None:
        """הגנת CSRF: כל טופס שמשנה מצב חייב להחזיר את האסימון שהשרת נתן לדף."""
        if request.method == "POST":
            sent = request.form.get("csrf_token", "")
            if not sent or not secrets.compare_digest(sent, session.get("csrf_token", "")):
                abort(400, description="csrf")

    @app.errorhandler(400)
    def bad_request(error):
        """טופס שפג תוקפו (למשל אחרי הפעלה מחדש של השרת) – הודעה מובנת וחזרה לדף."""
        flash(translate("msg.csrf"), "error")
        run_id = request.view_args.get("run_id") if request.view_args else None
        return redirect(url_for("home", run=run_id))

    @app.context_processor
    def template_helpers() -> dict:
        """מה שהתבנית צריכה: טקסטים ואסימון CSRF."""
        return {"t": translate, "csrf_token": _csrf_token}

    @app.get("/")
    def home():
        """דף העבודה: תפריט ריצות, והריצה שנבחרה במרכז."""
        run_id = request.args.get("run")
        view = service.view(run_id) if run_id else None
        if run_id and view is None:
            flash(translate("msg.no_run"), "error")
        days = service.available_days()
        return render_template(
            "workspace.html",
            view=view,
            runs=service.runs_by_stage(),
            today=(days[-1] if days else date.today()).isoformat(),  # ברירת מחדל: היום האחרון שיש לו קובץ
            first_day=days[0] if days else None,  # טווח הימים שיש להם קובץ - לשדה התאריך ולהסבר
            last_day=days[-1] if days else None,
        )

    @app.post("/runs")
    def start():
        """"הפעלת יום חדש": מריץ את הגרף עד העצירה לאישור."""
        try:
            run_date = date.fromisoformat(request.form.get("run_date", ""))
        except ValueError:
            flash(translate("msg.bad_date"), "error")
            return redirect(url_for("home"))
        try:
            run_id = service.start(run_date)
        except NoBankFileError:  # הודעה ברורה במקום ריצה ריקה
            flash(translate("msg.no_bank_file").format(day=format_day(run_date)), "warning")
            return redirect(url_for("home"))
        except RunAlreadyOpenError as exc:  # כבר יש ריצה פתוחה ליום הזה - פותחים אותה במקום ליצור שנייה
            flash(translate("msg.run_already_open").format(day=format_day(run_date)), "warning")
            return redirect(url_for("home", run=exc.run_id))
        except Exception:
            app.logger.exception("start_run failed for %s", run_date)  # הפרטים ביומן השרת, לא במסך
            flash(translate("msg.system"), "error")
            return redirect(url_for("home"))
        flash(translate("msg.started"), "success")
        return redirect(url_for("home", run=run_id))

    @app.get("/runs/<run_id>/report.md")
    def report(run_id: str):
        """הורדת דוח הריצה (סיכום, בקרה כספית, תוצאה לכל העברה) כקובץ Markdown."""
        text = service.report(run_id)
        if text is None:
            abort(404)
        return Response(text, mimetype="text/markdown; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="report-{run_id}.md"'})

    @app.post("/runs/<run_id>/decisions")
    def submit(run_id: str):
        """"שליחה ורישום": ממיר את הטופס להחלטות, בודק אותן מול השורות השמורות, ושולח לגרף."""
        approver = request.form.get("approver", "").strip()
        if not approver:
            flash(translate("msg.need_approver"), "error")
            return redirect(url_for("home", run=run_id))
        view = service.view(run_id)
        if view is None:
            flash(translate("msg.no_run"), "error")
            return redirect(url_for("home"))
        try:
            decisions = parse_decisions(request.form, [r.row for r in view.rows], approver)
        except ValueError as exc:
            flash(translate("msg.invalid", detail=str(exc)), "error")
            return redirect(url_for("home", run=run_id))
        if not decisions:
            flash(translate("msg.nothing"), "warning")
            return redirect(url_for("home", run=run_id))
        try:
            service.submit(run_id, decisions)
        except Exception as exc:
            flash(_error_message(app, exc), "error")
            return redirect(url_for("home", run=run_id))
        flash(translate("msg.submitted"), "success")
        return redirect(url_for("home", run=run_id))

    @app.post("/runs/<run_id>/continue")
    def continue_posting(run_id: str):
        """"המשך רישום": רק לריצה שהרישום שלה נעצר בתקלה."""
        view = service.view(run_id)
        if view is None or view.stage != "POSTING_STOPPED":
            flash(translate("msg.not_waiting"), "error")
            return redirect(url_for("home", run=run_id))
        try:
            service.continue_posting(run_id)
        except Exception as exc:
            flash(_error_message(app, exc), "error")
        else:
            flash(translate("msg.continued"), "success")
        return redirect(url_for("home", run=run_id))

    return app


def parse_decisions(form, rows, approver: str) -> list[Decision]:
    """ממיר את הטופס להחלטות. כל העברה חייבת להיות אחת שהוצגה, וכל פעולה – מותרת לה (בדיקה בצד השרת)."""
    allowed = {row.tx_id: row.allowed_actions for row in rows}  # העברה -> הפעולות המותרות, מהשורות השמורות
    decisions: list[Decision] = []
    for key in form:
        if not key.startswith(DECISION_PREFIX):
            continue  # שדה אחר (שם מאשר, אסימון)
        tx_id = key[len(DECISION_PREFIX):]
        if tx_id not in allowed:
            raise ValueError(f"העברה שלא הוצגה: {tx_id}")
        try:
            action = ApprovalAction(form[key])
        except ValueError:
            raise ValueError(f"פעולה לא מוכרת להעברה {tx_id}") from None
        if action not in allowed[tx_id]:
            raise ValueError(f"הפעולה לא מותרת להעברה {tx_id}")
        decisions.append(Decision(tx_id, action, approver))
    return decisions


def format_money(money: Money) -> str:
    """Money -> '₪4,200.00' (לתצוגה בלבד; בתבנית בתוך תג בכיוון שמאל-לימין)."""
    symbol = CURRENCY_SYMBOLS.get(str(money.currency), str(money.currency) + " ")
    return f"{symbol}{money.amount:,.2f}"


def isolate_ltr(text: str) -> Markup:
    """עברית עם סכומים / מזהים באנגלית (למשל "החסר 28.00 EUR"): כל רצף כזה נעטף ב-<bdi dir="ltr">.

    בלי זה הדפדפן מסדר את המספרים והאותיות בתוך משפט עברי בסדר הפוך ("EUR 28.00").
    כל הטקסט עובר escape - כך שגם טקסט מהמודל לא יכול להכניס HTML לדף.
    """
    text = text or ""
    parts, last = [], 0
    for match in LTR_RUN.finditer(text):
        parts.append(escape(text[last:match.start()]))  # הקטע העברי שלפני
        parts.append(Markup('<bdi dir="ltr">') + escape(match.group(0)) + Markup("</bdi>"))  # הרצף, מבודד
        last = match.end()
    parts.append(escape(text[last:]))
    return Markup("").join(parts)


def format_day(value) -> str:
    """date / datetime -> '09/11/2026' (פורמט מקומי)."""
    return value.strftime("%d/%m/%Y") if value else ""


def _csrf_token() -> str:
    """עזר: אסימון CSRF אחד לכל דפדפן, נשמר בעוגייה החתומה."""
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_urlsafe(32)
    return session["csrf_token"]


def _error_message(app: Flask, exc: Exception) -> str:
    """עזר: שגיאה -> הודעה מובנת. תקלה מערכתית נרשמת ביומן השרת, בלי פרטים טכניים במסך."""
    name = type(exc).__name__
    if name == "RunBusyError":
        return translate("msg.busy")
    if name == "RunNotWaitingError":
        return translate("msg.not_waiting")
    if isinstance(exc, ValueError):
        return translate("msg.invalid", detail=str(exc))
    app.logger.exception("posting failed")
    return translate("msg.system")


def main() -> None:
    """נקודת הכניסה: בונה את השירות האמיתי ומפעיל שרת מקומי."""
    from app.service import ApprovalService  # כאן ולא למעלה: הבדיקות לא צריכות את LangGraph
    from src.config import load_settings
    from src.observability import configure_logging

    settings = load_settings()
    configure_logging(settings)  # הלוג הטכני: data/logs/agent.log (ה-80)
    app = create_app(ApprovalService(settings))
    app.run(host="127.0.0.1", port=5000, debug=False)  # רק מהמחשב הזה


if __name__ == "__main__":
    main()
