"""
השירות שמאחורי מסך האישור (שלב 8, ה-79): הגשר בין המסך לגרף.

המסך (web.py) לא מכיר את LangGraph – הוא מדבר רק עם המחלקה הזו.
כך אפשר לבדוק את המסך עם שירות מדומה, בלי מודל ובלי גרף.
אין כאן לוגיקה עסקית חדשה: רק קריאה של מה שהגרף שמר, וקריאה לפונקציות שכבר קיימות.
"""

from __future__ import annotations

from datetime import date

from app.views import (
    DONE,
    POSTING_STOPPED,
    WAITING,
    NoBankFileError,
    RowView,
    RunAlreadyOpenError,
    RunsByStage,
    RunView,
    started_at,
)
from src.config import Settings
from src.financial_control import control_from_state, report_markdown
from src.graph.build import build_run_graph, continue_posting, make_run_id, resume_run, run_config, start_run
from src.graph.checkpoint import open_checkpointer
from src.graph.run_registry import DayAlreadyOpenError, RunRegistry
from src.graph.state import ApprovalRow, Decision, TxResult
from src.graph.toolbox import Toolbox, build_toolbox
from src.llm.explain import CHECK_PREFIX, INVESTIGATE_PREFIX, SUMMARY_KEY, ExplanationResult, TextOrigin, TextSource
from src.llm.insights import RejectCode


class ApprovalService:
    """הפעולות שהמסך צריך. כל אחת קוראת לפונקציה שכבר קיימת בגרף."""

    def __init__(self, settings: Settings, toolbox: Toolbox | None = None) -> None:
        self._toolbox = toolbox or build_toolbox(settings)  # המסד, הבנק, השערים, המודלים
        self._checkpointer = open_checkpointer(settings.checkpoint_path)  # קובץ השמירה
        self._registry = RunRegistry(settings.checkpoint_path)  # טבלת הריצות והנעילה - באותו קובץ
        self._graph = build_run_graph(self._checkpointer)  # הגרף, פעם אחת לכל השרת

    def runs_by_stage(self) -> RunsByStage:
        """כל הריצות הרשומות, מסווגות לפי מה שקובץ השמירה אומר (לא לפי הטבלה בלבד)."""
        waiting, stopped, history = [], [], []
        for run_id, _status in self._registry.runs():
            stage = self._stage(run_id)
            {WAITING: waiting, POSTING_STOPPED: stopped, DONE: history}.get(stage, history).append(run_id)
        return RunsByStage(waiting, stopped, history)

    def available_days(self) -> list[date]:
        """הימים שיש להם קובץ בנק - לשדה התאריך ולבדיקה לפני הרצה."""
        return self._toolbox.bank.available_days()

    def start(self, run_date: date) -> str:
        """מריץ יום בנק עד העצירה לאישור (קורא למודל האמיתי). מחזיר את מזהה הריצה.
        אין קובץ בנק ליום הזה -> NoBankFileError, ולא נוצרת ריצה ריקה."""
        if run_date not in self.available_days():
            raise NoBankFileError(run_date)
        run_id = make_run_id(run_date)
        try:
            start_run(self._graph, self._toolbox, self._registry, run_date, run_id)  # שומר את היום באטומיות
        except DayAlreadyOpenError as exc:  # כבר יש ריצה פתוחה לאותו יום - לא נוצרה שנייה
            raise RunAlreadyOpenError(exc.run_id) from exc
        return run_id

    def view(self, run_id: str) -> RunView | None:
        """מה להציג על ריצה (None = אין ריצה כזו בקובץ השמירה)."""
        snapshot = self._graph.get_state(run_config(run_id))
        values = snapshot.values
        if not values:
            return None
        results: dict[str, TxResult] = {r.tx.tx_id: r for r in values.get("checked_results", [])}
        explanations = values.get("explanations")
        stage = _stage_of(snapshot.next)
        return RunView(
            run_id=run_id,
            run_date=values.get("run_date"),
            started_at=started_at(run_id),
            stage=stage,
            summary=explanations.summary if explanations else "",
            summary_label=source_label(_origin(explanations, SUMMARY_KEY)),
            brief=explanations.brief if explanations else None,
            rows=[_row_view(row, results.get(row.tx_id), explanations) for row in values.get("approval_rows", [])],
            intake_issues=values.get("intake_issues", []),
            postings=values.get("postings", []),
            control=(  # בכל ריצה שהגרף שלה הגיע לסוף - גם אם הרישום לא החזיר כלום (וזה בעצמו פער)
                control_from_state(values.get("transactions", []), results.values(), values.get("postings", []))
                if stage == DONE
                else None  # ממתינה לאישור / הרישום נעצר - עוד אין מה לבדוק
            ),
            loaded=len(results),
            filtered=sum(1 for r in results.values() if r.match is None),
        )

    def report(self, run_id: str) -> str | None:
        """דוח הריצה כ-Markdown להורדה (None = אין ריצה כזו)."""
        view = self.view(run_id)
        if view is None:
            return None
        rows = {r.tx_id: (r.row.customer_name or "-", str(r.row.bank_amount)) for r in view.rows}
        return report_markdown(view.run_id, view.run_date, view.control, view.postings, rows)

    def submit(self, run_id: str, decisions: list[Decision]) -> None:
        """שולח את ההחלטות: resume_run בודק נעילה, מצב והחלטות, ואז רושם. שגיאות עולות למסך."""
        resume_run(self._graph, self._toolbox, self._registry, run_id, decisions)

    def continue_posting(self, run_id: str) -> None:
        """ממשיך רישום שנעצר בתקלה מערכתית."""
        continue_posting(self._graph, self._toolbox, self._registry, run_id)

    def _stage(self, run_id: str) -> str | None:
        """עזר של runs_by_stage: מצב הריצה לפי קובץ השמירה (None = אין נקודת שמירה)."""
        snapshot = self._graph.get_state(run_config(run_id))
        return _stage_of(snapshot.next) if snapshot.values else None


# ---------- עזר ----------


def _stage_of(next_nodes: tuple[str, ...]) -> str:
    """עזר: איפה הריצה עומדת, לפי הצומת הבא שלה בקובץ השמירה."""
    if "human_approval" in next_nodes:
        return WAITING
    if "post_receipts" in next_nodes:
        return POSTING_STOPPED
    return DONE


def source_label(origin: TextOrigin | None) -> str:
    """מקור הטקסט -> מפתח התווית במסך. None = ריצה מלפני שלב 8: בלי תווית."""
    if origin is None:
        return ""
    if origin.source == TextSource.LLM:
        return "source.ai"  # "ניתוח AI"
    if origin.source == TextSource.TEMPLATE:  # כולל NOT_SENT_LIMIT - החלטה מתוכננת
        return "source.rules"  # "הסבר מבוסס כללים"
    if origin.code in (RejectCode.MODEL_ERROR, RejectCode.OUTPUT_TRUNCATED):
        return "source.ai_unavailable"  # "ניתוח AI לא זמין · מוצג הסבר מבוסס כללים"
    return "source.ai_rejected"  # "ניתוח AI לא עבר אימות · מוצג הסבר מבוסס כללים"


def _origin(explanations: ExplanationResult | None, key: str) -> TextOrigin | None:
    """עזר: המקור של טקסט אחד (None = ריצה ישנה, בלי מקורות)."""
    return explanations.origins.get(key) if explanations else None


def _row_view(row: ApprovalRow, result: TxResult | None, explanations: ExplanationResult | None = None) -> RowView:
    """עזר של view: מצרף לשורת האישור את נתוני הבנק, אופן הזיהוי ומקור ההסבר."""
    match = result.match if result else None
    customer = result.customer if result else None
    return RowView(
        row=row,
        bank_text=result.tx.bank_text if result else "",
        tx_date=result.tx.tx_date if result else None,
        account_id=result.tx.account_id if result else "",
        identified_by=str(customer.identified_by) if customer and customer.identified_by else None,
        kind=str(match.kind) if match and match.kind else None,
        reason=str(match.exception_reason) if match and match.exception_reason else None,
        source_label=source_label(_origin(explanations, row.tx_id)),
        ai_check=explanations.checks.get(row.tx_id, "") if explanations else "",
        ai_check_label=source_label(_origin(explanations, CHECK_PREFIX + row.tx_id)),
        investigation=explanations.investigations.get(row.tx_id, "") if explanations else "",
        investigation_label=source_label(_origin(explanations, INVESTIGATE_PREFIX + row.tx_id)),
    )
