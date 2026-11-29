"""
מדיניות ההתאמה - כל הספים והכללים של סעיפים 4–8 במקום אחד.

המדיניות היא "חוברת הנהלים" - ערכים ולא פונקציות (זה לא ממשק).
אובייקט אחד שכל המנוע קורא ממנו, ולכן משנים כלל במקום אחד
(או בודקים סף אחר בניסוי) בלי לגעת בקוד ההתאמה.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from src.domain.money import Currency, Money
from src.engine.results import ExceptionReason


@dataclass(frozen=True)
class MatchPolicy:
    """הספים מסעיף 7 במדיניות + החלטות ה-52 עד ה-57."""

    # ---------- סינון (סעיף 4, ה-52) ----------
    internal_transfer_keywords: tuple[str, ...] = ("העברה בין חשבונות", "מסלול משלוחים")  # העברה פנימית / שם החברה -> מסוננת
    interest_keywords: tuple[str, ...] = ("ריבית",)  # ריבית -> מסוננת
    tax_refund_keywords: tuple[str, ...] = ("החזר מס", "רשות המסים")  # החזר מס -> מסוננת
    card_settlement_account: str = "ACC-04"  # חשבון הסליקה
    card_settlement_keyword: str = "סליקה"  # בחשבון הסליקה + המילה הזו -> חריג "לא נתמך"

    # ---------- זיהוי לקוח (סעיף 5, ה-53) ----------
    invoice_number_pattern: str = r"INV-\d{5}"  # איך נראה מספר חשבונית בטקסט הבנק
    fuzzy_accept: float = 90.0  # ציון דמיון שמספיק לזיהוי (סבירה)
    fuzzy_candidates: float = 75.0  # ציון שמספיק כדי להיות מועמד שנשלח למודל
    fuzzy_min_gap: float = 5.0  # שני לקוחות בהפרש קטן מזה -> לא בוחרים, שולחים למודל
    llm_quote_min_score: float = 70.0  # סימוכין מהמודל: דמיון מינימלי בין הציטוט לשם שבחר (ה-73)

    # ---------- מציאת חשבונית (סעיפים 6–8, ה-54 עד ה-57) ----------
    max_combination_size: int = 5  # עד כמה חשבוניות בצירוף אחד
    fee_limits: dict[Currency, Money] = field(  # עמלת בנק מקסימלית, לפי מטבע
        default_factory=lambda: {
            Currency.ILS: Money.of("25", Currency.ILS),  # העברה מקומית
            Currency.USD: Money.of("45", Currency.USD),  # בנק מתווך, דולר
            Currency.EUR: Money.of("40", Currency.EUR),  # בנק מתווך, אירו
        }
    )
    withholding_tolerance: Decimal = Decimal("1")  # סטייה מותרת בניכוי במקור (ביחידת מטבע)
    fx_match_tolerance: Decimal = Decimal("0.04")  # זיהוי חשבונית במט"ח: עד 4% מהצפוי (מרווח המרה של בנקים)
    fx_diff_tolerance: Decimal = Decimal("0.02")  # בקרה על הפרש שער: עד 2% = סבירה, מעל = חריג

    # ---------- הסברים והסיכום היומי (ה-80) ----------
    risk_exception_reasons: tuple[ExceptionReason, ...] = (  # חריגים שהם "דגל סיכון": כסף עלול להירשם למקום הלא נכון
        ExceptionReason.INVOICE_CONFLICT,
        ExceptionReason.AMBIGUOUS_MATCH,
        ExceptionReason.OVERPAYMENT,
    )
    duplicate_is_risk: bool = True  # חשד לתשלום כפול (possible_duplicate_of) = דגל סיכון
    max_exceptions_sent: int = 40  # ריצה גדולה: עד כמה חריגים מקבלים הסבר אישי מהמודל (השאר - תבנית, בכוונה)
    max_probables_sent: int = 40  # ועד כמה סבירות מקבלות "מה לבדוק"
    max_insights: int = 3  # תובנות בסיכום היומי - על היום כולו (פרטי העברה - בכרטיס שלה)
    max_priorities: int = 7  # פריטים בסדר הטיפול (דגלי סיכון נכנסים תמיד, גם מעבר לזה)
    max_customer_facts: int = 5  # ממצאי "לקוח בכמה שורות": רק הלקוחות עם הכי הרבה שורות
    max_fact_tx_in_prompt: int = 30  # בהודעה למודל: עד כמה מזהי תנועות לכל ממצא (הקישור נבדק מול הרשימה המלאה)
