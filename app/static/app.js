/* Bank Match – מסך האישור: לשוניות, חיפוש, מיון, חלונית פרטים, החלטות, סקירה ושליחה.
   הקובץ רק מכין החלטות ומציג. כל בדיקה אמיתית נעשית בשרת. */
(function () {
  "use strict";
  var T = window.BM_TEXT || {};
  var SYMBOLS = { ILS: "₪", USD: "$", EUR: "€" };
  var CERTAINTY_ORDER = { CERTAIN: 0, PROBABLE: 1, EXCEPTION: 2 };
  var DECISION_ORDER = { APPROVE: 0, APPLY_TO_OLDEST: 1, REJECT: 2, NONE: 3 };

  /* ---------- מצב טעינה בכל טופס ששולח לשרת ---------- */
  var busy = document.getElementById("busy");
  function showBusy(kind) {
    if (!busy) return;
    document.getElementById("busy-text").textContent = T[kind] || "";
    busy.hidden = false;
  }
  document.querySelectorAll("form[data-busy]").forEach(function (form) {
    if (form.id === "decisions-form") return; // נשלח רק מחלון הסקירה
    form.addEventListener("submit", function () {
      form.querySelectorAll("button[type=submit]").forEach(function (b) { b.disabled = true; });
      showBusy(form.dataset.busy);
    });
  });

  /* ---------- תוצאות: סינון ---------- */
  var resultsTable = document.getElementById("results-table");
  if (resultsTable) {
    document.querySelectorAll("[data-result-filter]").forEach(function (tab) {
      tab.addEventListener("click", function () {
        document.querySelectorAll("[data-result-filter]").forEach(function (t) { t.setAttribute("aria-selected", String(t === tab)); });
        var f = tab.dataset.resultFilter;
        resultsTable.querySelectorAll("tbody tr").forEach(function (tr) { tr.hidden = f !== "ALL" && tr.dataset.group !== f; });
      });
    });
  }

  var table = document.getElementById("rows");
  if (!table) return; // אין סביבת עבודה (אין ריצה / ריצה שהסתיימה)

  var tbody = table.querySelector(".card-list"); // כרטיס לכל העברה (במקום שורות טבלה)
  var rows = Array.prototype.slice.call(tbody.querySelectorAll(".row"));
  var decisions = {}; // tx_id -> APPROVE / REJECT / APPLY_TO_OLDEST (אין מפתח = ללא החלטה)
  var filter = "ALL";
  var query = "";
  var activeTx = null;
  var pinned = null; // תובנה / פריט שנבחר: רשימת מזהי העברות שרק הן מוצגות (null = הכל)

  function allowed(tr) { return (tr.dataset.allowed || "").split(","); }
  function visibleRows() { return rows.filter(function (tr) { return !tr.hidden; }); }

  /* ---------- סינון: לשונית + חיפוש ---------- */
  function applyFilter() {
    var shown = 0;
    rows.forEach(function (tr) {
      var okTab = filter === "ALL" || tr.dataset.certainty === filter;
      var okText = !query || tr.dataset.search.indexOf(query) !== -1;
      var okPin = !pinned || pinned.indexOf(tr.dataset.tx) !== -1;
      tr.hidden = !(okTab && okText && okPin);
      if (!tr.hidden) shown++;
    });
    document.getElementById("no-results").hidden = shown > 0;
  }
  document.querySelectorAll("[data-filter]").forEach(function (tab) {
    tab.addEventListener("click", function () {
      document.querySelectorAll("[data-filter]").forEach(function (t) { t.setAttribute("aria-selected", String(t === tab)); });
      filter = tab.dataset.filter;
      applyFilter();
    });
  });
  /* ---------- סיכום יומי: לחיצה על תובנה / פריט / ממצא מסננת את הטבלה להעברות שלו ---------- */
  var pinChip = document.getElementById("pin-chip");
  function pin(ids) {
    pinned = ids && ids.length ? ids : null;
    if (pinChip) pinChip.hidden = !pinned;
    if (pinned) {
      filter = "ALL";
      document.querySelectorAll("[data-filter]").forEach(function (t) { t.setAttribute("aria-selected", String(t.dataset.filter === "ALL")); });
    }
    applyFilter();
    if (pinned && pinned.length === 1) openDetail(pinned[0]); // פריט אחד - פותחים גם את הפרטים
    if (pinned) table.scrollIntoView({ behavior: "smooth", block: "start" });
  }
  document.querySelectorAll("[data-tx-ids]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var ids = (btn.dataset.txIds || "").split(",").filter(Boolean);
      if (ids.length) pin(ids);
    });
  });
  var pinClear = document.getElementById("pin-clear");
  if (pinClear) pinClear.addEventListener("click", function () { pin(null); });

  var search = document.getElementById("search");
  search.addEventListener("input", function () { query = search.value.trim().toLowerCase(); applyFilter(); });

  /* ---------- מיון ---------- */
  document.querySelectorAll(".sort").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var dir = btn.dataset.dir === "asc" ? "desc" : "asc";
      document.querySelectorAll(".sort").forEach(function (b) { delete b.dataset.dir; });
      btn.dataset.dir = dir;
      var key = btn.dataset.sort;
      var sign = dir === "asc" ? 1 : -1;
      rows.sort(function (a, b) {
        var va, vb;
        if (key === "amount") { va = parseFloat(a.dataset.amount); vb = parseFloat(b.dataset.amount); }
        else if (key === "certainty") { va = CERTAINTY_ORDER[a.dataset.certainty]; vb = CERTAINTY_ORDER[b.dataset.certainty]; }
        else { va = DECISION_ORDER[decisions[a.dataset.tx] || "NONE"]; vb = DECISION_ORDER[decisions[b.dataset.tx] || "NONE"]; }
        return (va - vb) * sign;
      });
      rows.forEach(function (tr) { tbody.appendChild(tr); });
    });
  });

  /* ---------- החלטות ---------- */
  function setDecision(tx, action) {
    if (!action || action === "LATER") delete decisions[tx]; else decisions[tx] = action;
    var tr = tbody.querySelector('.row[data-tx="' + CSS.escape(tx) + '"]');
    var current = decisions[tx] || "NONE";
    var cell = tr.querySelector(".cell-decision");
    cell.innerHTML = "";
    var badge = document.createElement("span");
    badge.className = "decision decision-" + current.toLowerCase();
    badge.textContent = T[current] || current;
    cell.appendChild(badge);
    tr.querySelectorAll("[data-quick]").forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.quick === current)); });
    tr.classList.toggle("is-decided", current !== "NONE");
    var panel = document.querySelector('[data-detail="' + CSS.escape(tx) + '"]');
    if (panel) panel.querySelectorAll("[data-action]").forEach(function (b) {
      b.setAttribute("aria-pressed", String(b.dataset.action === current || (current === "NONE" && b.dataset.action === "LATER")));
    });
    updateBar();
  }

  tbody.addEventListener("click", function (e) {
    var quick = e.target.closest("[data-quick]"); // כפתור החלטה בכרטיס: לחיצה שנייה מבטלת
    if (!quick) return;
    e.stopPropagation();
    var tx = quick.closest(".row").dataset.tx;
    setDecision(tx, decisions[tx] === quick.dataset.quick ? null : quick.dataset.quick);
  }, true);
  var selectCertain = document.getElementById("select-certain");
  if (selectCertain) selectCertain.addEventListener("click", function () {
    rows.forEach(function (tr) {
      if (tr.dataset.certainty === "CERTAIN" && allowed(tr).indexOf("APPROVE") !== -1 && !decisions[tr.dataset.tx]) setDecision(tr.dataset.tx, "APPROVE");
    });
  });

  /* ---------- חלונית פרטים ---------- */
  var workspace = document.getElementById("workspace");
  function openDetail(tx) {
    activeTx = tx;
    workspace.classList.add("has-detail");
    document.getElementById("detail-empty").hidden = true;
    document.querySelectorAll("[data-detail]").forEach(function (d) { d.hidden = d.dataset.detail !== tx; });
    rows.forEach(function (tr) { tr.classList.toggle("is-active", tr.dataset.tx === tx); });
  }
  function closeDetail() {
    activeTx = null;
    workspace.classList.remove("has-detail");
    document.querySelectorAll("[data-detail]").forEach(function (d) { d.hidden = true; });
    document.getElementById("detail-empty").hidden = false;
    rows.forEach(function (tr) { tr.classList.remove("is-active"); });
  }
  function step(delta) {
    var list = visibleRows();
    var i = list.findIndex(function (tr) { return tr.dataset.tx === activeTx; });
    var next = list[Math.min(Math.max(i + delta, 0), list.length - 1)];
    if (next) { openDetail(next.dataset.tx); next.focus({ preventScroll: false }); }
  }
  tbody.addEventListener("click", function (e) {
    if (e.target.closest("[data-quick]")) return;
    var tr = e.target.closest(".row");
    if (tr) openDetail(tr.dataset.tx);
  });
  tbody.addEventListener("keydown", function (e) {
    var tr = e.target.closest(".row");
    if (!tr || e.target.closest("input, button")) return;
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openDetail(tr.dataset.tx); }
    if (e.key === "ArrowDown") { e.preventDefault(); activeTx = tr.dataset.tx; step(1); }
    if (e.key === "ArrowUp") { e.preventDefault(); activeTx = tr.dataset.tx; step(-1); }
  });
  document.getElementById("detail-panel").addEventListener("click", function (e) {
    var nav = e.target.closest("[data-nav]");
    if (nav) {
      if (nav.dataset.nav === "close") closeDetail(); else step(nav.dataset.nav === "next" ? 1 : -1);
      return;
    }
    var act = e.target.closest("[data-action]");
    if (act && activeTx) {
      setDecision(activeTx, act.dataset.action);
      if (act.dataset.action !== "LATER") step(1); // עוברים לבאה – עבודה רציפה
    }
  });

  /* ---------- סרגל פעולות ---------- */
  function format(cur, amount) {
    return (SYMBOLS[cur] || cur + " ") + amount.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  }
  function totals() {
    var sums = {};
    rows.forEach(function (tr) {
      var d = decisions[tr.dataset.tx];
      if (d === "APPROVE" || d === "APPLY_TO_OLDEST") {
        // סכום לתצוגה בלבד (סנטים שלמים, בלי שגיאות עיגול); השרת רושם לפי ההצעה השמורה
        sums[tr.dataset.currency] = (sums[tr.dataset.currency] || 0) + Math.round(parseFloat(tr.dataset.amount) * 100);
      }
    });
    var parts = Object.keys(sums).map(function (c) { return format(c, sums[c] / 100); });
    return parts.length ? parts.join(" · ") : "—";
  }
  function counts() {
    var c = { approve: 0, manual: 0, none: 0 };
    rows.forEach(function (tr) {
      var d = decisions[tr.dataset.tx];
      if (d === "APPROVE" || d === "APPLY_TO_OLDEST") c.approve++; else if (d === "REJECT") c.manual++; else c.none++;
    });
    return c;
  }
  function updateBar() {
    var c = counts();
    document.getElementById("n-approve").textContent = c.approve;
    document.getElementById("n-manual").textContent = c.manual;
    document.getElementById("n-none").textContent = c.none;
    document.getElementById("bar-total").textContent = totals();
  }

  /* ---------- סקירה ושליחה ---------- */
  var dialog = document.getElementById("review");
  var form = document.getElementById("decisions-form");
  var approver = document.getElementById("approver");
  var errorBox = document.getElementById("review-error");
  var confirmBtn = document.getElementById("confirm-submit");
  var sending = false;

  document.getElementById("open-review").addEventListener("click", function () {
    var c = counts();
    document.getElementById("r-approve").textContent = c.approve;
    document.getElementById("r-manual").textContent = c.manual;
    document.getElementById("r-none").textContent = c.none;
    document.getElementById("r-total").textContent = totals();
    document.getElementById("review-approver").textContent = approver && approver.value.trim() ? (T.approverPrefix + ": " + approver.value.trim()) : "";
    var body = document.getElementById("review-rows");
    body.innerHTML = "";
    rows.forEach(function (tr) {
      var d = decisions[tr.dataset.tx];
      if (!d) return;
      var row = document.createElement("tr");
      [tr.dataset.tx, tr.dataset.customer, tr.dataset.money, T[d] || d].forEach(function (text, i) {
        var td = document.createElement("td");
        td.textContent = text;
        if (i === 0) { td.className = "mono"; td.dir = "ltr"; }
        if (i === 2) { td.className = "num"; td.dir = "ltr"; }
        row.appendChild(td);
      });
      body.appendChild(row);
    });
    var problem = !Object.keys(decisions).length ? T.nothing : (!approver || !approver.value.trim() ? T.needApprover : "");
    errorBox.textContent = problem;
    errorBox.hidden = !problem;
    confirmBtn.disabled = !!problem;
    dialog.showModal();
  });
  document.getElementById("close-review").addEventListener("click", function () { dialog.close(); });

  confirmBtn.addEventListener("click", function () {
    if (sending) return; // מניעת שליחה כפולה בצד הדפדפן (השרת והמסד מגנים בכל מקרה)
    sending = true;
    confirmBtn.disabled = true;
    var fields = document.getElementById("decision-fields");
    fields.innerHTML = "";
    Object.keys(decisions).forEach(function (tx) {
      var input = document.createElement("input");
      input.type = "hidden";
      input.name = "decision-" + tx; // רק העברה + פעולה. בלי סכומים.
      input.value = decisions[tx];
      fields.appendChild(input);
    });
    dialog.close();
    showBusy("posting");
    form.submit();
  });

  applyFilter();
  updateBar();
})();
