const state = { selectedProblemId: null, activeTab: "annotation", codeStaleness: null };

function renderStaleBanner(staleness) {
  state.codeStaleness = staleness;
  const el = document.getElementById("stale-banner");
  if (staleness && staleness.stale) {
    el.style.display = "block";
    el.textContent = `⚠ Server code changed since this process started (${staleness.changed_files.join(", ")}) — ` +
      `restart the server (Ctrl+C, then python -m pipeline.server) before running, or you'll spend API budget on stale logic.`;
  } else {
    el.style.display = "none";
  }
}

async function api(path, opts) {
  const res = await fetch(path, opts);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

function renderMath(root) {
  if (window.renderMathInElement) {
    renderMathInElement(root, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "$", right: "$", display: false },
      ],
      throwOnError: false,
    });
  }
}

// ───────────────────────── setup ─────────────────────────

async function loadModels() {
  const models = await api("/api/models");
  const annSel = document.getElementById("annotator-select");
  const revSel = document.getElementById("reviewer-select");
  annSel.innerHTML = "";
  revSel.innerHTML = "";
  for (const m of models) {
    const o1 = document.createElement("option");
    o1.value = m.slug; o1.textContent = m.display_name;
    annSel.appendChild(o1);
    const o2 = document.createElement("option");
    o2.value = m.slug; o2.textContent = m.display_name;
    revSel.appendChild(o2);
  }
}

// ───────────────────────── sessions ─────────────────────────
//
// Five exam families run as five independent sessions, each with its own
// registry file and its own slice of the queue. The controls bar, dashboard,
// queue and review panel all follow ONE selected session rather than being
// replicated five times — five full review panels would not fit, and only one
// problem is ever being reviewed at a time anyway. The strip is what shows all
// five at once, including the four you are not currently looking at.

function selectedSession() {
  return state.selectedSession || "jee_advanced";
}

function sessionCardHtml(s) {
  const c = s.counts || {};
  const total = Object.values(c).reduce((a, b) => a + b, 0);
  const badge = s.running ? `<span class="badge running">running</span>`
                          : `<span class="badge">idle</span>`;
  const auto = s.auto_mode ? `<span class="pill flagged">AUTO</span>` : "";
  const missing = s.registry.exists ? "" : `<span class="pill flagged">no registry</span>`;
  return `<div class="session-card ${selectedSession() === s.key ? "selected" : ""}"
               data-session="${s.key}">
    <div class="session-head">
      <strong>${s.display_name}</strong> ${badge} ${auto} ${missing}
    </div>
    <div class="session-meta">
      ${c.DONE || 0}/${total} done · pending ${c.PENDING || 0} · awaiting ${c.AWAITING_HUMAN || 0}
      · flagged ${c.FLAGGED || 0}
    </div>
    <div class="session-meta">
      ${s.registry.types}T / ${s.registry.theorems}Th (gen ${s.registry.generation})
      · $${(s.cost_usd || 0).toFixed(2)}
    </div>
    <div class="session-actions">
      <button class="session-start" data-session="${s.key}" ${s.running ? "disabled" : ""}>Start</button>
      <button class="session-stop" data-session="${s.key}" ${s.running ? "" : "disabled"}>Stop</button>
    </div>
  </div>`;
}

async function refreshSessions() {
  const d = await api("/api/sessions");
  state.sessions = d.sessions;
  renderStaleBanner(d.code_staleness);
  const strip = document.getElementById("session-strip");
  strip.innerHTML = d.sessions.map(sessionCardHtml).join("");

  strip.querySelectorAll(".session-card").forEach((el) => {
    el.addEventListener("click", (ev) => {
      if (ev.target.closest("button")) return;   // Start/Stop handle themselves
      if (state.selectedSession === el.dataset.session) return;
      state.selectedSession = el.dataset.session;
      state.selectedProblemId = null;
      refreshSessions();
      refreshDashboard();
      refreshQueue();
    });
  });
  strip.querySelectorAll(".session-start").forEach((b) => {
    b.addEventListener("click", async () => {
      // Same staleness gate the single Start button had: edited backend code
      // needs a restart, and running on stale logic burns real API spend.
      if (state.codeStaleness && state.codeStaleness.stale && !confirm(
        `Server code changed since this process started `
        + `(${state.codeStaleness.changed_files.join(", ")}). `
        + `Backend edits only take effect on restart — start anyway?`)) return;
      await api(`/api/session/${b.dataset.session}/start`, { method: "POST" });
      refreshSessions();
    });
  });
  strip.querySelectorAll(".session-stop").forEach((b) => {
    b.addEventListener("click", async () => {
      await api(`/api/session/${b.dataset.session}/stop`, { method: "POST" });
      refreshSessions();
    });
  });

  const label = document.getElementById("active-session-label");
  const sel = d.sessions.find((s) => s.key === selectedSession());
  if (label && sel) label.textContent = sel.display_name;
}

async function pushConfig(autoMode) {
  const maxTokens = parseInt(document.getElementById("max-tokens-input").value, 10);
  await api(`/api/session/${selectedSession()}/configure`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      annotator_slug: document.getElementById("annotator-select").value,
      reviewer_slug: document.getElementById("reviewer-select").value,
      max_tokens: Number.isFinite(maxTokens) ? maxTokens : null,
      auto_mode: autoMode,
    }),
  });
  refreshDashboard();
}

document.getElementById("apply-config-btn").addEventListener("click", () => pushConfig(null));

// Turning this on hands the accept/reject decision to the reviewer model and
// spends unattended, so it confirms once on the way on — never on the way off,
// since stopping an autonomous run should never be the harder action.
document.getElementById("auto-mode-toggle").addEventListener("change", async (ev) => {
  const on = ev.target.checked;
  if (on) {
    const reviewer = document.getElementById("reviewer-select").value;
    const ok = confirm(
      `Auto mode: run with NO human gate.\n\n` +
      `${reviewer} reviews every problem and its verdict becomes the decision — accepted types ` +
      `and theorems merge straight into the live registry with no one reading them first. ` +
      `Problems already parked for your review get drained through it too.\n\n` +
      `Rejections loop back as correction rounds (capped at ${state.autoMaxRounds || 2} review ` +
      `rounds per problem, then FLAGGED). This spends API budget unattended until you stop it.\n\n` +
      `Turn auto mode on?`);
    if (!ok) { ev.target.checked = false; return; }
  }
  await pushConfig(on);
});

function renderAutoModeBanner(d) {
  state.autoMaxRounds = d.auto_max_rounds;
  const toggle = document.getElementById("auto-mode-toggle");
  if (document.activeElement !== toggle) toggle.checked = !!d.auto_mode;
  const el = document.getElementById("auto-mode-banner");
  if (d.auto_mode) {
    el.style.display = "block";
    el.textContent = `⚡ AUTO MODE — no human gate. ${d.reviewer_slug} decides every proposal and ` +
      `merges accepted ones into the registry itself. Registry entries and proposals record it as ` +
      `the approver, not you.`;
  } else {
    el.style.display = "none";
  }
}

document.getElementById("enqueue-btn").addEventListener("click", async () => {
  const n = parseInt(document.getElementById("enqueue-n").value, 10) || 30;
  // Enqueues into the SELECTED session only; the server filters by that
  // session's books, so this can never load another family's problems into
  // a queue whose worker would annotate them against the wrong registry.
  const res = await api(`/api/session/${selectedSession()}/enqueue`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ limit: n, corpus: "training" }),
  });
  alert(`Enqueued ${res.enqueued} problem(s) into ${selectedSession()}.`);
  refreshSessions();
  refreshDashboard();
});

document.getElementById("preview-next-btn").addEventListener("click", async () => {
  const btn = document.getElementById("preview-next-btn");
  btn.disabled = true;
  try {
    const p = await api(`/api/next_problem_preview?session=${encodeURIComponent(selectedSession())}`);
    if (!p.problem_id) {
      alert("Nothing left to preview — every eligible problem is already in the queue or done.");
      return;
    }
    document.getElementById("preview-title").textContent =
      `${p.problem_id} ${p.enqueued ? "(already queued)" : "(next up if you enqueue)"}`;
    document.getElementById("preview-image").src = p.image_url;
    document.getElementById("preview-meta").textContent = `${p.book} · ${p.chapter} · ${p.topic}`;
    document.getElementById("preview-overlay").style.display = "flex";
  } finally {
    btn.disabled = false;
  }
});
document.getElementById("preview-close-btn").addEventListener("click", () => {
  document.getElementById("preview-overlay").style.display = "none";
});
document.getElementById("preview-overlay").addEventListener("click", (e) => {
  if (e.target.id === "preview-overlay") document.getElementById("preview-overlay").style.display = "none";
});

document.getElementById("start-btn").addEventListener("click", async () => {
  if (state.codeStaleness && state.codeStaleness.stale) {
    const proceed = confirm(
      `Server code changed since this process started (${state.codeStaleness.changed_files.join(", ")}) ` +
      `and was never restarted — starting now will run stale logic and spend API budget on it.\n\n` +
      `Cancel this, restart the server (Ctrl+C, then python -m pipeline.server), and try again.\n\n` +
      `Start anyway?`
    );
    if (!proceed) return;
  }
  const res = await api(`/api/session/${selectedSession()}/start`, { method: "POST" });
  if (res.code_staleness) renderStaleBanner(res.code_staleness);
  refreshSessions();
  refreshDashboard();
});
document.getElementById("stop-btn").addEventListener("click", async () => {
  await api(`/api/session/${selectedSession()}/stop`, { method: "POST" });
  refreshSessions();
  refreshDashboard();
});

// ───────────────────────── dashboard ─────────────────────────

function tile(label, value, sub) {
  return `<div class="stat-tile"><div class="label">${label}</div>
    <div class="value">${value}</div><div class="sub">${sub || ""}</div></div>`;
}

async function refreshDashboard() {
  const d = await api(`/api/session/${selectedSession()}/dashboard`);
  renderStaleBanner(d.code_staleness);
  renderAutoModeBanner(d);
  const ind = document.getElementById("run-indicator");
  ind.textContent = d.running ? "running" : "idle";
  ind.className = "badge" + (d.running ? " running" : "");

  // Sync from server state (another tab/device may have changed it) without
  // clobbering whatever's mid-edit in this tab right now.
  const maxTokensInput = document.getElementById("max-tokens-input");
  if (document.activeElement !== maxTokensInput && d.max_tokens != null) {
    maxTokensInput.value = d.max_tokens;
  }
  // The model selects were never synced, so they sat on whichever option
  // happened to be first (gemini-3-1-pro) no matter what the server was
  // actually configured with. Cosmetic until something POSTs configure
  // without the user having touched them — then the displayed-but-wrong slug
  // gets written back as real config, silently swapping the annotator
  // mid-run. Every configure caller sends both slugs, so they must show the
  // truth at all times, not just after someone opens the dropdown.
  for (const [id, slug] of [["annotator-select", d.annotator_slug],
                             ["reviewer-select", d.reviewer_slug]]) {
    const sel = document.getElementById(id);
    if (slug && document.activeElement !== sel && sel.value !== slug) sel.value = slug;
  }

  const sc = d.status_counts || {};
  const done = sc.DONE || 0;
  const total = d.total_problems || 0;
  const cost = d.cost || {};

  document.getElementById("dashboard").innerHTML = [
    tile("Progress", `${done}/${total}`,
      `pending ${sc.PENDING||0} · annotating ${sc.ANNOTATING||0} · awaiting ${sc.AWAITING_HUMAN||0} · flagged ${sc.FLAGGED||0}`),
    tile("Registry", `${d.registry.types}T / ${d.registry.theorems}Th`,
      `${d.registry.path} · gen ${d.registry.generation}`),
    tile("Total spend", `$${cost.total_cost_usd.toFixed(2)}`, `${cost.total_calls} calls`),
    tile("Avg $ / problem", `$${(d.avg_cost_per_problem||0).toFixed(3)}`, ""),
    tile("Last problem $", d.last_problem_cost != null ? `$${d.last_problem_cost.toFixed(3)}` : "—", ""),
    tile("Avg $ / call", `$${(cost.avg_cost_per_call||0).toFixed(4)}`, ""),
  ].join("");
}

// ───────────────────────── queue ─────────────────────────

function queueItemHtml(row) {
  const badges = [];
  if (row.new_types) badges.push(`<span class="pill type">+${row.new_types}T</span>`);
  if (row.new_theorems) badges.push(`<span class="pill theorem">+${row.new_theorems}Th</span>`);
  if (row.status === "FLAGGED") badges.push(`<span class="pill flagged">FLAGGED</span>`);
  return `<div class="queue-item ${state.selectedProblemId === row.problem_id ? "selected" : ""}"
              data-id="${row.problem_id}">
    <div class="pid">${row.problem_id}</div>
    <div class="meta">${row.chapter} · ${row.topic} <span class="status-tag">${row.status}</span></div>
    <div class="badges">${badges.join("")}</div>
  </div>`;
}

async function refreshQueue() {
  const status = document.getElementById("queue-status-filter").value;
  const q = await api(`/api/problems?status=${encodeURIComponent(status)}`
                      + `&session=${encodeURIComponent(selectedSession())}`);
  const list = document.getElementById("queue-list");
  list.innerHTML = q.problems.length
    ? q.problems.map(queueItemHtml).join("")
    : `<div style="color:var(--muted);font-size:12px">Nothing here.</div>`;
  list.querySelectorAll(".queue-item").forEach((el) => {
    el.addEventListener("click", () => selectProblem(el.dataset.id));
  });
}

// ───────────────────────── review panel ─────────────────────────

function stepCardHtml(step) {
  const status = step.verify_status || (step.verified === true ? "PASS" : step.verified === false ? "FAIL" : "UNVERIFIED");
  return `<div class="step-card">
    <div class="head">
      <strong>Step ${step.step_number} — ${step.type_id}</strong>
      <span class="verdict ${status}">${status}</span>
    </div>
    <div class="thought">${step.thought || ""}</div>
    <div class="io">inputs: <code>${escapeHtml(JSON.stringify(step.inputs || {}))}</code></div>
    <div class="io">claimed_result: <code>${escapeHtml(String(step.claimed_result || ""))}</code></div>
    ${step.error_detail ? `<div class="io" style="color:var(--fail)">error: ${escapeHtml(step.error_detail)}</div>` : ""}
  </div>`;
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function renderAnnotationTab(detail) {
  const ann = detail.annotation;
  if (!ann) return "<p>No annotation yet.</p>";
  const steps = (ann.solution_steps || []).map(stepCardHtml).join("");
  const summary = ann.summary || {};
  return `<div style="margin-bottom:10px;font-size:12px;color:var(--muted)">
      correct_answer: <strong>${escapeHtml(String(ann.correct_answer||""))}</strong> ·
      steps: ${summary.total_steps||0} · unique types: ${summary.unique_types_used||0} ·
      coverage: ${summary.type_coverage != null ? summary.type_coverage.toFixed(2) : "?"}
    </div>${steps}`;
}

function renderTranscriptionTab(detail) {
  const t = (detail.annotation || {}).transcription;
  if (!t) return "<p>No transcription captured.</p>";
  return `<div class="step-card">
    <div class="head"><strong>Problem statement</strong></div>
    <div>${t.problem_statement || ""}</div>
  </div>
  <div class="step-card">
    <div class="head"><strong>Book solution</strong></div>
    <div>${t.book_solution || ""}</div>
  </div>
  <div class="step-card">
    <div class="head"><strong>Final answer</strong> <span class="pill">${t.confidence || "?"} confidence</span></div>
    <div>${t.final_answer_from_book || ""}</div>
    ${t.confidence_note ? `<div class="thought">${t.confidence_note}</div>` : ""}
  </div>`;
}

const DECIDED_LABELS = {
  HUMAN_ACCEPTED: "accepted", HUMAN_REJECTED: "rejected",
  AUTO_ACCEPTED: "accepted", AUTO_REJECTED: "rejected",
  MERGED: "merged into registry", STAGED_FOR_ENGINEERING: "staged for engineering",
};

// Decided proposals are read-only history, but they have to be visible: in
// auto mode nobody ever saw them at decision time, so this tab is the only
// place the reviewer's call can be audited after the fact.
function renderDecidedProposals(decided) {
  if (!decided.length) return "";
  return `<h3 style="font-size:12px;color:var(--muted);margin:14px 0 6px">Already decided</h3>` +
    decided.map((p) => {
      const auto = (p.status || "").startsWith("AUTO_") ||
                    (p.decided_by && p.decided_by !== "human");
      const outcome = DECIDED_LABELS[p.status] || p.status;
      const rejected = p.status === "AUTO_REJECTED" || p.status === "HUMAN_REJECTED";
      return `<div class="proposal-card decided">
        <div class="head"><strong>${p.kind.toUpperCase()}: ${escapeHtml(p.proposal_id)}</strong>
          <span class="verdict-tag ${rejected ? "REJECT" : "ACCEPT"}">${escapeHtml(outcome)}</span>
          <span class="pill ${auto ? "auto" : ""}">${auto
            ? `auto · ${escapeHtml(p.decided_by || "reviewer")}`
            : "by you"}</span>
        </div>
        ${p.human_feedback ? `<div class="thought">${escapeHtml(p.human_feedback)}</div>` : ""}
      </div>`;
    }).join("");
}

function renderProposalsTab(detail) {
  const pending = detail.proposals.filter((p) => p.status === "PENDING");
  const decided = detail.proposals.filter((p) => p.status !== "PENDING");
  if (!pending.length) {
    return (decided.length ? "" : "<p>No proposals pending on this problem.</p>") +
           renderDecidedProposals(decided);
  }
  return pending.map((p) => `
    <div class="proposal-card" data-row-id="${p.id}">
      <div class="head"><strong>${p.kind.toUpperCase()}: ${p.proposal_id}</strong>
        ${p.requires_new_verify_method ? `<span class="pill needs-method">⚙ needs new verify method</span>` : ""}
      </div>
      ${p.requires_new_verify_method ? `<div class="dup-warning">This type can't be checked by any existing
        verify strategy. Accepting it stages it under staging/needs_new_verify_method/ for engineering —
        it will NOT be merged into the live registry until someone implements and promotes it
        (see pipeline/promote_verify_method.py).</div>` : ""}
      <pre>${escapeHtml(JSON.stringify(p.payload, null, 2))}</pre>
      ${p.justification ? `<div><em>Justification:</em> ${escapeHtml(p.justification)}</div>` : ""}
      ${p.duplicate_warning ? `<div class="dup-warning">⚠ ${escapeHtml(p.duplicate_warning)}</div>` : ""}
      ${p.llm_review_decision ? `
        <div class="review-verdict-card" style="margin-top:8px">
          <div class="head"><strong>${escapeHtml(p.llm_reviewer_slug || "Reviewer")} says</strong>
            <span class="verdict-tag ${p.llm_review_decision}">${escapeHtml(p.llm_review_decision)}</span></div>
          <div class="thought">${escapeHtml(p.llm_review_rationale || "")}</div>
          ${p.llm_review_decision === "REJECT" ? `
            <button type="button" class="use-feedback-btn" data-row-id="${p.id}"
                    data-rationale="${escapeHtml(p.llm_review_rationale || "")}">Use this as my feedback</button>
          ` : ""}
          ${p.llm_amended_proposal ? (p.amendment_applied ? `
            <div class="amendment-applied">✓ Amendment applied — the proposal shown above is
              ${escapeHtml(p.llm_reviewer_slug || "the reviewer")}'s amended version, and accepting
              commits that. Reject instead if you want Qwen's original back.</div>
          ` : `
            <div style="margin-top:6px">
              <em>Suggested fix:</em>
              <pre>${escapeHtml(JSON.stringify(p.llm_amended_proposal, null, 2))}</pre>
              <button type="button" class="apply-amendment-btn" data-row-id="${p.id}">Apply this amendment</button>
            </div>
          `) : ""}
        </div>` : ""}
      <div class="decision-row">
        <label><input type="radio" name="decision-${p.id}" value="accept" checked> Accept${p.requires_new_verify_method ? " (stage for engineering)" : ""}</label>
        <label><input type="radio" name="decision-${p.id}" value="reject"> Reject</label>
        <textarea placeholder="Feedback (used to prompt a revision if rejected)"></textarea>
      </div>
    </div>`).join("") + renderDecidedProposals(decided);
}

function renderReviewerTab(detail) {
  if (!detail.latest_review) {
    return `<p style="color:var(--muted)">No LLM review requested for this problem yet. It's optional —
      commit directly if you're confident, or click "Request LLM Review" below for a second opinion first.</p>`;
  }
  const r = detail.latest_review;
  const when = detail.latest_review_at ? new Date(detail.latest_review_at * 1000).toLocaleString() : "";
  const parts = [`<div style="font-size:11px;color:var(--muted);margin-bottom:8px">
    Reviewed by ${escapeHtml(detail.latest_review_reviewer_slug || "?")} at ${when}</div>`];

  for (const pr of r.proposal_reviews || []) {
    parts.push(`<div class="review-verdict-card">
      <div class="head"><strong>${escapeHtml(pr.proposal_id)}</strong>
        <span class="verdict-tag ${pr.decision}">${pr.decision}</span></div>
      <div class="thought">${escapeHtml(pr.rationale || "")}</div>
    </div>`);
  }
  const sanity = r.sanity_check || {};
  if (sanity.ran) {
    parts.push(`<div class="review-verdict-card">
      <div class="head"><strong>Sanity check</strong>
        <span class="verdict-tag ${sanity.verdict}">${sanity.verdict}</span></div>
      <div class="thought">${escapeHtml(sanity.notes || "")}</div>
    </div>`);
  }
  return parts.join("");
}

function renderConversationTab(detail) {
  return detail.conversation.map((m) => {
    const text = typeof m.content === "string" ? m.content
      : (m.content || []).map((c) => c.text || "[image]").join("\n");
    return `<div class="msg-turn ${m.role}"><div class="role">${m.role}</div>${escapeHtml(text).slice(0, 4000)}</div>`;
  }).join("");
}

const STATUS_MESSAGES = {
  DONE: (d) => `✓ DONE — saved to type_annotations/${d.book}/${d.problem_id}.json`,
  FLAGGED: (d) => `⚠ FLAGGED — ${d.error || "retry budget exhausted"}`,
  AWAITING_HUMAN: () => `⏸ Awaiting your review of the proposal(s) below.`,
  PENDING: () => `⏳ Queued, not started yet.`,
  ANNOTATING: () => `⏳ In progress — annotating.`,
  CORRECTING: () => `⏳ In progress — revising after feedback.`,
};

async function selectProblem(problemId) {
  state.selectedProblemId = problemId;
  document.querySelectorAll(".queue-item").forEach((el) => el.classList.toggle("selected", el.dataset.id === problemId));

  const detail = await api(`/api/problem/${encodeURIComponent(problemId)}`);
  document.getElementById("review-empty").style.display = "none";
  document.getElementById("review-content").style.display = "flex";
  document.getElementById("review-image").src = detail.image_url;
  // Training-corpus problems carry the official solution as a second crop —
  // the annotation is a transcription of it, so reviewing without it visible
  // means judging a solution path you can't see.
  const solutionWrap = document.getElementById("review-solution-wrap");
  if (detail.solution_image_url) {
    document.getElementById("review-solution-image").src = detail.solution_image_url;
    solutionWrap.style.display = "block";
  } else {
    solutionWrap.style.display = "none";
  }

  document.getElementById("tab-annotation").innerHTML = renderAnnotationTab(detail);
  document.getElementById("tab-transcription").innerHTML = renderTranscriptionTab(detail);
  document.getElementById("tab-proposals").innerHTML = renderProposalsTab(detail);
  document.getElementById("tab-reviewer").innerHTML = renderReviewerTab(detail);
  document.getElementById("tab-conversation").innerHTML = renderConversationTab(detail);
  renderMath(document.getElementById("review-detail-pane"));

  const banner = document.getElementById("status-banner");
  banner.className = detail.status;
  banner.textContent = (STATUS_MESSAGES[detail.status] || (() => detail.status))(detail);

  const bar = document.getElementById("decision-bar");
  const hasPendingProposals = detail.proposals.some((p) => p.status === "PENDING");
  const hasDecidedProposals = detail.proposals.some((p) => p.status === "HUMAN_ACCEPTED" || p.status === "HUMAN_REJECTED");
  const buttons = [];

  if (detail.status === "AWAITING_HUMAN") {
    // LLM review is optional and human-initiated — never triggered
    // automatically. A confident human can skip straight to submit/commit.
    buttons.push(`<button class="request-review" id="request-review-btn">Request LLM review</button>`);
    if (hasPendingProposals) {
      buttons.push(`<button class="submit" id="submit-decisions-btn">Submit decisions</button>`);
    } else {
      buttons.push(`<button class="commit" id="commit-btn">Commit</button>`);
    }
  }
  if (detail.status === "FLAGGED" && hasDecidedProposals) {
    // A decision was submitted (accept/reject) and the correction round that
    // followed flagged out — not a full revert (no version history), but
    // puts the proposals back to PENDING with feedback/reviewer opinion
    // intact so the decision can be resubmitted without retyping anything.
    buttons.push(`<button class="request-review" id="revert-btn">Revert to decision point</button>`);
  }
  buttons.push(`<button class="rerun" id="rerun-btn">Rerun ${detail.status === "AWAITING_HUMAN" ? "from scratch instead" : "this problem"}</button>`);
  bar.innerHTML = buttons.join("");

  const requestBtn = document.getElementById("request-review-btn");
  if (requestBtn) requestBtn.addEventListener("click", () => requestReview(problemId));
  const revertBtn = document.getElementById("revert-btn");
  if (revertBtn) revertBtn.addEventListener("click", () => revertToDecisionPoint(problemId));
  const submitBtn = document.getElementById("submit-decisions-btn");
  if (submitBtn) submitBtn.addEventListener("click", () => submitDecisions(problemId));
  const commitBtn = document.getElementById("commit-btn");
  if (commitBtn) commitBtn.addEventListener("click", () => submitCommit(problemId));
  document.getElementById("rerun-btn").addEventListener("click", () => submitRerun(problemId));
}

async function requestReview(problemId) {
  const btn = document.getElementById("request-review-btn");
  if (btn) { btn.disabled = true; btn.textContent = "Requesting…"; }
  await api(`/api/problem/${encodeURIComponent(problemId)}/request_review`, { method: "POST" });
  await selectProblem(problemId);  // refresh the whole detail view, including the Reviewer tab
  document.querySelector('.tab-btn[data-tab="reviewer"]').click();
}

async function submitCommit(problemId) {
  await api(`/api/problem/${encodeURIComponent(problemId)}/commit`, { method: "POST" });
  document.getElementById("review-content").style.display = "none";
  document.getElementById("review-empty").style.display = "block";
  document.getElementById("review-empty").textContent = "Committed. Select the next item.";
  refreshQueue();
  refreshDashboard();
}

async function submitDecisions(problemId) {
  const cards = document.querySelectorAll("#tab-proposals .proposal-card");
  const decisions = [];
  cards.forEach((card) => {
    const rowId = parseInt(card.dataset.rowId, 10);
    const checked = card.querySelector("input[type=radio]:checked");
    const feedback = card.querySelector("textarea").value;
    decisions.push({ proposal_row_id: rowId, decision: checked.value, feedback });
  });
  await api(`/api/problem/${encodeURIComponent(problemId)}/decide`, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ decisions }),
  });
  document.getElementById("review-content").style.display = "none";
  document.getElementById("review-empty").style.display = "block";
  document.getElementById("review-empty").textContent = "Decision submitted — pipeline resumed. Select the next item.";
  refreshQueue();
  refreshDashboard();
}

async function submitRerun(problemId) {
  if (!confirm(`Rerun ${problemId} from scratch? This clears its conversation, annotation, and any pending proposals, and re-queues it as PENDING. Past cost stays on the ledger.`)) {
    return;
  }
  await api(`/api/problem/${encodeURIComponent(problemId)}/rerun`, { method: "POST" });
  document.getElementById("review-content").style.display = "none";
  document.getElementById("review-empty").style.display = "block";
  document.getElementById("review-empty").textContent =
    `${problemId} reset to PENDING. Click Start (if not already running) to process it.`;
  refreshQueue();
  refreshDashboard();
}

async function revertToDecisionPoint(problemId) {
  if (!confirm(`Revert ${problemId} to its decision point? This is NOT a full undo — there's no version `+
               `history, so the current annotation/conversation stay as they are (whatever the correction `+
               `round that flagged left behind). What it DOES do: puts any accepted/rejected proposals back `+
               `to PENDING with your typed feedback and the reviewer's opinion intact, and returns the `+
               `problem to Awaiting Review so you can resubmit your decision.`)) {
    return;
  }
  const res = await api(`/api/problem/${encodeURIComponent(problemId)}/revert_to_decision`, { method: "POST" });
  await selectProblem(problemId);
  refreshQueue();
  refreshDashboard();
}

document.getElementById("queue-status-filter").addEventListener("change", refreshQueue);

// ───────────────────────── tabs ─────────────────────────

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    document.querySelectorAll(".tab-panel").forEach((p) => (p.style.display = "none"));
    document.getElementById(`tab-${btn.dataset.tab}`).style.display = "block";
  });
});

// ───────────────────────── proposal card actions ─────────────────────────
//
// Delegated once onto the static #tab-proposals panel rather than bound to
// each button, because selectProblem() replaces this panel's innerHTML on
// every render — including the render the amendment handler itself triggers.
// Bound per-node, the surviving buttons were references to nodes the next
// render had already detached, so applying two amendments back to back left
// the later buttons inert. Delegation survives any number of re-renders.
let amendmentInFlight = false;

document.getElementById("tab-proposals").addEventListener("click", async (ev) => {
  const feedbackBtn = ev.target.closest(".use-feedback-btn");
  if (feedbackBtn) {
    const card = feedbackBtn.closest(".proposal-card");
    card.querySelector('input[type=radio][value="reject"]').checked = true;
    card.querySelector("textarea").value = feedbackBtn.dataset.rationale;
    return;
  }

  const applyBtn = ev.target.closest(".apply-amendment-btn");
  if (!applyBtn) return;
  // Serialized: each apply re-renders the panel, so overlapping clicks would
  // race two selectProblem() calls against the same containers.
  if (amendmentInFlight) return;
  amendmentInFlight = true;
  applyBtn.disabled = true;

  const problemId = state.selectedProblemId;
  try {
    await api(`/api/problem/${encodeURIComponent(problemId)}/proposal/${applyBtn.dataset.rowId}/apply_amendment`,
              { method: "POST" });
    await selectProblem(problemId);
    document.querySelector('.tab-btn[data-tab="proposals"]').click();
  } catch (e) {
    // api() throws on any non-OK response and nothing used to catch it here,
    // so a rejected request surfaced as the button silently doing nothing.
    applyBtn.disabled = false;
    alert(`Could not apply amendment: ${e.message}`);
  } finally {
    amendmentInFlight = false;
  }
});

// ───────────────────────── live updates ─────────────────────────

function connectEvents() {
  const es = new EventSource("/api/events");
  es.onmessage = () => {
    refreshDashboard();
    refreshQueue();
  };
  es.onerror = () => setTimeout(connectEvents, 3000);
}

// ───────────────────────── pilot view ─────────────────────────
//
// Fully automated by design — pilot/run_pilot.py never touches
// ProductionOrchestrator, so there is no accept/reject step anywhere in
// this flow. This view exists purely for visibility (a live grid of what's
// been produced, so a bad run is obvious before it burns the rest of the
// budget) and a stop valve (pause/resume/stop). Disk stays the source of
// truth; polling /api/pilot/status just re-reads it each time.

let pilotPollHandle = null;
let pilotSelectedCell = null;
let productionPollHandles = [];

// Only the active view polls. Both used to run unconditionally in the
// background regardless of which tab was showing — three separate 4-5s
// poll loops (dashboard, queue, pilot status) all hitting the same SQLite
// connection concurrently with the pilot worker thread's own writes was a
// real contributor to the console appearing to hang while a pilot run was
// active (see store.py's WAL-mode comment for the other half of this fix).
function switchView(view) {
  document.getElementById("production-view").style.display = view === "production" ? "" : "none";
  document.getElementById("pilot-view").style.display = view === "pilot" ? "" : "none";
  document.getElementById("view-production-btn").classList.toggle("active", view === "production");
  document.getElementById("view-pilot-btn").classList.toggle("active", view === "pilot");

  if (view === "pilot") {
    productionPollHandles.forEach(clearInterval);
    productionPollHandles = [];
    if (!pilotPollHandle) {
      refreshPilotStatus();
      pilotPollHandle = setInterval(refreshPilotStatus, 4000);
    }
  } else {
    if (pilotPollHandle) {
      clearInterval(pilotPollHandle);
      pilotPollHandle = null;
    }
    if (!productionPollHandles.length) {
      refreshSessions();
      refreshDashboard();
      refreshQueue();
      productionPollHandles = [
        setInterval(refreshSessions, 5000),
        setInterval(refreshDashboard, 5000),
        setInterval(refreshQueue, 5000),
      ];
    }
  }
}
document.getElementById("view-production-btn").addEventListener("click", () => switchView("production"));
document.getElementById("view-pilot-btn").addEventListener("click", () => switchView("pilot"));

async function loadPilotModelPickers() {
  const models = await api("/api/models");
  const annList = document.getElementById("pilot-annotators-list");
  const revList = document.getElementById("pilot-reviewers-list");
  const refSelect = document.getElementById("pilot-reference-annotator");
  annList.innerHTML = "";
  revList.innerHTML = "";
  refSelect.innerHTML = "";
  for (const m of models) {
    annList.innerHTML += `<label><input type="checkbox" class="pilot-ann-cb" value="${m.slug}" checked> ${m.display_name}</label>`;
    revList.innerHTML += `<label><input type="checkbox" class="pilot-rev-cb" value="${m.slug}" checked> ${m.display_name}</label>`;
    refSelect.innerHTML += `<option value="${m.slug}">${m.display_name}</option>`;
  }
}

function gatherPilotConfig() {
  const annotators = [...document.querySelectorAll(".pilot-ann-cb:checked")].map((c) => c.value);
  const reviewers = [...document.querySelectorAll(".pilot-rev-cb:checked")].map((c) => c.value);
  const book = document.getElementById("pilot-book").value.trim();
  const maxTokens = parseInt(document.getElementById("pilot-max-tokens").value, 10);
  return {
    n: parseInt(document.getElementById("pilot-n").value, 10) || 30,
    annotators, reviewers,
    variant: document.getElementById("pilot-variant").value,
    reference_annotator: document.getElementById("pilot-reference-annotator").value || null,
    book: book || null,
    max_tokens: Number.isFinite(maxTokens) ? maxTokens : null,
    skip_reviews: document.getElementById("pilot-skip-reviews").checked,
  };
}

document.getElementById("pilot-estimate-btn").addEventListener("click", async () => {
  const cfg = gatherPilotConfig();
  if (!cfg.annotators.length || !cfg.reviewers.length) {
    alert("Pick at least one annotator and one reviewer.");
    return;
  }
  const out = document.getElementById("pilot-estimate-result");
  out.textContent = "Estimating…";
  try {
    const est = await api("/api/pilot/estimate", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(cfg),
    });
    const lines = [
      `${est.n_problems_selected}/${est.n_problems_requested} problem(s) selected.`,
      `${est.n_annotation_cells} of ${est.n_annotation_cells_total} annotation cell(s) missing, ` +
      `${est.n_review_cells} of ${est.n_review_cells_total} review cell(s) missing.`,
      ...Object.entries(est.by_model).map(([k, v]) =>
        `  ${k}  x${v.n}  ~$${v.cost_usd.toFixed(2)}  ($${v.per_unit.toFixed(4)}/unit)`),
      `TOTAL: ~$${est.total_usd.toFixed(2)}  (+/-60% — priors, not measurements)`,
    ];
    out.textContent = lines.join("\n");
  } catch (e) {
    out.textContent = "Error: " + e.message;
  }
});

document.getElementById("pilot-start-btn").addEventListener("click", async () => {
  const cfg = gatherPilotConfig();
  if (!cfg.annotators.length || !cfg.reviewers.length) {
    alert("Pick at least one annotator and one reviewer.");
    return;
  }
  if (!confirm("Start the pilot with this configuration? This spends real API budget with no human gate.")) return;
  await api("/api/pilot/start", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(cfg),
  });
  refreshPilotStatus();
});

document.getElementById("pilot-pause-btn").addEventListener("click", async () => {
  await api("/api/pilot/pause", { method: "POST" });
  refreshPilotStatus();
});
document.getElementById("pilot-resume-btn").addEventListener("click", async () => {
  await api("/api/pilot/resume", { method: "POST" });
  refreshPilotStatus();
});
document.getElementById("pilot-stop-btn").addEventListener("click", async () => {
  if (!confirm("Stop the pilot? It finishes whatever cell is currently running, then halts. Already-done cells are unaffected — resuming later just picks up where it left off.")) return;
  await api("/api/pilot/stop", { method: "POST" });
  refreshPilotStatus();
});

function pilotCellLabel(cell) {
  if (!cell) return "PENDING";
  return cell.status;
}

async function refreshPilotStatus() {
  const s = await api("/api/pilot/status");
  const badge = document.getElementById("pilot-control-badge");
  badge.textContent = s.control.toLowerCase();
  badge.className = "badge" + (s.control === "RUNNING" ? " running" : "");

  document.getElementById("pilot-pause-btn").style.display = s.control === "RUNNING" ? "" : "none";
  document.getElementById("pilot-resume-btn").style.display = s.control === "PAUSED" ? "" : "none";
  document.getElementById("pilot-stop-btn").style.display =
    (s.control === "RUNNING" || s.control === "PAUSED") ? "" : "none";

  const recoveredBanner = document.getElementById("pilot-recovered-banner");
  if (s.recovered) {
    recoveredBanner.style.display = "block";
    recoveredBanner.textContent =
      "Recovered a pilot run that was active when the server last stopped (crash or restart) — " +
      "nothing was lost, every completed cell was already saved to disk. Click Resume to continue " +
      "with this exact configuration, or Stop to discard tracking (already-done cells stay on disk either way).";
  } else {
    recoveredBanner.style.display = "none";
  }

  if (s.control === "IDLE" || !s.grid) {
    document.getElementById("pilot-progress-section").style.display = "none";
    document.getElementById("pilot-grid-table").innerHTML = "";
    return;
  }

  // Sync the config form to whatever's actually active/paused so it's never
  // showing stale defaults next to a real run's grid — matters most right
  // after a recovery, when the form would otherwise still show "N=30,
  // gemini-3-1-pro only" or whatever was last typed in this browser tab.
  if (s.config && document.activeElement && document.activeElement.tagName !== "INPUT"
      && document.activeElement.tagName !== "SELECT") {
    document.getElementById("pilot-n").value = s.config.n;
    document.getElementById("pilot-variant").value = s.config.variant;
    document.getElementById("pilot-book").value = s.config.book || "";
    document.getElementById("pilot-max-tokens").value = s.config.max_tokens || "";
    document.getElementById("pilot-skip-reviews").checked = !!s.config.skip_reviews;
    if (s.config.reference_annotator) document.getElementById("pilot-reference-annotator").value = s.config.reference_annotator;
    document.querySelectorAll(".pilot-ann-cb").forEach((cb) => { cb.checked = s.config.annotators.includes(cb.value); });
    document.querySelectorAll(".pilot-rev-cb").forEach((cb) => { cb.checked = s.config.reviewers.includes(cb.value); });
  }

  document.getElementById("pilot-progress-section").style.display = "";
  const p = s.progress, rp = s.review_progress;
  const pct = p.n_total ? Math.round((p.n_done / p.n_total) * 100) : 0;
  document.getElementById("pilot-progress-fill").style.width = pct + "%";
  const current = s.current_cell
    ? `now: ${s.current_cell.kind} ${s.current_cell.annotator_slug || s.current_cell.reviewer_slug} × ${s.current_cell.problem_id}`
    : "idle between cells";
  document.getElementById("pilot-progress-summary").innerHTML = `
    <span>${p.n_done}/${p.n_total} annotation cells (${pct}%)</span>
    <span>reviews: ${rp.n_done}/${rp.n_total}</span>
    <span>cost so far: $${p.total_cost_usd.toFixed(2)}</span>
    <span>${escapeHtml(current)}</span>
  `;

  const annotators = s.annotators;
  let html = "<tr><th>Problem</th>" + annotators.map((a) => `<th>${a}</th>`).join("") + "</tr>";
  for (const row of s.grid) {
    html += `<tr><td class="pilot-row-label" title="${escapeHtml(row.chapter + ' · ' + row.topic)}">${row.problem_id}</td>`;
    for (const a of annotators) {
      const cell = row.cells[a];
      const status = cell.status;
      const label = status === "DONE" || status === "FLAGGED" ? `$${(cell.cost_usd || 0).toFixed(2)}` : status[0];
      const clickable = status === "DONE" || status === "FLAGGED";
      html += `<td><span class="pilot-cell ${status}" ${clickable ? `data-annotator="${a}" data-problem-id="${row.problem_id}"` : ""}
                 title="${status}">${label}</span></td>`;
    }
    html += "</tr>";
  }
  document.getElementById("pilot-grid-table").innerHTML = html;
  document.querySelectorAll(".pilot-cell[data-problem-id]").forEach((el) => {
    el.addEventListener("click", () => showPilotCellDetail(el.dataset.annotator, el.dataset.problemId));
  });
}

async function showPilotCellDetail(annotatorSlug, problemId) {
  pilotSelectedCell = { annotatorSlug, problemId };
  const detail = await api(`/api/pilot/cell/${encodeURIComponent(annotatorSlug)}/${encodeURIComponent(problemId)}`);
  document.getElementById("pilot-cell-empty").style.display = "none";
  document.getElementById("pilot-cell-content").style.display = "flex";
  document.getElementById("pilot-cell-image").src = detail.image_url;
  const meta = detail.meta || {};
  document.getElementById("pilot-cell-meta").textContent =
    `${annotatorSlug} × ${problemId} — ${meta.flagged ? "FLAGGED" : "OK"} — $${(meta.cost_usd || 0).toFixed(4)} — ${meta.attempts_used || "?"} attempt(s)`;
  document.getElementById("pilot-tab-annotation").innerHTML = renderAnnotationTab(detail);
  document.getElementById("pilot-tab-transcription").innerHTML = renderTranscriptionTab(detail);
  renderMath(document.getElementById("pilot-cell-detail-pane"));
}

document.querySelectorAll('[data-pilot-tab]').forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll('#pilot-cell-detail-pane .tab-btn').forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    document.querySelectorAll('#pilot-cell-detail-pane .tab-panel').forEach((p) => (p.style.display = "none"));
    document.getElementById(`pilot-tab-${btn.dataset.pilotTab}`).style.display = "block";
  });
});

async function init() {
  await loadModels();
  await loadPilotModelPickers();
  await refreshSessions();
  await refreshDashboard();
  await refreshQueue();
  connectEvents();
  // These handles MUST go into productionPollHandles. They used to be started
  // bare, so switchView's clearInterval sweep could not stop them and the first
  // switch back to production added a second pair on top — dashboard and queue
  // were being polled twice per 5s before anyone opened a second panel. With a
  // session strip polling as well, that compounds.
  productionPollHandles = [
    setInterval(refreshSessions, 5000),
    setInterval(refreshDashboard, 5000),
    setInterval(refreshQueue, 5000),
  ];
}
init();
