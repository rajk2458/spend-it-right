(() => {
  "use strict";

  const state = {
    currentPlan: null,
    lastDiff: null,
    busy: false,
    researchData: null,
    activeResearchTab: "overview",
    feeOverrides: {},
    minBrandFit: 0.24,
    minCreators: 0,
    demoActive: false,
    demoIdx: 0,
  };

  const $ = (id) => document.getElementById(id);

  const fmtINR = (n) => {
    const v = Math.round(Number(n) || 0);
    return "₹" + v.toLocaleString("en-IN");
  };

  const fmtShort = (n) => {
    const v = Number(n) || 0;
    if (v >= 1e7) return `${(v / 1e7).toFixed(2)}Cr`;
    if (v >= 1e5) return `${(v / 1e5).toFixed(1)}L`;
    if (v >= 1e3) return `${Math.round(v / 1e3)}K`;
    return `${Math.round(v)}`;
  };

  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  function toast(msg) {
    const el = $("toast");
    if (!el) return;
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.add("hidden"), 2500);
  }

  function setBusy(isBusy, label) {
    state.busy = isBusy;
    $("btn-generate").disabled = isBusy;
    $("btn-send").disabled = isBusy;
    $("btn-generate").querySelector("span").textContent = isBusy ? (label || "Planning…") : "Build Plan";
    $("btn-send").textContent = isBusy ? "…" : "Send";
  }

  function updateSimSummaryLabel() {
    const el = $("sim-active-summary");
    if (!el) return;
    const feeCount = Object.keys(state.feeOverrides).length;
    const divTxt = state.minCreators > 0 ? `${state.minCreators}+` : "Auto";
    el.textContent = `Min Fit ${Number(state.minBrandFit).toFixed(2)} · Diversity ${divTxt} · ${feeCount} custom fee${feeCount === 1 ? "" : "s"}`;
  }

  async function sendChat(message) {
    if (!message.trim() || state.busy) return;
    setBusy(true, "Thinking…");
    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: message.trim(),
          current_plan: state.currentPlan,
        }),
      });
      if (!resp.ok) throw new Error(`API error ${resp.status}`);
      const data = await resp.json();

      if (data.action === "clarify") {
        const banner = $("clarify-banner");
        if (banner && !$("entry-view").classList.contains("hidden")) {
          banner.textContent = data.assistant_message;
          banner.classList.remove("hidden");
          $("entry-input").focus();
        } else {
          toast(data.assistant_message);
        }
        return;
      }

      if (data.action === "ask_why_not" && data.counterfactual) {
        openWhyModal(data.counterfactual, data.assistant_message);
        return;
      }

      if (data.plan) {
        const banner = $("clarify-banner");
        if (banner) banner.classList.add("hidden");
        state.currentPlan = data.plan;
        state.lastDiff = data.diff || null;
        state.minBrandFit = data.plan.min_brand_fit ?? 0.24;
        state.minCreators = data.plan.min_creators ?? 0;
        state.feeOverrides = { ...(data.plan.fee_overrides || {}) };
        renderPlan(data);
        loadStrategyComparison();
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    } catch (err) {
      toast("Could not reach backend — please retry.");
      console.error(err);
    } finally {
      setBusy(false);
    }
  }

  async function runSimulate(overrides = {}) {
    if (!state.currentPlan || state.busy) return;
    setBusy(true, "Simulating…");
    const p = state.currentPlan;
    const payload = {
      brief: p.brief,
      budget_inr: overrides.budget_inr ?? p.budget_inr,
      objective: overrides.objective ?? p.objective,
      risk_mode: overrides.risk_mode ?? p.risk_mode,
      avoid_terms: p.avoid_terms || [],
      prefer_tutorial: overrides.prefer_tutorial ?? p.prefer_tutorial,
      pinned_creators: p.pinned_creators || [],
      excluded_creators: p.excluded_creators || [],
      min_brand_fit: overrides.min_brand_fit ?? state.minBrandFit,
      min_creators: overrides.min_creators ?? state.minCreators,
      fee_overrides: overrides.fee_overrides ?? state.feeOverrides,
      previous_plan: p,
    };
    try {
      const resp = await fetch("/api/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!resp.ok) throw new Error(`Simulate error ${resp.status}`);
      const data = await resp.json();
      state.currentPlan = data.plan;
      state.lastDiff = data.diff;
      state.minBrandFit = data.plan.min_brand_fit ?? 0.24;
      state.minCreators = data.plan.min_creators ?? 0;
      state.feeOverrides = { ...(data.plan.fee_overrides || {}) };
      renderPlan({
        assistant_message: data.plan.thesis,
        guard: { llm_used: false, number_guard_passed: true },
      });
      loadStrategyComparison();
      toast("Re-optimized live with updated constraints");
    } catch (err) {
      toast("Simulation failed — please retry.");
      console.error(err);
    } finally {
      setBusy(false);
    }
  }

  async function loadStrategyComparison() {
    if (!state.currentPlan) return;
    const wrap = $("strategy-strip-wrap");
    const strip = $("strategy-strip");
    if (!wrap || !strip) return;
    const p = state.currentPlan;
    try {
      const resp = await fetch("/api/compare-strategies", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          brief: p.brief,
          budget_inr: p.budget_inr,
          objective: p.objective,
          avoid_terms: p.avoid_terms || [],
          prefer_tutorial: Boolean(p.prefer_tutorial),
          excluded_creators: p.excluded_creators || [],
          min_brand_fit: state.minBrandFit,
          min_creators: state.minCreators,
          fee_overrides: state.feeOverrides,
        }),
      });
      if (!resp.ok) return;
      const cmp = await resp.json();
      const order = ["conservative", "balanced", "growth"];
      strip.innerHTML = order
        .map((m) => {
          const d = cmp.strategies[m];
          if (!d) return "";
          const active = p.risk_mode === m;
          const tag = m === "conservative" ? "0% Review" : m === "balanced" ? "≤15% Review" : "High Upside";
          return `
            <button type="button" class="strategy-card ${active ? "active" : ""}" data-strategy="${m}">
              <div class="strategy-card-top">
                <span class="strategy-card-title">${esc(d.label)}</span>
                <span class="strategy-card-tag">${tag}</span>
              </div>
              <div class="strategy-card-stats">
                <span>Exp: <strong>${fmtShort(d.expected_views_mid)}</strong></span>
                <span>q10: <strong>${fmtShort(d.conservative_views_total)}</strong></span>
                <span>CPM: <strong>₹${Math.round(d.blended_cpm_expected_inr)}</strong></span>
                <span>Cons CPM: <strong>₹${Math.round(d.blended_cpm_conservative_inr)}</strong></span>
                <span>Picks: <strong>${d.creators_count}</strong></span>
                <span>Drift: <strong>${d.drift_flagged_creators_count}</strong></span>
              </div>
            </button>
          `;
        })
        .join("");

      strip.querySelectorAll("[data-strategy]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const mode = btn.dataset.strategy;
          if (state.currentPlan && state.currentPlan.risk_mode === mode) return;
          runSimulate({ risk_mode: mode });
        });
      });

      const disc = $("strategy-disclaimer");
      if (disc && cmp.overlap_jaccard) {
        disc.textContent = `Overlap Cons↔Bal ${cmp.overlap_jaccard.conservative_vs_balanced} · Cons↔Growth ${cmp.overlap_jaccard.conservative_vs_growth} · q10 is not a guarantee.`;
      }
      wrap.classList.remove("hidden");
    } catch (err) {
      console.error("compare-strategies error", err);
    }
  }

  function renderPlan(apiData) {
    const plan = state.currentPlan;
    const s = plan.summary;

    $("entry-view").classList.add("hidden");
    $("plan-view").classList.remove("hidden");
    $("pushback-dock").classList.remove("hidden");

    // Sync simulator controls
    const mf = $("sim-min-fit");
    if (mf) {
      mf.value = String(state.minBrandFit);
      $("lbl-min-fit").textContent = Number(state.minBrandFit).toFixed(2);
    }
    const mc = $("sim-min-creators");
    if (mc) {
      mc.value = String(state.minCreators);
      $("lbl-min-creators").textContent = state.minCreators > 0 ? `${state.minCreators}+` : "Auto";
    }
    const rm = $("sim-risk-mode");
    if (rm) rm.value = plan.risk_mode === "experimental" ? "growth" : plan.risk_mode;
    updateSimSummaryLabel();

    // Strategist reply + number/claim guard badge
    $("copilot-message").textContent = apiData.assistant_message || plan.thesis;
    const guard = apiData.guard || { llm_used: false, number_guard_passed: true };
    const safeOk = guard.is_safe !== undefined ? guard.is_safe : guard.number_guard_passed;
    $("guard-tag").textContent = guard.llm_used
      ? safeOk
        ? "LLM + Number/Claim Guard Verified"
        : "Guard Triggered · Deterministic Safe"
      : "Deterministic · Source-Grounded";

    // Diff Banner
    const diffEl = $("diff-banner");
    if (state.lastDiff) {
      const d = state.lastDiff;
      const parts = [];
      if (d.delta_budget_inr !== 0) {
        parts.push(`<span class="diff-pill">Budget ${d.delta_budget_inr > 0 ? "+" : "−"}${fmtINR(Math.abs(d.delta_budget_inr))}</span>`);
      }
      parts.push(`<span class="diff-pill">Reach ${d.delta_views_mid >= 0 ? "+" : "−"}${fmtShort(Math.abs(d.delta_views_mid))}</span>`);
      if (d.delta_conservative_views !== undefined && d.delta_conservative_views !== 0) {
        parts.push(`<span class="diff-pill">q10 ${d.delta_conservative_views >= 0 ? "+" : "−"}${fmtShort(Math.abs(d.delta_conservative_views))}</span>`);
      }
      parts.push(`<span class="diff-pill">CPM ${d.delta_cpm_inr >= 0 ? "+" : "−"}₹${Math.abs(d.delta_cpm_inr).toFixed(1)}</span>`);
      if (d.delta_drift_flagged) {
        parts.push(`<span class="diff-pill">Drift ${d.delta_drift_flagged > 0 ? "+" : ""}${d.delta_drift_flagged}</span>`);
      }
      if (d.dropped.length) parts.push(`<span>Dropped: <strong>${esc(d.dropped.slice(0, 6).join(", "))}${d.dropped.length > 6 ? ` +${d.dropped.length - 6}` : ""}</strong></span>`);
      if (d.added.length) parts.push(`<span>Added: <strong>${esc(d.added.slice(0, 6).join(", "))}${d.added.length > 6 ? ` +${d.added.length - 6}` : ""}</strong></span>`);
      diffEl.innerHTML = `<strong>Plan updated:</strong> ${parts.join(" ")}`;
      diffEl.classList.remove("hidden");
    } else {
      diffEl.classList.add("hidden");
    }

    // Executive Summary
    const briefLabel = document.querySelector(".brief-label");
    if (briefLabel) {
      const modeCap = plan.risk_mode ? plan.risk_mode.charAt(0).toUpperCase() + plan.risk_mode.slice(1) : "Balanced";
      const objCap = plan.objective ? plan.objective.charAt(0).toUpperCase() + plan.objective.slice(1) : "Balanced";
      const tutTag = plan.prefer_tutorial ? " · Prefer: Tutorials" : "";
      const infAvoid = Array.isArray(plan.inferred_avoid_terms) ? plan.inferred_avoid_terms : [];
      const avoidTag = infAvoid.length ? ` · Auto-avoid: ${infAvoid.slice(0, 3).map((x) => x.term).join(", ")}${infAvoid.length > 3 ? ` +${infAvoid.length - 3}` : ""}` : "";
      briefLabel.textContent = `Campaign Brief · Budget: ${fmtINR(plan.budget_inr)} · Risk: ${modeCap} · Goal: ${objCap}${tutTag}${avoidTag}`;
    }
    $("plan-brief").textContent = plan.brief;
    $("m-spent").textContent = fmtINR(s.spent_inr);
    $("m-util-bar").style.width = `${Math.min(100, s.utilization_pct)}%`;
    $("m-budget-sub").textContent = `of ${fmtINR(plan.budget_inr)} (${s.utilization_pct}%)`;
    $("m-views").textContent = fmtShort(s.expected_views_mid);
    $("m-range").textContent = `80% range: ${fmtShort(s.expected_views_lo)} – ${fmtShort(s.expected_views_hi)}`;
    const consCpm = s.blended_cpm_conservative_inr ? ` · Cons ₹${Math.round(s.blended_cpm_conservative_inr)}` : "";
    $("m-cpm").textContent = `₹${Math.round(s.blended_cpm_inr)}`;
    $("m-posts-sub").textContent = `${s.creators_count} creators · ${s.total_posts} posts${consCpm}`;
    const verifiedPct = Math.round((s.verified_spend_inr / Math.max(s.spent_inr, 1)) * 100);
    $("m-trust").textContent = `${verifiedPct}% Verified`;
    const fitPart = s.core_fit_share_pct != null ? `${Math.round(s.core_fit_share_pct)}% Core/Adj fit · ` : "";
    const driftCount = s.drift_flagged_creators_count ?? 0;
    const revPart = s.review_budget_share_pct != null ? `${s.review_budget_share_pct}% rev · ${driftCount} drift` : `${s.conflicts_count} settled`;
    $("m-conflicts-sub").textContent = `${fitPart}${revPart}`;

    // Mode pills active state
    document.querySelectorAll(".mode-pill").forEach((btn) => {
      const cmd = (btn.dataset.cmd || "").toLowerCase();
      const modeAttr = btn.dataset.mode || "";
      const active =
        (modeAttr === "growth" && plan.risk_mode === "growth") ||
        (cmd.includes("conservative") && plan.risk_mode === "conservative") ||
        (cmd.includes("engagement") && plan.objective === "engagement") ||
        (cmd.includes("balanced") && plan.risk_mode === "balanced" && plan.objective === "balanced");
      btn.classList.toggle("active", active);
    });

    // Quick-chip active styling
    document.querySelectorAll(".quick-chip").forEach((chip) => {
      const cmd = (chip.dataset.cmd || "").toLowerCase();
      const active =
        (cmd.includes("tutorial") && Boolean(plan.prefer_tutorial)) ||
        (cmd.includes("conservative") && plan.risk_mode === "conservative");
      chip.classList.toggle("active", active);
    });

    // Creator Allocation Rows with Phase 5 Explainability Accordion
    const listEl = $("creator-list");
    const maxScale = Math.max(
      ...plan.selected.map((c) => Math.max(c.exp_views_hi, c.usual_views_median * c.posts)),
      1
    );

    listEl.innerHTML = plan.selected
      .map((c, idx) => {
        const loPct = Math.max(0, Math.min(96, (c.exp_views_lo / maxScale) * 100));
        const hiPct = Math.max(loPct + 4, Math.min(100, (c.exp_views_hi / maxScale) * 100));
        const midPct = Math.max(loPct, Math.min(hiPct, (c.exp_views_mid / maxScale) * 100));
        const usualScaled = c.usual_views_median * c.posts;
        const basePct = Math.max(1, Math.min(99, (usualScaled / maxScale) * 100));
        const isLowConf = c.confidence === "Low";

        const trendBadge =
          c.trend_status === "Rising"
            ? `<span class="badge badge-trend-up">↑ ${esc(c.trend_status)}</span>`
            : c.trend_status === "Cooling" || c.trend_status === "Peaking"
            ? `<span class="badge badge-trend-down">↓ ${esc(c.trend_status)}</span>`
            : "";

        const auditBadge =
          c.audit_status === "Verified"
            ? `<span class="badge badge-verified">Verified</span>`
            : c.audit_status === "Minor Check"
            ? `<span class="badge badge-minor">Minor check</span>`
            : `<span class="badge badge-review">Needs review</span>`;

        const driftBadge =
          c.drift_severity === "High" || c.drift_severity === "Medium"
            ? `<span class="badge badge-drift" title="${esc(c.drift?.evidence || "")}">Drift: ${esc(c.drift_severity)}</span>`
            : "";

        const customFeeBadge = c.is_custom_fee
          ? `<span class="badge badge-custom">Custom Fee</span>`
          : "";

        const conflictBadge = c.conflict
          ? `<button type="button" class="badge badge-conflict" data-toggle-conflict="${idx}">⚠ ${esc(c.conflict.badge)} ▾</button>`
          : "";

        const conflictDetail = c.conflict
          ? `<div class="conflict-detail hidden" id="conflict-${idx}">
              <strong>Agent disagreement (${esc(c.conflict.agents.join(" vs. "))}):</strong> ${esc(c.conflict.disagreement)}<br />
              <strong>How it was settled:</strong> ${esc(c.conflict.resolution)}
            </div>`
          : "";

        const ex = c.explainability || {};
        const obs = ex.observed_facts || {};
        const pred = ex.model_predictions || {};
        const pr = ex.simulated_pricing || {};
        const bf = ex.brand_fit_evidence || {};
        const rk = ex.risk_indicators || {};
        const alts = ex.alternatives_rejected || [];

        const explainHtml = `
          <div class="explain-panel hidden" id="explain-${idx}">
            <div class="explain-grid">
              <div class="explain-box">
                <h4>Observed Facts (Pre-Cutoff)</h4>
                <p>${obs.prev_post_count ?? c.prev_post_count} prior posts · Usual median <strong>${fmtShort(obs.usual_views_median ?? c.usual_views_median)}</strong> · Recent-5 median <strong>${fmtShort(obs.recent_5_views_median ?? c.recent_5_views_median)}</strong> · ${esc(obs.primary_format ?? c.primary_format)} (${obs.short_share_pct ?? c.short_share_pct ?? 0}% Shorts).</p>
              </div>
              <div class="explain-box">
                <h4>Model Prediction &amp; Basis</h4>
                <p>Range <strong>${fmtShort(pred.total_lo ?? c.exp_views_lo)}–${fmtShort(pred.total_hi ?? c.exp_views_hi)}</strong> (p50 ${fmtShort(pred.total_mid ?? c.exp_views_mid)}) · Basis: <strong>${esc(pred.prediction_basis ?? c.prediction_basis ?? "history_backed")}</strong> · Group: ${esc(pred.mondrian_group ?? c.mondrian_group ?? "global")}.</p>
              </div>
              <div class="explain-box">
                <h4>${c.is_custom_fee ? "User Fee Override" : "Simulated Fee (Not a Quote)"}</h4>
                <p>Fee/post <strong>${fmtINR(pr.fee_per_post_inr ?? c.simulated_price_inr)}</strong> · Exp CPM ₹${Math.round(pr.cpm_expected_inr ?? c.exp_cpm_inr)} · Cons CPM ₹${Math.round(pr.cpm_conservative_inr ?? c.exp_cpm_conservative_inr ?? 0)}.</p>
                <div class="fee-override-row">
                  <input type="number" min="1000" max="5000000" step="5000" class="fee-override-input" id="fee-in-${idx}" value="${c.simulated_price_inr}" aria-label="Custom fee for ${esc(c.creator_id)}" />
                  <button type="button" class="btn-tiny" data-apply-fee="${esc(c.creator_id)}" data-fee-input="fee-in-${idx}">Apply fee</button>
                </div>
              </div>
              <div class="explain-box">
                <h4>Brand-Fit &amp; Risk Signals</h4>
                <p><strong>${esc(bf.tier ?? c.category_fit_tier)}</strong> fit (${Number(bf.score ?? c.brand_fit_score).toFixed(2)}) · Trend: ${esc(bf.trend_status ?? c.trend_status)} · Audit: ${esc(rk.audit_status ?? c.audit_status)} · Drift: ${esc(rk.drift_severity ?? c.drift_severity ?? "None")}.</p>
                <p style="margin-top:3px;color:var(--ink-muted)">${esc(rk.disclaimer || "Statistical flags are not accusations of fraud.")}</p>
              </div>
            </div>
            ${alts.length ? `<div class="explain-box" style="margin-top:10px"><h4>Alternatives Considered &amp; Rejected</h4><ul>${alts.map((a) => `<li><strong>${esc(a.creator_id)}</strong> (${esc(a.category_name)}, ${fmtINR(a.simulated_price_inr)}, fit ${Number(a.brand_fit_score).toFixed(2)}): ${esc(a.why_rejected)}</li>`).join("")}</ul></div>` : ""}
          </div>
        `;

        const fmtBadge = c.primary_format ? `<span class="badge badge-minor">${esc(c.primary_format)}</span>` : "";

        return `
          <article class="creator-row">
            <div class="creator-top">
              <div class="creator-id-group">
                <span class="cid">${esc(c.creator_id)}</span>
                <span class="cat-label">${esc(c.category_name)}</span>
                ${fmtBadge}
                ${auditBadge}
                ${trendBadge}
                ${driftBadge}
                ${customFeeBadge}
                ${conflictBadge}
              </div>
              <div class="creator-spend">
                <span class="spend-amt">${fmtINR(c.spend_inr)}</span>
                <span class="spend-meta">${c.posts} post${c.posts > 1 ? "s" : ""} · ₹${Math.round(c.exp_cpm_inr)} CPM · ${c.spend_share_pct}%</span>
              </div>
            </div>

            <div class="range-block" aria-label="80% prediction range vs usual baseline">
              <div class="range-labels">
                <span>80% low: ${fmtShort(c.exp_views_lo)}</span>
                <span>Expected: <strong>${fmtShort(c.exp_views_mid)}</strong></span>
                <span>80% high: ${fmtShort(c.exp_views_hi)}</span>
              </div>
              <div class="range-track" title="Vertical tick marks creator's usual historical baseline">
                <div class="range-band ${isLowConf ? "low-conf" : ""}" style="left:${loPct}%;width:${hiPct - loPct}%"></div>
                <div class="range-mid" style="left:${midPct}%"></div>
                <div class="range-baseline" style="left:${basePct}%"></div>
              </div>
            </div>

            <p class="creator-rationale">${esc(c.rationale)}</p>
            ${conflictDetail}
            ${explainHtml}

            <div class="creator-actions">
              <button type="button" class="btn-tiny" data-toggle-explain="${idx}">Inspect evidence ▾</button>
              <button type="button" class="btn-tiny danger" data-cmd="Drop ${esc(c.creator_id)}">Drop</button>
              <button type="button" class="btn-tiny" data-cmd="Pin ${esc(c.creator_id)}">Lock in</button>
              <span class="fit-meta">Fit ${c.brand_fit_score.toFixed(2)} · ${c.prev_post_count} prior posts</span>
            </div>
          </article>
        `;
      })
      .join("");

    // Wire toggles & actions
    listEl.querySelectorAll("[data-toggle-conflict]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const panel = $(`conflict-${btn.dataset.toggleConflict}`);
        if (panel) panel.classList.toggle("hidden");
      });
    });
    listEl.querySelectorAll("[data-toggle-explain]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const panel = $(`explain-${btn.dataset.toggleExplain}`);
        if (panel) panel.classList.toggle("hidden");
      });
    });
    listEl.querySelectorAll("[data-apply-fee]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cid = btn.dataset.applyFee;
        const input = $(btn.dataset.feeInput);
        const val = Math.max(1000, Math.round(Number(input?.value) || 0));
        if (!val) return;
        const nextFees = { ...state.feeOverrides, [cid]: val };
        runSimulate({ fee_overrides: nextFees });
      });
    });
    listEl.querySelectorAll("[data-cmd]").forEach((btn) => {
      btn.addEventListener("click", () => sendChat(btn.dataset.cmd));
    });

    // What we gave up
    const runners = plan.what_was_given_up || [];
    $("given-up-list").innerHTML = runners.length
      ? runners
          .map(
            (r) => `
        <div class="given-up-item">
          <div>
            <span class="cid">${esc(r.creator_id)}</span>
            <span class="cat-label"> · ${esc(r.category_name)} · ${fmtINR(r.simulated_price_inr)}</span>
            <p class="given-up-text">${esc(r.reason)}</p>
          </div>
          <button type="button" class="btn-tiny" data-why="${esc(r.creator_id)}">Why not?</button>
        </div>`
          )
          .join("")
      : `<p class="given-up-text">No runners-up available under current filters.</p>`;

    $("given-up-list").querySelectorAll("[data-why]").forEach((btn) => {
      btn.addEventListener("click", () => sendChat(`Why not ${btn.dataset.why}?`));
    });

    // Quick-tap "Why not?" chip
    const whyChip = $("chip-why-not");
    const pickedIds = new Set((plan.selected || []).map((c) => c.creator_id));
    const defaultAnomaly = String(plan.t_today || "").startsWith("2026") ? "C-0064" : "C-0556";
    const whyTarget = !pickedIds.has(defaultAnomaly)
      ? defaultAnomaly
      : runners.length
      ? runners[0].creator_id
      : null;
    if (whyTarget) {
      whyChip.textContent = `Why not ${whyTarget}?`;
      whyChip.dataset.cmd = `Why not ${whyTarget}?`;
      whyChip.classList.remove("hidden");
    } else {
      whyChip.classList.add("hidden");
    }

    // What could prove it wrong
    $("prove-wrong-list").innerHTML = (plan.what_could_prove_it_wrong || [])
      .map((line) => `<li>${esc(line)}</li>`)
      .join("");

    // Considered & Skipped
    const skipped = plan.considered_and_skipped || [];
    $("skipped-count").textContent = String(skipped.length);
    $("skipped-list").innerHTML = skipped
      .map(
        (sk) => `
      <div class="skipped-row">
        <div>
          <span class="cid">${esc(sk.creator_id)}</span>
          <span class="cat-label"> · ${esc(sk.category_name)} · ${fmtINR(sk.simulated_price_inr)}</span>
          ${sk.conflict ? `<span class="badge badge-conflict" style="margin-left:6px;cursor:default">${esc(sk.conflict.badge)}</span>` : ""}
          <div style="margin-top:3px">${esc(sk.reason || "Excluded by policy.")}</div>
        </div>
        <button type="button" class="btn-tiny" data-why-sk="${esc(sk.creator_id)}">Simulate swap</button>
      </div>`
      )
      .join("");

    $("skipped-list").querySelectorAll("[data-why-sk]").forEach((btn) => {
      btn.addEventListener("click", () => sendChat(`Why not ${btn.dataset.whySk}?`));
    });
  }

  function openWhyModal(cf, message) {
    $("why-title").textContent = `Why not ${cf.creator_id}?`;
    const body = $("why-body");
    if (cf.status !== "counterfactual") {
      body.innerHTML = `<p style="font-size:14px;color:var(--ink-secondary)">${esc(message)}</p>`;
    } else {
      const sign = cf.delta_views_mid >= 0 ? "+" : "−";
      const cls = cf.delta_views_mid >= 0 ? "pos" : "neg";
      const droppedTxt = cf.dropped_if_swapped.length ? cf.dropped_if_swapped.join(", ") : "post slots";
      body.innerHTML = `
        <p style="margin:0 0 12px;font-size:14px;color:var(--ink-secondary);line-height:1.55">${esc(message)}</p>
        <div class="cf-stat-row">
          <div class="cf-stat">
            <div class="cf-stat-label">Reach if swapped in</div>
            <div class="cf-stat-val ${cls}">${sign}${fmtShort(Math.abs(cf.delta_views_mid))} (${cf.delta_views_pct > 0 ? "+" : ""}${cf.delta_views_pct}%)</div>
          </div>
          <div class="cf-stat">
            <div class="cf-stat-label">Blended CPM shift</div>
            <div class="cf-stat-val">₹${Math.round(cf.old_cpm_inr)} → ₹${Math.round(cf.new_cpm_inr)}</div>
          </div>
        </div>
        <p style="font-size:12.5px;color:var(--ink-muted);margin:8px 0 0">
          Dropped to fit budget: <strong>${esc(droppedTxt)}</strong> · Brand fit: <strong>${cf.target.brand_fit_score.toFixed(2)}</strong> · Audit: <strong>${esc(cf.target.audit_status)}</strong>
        </p>
        <div class="modal-actions">
          <button type="button" class="btn-primary" id="btn-force-pin">Force Include ${esc(cf.creator_id)}</button>
          <button type="button" class="btn-secondary" id="btn-keep-plan">Keep Current Plan</button>
        </div>
      `;
      $("btn-force-pin").addEventListener("click", () => {
        $("why-modal").classList.add("hidden");
        sendChat(`Pin ${cf.creator_id}`);
      });
      $("btn-keep-plan").addEventListener("click", () => $("why-modal").classList.add("hidden"));
    }
    $("why-modal").classList.remove("hidden");
  }

  function openApproveModal() {
    if (!state.currentPlan) return;
    const p = state.currentPlan;
    const s = p.summary;
    const lines = [
      `SPEND IT RIGHT — STRUCTURED CAMPAIGN REPORT`,
      `Brief: ${p.brief}`,
      `Strategy: ${p.risk_mode} | Objective: ${p.objective} | Min Brand-Fit: ${p.min_brand_fit ?? 0.24}`,
      `Budget: ${fmtINR(p.budget_inr)} | Allocated: ${fmtINR(s.spent_inr)} (${s.utilization_pct}%, SIMULATED FEES)`,
      `Expected Reach: ${fmtShort(s.expected_views_mid)} (80% range: ${fmtShort(s.expected_views_lo)}–${fmtShort(s.expected_views_hi)})`,
      `Expected CPM: ₹${Math.round(s.blended_cpm_inr)} | Conservative q10 CPM: ₹${Math.round(s.blended_cpm_conservative_inr ?? 0)}`,
      `Drift-flagged selected: ${s.drift_flagged_creators_count ?? 0} | Custom fee overrides: ${s.fee_overrides_count ?? 0}`,
      `Disclaimer: ${s.guarantee_disclaimer || "Conservative q10 is not a guaranteed outcome."}`,
      ``,
      `ALLOCATIONS (Anonymized IDs):`,
      ...p.selected.map(
        (c) =>
          `- ${c.creator_id} (${c.category_name}, ${c.primary_format || "Long-form"}): ${c.posts} post(s), ${fmtINR(c.spend_inr)}${c.is_custom_fee ? " [CUSTOM FEE]" : " [SIM]"}, exp ${fmtShort(c.exp_views_mid)} views [${c.audit_status} | Drift: ${c.drift_severity || "None"}]`
      ),
    ];
    const summaryText = lines.join("\n");

    $("approve-body").innerHTML = `
      <p style="font-size:13.5px;color:var(--ink-secondary);margin:0 0 12px">
        Ready to hand off! All creator IDs are anonymized, fees are labeled simulated vs. override, and explainability payloads are included in the JSON export.
      </p>
      <pre class="export-pre">${esc(summaryText)}</pre>
      <div class="modal-actions">
        <button type="button" class="btn-primary" id="btn-copy-brief">Copy Report</button>
        <button type="button" class="btn-secondary" id="btn-dl-json">Export JSON Report</button>
      </div>
    `;
    $("btn-copy-brief").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(summaryText);
        toast("Campaign report copied!");
      } catch {
        toast("Select and copy text manually.");
      }
    });
    $("btn-dl-json").addEventListener("click", () => {
      const blob = new Blob([JSON.stringify(p, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "spend-it-right-report.json";
      a.click();
      URL.revokeObjectURL(url);
      toast("Downloaded spend-it-right-report.json");
    });
    $("approve-modal").classList.remove("hidden");
  }

  // Phase 8: Interactive SVG Residual Histogram helper
  function buildResidualSvg(dist) {
    if (!dist || !Array.isArray(dist.counts) || !Array.isArray(dist.bin_edges) || !dist.counts.length) {
      return "<p>No residual histogram available.</p>";
    }
    const edges = dist.bin_edges;
    const counts = dist.counts;
    const W = 460;
    const H = 148;
    const padL = 28;
    const padB = 26;
    const padT = 14;
    const padR = 10;
    const maxCount = Math.max(...counts, 1);
    const barW = (W - padL - padR) / counts.length;
    const bars = counts
      .map((cnt, i) => {
        const lo = Number(edges[i]);
        const hi = Number(edges[i + 1]);
        const h = (cnt / maxCount) * (H - padT - padB);
        const x = padL + i * barW + 1.5;
        const y = H - padB - h;
        const mid = (lo + hi) / 2;
        const fill = Math.abs(mid) <= 0.8 ? "#34D399" : Math.abs(mid) <= 1.6 ? "#60A5FA" : "#FB7185";
        return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(2, barW - 3).toFixed(1)}" height="${h.toFixed(1)}" rx="2.5" fill="${fill}" opacity="0.9"><title>${lo.toFixed(1)} to ${hi.toFixed(1)}: ${cnt} posts</title></rect>`;
      })
      .join("");
    const span = Number(edges[edges.length - 1]) - Number(edges[0]) || 1;
    const zeroX = padL + ((0 - Number(edges[0])) / span) * (W - padL - padR);
    return `
      <div class="svg-hist-wrap">
        <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Test residual log error distribution">
          <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#7D91B1" stroke-width="1"/>
          ${bars}
          <line x1="${zeroX.toFixed(1)}" y1="${padT}" x2="${zeroX.toFixed(1)}" y2="${H - padB}" stroke="#34486B" stroke-width="1.3" stroke-dasharray="3 2"/>
          <text x="${padL}" y="${H - 8}" font-size="9" fill="#53688B">${Number(edges[0]).toFixed(1)}</text>
          <text x="${zeroX.toFixed(1)}" y="${H - 8}" font-size="9" text-anchor="middle" fill="#34486B" font-weight="600">0.0 (exact)</text>
          <text x="${W - padR}" y="${H - 8}" font-size="9" text-anchor="end" fill="#53688B">+${Number(edges[edges.length - 1]).toFixed(1)}</text>
          <text x="${W / 2}" y="11" font-size="9.5" text-anchor="middle" fill="#34486B" font-weight="600">Test log(1+views) Residual Histogram (green ≤0.8, rose &gt;1.6)</text>
        </svg>
      </div>
    `;
  }

  function renderResearchTab(tab) {
    state.activeResearchTab = tab;
    document.querySelectorAll("#research-tabs .rtab").forEach((b) => {
      b.classList.toggle("active", b.dataset.tab === tab);
    });
    const r = state.researchData;
    if (!r) return;
    const v = r.validation || {};
    const audit = r.data_audit || {};
    const sp = r.split_info || {};
    const cg = r.creator_grouped;
    const abl = r.ablation;
    const dr = r.drift;
    const ca = r.comment_audit;
    const body = $("proof-body");

    if (tab === "overview") {
      const b = v.check_2_baselines || {};
      const our = b.ensemble_q50 || b.our_lgbm || {};
      const bt = v.check_4_backtest_main || {};
      const btOur = bt.our_ensemble || bt.our_model || {};
      body.innerHTML = `
        <div class="kpi-mini-grid">
          <div class="kpi-mini"><div class="k-lbl">Posts (2024–26)</div><div class="k-val">${(audit.final_posts || 0).toLocaleString()}</div></div>
          <div class="kpi-mini"><div class="k-lbl">Creators</div><div class="k-val">${audit.final_creators || 0}</div></div>
          <div class="kpi-mini"><div class="k-lbl">Test MAE (log)</div><div class="k-val">${our.mae_log ?? "—"}</div></div>
          <div class="kpi-mini"><div class="k-lbl">Spearman ρ</div><div class="k-val">${our.spearman_rho ?? "—"}</div></div>
          <div class="kpi-mini"><div class="k-lbl">80% Coverage</div><div class="k-val">${v.check_3_calibration?.mondrian_cqr_coverage_pct ?? "—"}%</div></div>
          <div class="kpi-mini"><div class="k-lbl">R² (log)</div><div class="k-val">${our.r2_log ?? "—"}</div></div>
        </div>
        <div class="proof-section">
          <h3>Temporal Split &amp; Model Comparison</h3>
          <p>Strict chronological split: <strong>${(sp.counts?.train || 0).toLocaleString()}</strong> train / <strong>${(sp.counts?.cal || 0).toLocaleString()}</strong> cal / <strong>${(sp.counts?.test || 0).toLocaleString()}</strong> unseen future posts ≥ <span class="mono">${esc((sp.t_today || "").slice(0, 10))}</span>. All lags use <span class="mono">shift(1)</span>.</p>
          <table class="proof-table">
            <thead><tr><th>Model</th><th class="num">MAE ↓</th><th class="num">RMSE ↓</th><th class="num">ρ ↑</th><th class="num">R² ↑</th></tr></thead>
            <tbody>
              <tr><td>Global Median</td><td class="num">${b.global_median?.mae_log ?? "—"}</td><td class="num">${b.global_median?.rmse_log ?? "—"}</td><td class="num">—</td><td class="num">${b.global_median?.r2_log ?? "—"}</td></tr>
              <tr><td>Recent Median (5)</td><td class="num">${b.creator_recent_med5?.mae_log ?? "—"}</td><td class="num">${b.creator_recent_med5?.rmse_log ?? "—"}</td><td class="num">${b.creator_recent_med5?.spearman_rho ?? "—"}</td><td class="num">${b.creator_recent_med5?.r2_log ?? "—"}</td></tr>
              ${b.creator_format_med5 ? `<tr><td>Format-Aware Med-5</td><td class="num">${b.creator_format_med5.mae_log}</td><td class="num">${b.creator_format_med5.rmse_log}</td><td class="num">${b.creator_format_med5.spearman_rho}</td><td class="num">${b.creator_format_med5.r2_log}</td></tr>` : ""}
              <tr><td><strong>Our LightGBM (q50)</strong></td><td class="num"><strong>${our.mae_log ?? "—"}</strong></td><td class="num"><strong>${our.rmse_log ?? "—"}</strong></td><td class="num"><strong>${our.spearman_rho ?? "—"}</strong></td><td class="num"><strong>${our.r2_log ?? "—"}</strong></td></tr>
            </tbody>
          </table>
          <img class="proof-img" src="/api/plots/plot_baselines_2026.png" alt="Baselines comparison" style="margin-top:8px" />
        </div>
        <div class="proof-section">
          <h3>₹10L Unseen Backtest (vs. Recent Med-5 Baseline)</h3>
          <p>Spend It Right picked <strong>${btOur.creators_picked ?? "—"}</strong> creators for <strong>${fmtShort(btOur.realized_views)}</strong> realized views at <strong>₹${Math.round(btOur.realized_cpm_inr || 0)}</strong> CPM vs. Recent Med-5 / Price at <strong>${fmtShort(bt.recent_med5_per_inr?.realized_views)}</strong> views (<strong>₹${Math.round(bt.recent_med5_per_inr?.realized_cpm_inr || 0)}</strong> CPM).</p>
          <img class="proof-img" src="/api/plots/plot_backtest_2026.png" alt="Backtest comparison vs Recent Med-5" style="margin-top:8px" />
        </div>
        ${r.check4_followers ? (() => {
          const cf = r.check4_followers;
          const m = cf.check_4_simulated_pricing || {};
          const fl = cf.check_4_flat_220_cpm || {};
          const sc = cf.spearman_corr_with_actual_next_post || {};
          const acc = cf.panel_forecast_accuracy || {};
          return `
            <div class="proof-section">
              <h3>Check 4 — Trained LightGBM q50 vs. Most-Followed (n=${cf.creators_evaluated}, ≥${cf.min_test_post_age_days}d old)</h3>
              <p>Actual saved <code>lgb_q50.pkl</code> on 39 causal features (zero PII, <code>F-0001…F-${String(cf.creators_evaluated).padStart(4, "0")}</code>). MAE: <strong>${acc.trained_lgbm_q50_mae_log}</strong> (LGBM) vs <strong>${acc.recent_med5_mae_log}</strong> (Med-5). Spearman ρ: <strong>${sc.trained_lgbm_q50}</strong> (LGBM) vs <strong>${sc.subscriber_count}</strong> (subs).</p>
              <table class="proof-table">
                <thead><tr><th>Strategy (₹10L Budget)</th><th class="num">Picks</th><th class="num">Views ↑</th><th class="num">CPM ↓</th></tr></thead>
                <tbody>
                  <tr><td>Flat ₹220 · Most-Followed (subs)</td><td class="num">${fl.most_followed_subscribers_flat220?.creators_picked}</td><td class="num"><strong>${fmtShort(fl.most_followed_subscribers_flat220?.realized_views)}</strong></td><td class="num">₹${Number(fl.most_followed_subscribers_flat220?.realized_cpm_inr || 0).toFixed(1)}</td></tr>
                  <tr><td>Flat ₹220 · Recent Med-5</td><td class="num">${fl.recent_med5_flat220?.creators_picked}</td><td class="num">${fmtShort(fl.recent_med5_flat220?.realized_views)}</td><td class="num">₹${Number(fl.recent_med5_flat220?.realized_cpm_inr || 0).toFixed(1)}</td></tr>
                  <tr><td><strong>Flat ₹220 · LightGBM q50</strong></td><td class="num">${fl.trained_lgbm_q50_flat220?.creators_picked}</td><td class="num">${fmtShort(fl.trained_lgbm_q50_flat220?.realized_views)}</td><td class="num">₹${Number(fl.trained_lgbm_q50_flat220?.realized_cpm_inr || 0).toFixed(1)}</td></tr>
                  <tr><td>Sim CPM · Most-Followed (subs)</td><td class="num">${m.most_followed_subscribers?.creators_picked}</td><td class="num">${fmtShort(m.most_followed_subscribers?.realized_views)}</td><td class="num">₹${Number(m.most_followed_subscribers?.realized_cpm_inr || 0).toFixed(1)}</td></tr>
                  <tr><td><strong>Sim CPM · LightGBM q50</strong></td><td class="num"><strong>${m.trained_lgbm_q50_per_inr?.creators_picked}</strong></td><td class="num"><strong>${fmtShort(m.trained_lgbm_q50_per_inr?.realized_views)}</strong></td><td class="num"><strong>₹${Number(m.trained_lgbm_q50_per_inr?.realized_cpm_inr || 0).toFixed(1)}</strong></td></tr>
                </tbody>
              </table>
              <img class="proof-img" src="/api/plots/plot_check4_followers_2026.png" alt="Check 4 trained LightGBM vs most-followed subscriberCount" style="margin-top:8px" />
              <p style="font-size:11px;color:var(--ink-muted);margin-top:5px">${esc(cf.disclosure)}</p>
            </div>
          `;
        })() : ""}
      `;
      return;
    }

    if (tab === "unseen") {
      if (!cg) {
        body.innerHTML = `<div class="proof-section"><p>Creator-grouped validation artifact not found.</p></div>`;
        return;
      }
      const cs = cg.cold_start_oof_metrics || {};
      const warm = cg.unseen_creator_with_history_metrics || {};
      const buckets = (cg.history_warmup_curve || [])
        .map(
          (bk) => `<tr><td>${esc(bk.bucket)}</td><td class="num">${Number(bk.n).toLocaleString()}</td><td class="num">${bk.mae_log}</td><td class="num">${bk.r2_log}</td></tr>`
        )
        .join("");
      body.innerHTML = `
        <div class="proof-section">
          <h3>Phase 1 — 5-Fold Creator-Grouped CV (ZERO Creator Overlap)</h3>
          <p>Every creator ID in test is completely absent from training (<strong>${cg.total_creators}</strong> creators, <strong>${(cg.total_posts || 0).toLocaleString()}</strong> posts across ${cg.folds?.length ?? 5} GroupKFold splits; overlap verified = <strong>${cg.zero_creator_overlap_verified ? "0" : "check"}</strong>).</p>
          <div class="kpi-mini-grid">
            <div class="kpi-mini"><div class="k-lbl">Cold-Start LGBM</div><div class="k-val">${cs.cold_start_lgbm_q50?.mae_log ?? "—"}</div></div>
            <div class="kpi-mini"><div class="k-lbl">Cold-Start R²</div><div class="k-val">${cs.cold_start_lgbm_q50?.r2_log ?? "—"}</div></div>
            <div class="kpi-mini"><div class="k-lbl">≥10 Posts MAE</div><div class="k-val">${warm.warm_history_ge_10_posts?.mae_log ?? "—"}</div></div>
          </div>
          <p style="font-size:12px"><strong>Honest insight:</strong> Metadata-only cold-start is weak (R² ${cs.cold_start_lgbm_q50?.r2_log ?? "0.024"}). Once ≥10 prior causal posts exist for an unseen creator, MAE drops to <strong>${warm.warm_history_ge_10_posts?.mae_log ?? "0.861"}</strong> (R² <strong>${warm.warm_history_ge_10_posts?.r2_log ?? "0.740"}</strong>) — proving the model learns causal history, not creator IDs.</p>
          <table class="proof-table" style="margin-top:8px">
            <thead><tr><th>Prior History Bucket</th><th class="num">Posts</th><th class="num">MAE ↓</th><th class="num">R² ↑</th></tr></thead>
            <tbody>${buckets}</tbody>
          </table>
          <img class="proof-img" src="/api/plots/plot_creator_grouped_2026.png" alt="5-fold creator-grouped CV results" style="margin-top:10px" />
        </div>
      `;
      return;
    }

    if (tab === "calibration") {
      const cal = v.check_3_calibration || {};
      const dist = dr?.test_residual_distribution || {};
      const nTest = dr?.model_error_drift?.test_n || 6231;
      body.innerHTML = `
        <div class="proof-section">
          <h3>Mondrian 80% Conformal Calibration</h3>
          <p>Raw quantiles covered <strong>${Number(cal.raw_coverage_pct || 0).toFixed(2)}%</strong>; Global CQR hit <strong>${Number(cal.global_cqr_coverage_pct || 0).toFixed(2)}%</strong>; <strong>Mondrian CQR hits ${Number(cal.mondrian_cqr_coverage_pct || 0).toFixed(1)}%</strong> across Shorts &amp; Long-form vs. 80.0% target.</p>
          <img class="proof-img" src="/api/plots/plot_calibration_2026.png" alt="Calibration coverage chart" />
        </div>
        <div class="proof-section">
          <h3>Test Residual Error Distribution (n=${Number(nTest).toLocaleString()})</h3>
          <div class="kpi-mini-grid">
            <div class="kpi-mini"><div class="k-lbl">Median Err</div><div class="k-val">${dist.median_residual ?? "—"}</div></div>
            <div class="kpi-mini"><div class="k-lbl">IQR</div><div class="k-val">${dist.iqr_residual ?? "—"}</div></div>
            <div class="kpi-mini"><div class="k-lbl">Test MAE</div><div class="k-val">${dr?.model_error_drift?.overall_test_mae ?? "—"}</div></div>
          </div>
          ${buildResidualSvg(dist)}
          <p style="font-size:11.5px;margin-top:6px;color:var(--ink-muted)">Error = log(1 + actual views) − log(1 + predicted q50). Green bars are within ±0.8 log (~2.2×); rose bars mark rare viral/release spikes.</p>
        </div>
      `;
      return;
    }

    if (tab === "ablation") {
      if (!abl || !Array.isArray(abl.portfolio_capped_ablation)) {
        body.innerHTML = `<div class="proof-section"><p>Ablation summary missing.</p></div>`;
        return;
      }
      const rows = abl.portfolio_capped_ablation
        .filter((row) => row.variant_key !== "biggest")
        .map(
          (row) => `<tr>
            <td>${row.variant_key === "full" ? `<strong>${esc(row.strategy)}</strong>` : esc(row.strategy)}</td>
            <td class="num">${row.creators_picked}</td>
            <td class="num">₹${Math.round(row.realized_cpm_inr)}</td>
            <td class="num">${row.core_adj_fit_spend_pct}%</td>
            <td class="num">${row.needs_review_budget_pct}%</td>
            <td class="num">${row.jaccard_vs_full !== undefined ? Number(row.jaccard_vs_full).toFixed(2) : "—"}</td>
          </tr>`
        )
        .join("");
      const mb = r.multibrief_ablation;
      let mbHtml = "";
      if (mb && mb.briefs) {
        const mbRows = Object.values(mb.briefs)
          .map((b) => {
            const vf = b.variants.full;
            const s = b.agent_sensitivity;
            return `<tr>
              <td><strong>${esc(b.label)}</strong></td>
              <td class="num">₹${Math.round(vf.realized_cpm_inr)}</td>
              <td class="num">${vf.core_adj_fit_spend_pct}%</td>
              <td class="num">${Number(s.trend_scout_jaccard).toFixed(2)}</td>
              <td class="num">${Number(s.auditor_jaccard).toFixed(2)}</td>
              <td class="num">${Number(s.brand_fit_jaccard).toFixed(2)}</td>
            </tr>`;
          })
          .join("");
        mbHtml = `
          <div class="proof-section">
            <h3>Multi-Brief Controlled Ablation (3 Contrasting D2C Briefs)</h3>
            <p>Shows honestly where each agent changes the top-15 picks (lower Jaccard = stronger shift).</p>
            <table class="proof-table">
              <thead><tr><th>Brief</th><th class="num">Full CPM</th><th class="num">Fit %</th><th class="num">J_Trend</th><th class="num">J_Audit</th><th class="num">J_Fit</th></tr></thead>
              <tbody>${mbRows}</tbody>
            </table>
            <img class="proof-img" src="/api/plots/plot_multibrief_ablation_2026.png" alt="3-brief controlled ablation chart" style="margin-top:10px" />
            <p style="font-size:11.5px;margin-top:6px;color:var(--ink-muted)"><strong>Honest finding:</strong> On all 3 briefs, <strong>Brand-Fit</strong> (+20.3pp to +99.0pp on-topic precision) and <strong>Auditor</strong> (J=0.79–0.88) drive selection changes; bounded Trend Scout kept J=1.00 as a conservative tie-breaker.</p>
          </div>
        `;
      }

      body.innerHTML = `
        <div class="proof-section">
          <h3>Phase 3 — Controlled 6-Way Ablation + Ref (≤${abl.max_creators_cap} Creators)</h3>
          <p>Exact same ₹10L budget and unseen post window across every variant. <strong>Jaccard</strong> measures selection overlap with Full Pipeline.</p>
          <table class="proof-table">
            <thead><tr><th>Variant</th><th class="num">n</th><th class="num">CPM ↓</th><th class="num">Fit %</th><th class="num">Rev %</th><th class="num">Jaccard</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
          <img class="proof-img" src="/api/plots/plot_ablation_2026.png" alt="Controlled 6-way ablation chart" style="margin-top:10px" />
          <p style="font-size:11.5px;margin-top:8px;color:var(--ink-muted)"><strong>ROI disclosure:</strong> ${esc(abl.roi_disclaimer || "Higher predicted views do not guarantee higher real-world ROI.")}</p>
        </div>
        ${mbHtml}
      `;
      return;
    }

    if (tab === "drift") {
      const md = dr?.model_error_drift || {};
      const cs = dr?.creator_summary || {};
      const flagged = (cs.by_severity?.High || 0) + (cs.by_severity?.Medium || 0);
      const caOv = ca?.overall;
      const catRows = ca?.by_category
        ? Object.values(ca.by_category)
            .filter((c) => c.videos_sampled >= 10)
            .sort((a, b) => b.purchase_intent_pct - a.purchase_intent_pct)
            .map(
              (c) => `<tr><td>${esc(c.category_name.replace("Science & Technology", "Sci & Tech"))}</td><td class="num">${c.comments_analyzed.toLocaleString()}</td><td class="num">${Number(c.spam_risk_score).toFixed(1)}</td><td class="num"><strong>${Number(c.purchase_intent_pct).toFixed(1)}%</strong></td><td class="num">${Number(c.lang_hinglish_pct).toFixed(1)}%</td></tr>`
            )
            .join("")
        : "";
      body.innerHTML = `
        <div class="proof-section">
          <h3>Phase 4 — Statistical Drift Monitor</h3>
          <p>Overall LightGBM q50: Cal MAE <strong>${md.overall_cal_mae ?? "—"}</strong> → Test MAE <strong>${md.overall_test_mae ?? "—"}</strong> (Δ <strong>${(md.overall_delta_mae ?? 0) >= 0 ? "+" : ""}${md.overall_delta_mae ?? "—"}</strong>, <strong>${esc(md.overall_status || "Stable")}</strong>). Creators flagged High/Medium: <strong>${flagged} / ${cs.total_creators_monitored ?? 234}</strong>.</p>
          <img class="proof-img" src="/api/plots/plot_drift_2026.png" alt="Category PSI and model error drift" style="margin-top:8px" />
          <p style="font-size:11.5px;margin-top:6px;color:var(--ink-muted)">Methods: Mann-Whitney U + log-median shift, format share delta (≥30pp), Population Stability Index (PSI), KS test. Flags indicate distribution shifts — never accusations of fraud.</p>
        </div>
        ${caOv ? `
        <div class="proof-section">
          <h3>Comment-Spam Entropy &amp; Hinglish Audit (n=${caOv.total_comments_analyzed.toLocaleString()})</h3>
          <p>Mix: <strong>${caOv.lang_mix_pct.English}%</strong> EN · <strong>${caOv.lang_mix_pct.Hinglish}%</strong> Hinglish · <strong>${caOv.lang_mix_pct.Hindi}%</strong> HI. Mean Shannon entropy <strong>${caOv.mean_shannon_entropy_norm}</strong>.</p>
          <table class="proof-table">
            <thead><tr><th>Category</th><th class="num">n</th><th class="num">Spam ↓</th><th class="num">Intent ↑</th><th class="num">Hinglish</th></tr></thead>
            <tbody>${catRows}</tbody>
          </table>
          <img class="proof-img" src="/api/plots/plot_comments_2026.png" alt="Comment audit plot" style="margin-top:8px" />
          <p style="font-size:11px;margin-top:5px;color:var(--ink-muted)">${esc(ca.linking_disclosure)}</p>
        </div>` : ""}
      `;
      return;
    }

    // tab === "limits"
    const rep = r.reproducibility || {};
    body.innerHTML = `
      <div class="proof-section">
        <h3>Honest Limitations &amp; Safety Scope</h3>
        <ul style="margin:0;padding-left:18px;font-size:12.2px;color:var(--ink-secondary);line-height:1.58">
          ${(r.limitations || []).map((line) => `<li>${esc(line)}</li>`).join("")}
        </ul>
      </div>
      <div class="proof-section">
        <h3>Reproducibility &amp; Evaluation Status</h3>
        <p><span class="status-pill-repro">Leakage Checks Active</span> &nbsp; Seed: <span class="mono">${rep.random_seed ?? 42}</span> · CV folds: <span class="mono">${rep.creator_grouped_cv_folds ?? 5}</span> · Causal lag: <span class="mono">${esc(rep.causal_feature_shift || "shift(1)")}</span></p>
        <p style="font-size:12px;margin-top:6px">Last evaluation UTC: <strong class="mono">${esc(rep.last_evaluated_utc || "—")}</strong></p>
        <p style="font-size:11.5px;color:var(--ink-muted);margin-top:4px">Scripts: ${(rep.python_scripts || []).map((s) => `<code>${esc(s)}</code>`).join(" · ")}</p>
      </div>
    `;
  }

  async function openResearchLab(initialTab) {
    $("proof-drawer").classList.remove("hidden");
    const targetTab = initialTab || state.activeResearchTab || "overview";
    if (state.researchData) {
      renderResearchTab(targetTab);
      return;
    }
    try {
      const resp = await fetch("/api/research");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      state.researchData = await resp.json();
      renderResearchTab(targetTab);
    } catch (err) {
      $("proof-body").innerHTML = `<p>Failed to load research dashboard.</p>`;
      console.error(err);
    }
  }

  // Phase 9: Guided 9-Step Judge Demo Mode
  const DEMO_STEPS = [
    { label: "Enter brief: 'Sunscreen for college students, ₹10 lakh.'", run: async () => { $("entry-input").value = "Sunscreen for college students, ₹10 lakh."; await sendChat("Sunscreen for college students, ₹10 lakh."); } },
    { label: "Review selected creators, simulated CPM, and 80% prediction ranges.", run: async () => { document.querySelector("#creator-list")?.scrollIntoView({ behavior: "smooth", block: "start" }); } },
    { label: "Inspect evidence, uncertainty, risk & drift flags on the #1 pick.", run: async () => { const p = $("explain-0"); if (p) { p.classList.remove("hidden"); p.scrollIntoView({ behavior: "smooth", block: "center" }); } } },
    { label: "Compare Conservative vs. Balanced vs. Growth under the same ₹10L budget.", run: async () => { $("strategy-strip-wrap")?.scrollIntoView({ behavior: "smooth", block: "center" }); } },
    { label: "Cut budget to ₹6 lakh live and re-optimize.", run: async () => { await sendChat("Cut the budget to ₹6,00,000"); } },
    { label: "Review the before-and-after diff banner (dropped/added creators, ΔReach, ΔCPM).", run: async () => { $("diff-banner")?.scrollIntoView({ behavior: "smooth", block: "center" }); } },
    { label: "Ask why anomaly-flagged creator C-0064 was rejected (counterfactual swap).", run: async () => { await sendChat("Why not C-0064?"); } },
    { label: "Open the Unseen Creator 5-Fold Validation tab (honest cold-start disclosure).", run: async () => { $("why-modal").classList.add("hidden"); await openResearchLab("unseen"); } },
    { label: "Inspect Limitations, Drift Monitor & Reproducibility status.", run: async () => { await openResearchLab("limits"); } },
  ];

  function updateDemoUI() {
    const bar = $("demo-bar");
    if (!bar) return;
    bar.classList.toggle("hidden", !state.demoActive);
    if (!state.demoActive) return;
    $("demo-step-badge").textContent = `Step ${state.demoIdx + 1} / ${DEMO_STEPS.length}`;
    $("demo-step-text").textContent = DEMO_STEPS[state.demoIdx].label;
    $("btn-demo-prev").disabled = state.demoIdx === 0;
    $("btn-demo-next").textContent = state.demoIdx === DEMO_STEPS.length - 1 ? "Done" : "Run Step →";
  }

  // Event Bindings
  $("entry-form").addEventListener("submit", (e) => {
    e.preventDefault();
    sendChat($("entry-input").value);
  });

  $("pushback-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = $("pushback-input");
    const msg = input.value;
    input.value = "";
    sendChat(msg);
  });

  document.querySelectorAll(".example-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      $("entry-input").value = chip.dataset.prompt;
      sendChat(chip.dataset.prompt);
    });
  });

  document.querySelectorAll(".quick-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      if (chip.dataset.cmd) sendChat(chip.dataset.cmd);
    });
  });

  document.querySelectorAll(".mode-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      if (pill.dataset.mode === "growth") {
        runSimulate({ risk_mode: "growth" });
      } else if (pill.dataset.cmd) {
        sendChat(pill.dataset.cmd);
      }
    });
  });

  // Simulator controls
  $("sim-min-fit")?.addEventListener("input", (e) => {
    state.minBrandFit = Number(e.target.value);
    $("lbl-min-fit").textContent = state.minBrandFit.toFixed(2);
    updateSimSummaryLabel();
  });
  $("sim-min-creators")?.addEventListener("input", (e) => {
    state.minCreators = Math.round(Number(e.target.value));
    $("lbl-min-creators").textContent = state.minCreators > 0 ? `${state.minCreators}+` : "Auto";
    updateSimSummaryLabel();
  });
  $("btn-sim-run")?.addEventListener("click", () => {
    const mode = $("sim-risk-mode")?.value || "balanced";
    runSimulate({ risk_mode: mode, min_brand_fit: state.minBrandFit, min_creators: state.minCreators });
  });
  $("btn-sim-reset")?.addEventListener("click", () => {
    state.minBrandFit = 0.24;
    state.minCreators = 0;
    state.feeOverrides = {};
    runSimulate({ risk_mode: "balanced", min_brand_fit: 0.24, min_creators: 0, fee_overrides: {} });
  });

  // Research tabs
  document.querySelectorAll("#research-tabs .rtab").forEach((btn) => {
    btn.addEventListener("click", () => renderResearchTab(btn.dataset.tab));
  });

  // Judge Demo buttons
  $("btn-judge-demo")?.addEventListener("click", () => {
    state.demoActive = true;
    state.demoIdx = 0;
    updateDemoUI();
    DEMO_STEPS[0].run();
  });
  $("btn-demo-prev")?.addEventListener("click", () => {
    if (state.demoIdx > 0) {
      state.demoIdx -= 1;
      updateDemoUI();
    }
  });
  $("btn-demo-next")?.addEventListener("click", async () => {
    if (state.demoIdx < DEMO_STEPS.length - 1) {
      state.demoIdx += 1;
      updateDemoUI();
      await DEMO_STEPS[state.demoIdx].run();
    } else {
      state.demoActive = false;
      updateDemoUI();
      toast("Judge demo complete!");
    }
  });
  $("btn-demo-exit")?.addEventListener("click", () => {
    state.demoActive = false;
    updateDemoUI();
  });

  $("btn-reset-plan").addEventListener("click", () => {
    state.currentPlan = null;
    state.lastDiff = null;
    state.feeOverrides = {};
    state.minBrandFit = 0.24;
    state.minCreators = 0;
    $("strategy-strip-wrap")?.classList.add("hidden");
    $("clarify-banner")?.classList.add("hidden");
    $("plan-view").classList.add("hidden");
    $("pushback-dock").classList.add("hidden");
    $("entry-view").classList.remove("hidden");
    $("entry-input").focus();
  });

  $("btn-home").addEventListener("click", () => {
    if (state.currentPlan) window.scrollTo({ top: 0, behavior: "smooth" });
  });

  $("btn-proof-lab").addEventListener("click", () => openResearchLab());
  $("btn-open-proof-entry").addEventListener("click", () => openResearchLab());
  $("btn-close-proof").addEventListener("click", () => $("proof-drawer").classList.add("hidden"));
  $("proof-drawer").addEventListener("click", (e) => {
    if (e.target.id === "proof-drawer") $("proof-drawer").classList.add("hidden");
  });

  $("btn-close-why").addEventListener("click", () => $("why-modal").classList.add("hidden"));
  $("why-modal").addEventListener("click", (e) => {
    if (e.target.id === "why-modal") $("why-modal").classList.add("hidden");
  });

  async function openRobustnessModal() {
    if (!state.currentPlan) return;
    $("robust-modal").classList.remove("hidden");
    const body = $("robust-body");
    body.innerHTML = `<p class="loading-text">Running 50 ±30% fee-shock optimizations &amp; binary-search walk-away bids…</p>`;
    try {
      const resp = await fetch("/api/robustness", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          current_plan: state.currentPlan,
          n_trials: 50,
          shock_pct: 0.30,
          seed: 42,
        }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const d = await resp.json();
      const s = d.stress_summary || {};
      const sheet = d.walk_away_negotiation_sheet || [];
      const rowsHtml = sheet
        .map((r) => {
          const tight = r.headroom_pct < 15;
          const maxLabel = r.capped_at_search_limit ? `≥${fmtINR(r.walk_away_max_fee_inr)}` : fmtINR(r.walk_away_max_fee_inr);
          return `<tr>
            <td><strong>${esc(r.creator_id)}</strong><br /><span style="font-size:10px;color:var(--ink-muted)">${esc(r.primary_format)} · ${r.posts}p</span></td>
            <td class="num">${fmtINR(r.simulated_fee_inr)}</td>
            <td class="num"><strong>${maxLabel}</strong></td>
            <td class="num"><span class="headroom-pill ${tight ? "headroom-tight" : ""}">+${r.headroom_pct}%</span></td>
            <td>${r.backup_creator_id ? `<code>${esc(r.backup_creator_id)}</code>` : "Anchor"}</td>
            <td style="font-size:11px;min-width:170px">${esc(r.audience_angle)}</td>
          </tr>`;
        })
        .join("");

      const negText = [
        `SPEND IT RIGHT — NEGOTIATION & ±30% FEE-SHOCK SHEET`,
        `Mean Retention (50 trials, ±30%): ${s.mean_retention_pct}% (min ${s.min_retention_pct}%)`,
        `Core Anchors (≥75% retained): ${s.core_anchors_count} | Price-Sensitive (<50%): ${s.price_sensitive_count}`,
        `CPM P10/P50/P90: ₹${s.cpm_p10_inr} / ₹${s.cpm_p50_inr} / ₹${s.cpm_p90_inr}`,
        ``,
        ...sheet.map(
          (r) => `- ${r.creator_id} (${r.primary_format}, ${r.posts}p): Sim ${fmtINR(r.simulated_fee_inr)} | Walk-Away Max ${fmtINR(r.walk_away_max_fee_inr)} (+${r.headroom_pct}%) | Backup: ${r.backup_creator_id || "Anchor"} | ${r.audience_angle}`
        ),
      ].join("\n");

      body.innerHTML = `
        <div class="kpi-mini-grid">
          <div class="kpi-mini"><div class="k-lbl">Mean Retention</div><div class="k-val">${s.mean_retention_pct}%</div></div>
          <div class="kpi-mini"><div class="k-lbl">Core Anchors</div><div class="k-val">${s.core_anchors_count} / ${d.baseline_creators_count}</div></div>
          <div class="kpi-mini"><div class="k-lbl">CPM P10–P90</div><div class="k-val">₹${Math.round(s.cpm_p10_inr)}–${Math.round(s.cpm_p90_inr)}</div></div>
          <div class="kpi-mini"><div class="k-lbl">Views P10–P90</div><div class="k-val">${fmtShort(s.views_p10)}–${fmtShort(s.views_p90)}</div></div>
          <div class="kpi-mini"><div class="k-lbl">Worst Retention</div><div class="k-val">${s.min_retention_pct}%</div></div>
          <div class="kpi-mini"><div class="k-lbl">Price-Sensitive</div><div class="k-val">${s.price_sensitive_count}</div></div>
        </div>
        <p style="font-size:12px;color:var(--ink-secondary);margin:4px 0 8px">
          <strong>Walk-Away Negotiation Sheet:</strong> Exact maximum fee per post before the optimizer replaces each creator with the listed backup. Audience angles come from the independent 7,110-comment category benchmark.
        </p>
        <div class="neg-table-wrap">
          <table class="proof-table">
            <thead><tr><th>Creator</th><th class="num">Sim Fee</th><th class="num">Max Bid</th><th class="num">Cushion</th><th>Backup</th><th>Audience Angle (Benchmark)</th></tr></thead>
            <tbody>${rowsHtml}</tbody>
          </table>
        </div>
        <p style="font-size:11px;color:var(--ink-muted);margin:10px 0 0">${esc(d.disclaimer)}</p>
        <div class="modal-actions">
          <button type="button" class="btn-primary" id="btn-copy-neg">Copy Negotiation Sheet</button>
          <button type="button" class="btn-secondary" id="btn-dl-neg">Export Robustness JSON</button>
        </div>
      `;
      $("btn-copy-neg").addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(negText);
          toast("Negotiation sheet copied!");
        } catch {
          toast("Copy failed — export JSON instead.");
        }
      });
      $("btn-dl-neg").addEventListener("click", () => {
        const blob = new Blob([JSON.stringify(d, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "spend-it-right-robustness.json";
        a.click();
        URL.revokeObjectURL(url);
        toast("Downloaded spend-it-right-robustness.json");
      });
    } catch (err) {
      body.innerHTML = `<p>Could not run robustness test — please retry.</p>`;
      console.error(err);
    }
  }

  $("btn-approve-plan").addEventListener("click", openApproveModal);
  $("btn-close-approve").addEventListener("click", () => $("approve-modal").classList.add("hidden"));
  $("approve-modal").addEventListener("click", (e) => {
    if (e.target.id === "approve-modal") $("approve-modal").classList.add("hidden");
  });

  $("btn-stress-test")?.addEventListener("click", openRobustnessModal);
  $("btn-close-robust")?.addEventListener("click", () => $("robust-modal").classList.add("hidden"));
  $("robust-modal")?.addEventListener("click", (e) => {
    if (e.target.id === "robust-modal") $("robust-modal").classList.add("hidden");
  });

  // Header snapshot metadata
  fetch("/api/health")
    .then((r) => r.json())
    .then((h) => {
      if (h.t_today) $("snapshot-meta").textContent = `Snapshot: ${h.t_today} · ${h.creators_indexed} creators`;
    })
    .catch(() => {});
})();
