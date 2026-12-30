(() => {
  "use strict";

  const state = {
    currentPlan: null,
    lastDiff: null,
    busy: false,
    validationLoaded: false,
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
    el.textContent = msg;
    el.classList.remove("hidden");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => el.classList.add("hidden"), 2400);
  }

  function setBusy(isBusy, label) {
    state.busy = isBusy;
    $("btn-generate").disabled = isBusy;
    $("btn-send").disabled = isBusy;
    $("btn-generate").querySelector("span").textContent = isBusy ? (label || "Planning…") : "Build Plan";
    $("btn-send").textContent = isBusy ? "…" : "Send";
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
        renderPlan(data);
        window.scrollTo({ top: 0, behavior: "smooth" });
      }
    } catch (err) {
      toast("Could not reach backend — please retry.");
      console.error(err);
    } finally {
      setBusy(false);
    }
  }

  function renderPlan(apiData) {
    const plan = state.currentPlan;
    const s = plan.summary;

    $("entry-view").classList.add("hidden");
    $("plan-view").classList.remove("hidden");
    $("pushback-dock").classList.remove("hidden");

    // Strategist reply + number guard badge
    $("copilot-message").textContent = apiData.assistant_message || plan.thesis;
    const guard = apiData.guard || { llm_used: false, number_guard_passed: true };
    $("guard-tag").textContent = guard.llm_used
      ? guard.number_guard_passed
        ? "LLM + Number Guard Verified"
        : "Guard Triggered · Deterministic Safe"
      : "Deterministic · Zero Invented Numbers";

    // Diff Banner
    const diffEl = $("diff-banner");
    if (state.lastDiff) {
      const d = state.lastDiff;
      const parts = [];
      if (d.delta_budget_inr !== 0) {
        parts.push(`<span class="diff-pill">Budget ${d.delta_budget_inr > 0 ? "+" : "−"}${fmtINR(Math.abs(d.delta_budget_inr))}</span>`);
      }
      parts.push(`<span class="diff-pill">Reach ${d.delta_views_mid >= 0 ? "+" : "−"}${fmtShort(Math.abs(d.delta_views_mid))}</span>`);
      parts.push(`<span class="diff-pill">CPM ${d.delta_cpm_inr >= 0 ? "+" : "−"}₹${Math.abs(d.delta_cpm_inr).toFixed(1)}</span>`);
      if (d.dropped.length) parts.push(`<span>Dropped: <strong>${esc(d.dropped.join(", "))}</strong></span>`);
      if (d.added.length) parts.push(`<span>Added: <strong>${esc(d.added.join(", "))}</strong></span>`);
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
      briefLabel.textContent = `Campaign Brief · Active budget: ${fmtINR(plan.budget_inr)} · Risk: ${modeCap} · Goal: ${objCap}${tutTag}`;
    }
    $("plan-brief").textContent = plan.brief;
    $("m-spent").textContent = fmtINR(s.spent_inr);
    $("m-util-bar").style.width = `${Math.min(100, s.utilization_pct)}%`;
    $("m-budget-sub").textContent = `of ${fmtINR(plan.budget_inr)} (${s.utilization_pct}%)`;
    $("m-views").textContent = fmtShort(s.expected_views_mid);
    $("m-range").textContent = `80% range: ${fmtShort(s.expected_views_lo)} – ${fmtShort(s.expected_views_hi)}`;
    $("m-cpm").textContent = `₹${Math.round(s.blended_cpm_inr)}`;
    $("m-posts-sub").textContent = `${s.creators_count} creators · ${s.total_posts} posts`;
    const verifiedPct = Math.round((s.verified_spend_inr / Math.max(s.spent_inr, 1)) * 100);
    $("m-trust").textContent = `${verifiedPct}% Verified`;
    const fitPart = s.core_fit_share_pct != null ? `${Math.round(s.core_fit_share_pct)}% Core/Adj fit · ` : "";
    const revPart = s.review_budget_share_pct != null ? `${s.review_budget_share_pct}% review (≤${s.max_review_cap_pct ?? 15}%)` : `${s.conflicts_count} disagreement${s.conflicts_count === 1 ? "" : "s"} settled`;
    $("m-conflicts-sub").textContent = `${fitPart}${revPart}`;

    // Active mode pill styling
    document.querySelectorAll(".mode-pill").forEach((btn) => {
      const cmd = btn.dataset.cmd.toLowerCase();
      const active =
        (cmd.includes("conservative") && plan.risk_mode === "conservative") ||
        (cmd.includes("engagement") && plan.objective === "engagement") ||
        (cmd.includes("balanced") && plan.risk_mode === "balanced" && plan.objective === "balanced");
      btn.classList.toggle("active", active);
    });

    // Active quick-chip styling (Tutorials / Verified only)
    document.querySelectorAll(".quick-chip").forEach((chip) => {
      const cmd = (chip.dataset.cmd || "").toLowerCase();
      const active =
        (cmd.includes("tutorial") && Boolean(plan.prefer_tutorial)) ||
        (cmd.includes("conservative") && plan.risk_mode === "conservative");
      chip.classList.toggle("active", active);
    });

    // Creator Allocation Rows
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

        const conflictBadge = c.conflict
          ? `<button type="button" class="badge badge-conflict" data-toggle-conflict="${idx}">⚠ ${esc(c.conflict.badge)} ▾</button>`
          : "";

        const conflictDetail = c.conflict
          ? `<div class="conflict-detail hidden" id="conflict-${idx}">
              <strong>Agent disagreement (${esc(c.conflict.agents.join(" vs. "))}):</strong> ${esc(c.conflict.disagreement)}<br />
              <strong>How it was settled:</strong> ${esc(c.conflict.resolution)}
            </div>`
          : "";

        const fmtBadge = c.primary_format
          ? `<span class="badge badge-minor">${esc(c.primary_format)}</span>`
          : "";

        return `
          <article class="creator-row">
            <div class="creator-top">
              <div class="creator-id-group">
                <span class="cid">${esc(c.creator_id)}</span>
                <span class="cat-label">${esc(c.category_name)}</span>
                ${fmtBadge}
                ${auditBadge}
                ${trendBadge}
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

            <div class="creator-actions">
              <button type="button" class="btn-tiny danger" data-cmd="Drop ${esc(c.creator_id)}">Drop</button>
              <button type="button" class="btn-tiny" data-cmd="Pin ${esc(c.creator_id)}">Lock in</button>
              <span class="fit-meta">Fit ${c.brand_fit_score.toFixed(2)} · ${c.prev_post_count} prior posts</span>
            </div>
          </article>
        `;
      })
      .join("");

    // Wire expandable conflict pills & row buttons
    listEl.querySelectorAll("[data-toggle-conflict]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const panel = $(`conflict-${btn.dataset.toggleConflict}`);
        if (panel) panel.classList.toggle("hidden");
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

    // Update quick-tap "Why not?" chip — showcase real peer-anomaly creator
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
      `SPEND IT RIGHT — APPROVED CAMPAIGN BRIEF`,
      `Brief: ${p.brief}`,
      `Budget: ${fmtINR(p.budget_inr)} | Allocated: ${fmtINR(s.spent_inr)} (SIMULATED FEES)`,
      `Expected Reach: ${fmtShort(s.expected_views_mid)} (80% range: ${fmtShort(s.expected_views_lo)}–${fmtShort(s.expected_views_hi)})`,
      `Blended CPM: ₹${Math.round(s.blended_cpm_inr)} | Disagreements Settled: ${s.conflicts_count}`,
      ``,
      `ALLOCATIONS (Anonymized IDs):`,
      ...p.selected.map(
        (c) => `- ${c.creator_id} (${c.category_name}): ${c.posts} post(s), ${fmtINR(c.spend_inr)}, exp ${fmtShort(c.exp_views_mid)} views [${c.audit_status}]`
      ),
    ];
    const summaryText = lines.join("\n");

    $("approve-body").innerHTML = `
      <p style="font-size:13.5px;color:var(--ink-secondary);margin:0 0 12px">
        Ready to hand off! All creator IDs are anonymized and simulated fees are clearly labeled.
      </p>
      <pre class="export-pre">${esc(summaryText)}</pre>
      <div class="modal-actions">
        <button type="button" class="btn-primary" id="btn-copy-brief">Copy Summary</button>
        <button type="button" class="btn-secondary" id="btn-dl-json">Download JSON</button>
      </div>
    `;
    $("btn-copy-brief").addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(summaryText);
        toast("Campaign brief copied!");
      } catch {
        toast("Select and copy text manually.");
      }
    });
    $("btn-dl-json").addEventListener("click", () => {
      const blob = new Blob([JSON.stringify(p, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "spend-it-right-plan.json";
      a.click();
      URL.revokeObjectURL(url);
      toast("Downloaded spend-it-right-plan.json");
    });
    $("approve-modal").classList.remove("hidden");
  }

  async function openProofLab() {
    $("proof-drawer").classList.remove("hidden");
    if (state.validationLoaded) return;

    try {
      const resp = await fetch("/api/validation");
      const { dataset: ds, validation: v, data_audit: audit, split_info: sp, ablation: abl, comment_audit: commentAudit } = await resp.json();
      const is26 = ds === "2026";
      const suf = is26 ? "_2026" : "";
      const b = v.check_2_baselines;
      const cal = v.check_3_calibration;
      const bt = v.check_4_backtest_main;
      const btf = is26 ? v.check_4_backtest_flat_cpm : v.check_4_backtest_sensitivity_flat_cpm;

      const ourModel = is26 ? b.ensemble_q50 : b.our_lgbm;
      const fmtRow = is26 && b.creator_format_med5
        ? `<tr><td>Format-Aware Med-5 (Short→Short)</td><td class="num">${b.creator_format_med5.mae_log}</td><td class="num">${b.creator_format_med5.rmse_log}</td><td class="num">${b.creator_format_med5.spearman_rho}</td><td class="num">${b.creator_format_med5.r2_log}</td></tr>`
        : "";
      const calText = is26
        ? `Raw quantiles covered <strong>${Number(cal.raw_coverage_pct).toFixed(2)}%</strong>; Global CQR hit <strong>${Number(cal.global_cqr_coverage_pct).toFixed(2)}%</strong>; <strong>Mondrian (subgroup-conditional) CQR hits ${Number(cal.mondrian_cqr_coverage_pct).toFixed(1)}%</strong> vs. 80.0% target across Shorts &amp; Long-form.`
        : `Raw LightGBM quantiles covered <strong>${cal.raw_coverage_pct}%</strong> of unseen posts. After Conformalized Quantile Regression (q̂ = ${cal.cqr_q_hat_log}), empirical coverage hits <strong>${cal.cqr_coverage_pct}%</strong> vs. 80.0% target.`;

      const btOur = is26 ? bt.our_ensemble : bt.our_model;
      const btFlatOur = is26 ? btf.our_ensemble_flat : btf.our_model_flat_cpm;
      const btFlatBig = is26 ? btf.naive_biggest_flat : btf.naive_biggest_flat_cpm;

      let crossEraHtml = "";
      if (v.cross_era_comparison && v.cross_era_comparison.era_2017_2018_trending) {
        const e18 = v.cross_era_comparison.era_2017_2018_trending;
        const e26 = v.cross_era_comparison.era_2024_2026_all_uploads_shorts;
        crossEraHtml = `
          <div class="proof-section">
            <h3>Cross-Era Proof (2018 Archive vs. 2026 Shorts)</h3>
            <p>Our pipeline generalizes across two completely different YouTube eras — pre-Shorts Trending (2017–2018) and modern all-uploads + Shorts (2024–2026).</p>
            <table class="proof-table">
              <thead><tr><th>Era / Dataset</th><th class="num">Posts</th><th class="num" style="text-transform:none">Spearman ρ ↑</th><th class="num">R² ↑</th><th class="num">80% Cov</th></tr></thead>
              <tbody>
                <tr><td>2017–18 Trending Archive</td><td class="num">${e18.posts.toLocaleString()}</td><td class="num">${e18.spearman_rho}</td><td class="num">${e18.r2_log}</td><td class="num">${Number(e18.cqr_coverage_pct).toFixed(2)}%</td></tr>
                <tr><td><strong>2024–26 All Uploads + Shorts</strong></td><td class="num"><strong>${e26.posts.toLocaleString()}</strong></td><td class="num"><strong>${e26.spearman_rho}</strong></td><td class="num"><strong>${e26.r2_log}</strong></td><td class="num"><strong>${Number(e26.cqr_coverage_pct).toFixed(1)}%</strong></td></tr>
              </tbody>
            </table>
          </div>
        `;
      }

      let ablationHtml = "";
      if (abl && Array.isArray(abl.portfolio_capped_ablation)) {
        const bias = abl.mean_vs_median_bias_audit;
        const rowsHtml = abl.portfolio_capped_ablation
          .filter((r) => /Biggest|Recent Med-5|LightGBM Only|Auditor|Brand-Fit/.test(r.strategy))
          .map(
            (r) => `<tr>
              <td>${/Brand-Fit/.test(r.strategy) ? `<strong>${esc(r.strategy)}</strong>` : esc(r.strategy)}</td>
              <td class="num">${r.creators_picked}</td>
              <td class="num">₹${Math.round(r.realized_cpm_inr)}</td>
              <td class="num">${r.pred_to_realized_ratio.toFixed(2)}</td>
              <td class="num">${r.core_adj_fit_spend_pct}%</td>
            </tr>`
          )
          .join("");
        ablationHtml = `
          <div class="proof-section">
            <h3>Portfolio-Capped Ablation (≤${abl.max_creators_cap} Creators)</h3>
            <p>Each specialist agent added step by step on the exact same ₹10L unseen future window.</p>
            <table class="proof-table">
              <thead>
                <tr><th>Strategy</th><th class="num">n</th><th class="num">CPM ↓</th><th class="num">Pred/Act</th><th class="num">Fit %</th></tr>
              </thead>
              <tbody>${rowsHtml}</tbody>
            </table>
            ${bias ? `<p style="margin-top:6px;font-size:12px"><strong>Jensen’s inequality audit:</strong> Median residual <strong>${bias.median_log_residual >= 0 ? "+" : ""}${bias.median_log_residual}</strong>. Duan smearing multiplier <strong>${bias.duan_smearing_mean_multiplier}×</strong> explains why summed q50 medians are conservative.</p>` : ""}
            <img class="proof-img" src="/api/plots/plot_ablation${suf}.png" alt="Portfolio-capped multi-agent ablation chart" style="margin-top:8px" />
          </div>
        `;
      }

      const failNote = is26
        ? `Music shows highest volatility (MAE ${v.category_breakdown["Music"]?.ensemble_q50?.mae_log ?? "1.33"}) due to label/release spikes; YouTube’s Mar 31, 2025 Shorts replay counting change shifted median Short views (${sp.shorts_regime_shift_check?.pre_change_shorts_median_views?.toLocaleString()} → ${sp.shorts_regime_shift_check?.post_change_shorts_median_views?.toLocaleString()}).`
        : `MdAPE is slightly higher than RecentMed5 (${ourModel.mdape_pct}% vs ${b.creator_recent_med5.mdape_pct}%); News &amp; Politics ρ = ${v.category_breakdown["News & Politics"]?.our_lgbm?.spearman_rho ?? "0.31"}.`;

      $("proof-body").innerHTML = `
        <div class="proof-section">
          <h3>Check 1 &amp; 2 — Temporal Split vs. Baselines (${is26 ? "2024–2026" : "2017–2018"})</h3>
          <p>Trained strictly on older posts (<strong>${sp.counts.train.toLocaleString()}</strong> train / <strong>${sp.counts.cal.toLocaleString()}</strong> cal) and tested on <strong>${sp.counts.test.toLocaleString()}</strong> unseen future posts after <span class="mono">${esc(sp.t_today.slice(0, 10))}</span>. All historical features use <span class="mono">shift(1)</span>.</p>
          <table class="proof-table">
            <thead>
              <tr><th>Model</th><th class="num">MAE ↓</th><th class="num">RMSE ↓</th><th class="num" style="text-transform:none">ρ ↑</th><th class="num">R² ↑</th></tr>
            </thead>
            <tbody>
              <tr><td>Global Median</td><td class="num">${b.global_median.mae_log}</td><td class="num">${b.global_median.rmse_log}</td><td class="num">—</td><td class="num">${b.global_median.r2_log}</td></tr>
              <tr><td>Recent Median (5)</td><td class="num">${b.creator_recent_med5.mae_log}</td><td class="num">${b.creator_recent_med5.rmse_log}</td><td class="num">${b.creator_recent_med5.spearman_rho}</td><td class="num">${b.creator_recent_med5.r2_log}</td></tr>
              ${fmtRow}
              <tr><td>Recent Mean (5)</td><td class="num">${b.creator_recent_mean5.mae_log}</td><td class="num">${b.creator_recent_mean5.rmse_log}</td><td class="num">${b.creator_recent_mean5.spearman_rho}</td><td class="num">${b.creator_recent_mean5.r2_log}</td></tr>
              <tr><td><strong>Our LightGBM (q50)</strong></td><td class="num"><strong>${ourModel.mae_log}</strong></td><td class="num"><strong>${ourModel.rmse_log}</strong></td><td class="num"><strong>${ourModel.spearman_rho}</strong></td><td class="num"><strong>${ourModel.r2_log}</strong></td></tr>
            </tbody>
          </table>
          <img class="proof-img" src="/api/plots/plot_baselines${suf}.png" alt="Baselines and format comparison" style="margin-top:8px" />
        </div>

        <div class="proof-section">
          <h3>Check 3 — ${is26 ? "Mondrian" : "CQR"} 80% Confidence Calibration</h3>
          <p>${calText}</p>
          <img class="proof-img" src="/api/plots/plot_calibration${suf}.png" alt="80% prediction interval calibration" />
        </div>

        <div class="proof-section">
          <h3>Check 4 — ₹10,00,000 Backtest (Unseen Posts)</h3>
          <p>Realized views on each creator’s actual post after <span class="mono">${esc(sp.t_today.slice(0, 10))}</span> using uncapped simulated fees:</p>
          <table class="proof-table">
            <thead>
              <tr><th>Strategy</th><th class="num">Picks</th><th class="num">Real Views ↑</th><th class="num">CPM ↓</th></tr>
            </thead>
            <tbody>
              <tr><td><strong>Spend It Right</strong></td><td class="num">${btOur.creators_picked}</td><td class="num"><strong>${fmtShort(btOur.realized_views)}</strong></td><td class="num"><strong>₹${Math.round(btOur.realized_cpm_inr)}</strong></td></tr>
              ${bt.recent_med5_per_inr ? `<tr><td>Recent Med-5 / Price</td><td class="num">${bt.recent_med5_per_inr.creators_picked}</td><td class="num">${fmtShort(bt.recent_med5_per_inr.realized_views)}</td><td class="num">₹${Math.round(bt.recent_med5_per_inr.realized_cpm_inr)}</td></tr>` : ""}
              <tr><td>Biggest Creators</td><td class="num">${bt.naive_biggest.creators_picked}</td><td class="num">${fmtShort(bt.naive_biggest.realized_views)}</td><td class="num">₹${Math.round(bt.naive_biggest.realized_cpm_inr)}</td></tr>
              <tr><td>Flat ₹220 CPM Check</td><td class="num">${btFlatOur.creators_picked} vs ${btFlatBig.creators_picked}</td><td class="num">${fmtShort(btFlatOur.realized_views)} vs ${fmtShort(btFlatBig.realized_views)}</td><td class="num">₹${Math.round(btFlatOur.realized_cpm_inr)}</td></tr>
            </tbody>
          </table>
          <img class="proof-img" src="/api/plots/plot_backtest${suf}.png" alt="₹10L backtest comparison" style="margin-top:8px" />
        </div>

        ${ablationHtml}
        ${crossEraHtml}
        ${(() => {
          if (!commentAudit || !commentAudit.overall || !commentAudit.by_category) return "";
          const ov = commentAudit.overall;
          const catRows = Object.values(commentAudit.by_category)
            .filter((c) => c.videos_sampled >= 10)
            .sort((a, b) => b.purchase_intent_pct - a.purchase_intent_pct)
            .map((c) => `<tr>
              <td>${esc(c.category_name.replace("Science & Technology", "Sci & Tech"))}</td>
              <td class="num">${c.comments_analyzed.toLocaleString()}</td>
              <td class="num">${Number(c.spam_risk_score).toFixed(1)}</td>
              <td class="num"><strong>${Number(c.purchase_intent_pct).toFixed(1)}%</strong></td>
              <td class="num">${Number(c.skeptic_flag_pct).toFixed(1)}%</td>
              <td class="num">${Number(c.lang_hinglish_pct).toFixed(1)}%</td>
            </tr>`)
            .join("");
          return `
            <div class="proof-section">
              <h3>Comment-Spam Entropy &amp; Hinglish Sentiment (n=${ov.total_comments_analyzed.toLocaleString()})</h3>
              <p>Real anonymized 2025–2026 Indian public YouTube comments across <strong>${ov.total_videos_sampled}</strong> videos (<strong>${ov.unique_channels_sampled}</strong> channels). Overall mix: <strong>${ov.lang_mix_pct.English}%</strong> English · <strong>${ov.lang_mix_pct.Hinglish}%</strong> Hinglish · <strong>${ov.lang_mix_pct.Hindi}%</strong> Hindi. Mean Shannon entropy <strong>${ov.mean_shannon_entropy_norm}</strong> · elevated spam videos <strong>${ov.elevated_spam_video_pct}%</strong>.</p>
              <table class="proof-table">
                <thead>
                  <tr><th>Category</th><th class="num">n</th><th class="num">Spam ↓</th><th class="num">Intent ↑</th><th class="num">Skeptic</th><th class="num">Hinglish</th></tr>
                </thead>
                <tbody>${catRows}</tbody>
              </table>
              <img class="proof-img" src="/api/plots/plot_comments_2026.png" alt="Purchase intent vs spam-risk and Hindi/Hinglish language mix" style="margin-top:8px" />
              <p style="margin-top:6px;font-size:11.5px;color:var(--ink-muted)"><strong>Privacy &amp; linking note:</strong> ${esc(commentAudit.linking_disclosure)} Zero usernames, channel IDs, video IDs, or raw comment text are stored.</p>
            </div>
          `;
        })()}

        <div class="proof-section">
          <h3>Honest Failures, Bias &amp; Leakage Audit</h3>
          <ul style="margin:0;padding-left:18px;font-size:12.5px;color:var(--ink-secondary);line-height:1.55">
            <li><strong>Where the model struggles:</strong> ${failNote}</li>
            ${audit.leakage_and_bias_notes.map((n) => `<li>${esc(n)}</li>`).join("")}
            <li><strong>Source:</strong> ${esc(audit.source_dataset)} (${audit.final_posts.toLocaleString()} unique anonymized posts, ${audit.final_creators} creators).</li>
          </ul>
        </div>
      `;
      state.validationLoaded = true;
    } catch (err) {
      $("proof-body").innerHTML = `<p>Failed to load validation metrics.</p>`;
      console.error(err);
    }
  }

  // Event bindings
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
    pill.addEventListener("click", () => sendChat(pill.dataset.cmd));
  });

  $("btn-reset-plan").addEventListener("click", () => {
    state.currentPlan = null;
    state.lastDiff = null;
    const banner = $("clarify-banner");
    if (banner) banner.classList.add("hidden");
    $("plan-view").classList.add("hidden");
    $("pushback-dock").classList.add("hidden");
    $("entry-view").classList.remove("hidden");
    $("entry-input").focus();
  });

  $("btn-home").addEventListener("click", () => {
    if (state.currentPlan) {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  });

  $("btn-proof-lab").addEventListener("click", openProofLab);
  $("btn-open-proof-entry").addEventListener("click", openProofLab);
  $("btn-close-proof").addEventListener("click", () => $("proof-drawer").classList.add("hidden"));
  $("proof-drawer").addEventListener("click", (e) => {
    if (e.target.id === "proof-drawer") $("proof-drawer").classList.add("hidden");
  });

  $("btn-close-why").addEventListener("click", () => $("why-modal").classList.add("hidden"));
  $("why-modal").addEventListener("click", (e) => {
    if (e.target.id === "why-modal") $("why-modal").classList.add("hidden");
  });

  $("btn-approve-plan").addEventListener("click", openApproveModal);
  $("btn-close-approve").addEventListener("click", () => $("approve-modal").classList.add("hidden"));
  $("approve-modal").addEventListener("click", (e) => {
    if (e.target.id === "approve-modal") $("approve-modal").classList.add("hidden");
  });

  // Update header snapshot date from API
  fetch("/api/health")
    .then((r) => r.json())
    .then((h) => {
      if (h.t_today) $("snapshot-meta").textContent = `Snapshot: ${h.t_today} · ${h.creators_indexed} creators`;
    })
    .catch(() => {});
})();
