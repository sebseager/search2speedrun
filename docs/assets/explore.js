// Explore page: noise slider, race to a finish, and the speed-reliability plane. All from the built JSON.
(function () {
  "use strict";
  const FPS = 60;
  const NS = "http://www.w3.org/2000/svg";
  const tip = document.getElementById("tip");
  let SITE, POL;
  const EP = {};  // level -> per-episode data, loaded on demand

  const s = (f) => (f / FPS);
  const fmtS = (f, nd = 1) => (f == null || !isFinite(f)) ? "never" : (f / FPS).toFixed(nd) + " s";
  const pct = (x) => Math.round(100 * x) + "%";
  const SHORTL = { slow: "slow", fast: "fast", ours: "ours" };
  const key = (lv, arm, p) => `${lv}|${arm}|${+p}`;
  const label = (arm) => arm === "tape" ? SITE.tape_meta.label : SITE.arm_meta[arm].label;
  const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function svg(w, h, parent, labelText) {
    const e = el("svg", { viewBox: `0 0 ${w} ${h}`, role: "img" }, parent);
    if (labelText) e.setAttribute("aria-label", labelText);
    return e;
  }
  // marker shapes match the swatches: circle, square, triangle, diamond
  const SHAPE = { ours: "circle", slow: "square", fast: "triangle", tape: "diamond" };
  function marker(g, arm, x, y, r, open) {
    const cls = `${open ? "mk-open" : "mk"} c-${arm}`;
    const sh = SHAPE[arm];
    if (sh === "circle") return el("circle", { cx: x, cy: y, r: r, class: cls }, g);
    if (sh === "square") return el("rect", { x: x - r * 0.9, y: y - r * 0.9, width: r * 1.8, height: r * 1.8, class: cls }, g);
    if (sh === "triangle") return el("path", { d: `M${x} ${y - r * 1.15}L${x + r * 1.1} ${y + r * 0.8}L${x - r * 1.1} ${y + r * 0.8}Z`, class: cls }, g);
    return el("path", { d: `M${x} ${y - r * 1.2}L${x + r * 1.2} ${y}L${x} ${y + r * 1.2}L${x - r * 1.2} ${y}Z`, class: cls }, g);
  }
  function niceTicks(a, b, n) {
    const span = b - a, raw = span / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((x) => span / x <= n) || 10 * mag;
    const out = [];
    for (let t = Math.ceil(a / step) * step; t <= b + 1e-9; t += step) out.push(+t.toFixed(6));
    return out;
  }
  function lvPix(lv) {
    const t = document.querySelector(`#lvpix [data-lv="${lv}"]`);
    return t ? t.innerHTML : esc(lv);
  }
  function showTip(evt, html) {
    tip.innerHTML = html;
    tip.hidden = false;
    let x, y;
    if (evt.type === "focus") {
      const r = evt.target.getBoundingClientRect();
      x = r.right; y = r.top;
    } else { x = evt.clientX; y = evt.clientY; }
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.min(window.innerWidth - w - 8, x + 14) + "px";
    tip.style.top = Math.max(8, y - h - 10) + "px";
  }
  function hideTip() { tip.hidden = true; }

  // ---------------------------------------------------------------------------------------------------------
  // (a) noise slider
  function noiseChart() {
    const slider = document.getElementById("noise-slider"), out = document.getElementById("noise-out");
    const box = document.getElementById("noise-chart"), tbl = document.getElementById("noise-table");
    const arms = SITE.arms, P = SITE.stickies, S = SITE.summary;
    // per-level time scale over all noise levels, so dots move with the slider
    const scale = {};
    SITE.levels.forEach(({ id }) => {
      let lo = Infinity, hi = -Infinity;
      P.forEach((p) => arms.forEach((a) => {
        const r = S[key(id, a, p)];
        if (!r || r.fpc == null) return;
        lo = Math.min(lo, r.fpc_lo ?? r.fpc, r.fpc); hi = Math.max(hi, r.fpc_hi ?? r.fpc, r.fpc);
      }));
      const pad = (hi - lo) * 0.06 + 30;
      scale[id] = [Math.max(0, lo - pad), hi + pad];
    });
    const R0 = 0.65, R1 = 1.6;  // ends of the ratio axis; an interval beyond them is cut and ends in an arrow
    function draw() {
      const p = P[+slider.value];
      out.textContent = pct(p);
      slider.setAttribute("aria-valuetext", pct(p) + " sticky actions");
      box.innerHTML = "";
      const head = document.createElement("div");
      head.className = "nrow headrow";
      head.innerHTML = "<span>Level</span><span>Time per finished run</span><span>Share of attempts finished</span><span class='verdict'>Ours ÷ baseline</span>";
      box.appendChild(head);
      SITE.levels.forEach(({ id, split }) => {
        const row = document.createElement("div");
        row.className = "nrow";
        row.innerHTML = `<div class="lvl">${lvPix(id)}<span class="split">${esc(split)}</span></div>`;
        const lane = 16, W = 400, H = arms.length * lane + 22;
        const [a0, a1] = scale[id];
        const X = (f) => 8 + (W - 40) * (f - a0) / (a1 - a0);
        const sv = svg(W, H, null, `Level ${id} at ${pct(p)} sticky actions: time per finished run`);
        const ax = el("g", { class: "axis" }, sv);
        niceTicks(s(a0), s(a1), 4).forEach((t) => {
          el("line", { x1: X(t * FPS), x2: X(t * FPS), y1: 2, y2: H - 18 }, ax);
          el("text", { x: X(t * FPS), y: H - 4, "text-anchor": "middle" }, ax).textContent = t + " s";
        });
        arms.forEach((a, i) => {
          const r = S[key(id, a, p)];
          const y = 10 + i * lane;
          if (!r) { el("text", { x: 8, y: y + 4, class: "tick" }, sv).textContent = `${label(a)}: not tested at this noise level`; return; }
          const lo = r.fpc_lo ?? r.fpc, hi = r.fpc_hi;
          if (lo == null) { el("text", { x: 8, y: y + 4, class: "tick" }, sv).textContent = `${label(a)}: never finished`; return; }
          el("line", { x1: X(lo), x2: hi == null ? W - 4 : X(hi), y1: y, y2: y, class: `whisk c-${a}`, "stroke-dasharray": hi == null ? "0" : "" }, sv);
          if (hi == null) el("path", { d: `M${W - 8} ${y - 4}L${W - 2} ${y}L${W - 8} ${y + 4}`, class: `whisk c-${a}`, fill: "none" }, sv);
          if (r.fpc != null) marker(sv, a, X(r.fpc), y, 5);
        });
        const c1 = document.createElement("div"); c1.appendChild(sv); row.appendChild(c1);
        // share bars
        const W2 = 260, sv2 = svg(W2, H, null, `Level ${id}: share of attempts finished`);
        const B = (x) => 4 + (W2 - 100) * x;
        const ax2 = el("g", { class: "axis" }, sv2);
        [0, 0.5, 1].forEach((t) => {
          el("line", { x1: B(t), x2: B(t), y1: 2, y2: H - 18 }, ax2);
          el("text", { x: B(t), y: H - 4, "text-anchor": "middle" }, ax2).textContent = pct(t);
        });
        arms.forEach((a, i) => {
          const r = S[key(id, a, p)];
          if (!r) return;
          const y = 10 + i * lane;
          el("rect", { x: B(0), y: y - 5, width: Math.max(1, B(r.share) - B(0)), height: 10, rx: 2, class: `bar c-${a}` }, sv2);
          el("text", { x: B(r.share) + 5, y: y + 4, class: "vlab" }, sv2).textContent = `${pct(r.share)} (n=${r.n})`;
        });
        const c2 = document.createElement("div"); c2.appendChild(sv2); row.appendChild(c2);
        // ratio of our time per finished run to each baseline's, drawn in that baseline's lane (log scale)
        const o = S[key(id, "ours", p)];
        const v = document.createElement("div"); v.className = "verdict";
        const W3 = 230, PL = 150, said = [];
        const sv3 = svg(W3, H, v, "");
        const RX = (r) => 6 + PL * Math.log(Math.min(R1, Math.max(R0, r)) / R0) / Math.log(R1 / R0);
        const ax3 = el("g", { class: "axis" }, sv3);
        [0.75, 1, 1.25, 1.5].forEach((t) => {
          el("line", { x1: RX(t), x2: RX(t), y1: 2, y2: H - 18, class: t === 1 ? "one" : "" }, ax3);
          el("text", { x: RX(t), y: H - 4, "text-anchor": "middle" }, ax3).textContent = t;
        });
        ["slow", "fast"].forEach((tag) => {
          const i = arms.indexOf(tag);
          if (i < 0 || !o || !S[key(id, tag, p)]) return;
          const y = 10 + i * lane, q = o[tag], qi = o[tag + "_inf"];
          const g = el("g", { class: "pt", tabindex: "0" }, sv3);
          el("rect", { x: 0, y: y - lane / 2, width: W3, height: lane, fill: "transparent" }, g);
          const lab = el("text", { x: PL + 22, y: y + 4, class: "vlab" }, g);
          let tipText;
          if (q || qi) {
            const lo = q ? q.lo : qi.lo, hi = q && isFinite(q.hi) ? q.hi : Infinity;
            el("line", { x1: RX(lo), x2: RX(hi), y1: y, y2: y, class: `whisk c-${tag}` }, g);
            if (hi > R1) el("path", { d: `M${RX(hi) - 4} ${y - 4}L${RX(hi) + 2} ${y}L${RX(hi) - 4} ${y + 4}`, class: `whisk c-${tag}`, fill: "none" }, g);
            if (lo < R0) el("path", { d: `M${RX(lo) + 4} ${y - 4}L${RX(lo) - 2} ${y}L${RX(lo) + 4} ${y + 4}`, class: `whisk c-${tag}`, fill: "none" }, g);
            if (q) marker(g, tag, RX(q.r), y, 5);
            const word = !q ? (qi.lo > 1 ? "ours behind" : "our median policy never finished") : q.hi < 1 ? "ours ahead" : q.lo > 1 ? "ours behind" : "interval includes 1";
            lab.textContent = q ? q.r.toFixed(2) : "∞";
            if (q ? q.hi < 1 : false) lab.setAttribute("class", "vlab good");
            if (q ? q.lo > 1 : qi.lo > 1) lab.setAttribute("class", "vlab bad");
            const n = q || qi;
            tipText = `ratio ${q ? q.r.toFixed(2) : "∞"}, ${SITE.ci_pct}% interval ${lo.toFixed(2)} to ${isFinite(hi) ? hi.toFixed(2) : "∞"} (${word}); ${n.n_ours} v ${n.n_base} policies`;
          } else {
            lab.textContent = "–";
            lab.setAttribute("class", "vlab none");
            tipText = "no ratio: neither learner's median policy finished";
          }
          const html = `<b>Ours ÷ ${esc(label(tag).toLowerCase())}</b><br>${esc(tipText)}`;
          g.addEventListener("mousemove", (e) => showTip(e, html));
          g.addEventListener("mouseleave", hideTip);
          g.addEventListener("focus", (e) => showTip(e, html));
          g.addEventListener("blur", hideTip);
          said.push(`Ours over ${label(tag).toLowerCase()}: ${tipText}.`);
        });
        sv3.setAttribute("aria-label", `Level ${id} at ${pct(p)} sticky actions, ratio of time per finished run. ${said.join(" ")}`);
        row.appendChild(v);
        box.appendChild(row);
      });
      // table view
      let h = `<table><thead><tr><th>Level</th><th>Learner</th><th>Time per finished run</th><th>${SITE.ci_pct}% interval</th><th>Share finished</th><th>Policies</th><th>Ours ÷ this baseline (${SITE.ci_pct}% interval)</th></tr></thead><tbody>`;
      SITE.levels.forEach(({ id }) => arms.forEach((a) => {
        const r = S[key(id, a, p)];
        if (!r) return;
        const o = S[key(id, "ours", p)] || {}, q = o[a], qi = o[a + "_inf"];
        const ratio = q ? `${q.r.toFixed(2)} (${q.lo.toFixed(2)} to ${isFinite(q.hi) ? q.hi.toFixed(2) : "∞"})` : qi ? `∞ (${qi.lo.toFixed(2)} to ∞)` : "";
        h += `<tr><td>${id}</td><td>${esc(label(a))}</td><td>${fmtS(r.fpc)}</td><td>${r.fpc_lo == null ? "" : fmtS(r.fpc_lo) + " to " + fmtS(r.fpc_hi)}</td><td>${pct(r.share)}</td><td>${r.n}</td><td>${ratio}</td></tr>`;
      }));
      tbl.innerHTML = h + "</tbody></table>";
    }
    slider.addEventListener("input", draw);
    draw();
  }

  // ---------------------------------------------------------------------------------------------------------
  // (b) race to a finish
  async function episodes(lv) {
    if (!EP[lv]) EP[lv] = await (await fetch(`data/episodes/${lv}.json`)).json();
    return EP[lv];
  }
  const MAX_TRIES = 1000;
  function raceOnce(pols, p) {
    // pick a policy uniformly, then its stored attempts uniformly with replacement until one finishes
    const pol = pols[Math.floor(Math.random() * pols.length)];
    const eps = pol.by[p];
    const tries = [];
    let total = 0;
    for (let i = 0; i < MAX_TRIES; i++) {
      const e = eps[Math.floor(Math.random() * eps.length)];
      tries.push(e);
      total += Math.abs(e);
      if (e > 0) return { pol: pol.id, tries, total, done: true };
    }
    return { pol: pol.id, tries, total, done: false };
  }
  function racePanel() {
    const lvSel = document.getElementById("race-level"), nSel = document.getElementById("race-noise");
    const chart = document.getElementById("race-chart"), status = document.getElementById("race-status");
    const dist = document.getElementById("race-dist");
    let anim = null;
    async function one() {
      const lv = lvSel.value, p = String(+nSel.value);
      const E = await episodes(lv);
      const arms = SITE.arms.filter((a) => E[a] && E[a].some((q) => q.by[p]));
      const res = arms.map((a) => { const pols = E[a].filter((q) => q.by[p]); return { arm: a, npol: pols.length, ...raceOnce(pols, p) }; });
      const maxT = Math.max(...res.map((r) => r.total));
      chart.innerHTML = "";
      const lanes = res.map((r) => {
        const d = document.createElement("div");
        d.className = "lane";
        d.innerHTML = `<span class="lname"><span class="sw sw-${r.arm}"></span>${esc(label(r.arm))} (${r.npol})</span>`;
        const sv = svg(600, 26, d, `${label(r.arm)}: ${r.tries.length - 1} failed attempts, then a finished run; ${fmtS(r.total)} in all`);
        sv.setAttribute("preserveAspectRatio", "none");
        const t = document.createElement("span"); t.className = "ltime"; d.appendChild(t);
        chart.appendChild(d);
        return { r, sv, t };
      });
      const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      const dur = reduce ? 0 : 2600;  // ms for the slowest learner
      const t0 = performance.now();
      if (anim) cancelAnimationFrame(anim);
      function frame(now) {
        const T = dur ? Math.min(1, (now - t0) / dur) * maxT : maxT;
        lanes.forEach(({ r, sv, t }) => {
          sv.innerHTML = "";
          let x = 0;
          for (const e of r.tries) {
            const len = Math.abs(e);
            if (x >= T) break;
            const w = Math.min(len, T - x);
            el("rect", { x: 600 * x / maxT, y: 3, width: Math.max(0.5, 600 * w / maxT - 1.2), height: 20, class: (e > 0 ? "seg-ok" : "seg-f") + ` c-${r.arm}` }, sv);
            x += len;
          }
          const shown = Math.min(T, r.total);
          t.textContent = (shown >= r.total ? "" : "") + fmtS(shown);
        });
        if (T < maxT) anim = requestAnimationFrame(frame);
        else {
          const order = [...res].sort((a, b) => a.total - b.total);
          status.textContent = order.map((r) => `${label(r.arm)}: ${r.tries.length - 1} failed attempt${r.tries.length === 2 ? "" : "s"}, then a finished run; ${fmtS(r.total)} in all (policy ${r.pol})${r.done ? "" : ", stopped after " + MAX_TRIES + " attempts"}.`).join(" ");
        }
      }
      anim = requestAnimationFrame(frame);
    }
    async function many() {
      const lv = lvSel.value, p = String(+nSel.value), N = 500;
      const E = await episodes(lv);
      const arms = SITE.arms.filter((a) => E[a] && E[a].some((q) => q.by[p]));
      const tot = {};
      arms.forEach((a) => { const pols = E[a].filter((q) => q.by[p]); tot[a] = Array.from({ length: N }, () => raceOnce(pols, p).total); });
      const first = {};
      arms.forEach((a) => first[a] = 0);
      for (let i = 0; i < N; i++) { let best = null; arms.forEach((a) => { if (best == null || tot[a][i] < tot[best][i]) best = a; }); first[best]++; }
      const all = arms.flatMap((a) => tot[a]).sort((x, y) => x - y);
      const hiQ = all[Math.floor(0.98 * (all.length - 1))];
      const lo = 0, W = 700, lane = 46, H = arms.length * lane + 30;
      const X = (f) => 130 + (W - 150) * Math.min(f, hiQ) / hiQ;
      dist.innerHTML = "";
      const sv = svg(W, H, dist, `${N} races on level ${lv} at ${pct(+p)} sticky actions: total time to the first finish per learner`);
      const ax = el("g", { class: "axis" }, sv);
      niceTicks(0, s(hiQ), 6).forEach((t) => {
        el("line", { x1: X(t * FPS), x2: X(t * FPS), y1: 4, y2: H - 20 }, ax);
        el("text", { x: X(t * FPS), y: H - 6, "text-anchor": "middle" }, ax).textContent = t + " s";
      });
      const q = (arr, f) => { const b = [...arr].sort((x, y) => x - y); return b[Math.floor(f * (b.length - 1))]; };
      arms.forEach((a, i) => {
        const y = 22 + i * lane;
        const t = el("text", { x: 0, y: y + 4, class: "vlab" }, sv); t.textContent = `${label(a)} (${E[a].filter((q) => q.by[p]).length})`;
        tot[a].forEach((v, j) => {
          const jit = ((j * 7919) % 97) / 97 - 0.5;
          el("circle", { cx: X(v), cy: y + jit * 22, r: 2.2, class: `bar c-${a}`, opacity: 0.35 }, sv);
        });
        const med = q(tot[a], 0.5);
        el("line", { x1: X(med), x2: X(med), y1: y - 15, y2: y + 15, stroke: "currentColor", "stroke-width": 2.5, class: "medtick" }, sv);
      });
      const lines = arms.map((a) => {
        const mean = tot[a].reduce((x, y) => x + y, 0) / N;
        return `${label(a)}: median ${fmtS(q(tot[a], 0.5))}, mean ${fmtS(mean)}, 90th percentile ${fmtS(q(tot[a], 0.9))}; first to finish in ${pct(first[a] / N)} of races.`;
      });
      status.textContent = `${N} races on ${lv} at ${pct(+p)} sticky actions. ` + lines.join(" ") + (hiQ < all[all.length - 1] ? " Races longer than the axis are drawn at its right end." : "");
    }
    document.getElementById("race-one").addEventListener("click", one);
    document.getElementById("race-many").addEventListener("click", many);
  }

  // ---------------------------------------------------------------------------------------------------------
  // (c) speed against reliability
  function planePanel() {
    const sel = document.getElementById("plane-noise"), box = document.getElementById("plane-chart");
    const tbl = document.getElementById("plane-table");
    function draw() {
      const p = String(+sel.value);
      box.innerHTML = "";
      let rowsT = "";
      SITE.levels.forEach(({ id, split }) => {
        const fig = document.createElement("figure");
        const pts = [];
        SITE.arms.forEach((a) => (POL[id][a] || []).forEach((q) => { const v = q.by[p]; if (v) pts.push({ a, q, fpc: v[0], share: v[1], ct: v[2] }); }));
        const cnt = SITE.arms.map((a) => `${SHORTL[a]} ${pts.filter((d) => d.a === a).length}`).join(", ");
        fig.innerHTML = `<figcaption>${lvPix(id)}<span>${esc(split)}</span><span class="cnt">n: ${cnt}</span></figcaption>`;
        if (!pts.length) { box.appendChild(fig); return; }
        const W = 260, H = 210, L = 40, R = 10, T = 8, Bm = 34;
        const sh = pts.map((d) => d.share), ct = pts.filter((d) => d.ct != null).map((d) => d.ct);
        const x0 = Math.max(0, Math.floor((Math.min(...sh) - 0.04) * 10) / 10);
        let y0 = Math.min(...ct), y1 = Math.max(...ct);
        const py = (y1 - y0) * 0.1 + 20; y0 -= py; y1 += py;
        const X = (v) => L + (W - L - R) * (v - x0) / (1 - x0);
        const Y = (f) => T + (H - T - Bm) * (1 - (f - y0) / (y1 - y0));
        const sv = svg(W, H, fig, `Level ${id} at ${pct(+p)} sticky actions: each policy's share of attempts finished against the median time of its finished runs`);
        const ax = el("g", { class: "axis" }, sv);
        niceTicks(x0, 1, 4).forEach((t) => { el("line", { x1: X(t), x2: X(t), y1: T, y2: H - Bm }, ax); el("text", { x: X(t), y: H - Bm + 14, "text-anchor": "middle" }, ax).textContent = pct(t); });
        niceTicks(s(y0), s(y1), 4).forEach((t) => { el("line", { x1: L, x2: W - R, y1: Y(t * FPS), y2: Y(t * FPS) }, ax); el("text", { x: L - 5, y: Y(t * FPS) + 4, "text-anchor": "end" }, ax).textContent = t + " s"; });
        el("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle", class: "tick" }, sv).textContent = "Share of attempts finished";
        pts.forEach((d) => {
          const g = el("g", { class: "pt", tabindex: "0", role: "img" }, sv);
          const desc = `${label(d.a)}, policy ${d.q.id} (network ${d.q.net}, seed ${d.q.seed}): finished ${pct(d.share)} of attempts; median finished run ${fmtS(d.ct)}; time per finished run ${fmtS(d.fpc)}`;
          g.setAttribute("aria-label", desc);
          const none = d.ct == null;
          marker(g, d.a, X(d.share), none ? H - Bm : Y(d.ct), 4.5, none);
          el("circle", { cx: X(d.share), cy: none ? H - Bm : Y(d.ct), r: 10, fill: "transparent" }, g);
          const html = `<b>${esc(label(d.a))}</b><br>${esc(d.q.id)}<br>Network ${d.q.net}, seed ${d.q.seed}<br>Finished ${pct(d.share)} of attempts<br>Median finished run ${fmtS(d.ct)}<br>Time per finished run ${fmtS(d.fpc)}`;
          g.addEventListener("mousemove", (e) => showTip(e, html));
          g.addEventListener("focus", (e) => showTip(e, html));
          g.addEventListener("mouseleave", hideTip);
          g.addEventListener("blur", hideTip);
          rowsT += `<tr><td>${id}</td><td>${esc(label(d.a))}</td><td>${esc(d.q.id)}</td><td>${pct(d.share)}</td><td>${fmtS(d.ct)}</td><td>${fmtS(d.fpc)}</td></tr>`;
        });
        box.appendChild(fig);
      });
      tbl.innerHTML = `<table><thead><tr><th>Level</th><th>Learner</th><th>Policy</th><th>Share finished</th><th>Median finished run</th><th>Time per finished run</th></tr></thead><tbody>${rowsT}</tbody></table>`;
    }
    sel.addEventListener("change", draw);
    draw();
  }

  Promise.all([fetch("data/site.json").then((r) => r.json()), fetch("data/policies.json").then((r) => r.json())])
    .then(([site, pol]) => { SITE = site; POL = pol; noiseChart(); racePanel(); planePanel(); })
    .catch((e) => {
      document.querySelectorAll(".noise-chart, .race-chart, .plane-grid").forEach((b) => {
        b.innerHTML = `<p class="status">The data did not load (${esc(e.message)}). This page needs to be served over HTTP, for example with <code>python -m http.server</code> in the docs folder.</p>`;
      });
    });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") hideTip(); });
})();
