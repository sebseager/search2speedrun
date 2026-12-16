// Results page: training curves of one level at a time, from data/curves/<level>.json (written by build.py).
(function () {
  "use strict";
  const box = document.getElementById("curves"), metaEl = document.getElementById("curves-meta");
  if (!box || !metaEl) return;
  const META = JSON.parse(metaEl.textContent);
  const picker = document.getElementById("curves-levels"), tbl = document.getElementById("curves-table");
  const NS = "http://www.w3.org/2000/svg";
  const cache = {};
  const tip = document.createElement("div");
  tip.className = "tip";
  tip.setAttribute("role", "status");
  tip.hidden = true;
  document.body.appendChild(tip);

  const pct = (x) => Math.round(100 * x) + "%";
  const secs = (x) => x.toFixed(1) + " s";
  const esc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  function el(tag, attrs, parent) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function niceTicks(a, b, n) {
    const span = b - a, mag = Math.pow(10, Math.floor(Math.log10(span / n)));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((x) => span / x <= n) || 10 * mag;
    const out = [];
    for (let t = Math.ceil(a / step) * step; t <= b + 1e-9; t += step) out.push(+t.toFixed(6));
    return out;
  }
  // series: an array of [q25, q50, q75] or [q50], or null where there is no value
  function linePath(series, k, X, Y, step) {
    let d = "", pen = false;
    series.forEach((v, i) => {
      if (v == null) { pen = false; return; }
      d += (pen ? "L" : "M") + X(i * step).toFixed(1) + " " + Y(v[k]).toFixed(1);
      pen = true;
    });
    return d;
  }
  function bandPath(series, X, Y, step) {
    let d = "", run = [];
    const flush = () => {
      if (run.length > 1) {
        d += "M" + run.map((i) => X(i * step).toFixed(1) + " " + Y(series[i][2]).toFixed(1)).join("L")
          + "L" + run.slice().reverse().map((i) => X(i * step).toFixed(1) + " " + Y(series[i][0]).toFixed(1)).join("L") + "Z";
      }
      run = [];
    };
    series.forEach((v, i) => { if (v == null) flush(); else run.push(i); });
    flush();
    return d;
  }

  function draw(lv, D) {
    const info = META.levels.find((x) => x.id === lv);
    const arms = Object.keys(META.arms).filter((a) => D.arms[a]);
    const longs = Object.keys(META.arms).filter((a) => D.long && D.long[a]);
    const step = D.step;
    const xmax = Math.max(...arms.map((a) => (D.arms[a].rate.length - 1) * step),
      ...longs.map((a) => (D.long[a].rate.length - 1) * step));
    const W = 760, L = 50, R = 16, T1 = 26, H1 = 140, T2 = T1 + H1 + 46, H2 = 150, H = T2 + H2 + 38;
    const X = (m) => L + (W - L - R) * m / xmax;
    const Y1 = (v) => T1 + H1 * (1 - v);
    const goal = info.goal / META.fps;
    let lo = goal, hi = goal;
    arms.forEach((a) => D.arms[a].time.forEach((v) => { if (v) { lo = Math.min(lo, v[0]); hi = Math.max(hi, v[2]); } }));
    longs.forEach((a) => D.long[a].time.forEach((v) => { if (v) { lo = Math.min(lo, v[0]); hi = Math.max(hi, v[0]); } }));
    const pad = (hi - lo) * 0.06 + 0.2;
    lo -= 3 * pad; hi += pad;   // room below the reference line for its label
    const Y2 = (t) => T2 + H2 * (1 - (t - lo) / (hi - lo));

    box.innerHTML = "";
    const sv = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", tabindex: "0" }, box);
    const last = (a, key) => { const s = D.arms[a][key].filter((v) => v); return s.length ? s[s.length - 1][1] : null; };
    sv.setAttribute("aria-label", `Training curves of level ${lv} (${info.split}). At the end of training: `
      + arms.map((a) => `${META.arms[a]} finishes ${pct(last(a, "rate"))} of its training episodes from the level start`
        + (last(a, "time") == null ? "" : `, in ${secs(last(a, "time"))} on average`)).join("; ")
      + `. The fastest clear of our search takes ${secs(goal)} without noise.`);
    const ax = el("g", { class: "axis" }, sv);
    for (let m = 0; m <= xmax + 1e-9; m += 10) {
      el("line", { x1: X(m), x2: X(m), y1: T1, y2: T1 + H1 }, ax);
      el("line", { x1: X(m), x2: X(m), y1: T2, y2: T2 + H2 }, ax);
      el("text", { x: X(m), y: T2 + H2 + 15, "text-anchor": "middle" }, ax).textContent = m;
    }
    el("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }, ax).textContent = "Training frames (millions)";
    [0, 0.5, 1].forEach((v) => {
      el("line", { x1: L, x2: W - R, y1: Y1(v), y2: Y1(v) }, ax);
      el("text", { x: L - 6, y: Y1(v) + 4, "text-anchor": "end" }, ax).textContent = pct(v);
    });
    niceTicks(lo, hi, 4).forEach((t) => {
      el("line", { x1: L, x2: W - R, y1: Y2(t), y2: Y2(t) }, ax);
      el("text", { x: L - 6, y: Y2(t) + 4, "text-anchor": "end" }, ax).textContent = t + " s";
    });
    el("text", { x: L, y: T1 - 10, class: "ptitle" }, sv).textContent = `Level ${lv}: share of training episodes that finish`;
    el("text", { x: L, y: T2 - 10, class: "ptitle" }, sv).textContent = "Mean time of the finished training episodes";
    // the noise-free time of the search's fastest clear
    el("line", { x1: L, x2: W - R, y1: Y2(goal), y2: Y2(goal), class: "ref" }, sv);
    el("text", { x: W - R - 4, y: Y2(goal) + 14, "text-anchor": "end", class: "tick" }, sv)
      .textContent = `Fastest clear of our search, without noise: ${secs(goal)}`;

    [["rate", Y1], ["time", Y2]].forEach(([key, Y]) => {
      arms.forEach((a) => el("path", { d: bandPath(D.arms[a][key], X, Y, step), class: `band c-${a}` }, sv));
      longs.forEach((a) => el("path", { d: linePath(D.long[a][key], 0, X, Y, step), class: `cl long c-${a}` }, sv));
      arms.forEach((a) => el("path", { d: linePath(D.arms[a][key], 1, X, Y, step), class: `cl c-${a}`, "stroke-dasharray": META.dash[a] || "" }, sv));
    });

    // crosshair and tooltip: the values of every curve at one training length
    const cross = el("g", { visibility: "hidden" }, sv);
    el("line", { y1: T1, y2: T1 + H1, class: "cross" }, cross);
    el("line", { y1: T2, y2: T2 + H2, class: "cross" }, cross);
    const n = Math.round(xmax / step);
    let at = null;
    function show(i) {
      at = Math.max(0, Math.min(n, i));
      const m = at * step;
      cross.setAttribute("visibility", "visible");
      cross.querySelectorAll("line").forEach((l) => { l.setAttribute("x1", X(m)); l.setAttribute("x2", X(m)); });
      const row = (name, a, r, t) => (r == null ? "" : `<br><span class="sw sw-${a}"></span>${esc(name)}: ${pct(r)}`
        + (t == null ? "" : `, ${secs(t)}`));
      let h = `<b>${m.toFixed(1)} M frames</b>`;
      arms.forEach((a) => { const r = D.arms[a].rate[at], t = D.arms[a].time[at]; h += row(META.arms[a], a, r && r[1], t && t[1]); });
      longs.forEach((a) => { const r = D.long[a].rate[at], t = D.long[a].time[at]; h += row(META.arms[a] + ", 80 M run", a, r && r[0], t && t[0]); });
      tip.innerHTML = h;
      tip.hidden = false;
      const b = sv.getBoundingClientRect(), px = b.left + b.width * X(m) / W;
      const w = tip.offsetWidth;
      tip.style.left = Math.max(8, Math.min(window.innerWidth - w - 8, px + 14)) + "px";
      tip.style.top = Math.max(8, b.top + b.height * T1 / H) + "px";
    }
    function hide() { cross.setAttribute("visibility", "hidden"); tip.hidden = true; at = null; }
    sv.addEventListener("mousemove", (e) => {
      const b = sv.getBoundingClientRect(), x = (e.clientX - b.left) * W / b.width;
      if (x < L - 4 || x > W - R + 4) { hide(); return; }
      show(Math.round((x - L) / (W - L - R) * n));
    });
    sv.addEventListener("mouseleave", hide);
    sv.addEventListener("blur", hide);
    sv.addEventListener("keydown", (e) => {
      const jump = Math.round(1 / step);
      if (e.key === "ArrowRight") { show((at == null ? 0 : at) + jump); e.preventDefault(); }
      else if (e.key === "ArrowLeft") { show((at == null ? n : at) - jump); e.preventDefault(); }
      else if (e.key === "Escape") hide();
    });

    // table view: every 5 M frames
    let h = "<table><thead><tr><th>Frames</th>" + arms.map((a) => `<th>${esc(META.arms[a])}: share, time</th>`).join("")
      + longs.map((a) => `<th>${esc(META.arms[a])}, 80 M run: share, time</th>`).join("") + "</tr></thead><tbody>";
    const cell = (s, k, i) => {
      const r = s.rate[i], t = s.time[i];
      return "<td>" + (r == null ? "" : pct(r[k]) + (t == null ? "" : ", " + secs(t[k]))) + "</td>";
    };
    for (let m = 5; m <= xmax + 1e-9; m += 5) {
      const i = Math.round(m / step);
      h += `<tr><td>${m} M</td>` + arms.map((a) => cell(D.arms[a], 1, i)).join("") + longs.map((a) => cell(D.long[a], 0, i)).join("") + "</tr>";
    }
    tbl.innerHTML = h + "</tbody></table>";
  }

  async function pick(lv) {
    picker.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.lv === lv ? "true" : "false"));
    try {
      if (!cache[lv]) cache[lv] = await (await fetch(`data/curves/${lv}.json`)).json();
      draw(lv, cache[lv]);
    } catch (e) {
      box.innerHTML = `<p class="status">The training curves did not load (${esc(e.message)}). This chart needs the site to be served over HTTP.</p>`;
    }
  }
  META.levels.forEach(({ id, split }) => {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.lv = id;
    b.textContent = id;
    b.title = `Level ${id} (${split})`;
    b.addEventListener("click", () => pick(id));
    picker.appendChild(b);
  });
  pick(META.start);
})();
