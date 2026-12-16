// Shared page behavior: clip timers, the hero clips (autoplay only without a reduced-motion preference), and
// the sticky-actions diagram of the Method page.
(function () {
  "use strict";
  const FPS = 60;
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function clockFor(v) {
    const fig = v.closest("figure");
    return fig ? fig.querySelector(".clock") : null;
  }
  function show(v) {
    const c = clockFor(v);
    if (!c) return;
    const n = +v.dataset.frames;
    const f = Math.min(Math.round(v.currentTime * FPS), n);
    c.textContent = (f / FPS).toFixed(1) + " s";
  }
  function tick(v) {
    show(v);
    if (!v.paused && !v.ended) requestAnimationFrame(() => tick(v));
  }

  document.querySelectorAll(".screen video").forEach((v) => {
    if (v.dataset.autoplay && !reduce) {
      v.loop = true;
      v.autoplay = true;
      v.play().catch(() => { v.controls = true; });
    } else {
      v.controls = true;
    }
    v.addEventListener("play", () => tick(v));
    v.addEventListener("seeked", () => show(v));
    v.addEventListener("loadedmetadata", () => show(v));
    show(v);
  });

  // Sticky actions: redraw the lower row of the diagram for a new draw or another rate.
  const st = document.getElementById("sticky"), rate = document.getElementById("sticky-rate");
  if (st && rate) {
    const out = document.getElementById("sticky-out");
    const req = st.dataset.req.split(","), rates = rate.dataset.rates.split(",").map(Number);
    const cells = st.querySelectorAll("rect.got"), dots = st.querySelectorAll("circle.cdot");
    const draw = () => {
      const p = rates[+rate.value];
      out.textContent = Math.round(100 * p) + "%";
      let prev = req[0];
      req.forEach((m, i) => {
        const stuck = Math.random() < p;
        if (!stuck) prev = m;
        cells[i].setAttribute("class", (prev === "RJ" ? "cj" : "cr") + " got");
        dots[i].setAttribute("visibility", stuck ? "visible" : "hidden");
      });
    };
    rate.addEventListener("input", draw);
    document.getElementById("sticky-draw").addEventListener("click", draw);
    document.querySelector(".sticky-ctl").hidden = false;
  }
})();
