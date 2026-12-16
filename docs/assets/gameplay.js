// Gameplay page: start the clips of a level together. A clip is never reloaded: every start rewinds the clips,
// waits until each one can play, and then starts them all in the same step.
(function () {
  "use strict";
  const EVENTS = ["canplay", "seeked", "loadeddata"];
  const rewind = (v) => { v.pause(); if (v.currentTime > 0) v.currentTime = 0; };
  const ready = (v) => new Promise((done) => {
    const check = () => {
      if (v.readyState < 3 || v.seeking) return;
      EVENTS.forEach((e) => v.removeEventListener(e, check));
      done();
    };
    EVENTS.forEach((e) => v.addEventListener(e, check));
    check();
  });
  document.querySelectorAll("section.level").forEach((sec) => {
    let turn = 0;  // a later click replaces an earlier one that is still waiting for its clips
    sec.querySelectorAll("button[data-play]").forEach((b) => {
      b.addEventListener("click", async () => {
        const mine = ++turn;
        const kind = b.dataset.play;
        const vs = kind === "stop" ? [] : [...sec.querySelectorAll(`.k-${kind} video`)];
        sec.querySelectorAll("video").forEach(rewind);
        vs.forEach((v) => { v.preload = "auto"; });
        await Promise.all(vs.map(ready));
        if (mine === turn) vs.forEach((v) => v.play());
      });
    });
  });
})();
