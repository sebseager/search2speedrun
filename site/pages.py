"""HTML pages of the site. Numbers in the text are computed here from the build data, not typed by hand."""
import html
import json
import math
import random

import config as C
import pixelfont

FPS = C.FPS


def sec(frames, nd=1):
    return f"{frames / FPS:.{nd}f}"


def pct(x, nd=0):
    return f"{100 * x:.{nd}f}%"


def esc(s):
    return html.escape(str(s))


def swatch(arm, tape=False):
    return f'<span class="sw sw-{esc(arm)}" aria-hidden="true"></span>'


def arm_label(arm):
    return C.TAPE["label"] if arm == "tape" else C.ARMS[arm]["label"]


# -- shell ------------------------------------------------------------------------------------------------------
def shell(title, page, body, scripts=()):
    nav = "".join(
        f'<a href="{href}"{" aria-current=page" if key == page else ""}>{label}</a>'
        for key, href, label in (("index", "index.html", "Method"), ("results", "results.html", "Results"),
                                 ("gameplay", "gameplay.html", "Gameplay"),
                                 ("explore", "explore.html", "Explore the data")))
    scr = "".join(f'<script src="assets/{s}" defer></script>' for s in scripts)
    arm_css = "".join(
        f".sw-{k},.c-{k}{{--c:{v['color']}}}" for k, v in C.ARMS.items()) + f".sw-tape,.c-tape{{--c:{C.TAPE['color']}}}"
    arm_dark = "".join(
        f".sw-{k},.c-{k}{{--c:{v['dark']}}}" for k, v in C.ARMS.items()) + f".sw-tape,.c-tape{{--c:{C.TAPE['dark']}}}"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<meta name="description" content="Learning to speedrun Super Mario Land under input noise. A search finds a fast route through each level, and reinforcement learning trains a policy that follows the route when the controller lags at random.">
<link rel="icon" href="data:,">
<link rel="stylesheet" href="assets/site.css">
<style>{arm_css}@media (prefers-color-scheme: dark){{{arm_dark}}}</style>
{scr}
</head>
<body class="page-{page}">
<a class="skip" href="#main">Skip to content</a>
<header class="top"><div class="wrap top-in">
<a class="brand" href="index.html">Learning to Speedrun under Input Noise</a>
<nav aria-label="Pages">{nav}</nav>
</div></header>
<main id="main">
{body}
</main>
<footer class="foot"><div class="wrap">
<p><a href="{esc(C.PAPER_URL)}">Paper (PDF)</a> <a href="{esc(C.REPO_URL)}">Code and data</a></p>
<p class="fine">Final project, ELEN E6885 Reinforcement Learning, Columbia University, Fall 2026. Gameplay clips are recordings of
<i>Super Mario Land</i> (Nintendo, 1989) made in the PyBoy emulator; the game ROM is not part of this site or
its repository.</p>
</div></footer>
</body>
</html>
"""


# -- shared numbers --------------------------------------------------------------------------------------------
def list_words(xs):
    xs = list(xs)
    if len(xs) <= 1:
        return "".join(xs)
    if len(xs) == 2:
        return f"{xs[0]} and {xs[1]}"
    return ", ".join(xs[:-1]) + f", and {xs[-1]}"


NUM = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
       10: "ten"}


def num(n):
    return NUM.get(n, str(n))


def ratio_of(site, lv, tag, p=None):
    p = site["clip_sticky"] if p is None else p
    return (site["summary"].get(f"{lv}|ours|{p:g}") or {}).get(tag)


def inf_of(site, lv, tag, p=None):
    """An infinite ratio (our median policy never clears, the baseline's does): its lower end and counts."""
    p = site["clip_sticky"] if p is None else p
    return (site["summary"].get(f"{lv}|ours|{p:g}") or {}).get(f"{tag}_inf")


def classify(site, tag, p=None):
    """Levels where ours is ahead (whole interval below 1), behind (whole interval above 1), or neither (the
    interval includes 1), by the ratio of median frames per clear against one baseline, as
    analysis/make_tables.py reads it. The fourth list holds the levels where our median policy cleared no attempt
    and the interval still includes 1; the text describes those in words."""
    ahead, behind, unclear, noclear = [], [], [], []
    for x in site["levels"]:
        q = ratio_of(site, x["id"], tag, p)
        if not q:
            qi = inf_of(site, x["id"], tag, p)
            if qi:
                (behind if qi["lo"] > 1 else noclear).append(x["id"])
            continue
        (ahead if q["hi"] < 1 else behind if q["lo"] > 1 else unclear).append(x["id"])
    return ahead, behind, unclear, noclear


def facts(site):
    levels = [lv["id"] for lv in site["levels"]]
    f = {"levels": levels, "n_compared": {}}
    for tag in ("slow", "fast"):
        f[tag] = classify(site, tag)
        cts = [ratio_of(site, lv, tag)["ct"] for lv in levels if ratio_of(site, lv, tag)
               and ratio_of(site, lv, tag).get("ct") is not None]
        f[f"ct_{tag}"] = cts
        f["n_compared"][tag] = sum(1 for lv in levels if ratio_of(site, lv, tag) or inf_of(site, lv, tag))
    T = site["tapes"]
    f["tape_clears"] = sum(t["clears"] for t in T.values())
    f["tape_eps"] = sum(t["episodes"] for t in T.values())
    f["tape_levels"] = len(T)
    return f


def story(site, policies):
    """The numbers of the paper's headline, from the pooled table, the per-policy table, and the searches'
    noise-free times (tape_noise.csv), computed as analysis/make_tables.py computes them for the paper."""
    p = f'{site["clip_sticky"]:g}'
    S = site["summary"]
    goal = site["searches"]["goal"]
    split = {x["id"]: x["split"] for x in site["levels"]}
    levels = [x["id"] for x in site["levels"]]

    def g(lv, arm):
        return S.get(f"{lv}|{arm}|{p}") or {}

    def pols(lvs):
        rows = [r for lv in lvs for r in policies.get(lv, {}).get("ours", []) if p in r["by"]]
        return len(rows), sum(1 for r in rows if r["by"][p][1] > 0)

    def near(lvs, arm):
        return [g(lv, arm)["ct"] / goal[lv] - 1 for lv in lvs]

    s = {"dev": [lv for lv in levels if split[lv] == "development"],
         "held": [lv for lv in levels if split[lv] == "held-out"],
         "boss": [lv for lv in levels if split[lv] == "boss"]}
    s["new"] = s["held"] + s["boss"]
    s["new_n"], s["new_cleared"] = pols(s["new"])
    s["new_near"] = near(s["new"], "ours")
    s["new_ctgain"] = [1 - g(lv, "ours")["slow"]["ct"] for lv in s["new"]]
    s["new_share"] = {lv: g(lv, "ours")["share"] for lv in s["new"]}
    s["clearing"] = [lv for lv in levels if g(lv, "ours").get("fpc") is not None]
    s["failing"] = [lv for lv in levels if lv not in s["clearing"]]
    s["all_n"], s["all_cleared"] = pols(s["clearing"])
    s["near_ours"], s["near_slow"] = near(s["clearing"], "ours"), near(s["clearing"], "slow")
    s["fail_n"] = {lv: pols([lv]) for lv in s["failing"]}
    ahead = classify(site, "slow")[0]
    s["fpc_gain"] = [1 - ratio_of(site, lv, "slow")["r"] for lv in ahead]
    return s


def span(xs):
    """'2% to 8%' from a list of fractions, rounded as the paper rounds."""
    return f"{pct(min(xs))} to {pct(max(xs))}"


# -- diagrams ------------------------------------------------------------------------------------------------
STICKY_REQ = ["R"] * 6 + ["RJ"] * 7 + ["R"] * 5 + ["RJ"] * 6


def sticky_diagram(p, rates):
    """Requested buttons and what the game receives under sticky actions. The page holds one fixed draw at rate
    `p`; site.js redraws the lower row for a new draw or another of the tested `rates`."""
    rng = random.Random(7)
    got, prev, stuck = [], "R", []
    for m in STICKY_REQ:
        s = rng.random() < p
        prev = prev if s else m
        got.append(prev)
        stuck.append(s)
    n, w, h, x0 = len(STICKY_REQ), 22, 26, 150
    out = [f'<div class="tscroll"><svg class="diag narrow" id="sticky" data-req="{",".join(STICKY_REQ)}" viewBox="0 0 {x0 + n * w + 10} 112" '
           'role="img" aria-labelledby="stk-t stk-d"><title id="stk-t">Sticky actions, illustrated</title>'
           f'<desc id="stk-d">Two rows of {n} frames. The top row shows the buttons requested by the policy: run '
           'right, then right with jump, then right, then right with jump. The bottom row shows the buttons '
           'received by the game. On some frames, the game repeats the buttons of the previous frame instead, so '
           'a jump starts and ends late.</desc>']
    for row, (lab, seq) in enumerate((("Policy asks for", STICKY_REQ), ("Game receives", got))):
        y = 10 + row * 52
        out.append(f'<text x="0" y="{y + 17}" class="dl">{lab}</text>')
        for i, m in enumerate(seq):
            cls = ("cj" if m == "RJ" else "cr") + (" got" if row else "")
            out.append(f'<rect x="{x0 + i * w}" y="{y}" width="{w - 2}" height="{h}" class="{cls}"/>')
            if row:
                vis = "visible" if stuck[i] else "hidden"
                out.append(f'<circle cx="{x0 + i * w + (w - 2) / 2}" cy="{y + h + 9}" r="3" class="cdot" '
                           f'visibility="{vis}"/>')
    out.append("</svg></div>")
    stops = [0.0] + [r for r in rates if r > 0]
    return ("".join(out)
            + '<p class="diag-key"><span class="k k-r"></span>Run right <span class="k k-j"></span>Run right and '
              'jump <span class="k k-dot"></span>The game repeated the previous frame</p>'
            + f'<div class="ctl-row sticky-ctl" hidden><label for="sticky-rate">Sticky rate: <output id="sticky-out" '
              f'for="sticky-rate">{pct(p)}</output></label><input type="range" id="sticky-rate" min="0" '
              f'max="{len(stops) - 1}" step="1" value="{stops.index(p)}" data-rates="{",".join(f"{r:g}" for r in stops)}">'
              '<button type="button" id="sticky-draw">Draw again</button></div>')


ATTEMPTS = [(420, False), (1730, False), (1500, True)]   # an invented example: two failures, then a clear


def attempts_diagram():
    total = sum(s for s, _ in ATTEMPTS)
    W = 640
    out = ['<div class="tscroll"><svg class="diag narrow" viewBox="0 0 660 84" role="img" aria-labelledby="att-t att-d">'
           '<title id="att-t">Three attempts, illustrated</title>'
           f'<desc id="att-d">Three attempts in a row: a failure after {sec(ATTEMPTS[0][0])} s, a failure after '
           f'{sec(ATTEMPTS[1][0])} s, and a finished run of {sec(ATTEMPTS[2][0])} s. Together they took '
           f'{sec(total)} s for one finished run.</desc>']
    x = 0
    for fr, ok in ATTEMPTS:
        w = W * fr / total
        out.append(f'<rect x="{x:.1f}" y="10" width="{w - 3:.1f}" height="26" class="{"att-ok" if ok else "att-f"}"/>')
        out.append(f'<text x="{x + 6:.1f}" y="28" class="dl small inv">{"finish" if ok else "fail"} {sec(fr)} s</text>')
        x += w
    out.append(f'<path d="M0 50v6h{W - 3}v-6" class="brk"/>')
    out.append(f'<text x="{(W - 3) / 2}" y="76" class="dl" text-anchor="middle">{sec(total)} s played for one '
               'finished run</text></svg></div>')
    return "".join(out)


def measures():
    """The three measures, each with its value in the example of attempts_diagram()."""
    total = sum(s for s, _ in ATTEMPTS)
    done = [s for s, ok in ATTEMPTS if ok]
    assert len(done) == 1  # the example's clear time is the time of its one finished run
    rows = [("Clear time", "", "The median time of a policy's finished runs.", f"{sec(done[0])} s"),
            ("Finish rate", "clear share", "The share of attempts that reach the goal.",
             f"{len(done)} of {len(ATTEMPTS)}"),
            ("Time per finished run", "frames per clear",
             "All time played, failed attempts included, divided by the number of finished runs.",
             f"{sec(total / len(done))} s")]
    return '<dl class="measures">' + "".join(
        f'<div><dt>{t}{f" <span class=aka>in the paper: {aka}</span>" if aka else ""}</dt><dd>{d} '
        f'<span class="eg">Above: {eg}.</span></dd></div>' for t, aka, d, eg in rows) + "</dl>"


def level_strip(St):
    groups = [("Development", St["dev"]), ("Held-out", St["held"]), ("Held-out, with a boss fight", St["boss"])]
    return '<div class="lvstrip full" role="group" aria-label="The ten levels">' + "".join(
        f'<div class="lvgroup"><span class="lvg-name">{name}</span><span class="lvchips">'
        + "".join(pixelfont.svg(lv, px=3, cls="pix lv-pix", label="Level " + lv) for lv in lvs) + "</span></div>"
        for name, lvs in groups if lvs) + "</div>"


def pipeline_diagram(train_M):
    """Search -> three outputs -> PPO under noise -> policy."""
    outs = [("First clear", "found early, slower"), ("Fastest clear", "the best at the end of the search"),
            ("Time-to-goal table", "frames left from each place on a clear")]
    boxes = "".join(
        f'<rect x="212" y="{4 + 64 * i}" width="262" height="52" class="box soft"/>'
        f'<text x="226" y="{26 + 64 * i}" class="dl">{t}</text>'
        f'<text x="226" y="{44 + 64 * i}" class="dl small">{d}</text>' for i, (t, d) in enumerate(outs))
    return f"""
<svg class="diag pipe" viewBox="0 0 850 188" role="img" aria-labelledby="pipe-t pipe-d">
<title id="pipe-t">The two phases</title>
<desc id="pipe-d">Phase 1 is a search on the noise-free emulator. It produces three outputs: the first clear, which
is found early and is slower; the fastest clear; and a table of the fewest frames to the goal from each place on a
clear. In phase 2, a PPO learner that starts from a pretrained network is trained on the same level under sticky
actions with these three outputs. The result is a policy.</desc>
<rect x="2" y="61" width="162" height="66" class="box"/>
<text x="83" y="88" text-anchor="middle" class="dl">Phase 1: search</text>
<text x="83" y="108" text-anchor="middle" class="dl small">no noise, {COST["search_M"]} M frames</text>
<path d="M164 94 H212 M164 94 C190 94 186 30 212 30 M164 94 C190 94 186 158 212 158" class="arr"/>
{boxes}
<path d="M474 30 C510 30 500 94 536 94 M474 94 H536 M474 158 C510 158 500 94 536 94" class="arr"/>
<rect x="536" y="50" width="222" height="88" class="box"/>
<text x="647" y="76" text-anchor="middle" class="dl">Phase 2: PPO</text>
<text x="647" y="96" text-anchor="middle" class="dl small">{pct(C.CLIP_STICKY)} sticky actions, {train_M} M frames</text>
<text x="647" y="114" text-anchor="middle" class="dl small">from a pretrained network</text>
<path d="M758 94 H790" class="arr"/>
<text x="796" y="98" class="dl">policy</text>
</svg>"""


def record_figure(rec):
    """The search record of one level, as in the paper's figure: the time-to-goal table as a map with the first and
    the fastest clear drawn over it, and below, on the same horizontal scale, each clear's time against position."""
    if not rec:
        return ""
    P, tg, lv = rec["paths"], rec["togo"], rec["level"]
    xb, yb = tg["x_bin"], tg["y_bin"]
    cells = {}
    for cx, cy, _big, v in tg["cells"]:
        cells[(cx, cy)] = min(v, cells.get((cx, cy), 1 << 30))
    vmax = max(cells.values())
    xmax = max(max(max(P[k]["x"]) for k in P), (max(c[0] for c in cells) + 1) * xb)
    ys = P["first"]["y"] + P["fast"]["y"]
    y0, y1 = min(ys) - 14, max(ys) + 14
    cells = {k: v for k, v in cells.items() if y0 <= k[1] * yb and (k[1] + 1) * yb <= y1 + yb}
    W, L, R = 960, 40, 64
    sx = (W - L - R) / xmax
    X = lambda x: L + sx * x  # noqa: E731
    MT, MH = 30, 150
    MY = lambda y: MT + MH * (y - y0) / (y1 - y0)  # noqa: E731
    out = [f'<text x="{L}" y="12" class="tick">Places on the search\'s clears, shaded by the time left to the goal'
           '</text>']
    # shade scale, at the right end of the same line
    gx = W - R - 214
    out.append(f'<text x="{gx - 6}" y="12" class="tick" text-anchor="end">{sec(vmax)} s left</text>'
               + "".join(f'<rect x="{gx + 12 * i}" y="3" width="12" height="10" class="tgc" '
                         f'style="opacity:{0.08 + 0.47 * (1 - i / 9):.2f}"/>' for i in range(10))
               + f'<text x="{gx + 126}" y="12" class="tick">0 s left</text>')
    ch = MH * yb / (y1 - y0)
    out.append('<g class="tgc">' + "".join(
        f'<rect x="{X(cx * xb):.1f}" y="{MY(cy * yb):.1f}" width="{sx * xb + .3:.1f}" height="{ch + .3:.1f}" '
        f'style="opacity:{0.08 + 0.47 * v / vmax:.2f}"/>' for (cx, cy), v in sorted(cells.items())) + "</g>")
    names = {"fast": "Fastest clear", "first": "First clear", "plain": "Plain search's clear"}
    for k in ("first", "fast"):
        pts = " ".join(f"{X(x):.1f},{MY(y):.1f}" for x, y in list(zip(P[k]["x"], P[k]["y"]))[::4])
        out.append(f'<polyline points="{pts}" class="rl rl-{k}"><title>{names[k]}: {sec(P[k]["frames"])} s</title>'
                   '</polyline>')
    # time against position
    TT, TH = MT + MH + 30, 150
    tmax = max(P[k]["frames"] for k in P)
    Y = lambda t: TT + TH * (1 - t / tmax)  # noqa: E731
    step = 500 if xmax > 1500 else 250
    for t in range(0, int(xmax) + 1, step):
        out.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{MT}" y2="{TT + TH}" class="gridl"/>'
                   f'<text x="{X(t):.1f}" y="{TT + TH + 14}" class="tick" text-anchor="middle">{t:,}</text>')
    for t in range(0, int(tmax / FPS) + 1, 20):
        out.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(t * FPS):.1f}" y2="{Y(t * FPS):.1f}" class="gridl"/>'
                   f'<text x="{L - 6}" y="{Y(t * FPS) + 4:.1f}" class="tick" text-anchor="end">{t} s</text>')
    out.append(f'<text x="{L}" y="{TT - 8}" class="tick">Time elapsed at each position</text>'
               f'<text x="{(L + W - R) / 2}" y="{TT + TH + 30}" class="tick" text-anchor="middle">Position in the '
               'level (pixels)</text>')
    for k in ("plain", "first", "fast"):
        far, pts = 0, []
        for i, x in enumerate(P[k]["x"]):
            far = max(far, x)
            if i % 4 == 0 or i == len(P[k]["x"]) - 1:
                pts.append(f"{X(far):.1f},{Y(i + 1):.1f}")
        out.append(f'<polyline points="{" ".join(pts)}" class="rl rl-{k}{" c-slow" if k == "plain" else ""}"><title>{names[k]}: {sec(P[k]["frames"])} s'
                   f'</title></polyline><text x="{X(far) + 8:.1f}" y="{Y(P[k]["frames"]) + 4:.1f}" class="vlab">'
                   f'{sec(P[k]["frames"])} s</text>')
    H = TT + TH + 36
    desc = (f"Level {lv}. The fastest clear of our search takes {sec(P['fast']['frames'])} s, its first clear "
            f"{sec(P['first']['frames'])} s, and the plain search's clear {sec(P['plain']['frames'])} s. The table "
            f"has {len(tg['cells'])} places, with at most {sec(vmax)} s left to the goal.")
    key = "".join(f'<span class="lg"><span class="lnk rl-{k}{" c-slow" if k == "plain" else ""}" aria-hidden="true">'
                  f'</span>{t}</span>' for k, t in (
        ("fast", "Fastest clear"), ("first", "First clear"),
        ("plain", "Plain search's clear (the slow-clear baseline's demonstration)")))
    return (f'<figure class="chart record wrap"><div class="tscroll" tabindex="0" role="region" '
            f'aria-label="The search record of level {lv}"><svg viewBox="0 0 {W} {H}" role="img" '
            f'aria-labelledby="rec-t rec-d"><title id="rec-t">What one search of level {lv} returns</title>'
            f'<desc id="rec-d">{esc(desc)}</desc>{"".join(out)}</svg></div>'
            f'<figcaption class="chart-key">{key}<br>What one search of level {lv} returns. Top: the time-to-goal '
            'table as a map of the level (heights stretched), with the two clears drawn over it. Bottom: the time '
            'elapsed along each clear.</figcaption></figure>')


# -- pages ---------------------------------------------------------------------------------------------------
def clip_tag(c, alt, cls="", autoplay=False):
    if not c or not c.get("ready"):
        msg = ("No clip is shown, because a replay of this policy's stored checkpoint did not reproduce its "
               "test." if c and c.get("unverified") else "Clip not built yet")
        return f'<div class="screen empty {cls}"><span>{msg}</span></div>'
    ap = ' data-autoplay="1"' if autoplay else ""
    return (f'<div class="screen {cls}"><video src="{esc(c["file"])}" poster="{esc(c.get("poster", ""))}" muted playsinline preload="metadata"'
            f' aria-label="{esc(alt)}" data-frames="{c["frames"]}"{ap}></video></div>')


def outcome_text(c):
    return f"{'Finished in' if c['cleared'] else 'Failed after'} {sec(c['frames'])} s"


SHORT = {"slow": "Slow", "fast": "Fast", "ours": "Ours"}
BOULDER = ", where Mario must ride a falling boulder across a spike pit"
TITLE = "Search for Speed, Train for Reliability"
PAPER_TITLE = TITLE + ": Learning to Speedrun under Input Noise"
# Typed in from the paper's appendix (compute, pretraining, and the plain search's budget).
COST = dict(pretrain_M=160, search_M=100, plain_M=200, search_h="1.2", search_cores=16, train_h="0.9")
# Level 1-1 in SpeedrunBench (Fujinuma et al., 2026, arXiv:2610.08076), as that paper reports it, in frames.
SB = dict(best=2314, evals="220,000", scratch=(2835, 4113))
SB_URL = "https://arxiv.org/abs/2610.08076"
TAS_URL = "https://tasvideos.org/2091M"


def common(site, policies):
    """Numbers that the Method and Results pages both quote, with the checks that keep the text true."""
    F, St, V = facts(site), story(site, policies), site["paper"]  # V: the numbers the paper's text quotes
    zs, ns = site.get("zero_shot") or {}, site.get("no_search") or {}
    assert zs and zs["levels"] == 10 and ns, (zs, ns)
    fail_short = " ".join(
        f"On {lv}{BOULDER if lv == '3-1' else ''}, {num(n - c)} of our {num(n)} policies fail every test attempt."
        for lv, (n, c) in St["fail_n"].items())
    z_s = F["slow"][3]
    assert set(z_s) <= set(St["fail_n"]), z_s  # each level without a finite ratio is described by fail_short
    # The text sets apart the levels where our median policy never clears, in one sentence (fail_short).
    apart = [lv for lv in F["levels"] if lv in z_s or not ratio_of(site, lv, "fast")]
    assert list_words(apart) == V["apart-list"] and len(St["fail_n"]) == len(apart), (apart, V["apart-list"])
    assert F["n_compared"]["fast"] == int(V["rest-count"]) == len(F["levels"]) - len(apart)
    return dict(F=F, St=St, V=V, zs=zs, ns=ns, fail_short=fail_short, fail_plain=fail_short.replace(BOULDER, ""),
                train_M=site["show"]["train_M"], n_levels=num(len(F["levels"])), rest_n=num(int(V["rest-count"])),
                share=lambda k: pct(float(V[k])))


def learners_table():
    """What each learner takes from a search. A cell that the baselines lack is marked as such."""
    rows = [("slow", f"The best clear of a plain search ({COST['plain_M']} M frames)", "Along the demonstration",
             "Fixed weight", None),
            ("fast", "The fastest clear of our search", "Along the demonstration", "Fixed weight", None),
            ("ours", "The first and the fastest clear of our search", "Along both clears",
             "Gated by the finish rate",
             "From the time-to-goal table")]
    body = "".join(
        f'<tr{" class=ours" if a == "ours" else ""}><th scope="row">{swatch(a)}{esc(arm_label(a))}</th><td>{demo}</td>'
        f'<td>{rs}</td><td>{im}</td>' + (f"<td>{sh}</td>" if sh else '<td class="no">None</td>') + "</tr>"
        for a, demo, rs, im, sh in rows)
    return f"""<div class="tscroll" tabindex="0" role="region" aria-label="What each learner takes from a search">
<table class="arms">
<caption class="vh">What each learner takes from a search</caption>
<thead><tr><th scope="col">Learner</th><th scope="col">Demonstration</th><th scope="col">Restarts</th>
<th scope="col">Self-imitation</th><th scope="col">Shaping reward</th></tr></thead>
<tbody>{body}</tbody></table></div>
<p class="tnote">All three start from the same pretrained network, with the same PPO settings and training budget.
The plain search lacks the action prior and the rules that direct our search at speed. The comparison with
the slow-clear baseline therefore covers the whole pipeline, and the comparison with the fast-clear baseline
isolates the learner.</p>"""


def index_page(site, record, policies):
    p = site["clip_sticky"]
    sel, T = site["selection"], site["tapes"]
    K = common(site, policies)
    F, St, train_M = K["F"], K["St"], K["train_M"]
    hero_lv = "1-2" if "1-2" in sel else F["levels"][0]
    tc = T.get(hero_lv, {}).get("clips", {}).get("fail")
    oc = sel.get(hero_lv, {}).get("ours", {}).get("clips", {}).get("clear")
    hero = ""
    if tc and oc:
        t, o = T[hero_lv], sel[hero_lv]["ours"]
        hero = f"""
<div class="hero-clips" data-group="hero">
<figure>{clip_tag(tc, f"Level {hero_lv}: the search's fastest clear replayed as a fixed button sequence under {pct(p)} sticky actions; Mario dies after {sec(tc['frames'])} seconds.", autoplay=True)}
<figcaption>{swatch("tape")}<b>A fixed sequence fails.</b> Replayed under {pct(p)} sticky actions, the search's
fastest clear of level {hero_lv} finishes {t["clears"]} of {t["episodes"]} attempts. Shown: the median failed
attempt.</figcaption></figure>
<figure>{clip_tag(oc, f"Level {hero_lv}: a policy trained with our method finishes under the same noise in {sec(oc['frames'])} seconds.", autoplay=True)}
<figcaption>{swatch("ours")}<b>A trained policy finishes.</b> Under the same noise, our policy finishes
{round(o["share"] * o["episodes"])} of {o["episodes"]} attempts. Shown: the median finished run
({sec(oc["frames"])} s).</figcaption></figure>
</div>"""

    line = lambda t, n: pixelfont.svg(t, px=5, cls="pix h1-pix", label=t.capitalize(),  # noqa: E731
                                      style=f"width:min(100%,{37.5 * len(t) / n:.1f}rem)")
    h1 = ("SEARCH FOR SPEED,", "TRAIN FOR RELIABILITY")
    body = f"""
<section class="hero wrap">
<h1>{line(h1[0], len(h1[1]))}<br>
{line(h1[1], len(h1[1]))}</h1>
<p class="sub">Learning to speedrun <i>Super Mario Land</i> under input noise. A search finds fast <b>clears</b>
of each level (button sequences that reach the goal), and reinforcement learning trains a policy to follow them
when the controller lags at random.</p>
{hero}
<p class="more"><a href="results.html">See the results</a> <a href="gameplay.html">Watch the gameplay</a></p>
</section>

<section class="wrap prose" aria-labelledby="h-env">
<h2 id="h-env">Setting</h2>
<p>The method was developed on {num(len(St["dev"]))} levels of <i>Super Mario Land</i> (Game Boy) and evaluated
on {num(len(St["new"]))} held-out levels. Every level receives its own search and training runs.</p>
{level_strip(St)}
<h3 id="h-noise">Input noise</h3>
<p>Training and tests run under <b>sticky actions</b>: on each frame, with probability {pct(p)}, the game repeats
the previous frame's buttons.</p>
{sticky_diagram(p, site["stickies"])}
<h3 id="h-measures">Measures</h3>
<p>Each policy is tested for 100 attempts. The example shows three.</p>
{attempts_diagram()}
{measures()}
</section>

<section class="wrap prose" aria-labelledby="h-method">
<h2 id="h-method">Method</h2>
<figure class="full pipefig tscroll">{pipeline_diagram(train_M)}</figure>
<div class="phases full">
<div><h3>Phase 1: search without noise</h3>
<ul>
<li>An archive keeps the fastest known button sequence to each place Mario has reached.</li>
<li>The search explores from archived places with actions drawn from a fixed prior.</li>
<li>After the first clear, it explores only places from which a faster clear is still possible.</li>
<li>Cost: about {COST["search_h"]} hours on {COST["search_cores"]} CPU cores.</li>
</ul></div>
<div><h3>Phase 2: PPO under noise</h3>
<ul>
<li>Training starts from a network pretrained for {COST["pretrain_M"]} M frames on the development levels,
excluding the level being trained.</li>
<li><b>Restarts.</b> Half of the episodes begin from a state saved along the first or the fastest clear.</li>
<li><b>Gated self-imitation.</b> The policy imitates the eight fastest clears of the level, its own included.
The imitation weight falls to zero as the policy's finish rate from the level start rises to 20%.</li>
<li><b>Shaping.</b> The time-to-goal table rewards progress toward places with less time left.</li>
<li>Cost: about {COST["train_h"]} hours with a GPU.</li>
</ul></div>
</div>
</section>
{record_figure(record)}

<section class="wrap prose" aria-labelledby="h-arms">
<h2 id="h-arms">Learners compared</h2>
<p>Two baselines each learn from a single demonstration.</p>
</section>
<div class="wrap wide">
{learners_table()}
</div>
"""
    return shell(PAPER_TITLE, "index", body, ["site.js"])


# -- result charts: static SVG. Every mark carries a <title>, and the table on the page holds the numbers. -----
def mark(arm, x, y, r=5, hollow=False, title=""):
    """A learner's marker, in the shapes of explore.js: circle (ours), square (slow), triangle (fast), diamond."""
    cls = f'{"mk-open" if hollow else "mk"} c-{arm}'
    tt = f"<title>{esc(title)}</title>" if title else ""
    if arm == "ours":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="{cls}">{tt}</circle>'
    if arm == "slow":
        return (f'<rect x="{x - r * .9:.1f}" y="{y - r * .9:.1f}" width="{r * 1.8:.1f}" height="{r * 1.8:.1f}" '
                f'class="{cls}">{tt}</rect>')
    if arm == "fast":
        return (f'<path d="M{x:.1f} {y - r * 1.15:.1f}L{x + r * 1.1:.1f} {y + r * .8:.1f}L{x - r * 1.1:.1f} '
                f'{y + r * .8:.1f}Z" class="{cls}">{tt}</path>')
    return (f'<path d="M{x:.1f} {y - r * 1.2:.1f}L{x + r * 1.2:.1f} {y:.1f}L{x:.1f} {y + r * 1.2:.1f}L{x - r * 1.2:.1f} '
            f'{y:.1f}Z" class="{cls}">{tt}</path>')


def whisker(arm, x0, x1, y, x_end=None, title=""):
    """An interval from x0 to x1; an end beyond x_end is cut there and drawn as an arrow."""
    tt = f"<title>{esc(title)}</title>" if title else ""
    out = ""
    if x_end is not None and x1 > x_end:
        x1 = x_end
        out = f'<path d="M{x1 - 5:.1f} {y - 4:.1f}L{x1 + 1:.1f} {y:.1f}L{x1 - 5:.1f} {y + 4:.1f}" class="whisk c-{arm}" fill="none"/>'
    return f'<line x1="{x0:.1f}" x2="{x1:.1f}" y1="{y:.1f}" y2="{y:.1f}" class="whisk c-{arm}">{tt}</line>' + out


LANE = 14
DASH = {"slow": "6 4", "fast": "8 3 2 3", "ours": ""}   # line styles of the learners


def level_frame(site, lanes, W, top=26, pad=12):
    """Row labels and rules of a per-level chart. Returns the SVG parts, the y of each level's first lane, and
    the y below the last row."""
    rowh = lanes * LANE + pad
    out, ys, y = [f'<line x1="0" x2="{W}" y1="{top}" y2="{top}" class="gridl strong"/>'], {}, top
    for x in site["levels"]:
        ys[x["id"]] = y + pad / 2 + LANE / 2
        mid = y + rowh / 2
        out.append(f'<text x="0" y="{mid - 1:.1f}" class="lvname">{x["id"]}</text>'
                   f'<text x="0" y="{mid + 12:.1f}" class="tick">{esc(x["split"])}</text>'
                   f'<line x1="0" x2="{W}" y1="{y + rowh}" y2="{y + rowh}" class="gridl"/>')
        y += rowh
    return out, ys, y


def chart(svg_parts, W, H, title, desc, key, cid):
    return (f'<figure class="chart wrap"><div class="tscroll" tabindex="0" role="region" aria-label="{esc(title)}">'
            f'<svg viewBox="0 0 {W} {H}" role="img" aria-labelledby="{cid}-t {cid}-d">'
            f'<title id="{cid}-t">{esc(title)}</title><desc id="{cid}-d">{esc(desc)}</desc>'
            f'{"".join(svg_parts)}</svg></div><figcaption class="chart-key">{key}</figcaption></figure>')


def key_item(sw, text):
    return f'<span class="lg">{sw}{text}</span>'


def frames_of(s):
    return float(str(s).replace(",", ""))


def clear_chart(site):
    """Clear time of each learner's policies and of the reference points, relative to our search's fastest clear."""
    V, S, p = site["paper"], site["summary"], f'{site["clip_sticky"]:g}'
    goal = site["searches"]["goal"]
    W, L, R = 720, 96, 20
    rows = {}
    for x in site["levels"]:
        lv = x["id"]
        d = {a: (S.get(f"{lv}|{a}|{p}") or {}).get("ct") for a in C.ARM_ORDER}
        d["plain"] = frames_of(V[f"srch-plain-{lv}"]) if f"srch-plain-{lv}" in V else None
        d["tas"] = frames_of(V[f"tas-frames-{lv}"]) if f"tas-frames-{lv}" in V else None
        rows[lv] = d
    top_r = max(v / goal[lv] for lv, d in rows.items() for v in d.values() if v)
    lo, hi = 0.95, int(top_r * 10 + 1) / 10 + 0.02
    X = lambda r: L + (W - L - R) * (r - lo) / (hi - lo)  # noqa: E731
    out, ys, bottom = level_frame(site, 4, W)
    t = 1.0
    while t <= hi:
        out.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="26" y2="{bottom}" class="gridl{" one" if t == 1 else ""}"/>'
                   f'<text x="{X(t):.1f}" y="{bottom + 14}" class="tick" text-anchor="middle">{t:.1f}</text>')
        t = round(t + 0.2, 1)
    out.append(f'<text x="{X(1) + 5:.1f}" y="18" class="tick">1.0 = our search\'s fastest clear, without noise</text>')
    out.append(f'<text x="{(L + W - R) / 2:.1f}" y="{bottom + 30}" class="tick" text-anchor="middle">Clear time '
               'relative to our search\'s fastest clear (lower is faster)</text>')
    said = []
    for lv, d in rows.items():
        y, g = ys[lv], goal[lv]
        rel = lambda v: f"{abs(100 * (v / g - 1)):.0f}% {'longer' if v >= g else 'shorter'} than"  # noqa: E731
        if d["plain"]:
            out.append(mark("slow", X(d["plain"] / g), y, hollow=True, title=(
                f"Level {lv}, plain search: its clear takes {sec(d['plain'])} s without noise, {rel(d['plain'])} "
                f"our search's fastest clear ({sec(g)} s).")))
        if d["tas"]:
            x = X(d["tas"] / g)
            out.append(f'<path d="M{x - 4:.1f} {y - 4:.1f}L{x + 4:.1f} {y + 4:.1f}M{x - 4:.1f} {y + 4:.1f}L{x + 4:.1f} '
                       f'{y - 4:.1f}" class="xmark"><title>Level {lv}, tool-assisted speedrun: {sec(d["tas"])} s in '
                       f'this level, {rel(d["tas"])} our search\'s fastest clear ({sec(g)} s).</title></path>')
        for i, a in enumerate(C.ARM_ORDER):
            yy = y + (i + 1) * LANE
            if d[a] is None:
                if S.get(f"{lv}|{a}|{p}"):
                    out.append(f'<text x="{X(1) + 6:.1f}" y="{yy + 4:.1f}" class="tick">{esc(arm_label(a))}: never '
                               'finished</text>')
                continue
            out.append(mark(a, X(d[a] / g), yy, title=(
                f"Level {lv}, {arm_label(a)}: median clear time {sec(d[a])} s under 25% sticky actions, "
                f"{rel(d[a])} our search's fastest clear ({sec(g)} s).")))
        said.append(f"{lv}: " + ", ".join(f"{arm_label(a)} {d[a] / g:.2f}" for a in C.ARM_ORDER if d[a]))
    key = (key_item(swatch("slow"), "Slow-clear baseline") + key_item(swatch("fast"), "Fast-clear baseline")
           + key_item(swatch("ours"), "Ours")
           + key_item('<span class="sw sw-slow sw-open" aria-hidden="true"></span>',
                      "clear of the plain search (the slow-clear baseline's demonstration), without noise")
           + key_item('<span class="sw-x" aria-hidden="true">×</span>',
                      f'<a href="{TAS_URL}">tool-assisted speedrun</a>, on the {num(int(V["tas-count"]))} levels '
                      'compared'))
    return chart(out, W, bottom + 36, "Clear time relative to our search's fastest clear",
                 "For each level, the median clear time of each learner's policies under 25% sticky actions, as a "
                 "multiple of the noise-free time of our search's fastest clear. " + "; ".join(said) + ".", key,
                 "cc")


def share_chart(site):
    """Share of attempts finished: a fixed sequence replayed under noise, and each learner's policies."""
    V, S, p = site["paper"], site["summary"], f'{site["clip_sticky"]:g}'
    W, L, R = 720, 96, 84
    X = lambda s: L + (W - L - R) * s  # noqa: E731
    out, ys, bottom = level_frame(site, 4, W)
    for t in (0, .25, .5, .75, 1):
        out.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="26" y2="{bottom}" class="gridl"/>'
                   f'<text x="{X(t):.1f}" y="{bottom + 14}" class="tick" text-anchor="middle">{pct(t)}</text>')
    out.append(f'<text x="{(L + W - R) / 2:.1f}" y="{bottom + 30}" class="tick" text-anchor="middle">Share of test '
               'attempts that finished</text>')
    said = []
    for x in site["levels"]:
        lv, parts = x["id"], []
        k, n = int(frames_of(V[f"tape-clears-{lv}"])), int(frames_of(V[f"tape-episodes-{lv}"]))
        bars = [("tape", k / n, f"{k} of {n}", f"Level {lv}, the searches' fastest clears replayed as fixed "
                 f"button sequences: {k} of {n} attempts finished.")]
        for a in C.ARM_ORDER:
            r = S.get(f"{lv}|{a}|{p}")
            if r:
                bars.append((a, r["share"], pct(r["share"]), f"Level {lv}, {arm_label(a)}: {pct(r['share'])} of "
                             f"attempts finished, on average over {r['n']} policies."))
        for i, (a, s, lab, tt) in enumerate(bars):
            y = ys[lv] + i * LANE
            out.append(f'<rect x="{X(0):.1f}" y="{y - 4.5:.1f}" width="{max(1.5, X(s) - X(0)):.1f}" height="9" rx="2" '
                       f'class="bar c-{a}"><title>{esc(tt)}</title></rect>'
                       f'<text x="{X(s) + 6:.1f}" y="{y + 4:.1f}" class="vlab">{lab}</text>')
            parts.append(f"{arm_label(a)} {lab}")
        said.append(f"{lv}: " + ", ".join(parts))
    key = (key_item(swatch("tape"), "the searches' fastest clears, replayed as fixed button sequences")
           + key_item(swatch("slow"), "Slow-clear baseline") + key_item(swatch("fast"), "Fast-clear baseline")
           + key_item(swatch("ours"), "Ours"))
    return chart(out, W, bottom + 36, "Share of attempts finished under 25% sticky actions",
                 "For each level, the share of test attempts that finished. " + "; ".join(said) + ".", key, "sc")


def ratio_chart(site):
    """Ratio of our time per finished run to each baseline's, with its interval, on a log scale."""
    V, S, p, ci = site["paper"], site["summary"], f'{site["clip_sticky"]:g}', site["ci_pct"]
    W, L, R = 720, 96, 170
    r0, r1 = 0.7, 1.6
    X = lambda r: L + (W - L - R) * math.log(min(r1, max(r0, r)) / r0) / math.log(r1 / r0)  # noqa: E731
    out, ys, bottom = level_frame(site, 3, W)
    for t in (0.75, 1, 1.25, 1.5):
        out.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="26" y2="{bottom}" class="gridl{" one" if t == 1 else ""}"/>'
                   f'<text x="{X(t):.1f}" y="{bottom + 14}" class="tick" text-anchor="middle">{t:g}</text>')
    out.append(f'<text x="{X(1) - 8:.1f}" y="18" class="tick" text-anchor="end">← ours takes less time</text>'
               f'<text x="{X(1) + 8:.1f}" y="18" class="tick">ours takes more time →</text>'
               f'<text x="{(L + W - R) / 2:.1f}" y="{bottom + 30}" class="tick" text-anchor="middle">Ratio of time '
               f'per finished run, ours over the baseline, with its {ci}% interval</text>')
    num_of = lambda s: float("inf") if "∞" in s else float(s)  # noqa: E731
    fmt = lambda v: "∞" if v == float("inf") else f"{v:.2f}"  # noqa: E731
    said = []
    for x in site["levels"]:
        lv = x["id"]
        o = S.get(f"{lv}|ours|{p}") or {}
        lanes = []
        for tag in ("slow", "fast"):
            q, qi = o.get(tag), o.get(f"{tag}_inf")
            if q:
                lanes.append((tag, False, q["r"], q["lo"], q["hi"], f"{q['n_ours']} v {q['n_base']} policies"))
            elif qi:
                lanes.append((tag, False, float("inf"), qi["lo"], float("inf"), f"{qi['n_ours']} v {qi['n_base']} policies"))
            else:
                lanes.append((tag, False, None, None, None, ""))
        k = f"p80-ratio-{lv}-80"
        if k in V:
            lanes.append(("slow", True, num_of(V[k]), num_of(V[f"p80-ratio-lo-{lv}-80"]),
                          num_of(V[f"p80-ratio-hi-{lv}-80"]), f"{V[f'p80-n-{lv}-80']} policies per learner"))
        for i, (tag, late, r, a, b, n) in enumerate(lanes):
            y = ys[lv] + i * LANE
            what = f"ours over the {arm_label(tag).lower()}" + (", separate runs of 80 M frames" if late else "")
            if r is None:
                out.append(f'<text x="{W - R + 14}" y="{y + 4:.1f}" class="vlab none">– (neither finished)</text>')
                continue
            tt = f"Level {lv}, {what}: ratio {fmt(r)}, {ci}% interval {fmt(a)} to {fmt(b)}; {n}."
            out.append(whisker(tag, X(a), X(b) if b <= r1 else W, y, x_end=X(r1) + 8, title=tt))
            if r != float("inf"):
                out.append(mark(tag, X(r), y, hollow=late, title=tt))
            cls = "vlab good" if b < 1 else "vlab bad" if a > 1 else "vlab"
            out.append(f'<text x="{W - R + 14}" y="{y + 4:.1f}" class="{cls}">{fmt(r)} '
                       f'<tspan class="ci">({fmt(a)} to {fmt(b)})</tspan></text>')
            said.append(f"{lv}, {what}: {fmt(r)} ({fmt(a)} to {fmt(b)})")
    key = (key_item(swatch("slow"), f"ours over the slow-clear baseline, {site['show']['train_M']} M frames")
           + key_item(swatch("fast"), f"ours over the fast-clear baseline, {site['show']['train_M']} M frames")
           + key_item('<span class="sw sw-slow sw-open" aria-hidden="true"></span>',
                      "ours over the slow-clear baseline, separate runs of 80 M frames")
           + "<br>Ours is ahead where the whole interval is below 1 (bold) and behind where it is above 1 (italic).")
    return chart(out, W, bottom + 36, "Ratio of time per finished run, ours over each baseline",
                 "For each level, the ratio of the median time per finished run of our method to that of each "
                 "baseline. " + "; ".join(said) + ".", key, "rc")


def bench_chart(site):
    """Level 1-1 in the frame count of SpeedrunBench: its language-model agents, the plain search, and ours."""
    V = site["paper"]
    f = lambda k: int(frames_of(V[k]))  # noqa: E731
    rows = [("Four language-model agents, from scratch", "tape", SB["scratch"][0], SB["scratch"][1], False),
            ("Plain archive search, 200 M frames", "slow", f("sb-plain-min"), f("sb-plain-max"), True),
            (f"Best language-model agent, {SB['evals']} candidates", "tape", SB["best"], SB["best"], False),
            ("Our policies, under 25% sticky actions", "ours", f("sb-pol-ours"), f("sb-pol-ours"), False),
            (f"Our search, {COST['search_M']} M frames, without noise", "ours", f("sb-search-min"), f("sb-search-max"), True)]
    W, L, R, rowh, top = 720, 330, 96, 26, 10
    lo, hi = 2200, int(max(r[3] for r in rows) / 100 + 1) * 100
    X = lambda v: L + (W - L - R) * (v - lo) / (hi - lo)  # noqa: E731
    bottom = top + rowh * len(rows)
    out = []
    for t in range(2500, hi + 1, 500):
        out.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{top}" y2="{bottom}" class="gridl"/>'
                   f'<text x="{X(t):.1f}" y="{bottom + 14}" class="tick" text-anchor="middle">{t:,}</text>')
    out.append(f'<text x="{(L + W - R) / 2:.1f}" y="{bottom + 30}" class="tick" text-anchor="middle">Frames to clear '
               'level 1-1, in the count of SpeedrunBench (lower is faster)</text>')
    said = []
    for i, (lab, arm, a, b, hollow) in enumerate(rows):
        y = top + rowh * i + rowh / 2
        val = f"{a:,}" if a == b else f"{a:,} to {b:,}"
        out.append(f'<text x="0" y="{y + 4:.1f}" class="rowlab">{esc(lab)}</text>')
        if b - a > 0.004 * (hi - lo):
            out.append(f'<rect x="{X(a):.1f}" y="{y - 3.5:.1f}" width="{X(b) - X(a):.1f}" height="7" rx="3.5" '
                       f'class="bar c-{arm}"><title>{esc(lab)}: {val} frames</title></rect>')
        else:
            out.append(mark(arm, X((a + b) / 2), y, hollow=hollow, title=f"{lab}: {val} frames"))
        out.append(f'<text x="{X(b) + 10:.1f}" y="{y + 4:.1f}" class="vlab">{val}</text>')
        said.append(f"{lab}: {val} frames")
    return chart(out, W, bottom + 36, "Level 1-1 in the frame count of SpeedrunBench", ". ".join(said) + ".",
                 "", "bc")


ABL_ROWS = [("ours", "ours", "Ours", False), ("ours", "np", "from an untrained network", True),
            ("ours", "table", "without the time-to-goal table", True),
            ("ours", "restarts", "without restarts along the fastest clear", True),
            ("ours", "gate", "without the imitation gate", True),
            ("ours", "imitation", "without self-imitation", True),
            ("fast", "fast", "Fast-clear baseline", False), ("fast", "fcrestarts", "without restarts", True)]


def ablation_chart(site):
    """Finish rate of each ablation on the ablation levels (paper/tables/numbers_appendix.tex)."""
    V = site["paper"]
    levels = [s.strip() for s in V["abl-levels"].split(",")]
    W, L, top, rowh = 720, 290, 30, 22
    colw = (W - L) / len(levels)
    track = colw - 46
    out = [f'<line x1="0" x2="{W}" y1="{top}" y2="{top}" class="gridl strong"/>']
    for j, lv in enumerate(levels):
        out.append(f'<text x="{L + j * colw:.1f}" y="{top - 9}" class="lvname">{lv}</text>')
    said = []
    n_np = sum(f"np-share-ours-{lv}" in V for lv in levels)
    for i, (arm, key, lab, sub) in enumerate(ABL_ROWS):
        y = top + rowh * i + rowh / 2 + 2
        out.append(f'<text x="{14 if sub else 0}" y="{y + 4:.1f}" class="rowlab{" sub" if sub else ""}">{esc(lab)}</text>')
        vals = []
        for j, lv in enumerate(levels):
            k = f"np-share-ours-{lv}" if key == "np" else f"abl-sharepct-{key}-{lv}"
            if k not in V:
                continue
            s = float(V[k]) if key == "np" else float(V[k]) / 100
            x0 = L + j * colw
            what = lab if not sub else f"{'Ours' if arm == 'ours' else 'Fast-clear baseline'} {lab}"
            out.append(f'<rect x="{x0:.1f}" y="{y - 4.5:.1f}" width="{max(1.5, track * s):.1f}" height="9" rx="2" '
                       f'class="bar c-{arm}{" faded" if sub else ""}"><title>Level {lv}, {esc(what)}: {pct(s)} of '
                       f'attempts finished.</title></rect>'
                       f'<text x="{x0 + track * s + 5:.1f}" y="{y + 4:.1f}" class="vlab">{pct(s)}</text>')
            vals.append(f"{lv} {pct(s)}")
        said.append(f"{lab}: " + ", ".join(vals))
        if i + 1 < len(ABL_ROWS) and not ABL_ROWS[i + 1][3]:
            out.append(f'<line x1="0" x2="{W}" y1="{top + rowh * (i + 1) + 2}" y2="{top + rowh * (i + 1) + 2}" class="gridl"/>')
    bottom = top + rowh * len(ABL_ROWS) + 4
    out.append(f'<line x1="0" x2="{W}" y1="{bottom}" y2="{bottom}" class="gridl"/>')
    return chart(out, W, bottom + 4, "Finish rate of each ablation",
                 "The share of test attempts finished under 25% sticky actions, by level. " + ". ".join(said) + ".",
                 f"Finish rate; a bar's full width is 100%. Every row uses the first pretrained network only. The "
                 f"untrained network was run on {num(n_np)} of the {num(len(levels))} levels.", "ac")


def results_table(site):
    """Every number of the charts' main run set, from analysis/tables/summary.csv."""
    p, S, arms, ci = site["clip_sticky"], site["summary"], site["arms"], site["ci_pct"]

    def end(v):  # an interval end that would round to 1.00 gets three decimals, as in the paper
        return f"{v:.3f}" if f"{v:.2f}" == "1.00" and v != 1 else f"{v:.2f}"

    def rcell(q, qi=None, neither=False):
        if not q and qi:
            cls = "bad" if qi["lo"] > 1 else ""
            return (f'<td class="{cls}">∞<span class="ci">{end(qi["lo"])} to ∞</span>'
                    f'<span class="ci">{qi["n_ours"]} v {qi["n_base"]}</span></td>')
        if not q:
            return '<td class="na">neither cleared</td>' if neither else '<td class="na">no data</td>'
        cls = "good" if q["hi"] < 1 else "bad" if q["lo"] > 1 else ""
        return (f'<td class="{cls}">{q["r"]:.2f}<span class="ci">{end(q["lo"])} to {end(q["hi"])}</span>'
                f'<span class="ci">{q["n_ours"]} v {q["n_base"]}</span></td>')
    rows = []
    for x in site["levels"]:
        lv = x["id"]
        g = {a: S.get(f"{lv}|{a}|{p:g}") for a in arms}
        o = g.get("ours") or {}
        ns = "/".join(str(g[a]["n"]) if g[a] else "0" for a in arms)
        cells = lambda key, fn: "".join(f"<td>{fn(g[a][key]) if g[a] and g[a][key] is not None else 'never' if g[a] else ''}</td>" for a in arms)  # noqa: E731
        rows.append(f'<tr><th scope="row">{lv} <span class="split">{esc(x["split"])}</span></th><td>{ns}</td>'
                    + cells("fpc", sec) + "".join(
                        rcell(o.get(t), o.get(f"{t}_inf"), neither=bool(o and g.get(t) and o.get("fpc") is None
                                                                       and g[t].get("fpc") is None))
                        for t in ("slow", "fast"))
                    + cells("share", pct) + cells("ct", sec) + "</tr>")
    head_arms = "".join(f'<th scope="col">{swatch(a)}{SHORT[a]}</th>' for a in arms)
    return f"""<table class="res">
<caption>Test results at {pct(p)} sticky actions after {site["show"]["train_M"]} M training frames. n is the
number of policies per learner ({"/".join(SHORT[a].lower() for a in arms)}), each tested for 100 attempts. Times
are medians over policies, in seconds, and share finished is the mean finish rate. Ratios are of median time per
finished run, ours over the baseline, with the {ci}% bootstrap interval and the number of policies on each side
(ours v baseline). A ratio is bold when its whole interval is below 1 and italic when it is above 1.</caption>
<thead><tr><th scope="col" rowspan="2">Level</th><th scope="col" rowspan="2">n</th>
<th scope="colgroup" colspan="{len(arms)}">Time per finished run</th>
<th scope="col" rowspan="2">Ours / slow</th><th scope="col" rowspan="2">Ours / fast</th>
<th scope="colgroup" colspan="{len(arms)}">Share finished</th><th scope="colgroup" colspan="{len(arms)}">Clear time</th></tr>
<tr>{head_arms}{head_arms}{head_arms}</tr></thead>
<tbody>{"".join(rows)}</tbody></table>"""


def controls_chart(site):
    """Held-out levels: the pretrained networks before any training on the level, PPO without a search, and ours
    (the paper's two controls, from policies.csv and summary.csv)."""
    Ct = site["controls"]
    levels = [x["id"] for x in site["levels"] if x["id"] in Ct]
    rows = [("tape", "Pretrained networks alone", lambda d: d["zero"][0] / d["zero"][1]),
            ("tape", "PPO without a search", lambda d: d["nosearch"]),
            ("ours", "Ours", lambda d: d["ours"])]
    W, L, top, rowh = 720, 290, 30, 22
    colw = (W - L) / len(levels)
    track = colw - 46
    out = [f'<line x1="0" x2="{W}" y1="{top}" y2="{top}" class="gridl strong"/>']
    for j, lv in enumerate(levels):
        out.append(f'<text x="{L + j * colw:.1f}" y="{top - 9}" class="lvname">{lv}</text>')
    said = []
    for i, (arm, lab, fn) in enumerate(rows):
        y = top + rowh * i + rowh / 2 + 2
        out.append(f'<text x="0" y="{y + 4:.1f}" class="rowlab">{esc(lab)}</text>')
        vals = []
        for j, lv in enumerate(levels):
            s, x0 = fn(Ct[lv]), L + j * colw
            out.append(f'<rect x="{x0:.1f}" y="{y - 4.5:.1f}" width="{max(1.5, track * s):.1f}" height="9" rx="2" '
                       f'class="bar c-{arm}"><title>Level {lv}, {esc(lab)}: {pct(s)} of attempts finished.</title>'
                       f'</rect><text x="{x0 + track * s + 5:.1f}" y="{y + 4:.1f}" class="vlab">{pct(s)}</text>')
            vals.append(f"{lv} {pct(s)}")
        said.append(f"{lab}: " + ", ".join(vals))
    bottom = top + rowh * len(rows) + 4
    out.append(f'<line x1="0" x2="{W}" y1="{bottom}" y2="{bottom}" class="gridl"/>')
    ns = sorted({Ct[lv][k] for lv in levels for k in ("nosearch_n", "ours_n")})
    return chart(out, W, bottom + 4, "Finish rate on the held-out levels with and without the search",
                 "The share of test attempts finished under 25% sticky actions, by level. " + ". ".join(said) + ".",
                 f"Finish rate on the held-out levels; a bar's full width is 100%. The lower two rows are trained from "
                 f"the first pretrained network, with {ns[0]} to {ns[-1]} policies per bar.", "kc")


def curves_panel(site):
    """The training curves (drawn by curves.js from data/curves/<level>.json), with a level picker."""
    V, goal, lvs = site["paper"], site["searches"]["goal"], site.get("curve_levels") or []
    if not lvs:
        return ""
    low = [s.strip().removeprefix("and ") for s in V["shlow-list"].split(",")]
    meta = {"levels": [{"id": x["id"], "split": x["split"], "goal": goal[x["id"]]} for x in site["levels"]
                       if x["id"] in lvs],
            "start": next((lv for lv in low if lv in lvs and site_split(site, lv) != "development"), lvs[0]),
            "arms": {a: arm_label(a) for a in site["arms"]}, "dash": DASH, "fps": FPS,
            "train_M": site["show"]["train_M"]}
    legend = "".join(f'<span class="lg"><span class="lnk c-{a}" style="--dash:{DASH[a] or "none"}" aria-hidden="true">'
                     f'</span>{esc(arm_label(a))}</span>' for a in site["arms"])
    return f"""<div class="wrap wide curves-wrap">
<div class="ctl-row" id="curves-levels" role="group" aria-label="Level"></div>
<div id="curves" class="curves"><p class="status">The training curves are drawn by a script and need the site to be
served over HTTP.</p></div>
<p class="chart-key">{legend}<span class="lg"><span class="lnk lnk-dot" aria-hidden="true"></span>separate runs of 80 M
frames (median)</span><br>Only training
episodes from the level start are counted. Lines are medians over runs, and bands cover the middle half of the
runs.</p>
<details class="tablev"><summary>Show as a table</summary><div id="curves-table" class="tscroll" tabindex="0"></div></details>
<script type="application/json" id="curves-meta">{json.dumps(meta)}</script>
</div>"""


def results_page(site, policies):
    p = site["clip_sticky"]
    K = common(site, policies)
    F, St, V, zs, ns, share, train_M, rest_n = (K[k] for k in ("F", "St", "V", "zs", "ns", "share", "train_M",
                                                              "rest_n"))
    a_s, b_s, u_s, _ = F["slow"]
    a_f, b_f, u_f, _ = F["fast"]
    srch = site["searches"]
    ns_all = sorted({v["n"] for v in site["summary"].values()})

    def sep_txt(ahead, behind, unclear, n, gain=""):
        if not ahead and not behind:
            return f"the interval includes 1 on each of the {num(n)} levels compared"
        out = [f"ahead on {num(len(ahead))} of {num(n)} levels" + (f" ({list_words(ahead)})" if 0 < len(ahead) < n else "")
               + gain]
        if behind:
            out.append(f"behind on {num(len(behind))} ({list_words(behind)})")
        if unclear:
            out.append(f"neither on {num(len(unclear))} ({list_words(unclear)})")
        return list_words(out)
    below, total = site["train_below_test"]
    assert below > 2 * total / 3, (below, total)   # the text says "most"
    below_txt = f"most test finish rates are higher than the final training rates ({below} of {total} cases)"
    body = f"""
<section class="wrap prose intro">
<h1 class="pageh">Results</h1>
<p class="lede">Test results under {pct(p)} sticky actions after {train_M} M training frames, with {ns_all[0]} to
{ns_all[-1]} policies per learner and level. {K["fail_plain"]} The ranges below cover the other {rest_n}
levels. The <a href="#h-train">training curves</a> are at the end.</p>
</section>

<section class="wrap prose" aria-labelledby="h-ct">
<h2 id="h-ct">Clear time follows the demonstration</h2>
<p>Under noise, our median clear time is {span(St["near_ours"])} above the noise-free time of our search's fastest
clear, and {V["ctgain-restmin-slow"]}% to {V["ctgainmax-slow"]}% shorter than the slow-clear baseline's on
{num(int(V["ctgain-rest-count-slow"]))} levels. That baseline's policies become {V["slow-own-pct-min"]}% to
{V["slow-own-pct-max"]}% faster than their own demonstration. Our search's clear is within
{V["tas-within-pct"]}% of a tool-assisted speedrun on the {num(int(V["tas-count"]))} levels compared.</p>
</section>
{clear_chart(site)}

<section class="wrap prose" aria-labelledby="h-rel">
<h2 id="h-rel">Reliability is harder to learn from the faster demonstration</h2>
<p>Our finish rate is within {round(100 * float(V["shsame-gap-max"]))} percentage points of the slow-clear
baseline's on {num(int(V["shsame-count"]))} levels. On {V["shlow-list"]}, it is {share("shlow-ours-min")} to
{share("shlow-ours-max")}, against {share("shlow-slow-min")} to {share("shlow-slow-max")}. In separate runs of
80 M frames, it reaches {share("p80-low-ours-min")} to {share("p80-low-ours-max")}, against
{share("p80-low-slow-min")} to {share("p80-low-slow-max")}. Replayed as fixed
sequences, the fastest clears of all {srch["searches"]} searches finish {srch["clears"]} of
{srch["episodes"]:,} attempts.</p>
</section>
{share_chart(site)}
<section class="wrap prose">
<p class="more"><a href="gameplay.html">See where the failed attempts end</a></p>
</section>

<section class="wrap prose" aria-labelledby="h-ctl">
<h2 id="h-ctl">Reliability must be learned on each level</h2>
<p>Before training on the level, the pretrained networks finish {zs["clears"]} of {zs["episodes"]:,} attempts.
Without a search, PPO learns {list_words(ns["clear"])}, but on {list_words(ns["fail"])}, {ns["fail_zero"]} of
its {ns["fail_n"]} policies fail every test attempt.</p>
</section>
{controls_chart(site)}

<section class="wrap prose" aria-labelledby="h-fpc">
<h2 id="h-fpc">Time per finished run</h2>
<p>This measure also counts the time spent on failed attempts. Against the slow-clear baseline, our method is
{sep_txt(a_s, b_s, u_s, int(V["rest-count"]), f", by {span(St['fpc_gain'])}")}. After 80 M frames, it is ahead on
{V["p80-ahead-list"]} and behind on {V["p80-behind-list"]}. Against the fast-clear baseline, which learns from the
same fastest clear, {sep_txt(a_f, b_f, u_f, F["n_compared"]["fast"])}.</p>
</section>
{ratio_chart(site)}

<section class="wrap prose" aria-labelledby="h-sb">
<h2 id="h-sb">Level 1-1 against language-model agents</h2>
<p><a href="{SB_URL}">SpeedrunBench</a> scores language-model agents by the frames they take to clear level 1-1.
The chart adds the searches and our policies, in the same frame count.</p>
</section>
{bench_chart(site)}

<section class="wrap prose" aria-labelledby="h-abl">
<h2 id="h-abl">Ablations</h2>
<ul class="points">
<li><b>Pretraining.</b> From an untrained network, our time per finished run on {V["np-levels"]} is
{V["np-ratio-ours-min"]} to {V["np-ratio-ours-max"]} times higher.</li>
<li><b>Self-imitation.</b> Without it, all {V["abl-zero-imitation"]} policies trained on
{V["abl-zero-imitation-levels"]} fail every test attempt.</li>
<li><b>Restarts.</b> Without them, the finish rate of the fast-clear baseline on 4-1 falls from
{V["abl-sharepct-fast-4-1"]}% to {V["abl-sharepct-fcrestarts-4-1"]}%.</li>
<li><b>Gate, shaping, and first clear.</b> Together, they do not change the time per finished run significantly.
Pooled over {num(int(V["pool-fast-levels"]))} levels, the ratio of our learner to the fast-clear baseline, which
omits all three, is {V["pool-fast"]} ({V["pool-fast-lo"]} to {V["pool-fast-hi"]}).</li>
</ul>
</section>
{ablation_chart(site)}

<div class="wrap wide">
<details class="tablev"><summary>Show the main results as a table</summary>
<div class="tscroll" tabindex="0" role="region" aria-label="Results table">{results_table(site)}</div></details>
</div>

<section class="wrap prose part" aria-labelledby="h-train">
<h2 id="h-train">During training</h2>
<p>The curves show training episodes, in which the policy samples its actions. Tests use greedy actions, and
{below_txt}. Our clear time is close to the fastest clear's from the first few million frames, whereas the
slow-clear baseline's falls slowly.</p>
</section>
{curves_panel(site)}

<div class="wrap wide">
<p class="more"><a href="gameplay.html">Watch the gameplay</a> <a href="explore.html">Explore the data by noise
level</a></p>
</div>
"""
    return shell(f"Results: {TITLE}", "results", body, ["site.js", "curves.js"])


def site_split(site, lv):
    return next(x["split"] for x in site["levels"] if x["id"] == lv)



def failures_svg(lv, F):
    """Where failed test attempts ended (analysis/tables/failures.csv): per learner, the share of all its test
    attempts that ended in each 64-pixel stretch of the level."""
    arms = [a for a in C.ARM_ORDER if a in F]
    if not arms:
        return ""
    xmax = max(b for a in arms for b in F[a]["bins"]) + 64
    ymax = max(c / F[a]["episodes"] for a in arms for c in F[a]["bins"].values())
    W, H, L, B = 720, 170, 44, 30
    X = lambda x: L + (W - L - 10) * x / xmax  # noqa: E731
    Y = lambda y: 14 + (H - 14 - B) * (1 - y / ymax)  # noqa: E731
    out = [f'<svg class="fails" viewBox="0 0 {W} {H}" role="img" aria-labelledby="fl-t-{lv} fl-d-{lv}">'
           f'<title id="fl-t-{lv}">Where failed attempts ended on level {lv}</title>']
    desc, legend = [], []
    step = 500 if xmax > 1500 else 250
    for t in range(0, xmax + 1, step):
        out.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="14" y2="{H - B}" class="gridl"/>'
                   f'<text x="{X(t):.1f}" y="{H - B + 14}" class="tick" text-anchor="middle">{t:,}</text>')
    yt = 0.1 if ymax > 0.15 else 0.05 if ymax > 0.06 else 0.02
    v = 0.0
    while v <= ymax + 1e-9:
        out.append(f'<text x="{L - 6}" y="{Y(v) + 4:.1f}" class="tick" text-anchor="end">{pct(v)}</text>')
        v += yt
    out.append(f'<text x="{(L + W) / 2}" y="{H - 2}" class="tick" text-anchor="middle">Position in the level '
               '(pixels)</text>')
    for a in arms:
        d = F[a]
        path = f"M{X(0):.1f} {Y(0):.1f}"
        for b in range(0, xmax, 64):
            y = d["bins"].get(b, 0) / d["episodes"]
            path += f"V{Y(y):.1f}H{X(b + 64):.1f}"
        out.append(f'<path d="{path}" class="fline c-{a}" stroke-dasharray="{DASH[a]}"/>')
        top = max(d["bins"].items(), key=lambda kv: kv[1])
        nf = sum(d["bins"].values())
        desc.append(f"{arm_label(a)} ({d['policies']} policies, {d['episodes']:,} attempts): {pct(nf / d['episodes'])} "
                    f"of attempts failed; {pct(top[1] / nf)} of the failures ended between x {top[0]:,} and "
                    f"{top[0] + 64:,}.")
        legend.append(f'<li><span class="ln c-{a}" style="--dash:{DASH[a] or "none"}"></span>{esc(arm_label(a))}: '
                      f'{pct(nf / d["episodes"])} of attempts failed</li>')
        if a == "ours" and top[1] / nf >= 0.2:   # name the one place where our failures concentrate
            x, right = X(top[0] + 32), X(top[0] + 32) > 0.6 * W
            out.append(f'<text x="{x + (-10 if right else 10):.1f}" y="{Y(top[1] / d["episodes"]) + 9:.1f}" class="vlab" '
                       f'text-anchor="{"end" if right else "start"}">{pct(top[1] / nf)} of our failures end here</text>')
    out.insert(1, f'<desc id="fl-d-{lv}">{esc(" ".join(desc))}</desc>')
    out.append("</svg>")
    return (f'<figure class="failfig"><figcaption>Where failed attempts ended: the share of each learner\'s test '
            f'attempts that ended in each 64-pixel stretch of the level.</figcaption>{"".join(out)}'
            f'<ul class="flegend">{"".join(legend)}</ul></figure>')


def gameplay_page(site):
    sel, T = site["selection"], site["tapes"]
    p = site["clip_sticky"]
    cols = C.ARM_ORDER + ["tape"]
    FL = site.get("failures", {})
    kinds = (("clear", "Finished run of median time", "No finished run"),
             ("fail", "Failed attempt of median length", "No failed attempt"))
    sections = []
    for lvd in site["levels"]:
        lv = lvd["id"]
        heads, clips = [], {}
        for arm in cols:
            name = f"{swatch(arm)}{esc(arm_label(arm))}"
            if arm == "tape" and lv in T:
                t = T[lv]
                heads.append(f'<div class="col-head"><h3>{name}</h3><p class="meta"><b>{t["clears"]} of '
                             f'{t["episodes"]}</b> attempts finished<br>{sec(t["goal"])} s without noise</p></div>')
                clips[arm] = t["clips"]
            elif arm in sel.get(lv, {}):
                s = sel[lv][arm]
                per = f"{sec(s['fpc'])} s per finished run" if s["fpc"] is not None else "no finished run"
                heads.append(f'<div class="col-head"><h3>{name}</h3><p class="meta"><b>{pct(s["share"])}</b> of '
                             f'{s["episodes"]} attempts finished<br>{per} <code title="The policy shown: the one '
                             f'with the median time per finished run">{esc(s["policy"])}</code></p></div>')
                clips[arm] = s["clips"]
        rows = []
        for kind, what, none in kinds:
            rows.append(f'<h4 class="rowh">{what}</h4>')
            for arm in clips:
                c = clips[arm].get(kind)
                who = f'<span class="who">{swatch(arm)}{esc(arm_label(arm))}</span>'
                if c:
                    alt = f"Level {lv}, {arm_label(arm)}, {what.lower()}: {outcome_text(c).lower()}."
                    rows.append(f'<figure class="clip k-{kind}" title="Test attempt {c["episode"]}">{clip_tag(c, alt)}'
                                f'<figcaption>{who}<span class="out">{outcome_text(c)}</span>'
                                f'<span class="clock" aria-hidden="true"></span></figcaption></figure>')
                else:
                    rows.append(f'<figure class="clip k-{kind} none"><div class="screen empty"><span>{none}</span>'
                                f'</div><figcaption>{who}</figcaption></figure>')
        sections.append(f"""
<section class="level" id="level-{lv}" aria-labelledby="lh-{lv}" data-group="{lv}">
<div class="level-head">
<h2 id="lh-{lv}">{pixelfont.svg(lv, px=6, cls="pix lv-pix", label="Level " + lv)}<span class="split">{esc(lvd["split"])} level</span></h2>
<div class="race-ctl" role="group" aria-label="Play the clips of level {lv}">
<button type="button" data-play="clear">Race the finished runs</button>
<button type="button" data-play="fail">Play the failed attempts</button>
<button type="button" data-play="stop">Stop</button>
</div></div>
<div class="cols">{"".join(heads)}{"".join(rows)}</div>
{failures_svg(lv, FL[lv]) if lv in FL else ""}
</section>""")
    toc = "".join(f'<a href="#level-{x["id"]}">{x["id"]}</a>' for x in site["levels"])
    body = f"""
<section class="wrap prose intro">
<h1 class="pageh">Gameplay under {pct(p)} sticky actions</h1>
<p>Each clip is one recorded test attempt, so each learner's finish rate is given above its clips.</p>
<details class="rule"><summary>How the clips were chosen</summary>
<ol>
<li>For each learner and level, the policy with the median time per finished run was selected.</li>
<li>From that policy's 100 test attempts, the finished run of median time and the failed attempt of median
length were selected.</li>
<li>The search's fastest clear was replayed as a fixed button sequence 100 times under the same noise, and rule 2
was applied.</li>
</ol>
<p>The timer under a clip stops when the attempt ends, and the clip runs for {C.TAIL_FRAMES / FPS:.1f} s more to
show the finish or the fall.</p>
</details>
<p class="toc" aria-label="Levels">{toc}</p>
</section>
<div class="wrap wide runs">{"".join(sections)}</div>
"""
    return shell(f"Gameplay: {TITLE}", "gameplay", body, ["site.js", "gameplay.js"])


def explore_page(site):
    lv_opts = "".join(f'<option value="{x["id"]}">{x["id"]} ({x["split"]})</option>' for x in site["levels"])
    st = site["stickies"]
    st_opts = "".join(f'<option value="{q:g}"{" selected" if q == site["clip_sticky"] else ""}>{pct(q)}</option>'
                      for q in st)
    legend = "".join(f'<span class="lg">{swatch(a)}{esc(arm_label(a))}</span>' for a in site["arms"])
    ns = sorted({v["n"] for v in site["summary"].values()})
    n_txt = str(ns[0]) if len(ns) == 1 else f"{ns[0]} to {ns[-1]}"
    pix = "".join(f'<span data-lv="{x["id"]}">{pixelfont.svg(x["id"], px=3, cls="pix lv-pix", label="Level " + x["id"])}</span>'
                  for x in site["levels"])
    body = f"""
<section class="wrap prose intro">
<h1 class="pageh">Explore the test data</h1>
<p>{n_txt[0].upper() + n_txt[1:]} policies per learner and level, each tested for 100 attempts at each noise level.
The measures are defined on the <a href="index.html#h-measures">Method page</a>.</p>
<p class="legend-row">{legend}</p>
</section>

<section class="wrap wide" aria-labelledby="h-noise" id="noise">
<div class="prose"><h2 id="h-noise">Time and reliability as the noise grows</h2>
<p>The slider sets the sticky rate of the test. All policies were trained at {pct(site["clip_sticky"])}.</p></div>
<div class="ctl-row">
<label for="noise-slider">Sticky actions: <output id="noise-out" for="noise-slider">25%</output></label>
<input type="range" id="noise-slider" min="0" max="{len(st) - 1}" step="1" value="{len(st) - 1}"
 aria-valuetext="25% sticky actions">
</div>
<div id="noise-chart" class="noise-chart" aria-live="polite"></div>
<p class="chart-key">Times are medians over policies with {site["ci_pct"]}% bootstrap intervals, on a separate
scale per level. Shares are means over policies. Left of the line at 1, ours takes less time per finished run.</p>
<details class="tablev"><summary>Show as a table</summary><div id="noise-table" class="tscroll" tabindex="0"></div></details>
</section>

<section class="wrap wide" aria-labelledby="h-race" id="race">
<div class="prose"><h2 id="h-race">Race to a finish</h2>
<p>Each learner retries the level until it finishes once. A race draws one policy per learner at random, then
draws from its stored test attempts until one finishes.</p></div>
<div class="ctl-row">
<label for="race-level">Level</label><select id="race-level">{lv_opts}</select>
<label for="race-noise">Sticky actions</label><select id="race-noise">{st_opts}</select>
<button type="button" id="race-one">Run one race</button>
<button type="button" id="race-many">Run 500 races</button>
</div>
<div id="race-chart" class="race-chart"></div>
<p id="race-status" class="status" aria-live="polite"></p>
<div id="race-dist" class="race-dist"></div>
</section>

<section class="wrap wide" aria-labelledby="h-plane" id="plane">
<div class="prose"><h2 id="h-plane">Speed against reliability</h2>
<p>Each mark is one policy: its finish rate against the median time of its finished runs. Fast and reliable
policies are at the bottom right.</p></div>
<div class="ctl-row"><label for="plane-noise">Sticky actions</label><select id="plane-noise">{st_opts}</select></div>
<div id="plane-chart" class="plane-grid"></div>
<details class="tablev"><summary>Show as a table</summary><div id="plane-table" class="tscroll" tabindex="0"></div></details>
</section>
<div id="tip" class="tip" role="status" hidden></div>
<div id="lvpix" hidden>{pix}</div>
"""
    return shell(f"Explore: {TITLE}", "explore", body, ["site.js", "explore.js"])


def write_all(docs, site, policies, record):
    (docs / "index.html").write_text(index_page(site, record, policies))
    (docs / "results.html").write_text(results_page(site, policies))
    (docs / "gameplay.html").write_text(gameplay_page(site))
    (docs / "explore.html").write_text(explore_page(site))
