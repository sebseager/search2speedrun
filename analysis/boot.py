"""Frames per clear (fpc) and its bootstrap intervals, in one place.

fpc of a policy = all frames played over its test episodes / clears (inf if it never clears): what a player
who resets on every failure pays per finished run.

Bootstrap (collect.py uses these functions for the tables):
  * per policy, episodes are resampled (B draws);
  * per group (an arm on a level, several learner seeds), seeds are resampled with replacement and the
    statistic is the median over seeds of the per-policy draws ("seeds+episodes");
  * a ratio of two groups' medians gets its interval from the two groups' independent bootstraps; a draw where
    both never clear (nan) counts as inf (not better);
  * intervals at level CI (95%) with quantile methods "lower" and "higher".
  * as a check, boot_search resamples whole searches first (the policies of an arm on a level share three or
    five searches), then the policies of each drawn search, then episodes.
Each policy and each group draws from its own random stream, seeded from its name, so a number does not
depend on the order in which groups are processed.

Command line (a quick reading of results/test):
  uv run python analysis/boot.py [--sticky 0.25] [--train 40] [--nets net0,net1] [--levels 1-2,2-1]
prints per-policy fpc with its episode interval, per-group medians with both intervals, and the ratios of
ours to each baseline. As in collect.py, a ratio uses only the pretrained networks that both arms have. The
command line seeds its random streams differently from collect.py, so its intervals can differ from the
tables' in the Monte Carlo noise; point values are the same.
"""
import argparse
import hashlib
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARM, LEVELS, RESULTS, parse_run  # noqa: E402

# Bootstrap draws. Measured on the stored tests (interval ends of a ratio across random streams): with 10
# policies an arm the ends move by less than 0.01 already at 4,000 draws; with 5 policies an arm they move by up
# to 0.1 at 4,000 and by about 0.01 at 20,000, except where the 95% level falls on a jump of the five-policy
# bootstrap (up to 0.04). Intervals are therefore reported to two decimals.
B = 20000
CI = 0.95  # level of every reported interval
PCT = f"{100 * CI:.0f}%"


def rng_for(*key):
    h = hashlib.sha256("|".join(map(str, key)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def fpc(fr, cl):
    """Frames per clear along the last axis; inf where nothing clears."""
    n = cl.sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(n > 0, fr.sum(axis=-1) / np.maximum(n, 1), np.inf)


def boot_policy(fr, cl, key, b=B):
    """b bootstrap fpc values of one policy, episodes resampled."""
    i = rng_for("pol", *key).integers(0, len(fr), (b, len(fr)))
    return fpc(fr[i], cl[i])


def boot_group(B_pol, key, stat=np.median):
    """B_pol: seeds x b array of per-policy draws (or seeds x 1 fixed values, broadcast).
    Resample seeds with replacement and take the statistic over them: returns b draws."""
    B_pol = np.asarray(B_pol, float)
    k = B_pol.shape[0]
    b = B if B_pol.shape[1] == 1 else B_pol.shape[1]
    si = rng_for("grp", *key).integers(0, k, (b, k))
    col = np.arange(b)[:, None] if B_pol.shape[1] > 1 else np.zeros((b, 1), int)
    with warnings.catch_warnings():  # nanmedian of a draw of only no-clear policies is nan, on purpose
        warnings.simplefilter("ignore", RuntimeWarning)
        return stat(B_pol[si, col], axis=1)


def boot_search(pols, labels, key):
    """Bootstrap that resamples whole searches. pols: list of (search seed, b draws of one policy);
    labels: b x k array of drawn search seeds. One draw: for every drawn search, its policies are resampled
    with replacement (their episode draws are in pols), and the statistic is the median over all of them.
    Two arms that learned from the same searches are given the same `labels`."""
    by = {}
    for c, x in pols:
        by.setdefault(c, []).append(x)
    b, k = labels.shape
    nmax = max(len(v) for v in by.values())
    out = np.full((b, k * nmax), np.nan)
    rng = rng_for("srch", *key)
    for j in range(k):
        for c, xs in by.items():
            rows = np.flatnonzero(labels[:, j] == c)
            if len(rows):
                u = rng.integers(0, len(xs), (len(rows), len(xs)))
                out[rows[:, None], j * nmax + np.arange(len(xs))] = np.stack(xs)[u, rows[:, None]]
    with warnings.catch_warnings():  # a draw with none of this arm's searches is nan
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(out, axis=1)


def interval(x):
    x = np.asarray(x, float)
    a = (1 - CI) / 2
    return (float(np.quantile(x, a, method="lower")), float(np.quantile(x, 1 - a, method="higher")))


def ratio_interval(bx, by):
    with np.errstate(invalid="ignore", divide="ignore"):
        rb = bx / by
    rb = np.where(np.isnan(rb), np.inf, rb)  # both never clear: count as not better
    return interval(rb)


# -- command line ---------------------------------------------------------------------------------------------------
def _s(v):
    return "inf" if not math.isfinite(v) else f"{v:,.0f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sticky", type=float, default=0.25)
    ap.add_argument("--train", type=int, default=40, help="training frames (M) of the tested policies")
    ap.add_argument("--nets", default="net0,net1")
    ap.add_argument("--levels", default=",".join(LEVELS))
    ap.add_argument("--probe80", action="store_true", help="read the 80 M runs (-80M) instead of the 40 M runs")
    a = ap.parse_args(argv)
    nets = a.nets.split(",")
    G = {}
    for lv in a.levels.split(","):
        for armdir in sorted((RESULTS / "test" / lv).glob("*")):
            for rd in sorted(armdir.iterdir()):
                p = parse_run(rd.name)
                f = rd / f"sticky-p{a.sticky:g}.json"
                if not p or not f.exists() or p[0] not in nets or p[3] != a.train or (p[2] == 80) != a.probe80:
                    continue
                E = json.loads(f.read_text())["episodes"]
                G.setdefault((lv, armdir.name), []).append(
                    (rd.name, np.array([e["frames"] for e in E], float), np.array([e["cleared"] for e in E], float)))
    print(f"| Level | Arm | Policy | Episodes | Clear share | fpc | {PCT} interval (episodes) |")
    print("|---|---|---|---|---|---|---|")
    MED, POL = {}, {}
    for (lv, arm), pols in sorted(G.items(), key=lambda kv: (LEVELS.index(kv[0][0]), kv[0][1])):
        bs, point = [], []
        for name, fr, cl in sorted(pols, key=lambda t: parse_run(t[0])[:2]):
            x = boot_policy(fr, cl, (lv, arm, name, a.sticky))
            bs.append(x)
            point.append(float(fpc(fr, cl)))
            POL.setdefault((lv, arm), []).append((parse_run(name)[0], x, point[-1]))
            lo, hi = interval(x)
            print(f"| {lv} | {ARM.get(arm, arm)} | {name} | {len(fr)} | {cl.mean():.2f} | {_s(point[-1])} | "
                  f"{_s(lo)} to {_s(hi)} |")
        Bp = np.stack(bs)
        m_se = boot_group(Bp, ("fpc", lv, arm, a.sticky, a.train))
        MED[(lv, arm)] = (float(np.median(point)), np.median(Bp, axis=0), m_se, len(point))
    print()
    print(f"| Level | Arm | Seeds | Median fpc | {PCT} (episodes) | {PCT} (seeds+episodes) |")
    print("|---|---|---|---|---|---|")
    for (lv, arm), (med, m_ep, m_se, k) in MED.items():
        e, se = interval(m_ep), interval(m_se)
        print(f"| {lv} | {ARM.get(arm, arm)} | {k} | {_s(med)} | {_s(e[0])} to {_s(e[1])} | {_s(se[0])} to {_s(se[1])} |")
    print()
    print(f"| Level | Ratio | Seeds | Median fpc | Ratio of medians | {PCT} interval |")
    print("|---|---|---|---|---|---|")
    for lv in LEVELS:
        if (lv, "ours") not in MED:
            continue
        for base in ("slow_clear", "fast_clear"):
            if (lv, base) not in MED:
                continue
            common = {n for n, _, _ in POL[(lv, "ours")]} & {n for n, _, _ in POL[(lv, base)]}
            side = []
            for arm in ("ours", base):  # only the networks both arms have, as in collect.py
                sel = [(x, pt) for n, x, pt in POL[(lv, arm)] if n in common]
                if len(sel) == len(POL[(lv, arm)]):
                    m, _, b, k = MED[(lv, arm)]
                else:
                    b = boot_group(np.stack([x for x, _ in sel]), ("fpc", lv, arm, a.sticky, a.train, "matched", base))
                    m, k = float(np.median([pt for _, pt in sel])), len(sel)
                side.append((m, b, k))
            if not common:
                continue
            (mx, bx, kx), (my, by, ky) = side
            lo, hi = ratio_interval(bx, by)
            with np.errstate(invalid="ignore", divide="ignore"):
                rp = mx / my
            print(f"| {lv} | ours / {ARM[base]} | {kx} / {ky} | {_s(mx)} / {_s(my)} | {rp:.3f} | {lo:.3f} to {hi:.3f} |")


if __name__ == "__main__":
    main()
