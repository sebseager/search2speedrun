"""Build the project site in docs/ from the analysis tables and the stored tests.

    uv run --no-project python site/build.py              # everything: data, tape tests, clips, pages
    uv run --no-project python site/build.py --no-clips   # data and pages only (no emulator; seconds)

Run from the repository root (the build also changes to it). Paths and settings are in site/config.py. The
pooled and per-policy numbers come from analysis/tables (rebuild those first: analysis/collect.py, then
analysis/make_tables.py); the build checks them against analysis/tables/main.md and stops on a difference.
The emulator steps (tape tests and clips) run as `uv run --project . --extra rl python site/render.py`, at most
config.WORKERS at once. Their results are cached (site/cache/), so a rebuild only films what changed.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE.parent)
sys.path.insert(0, str(HERE))
import config as C  # noqa: E402
import data as D  # noqa: E402
import pages  # noqa: E402


def rnd(v, n=1):
    return None if v is None or v == float("inf") else round(v, n)


def fin(v):
    return isinstance(v, (int, float)) and v == v and v not in (float("inf"), float("-inf"))


def uv_render(cmd, job):
    jf = Path(job["out_json"]).with_suffix(".job.json")
    jf.write_text(json.dumps(job))
    r = subprocess.run(["uv", "run", "--project", str(C.PROJECT), "--extra", "rl", "python",
                        "site/render.py", cmd, str(jf)], capture_output=True, text=True)
    jf.unlink(missing_ok=True)
    if r.returncode != 0:
        raise RuntimeError(f"render {cmd} {job['name']} failed:\n{r.stderr[-3000:]}")
    print(r.stdout.strip(), flush=True)
    return json.loads(Path(job["out_json"]).read_text())


def key_of(job):
    return hashlib.sha1(json.dumps({k: job[k] for k in sorted(job) if k not in ("out_json", "out_mp4")},
                                   sort_keys=True).encode()).hexdigest()[:10]


def start_state(level):
    return str(C.STATES / f"start_{level}.state")


def select_episodes(frames, cleared):
    """Indices of the clear with the median clear time and of the failed episode with the median length
    (lower median; ties go to the earlier episode). None where there is no such episode."""
    out = {}
    for kind, want in (("clear", True), ("fail", False)):
        idx = [i for i, c in enumerate(cleared) if c == want]
        j = D.lower_median_index([frames[i] for i in idx])
        out[kind] = idx[j] if j is not None else None
    return out


def short_id(policy):
    return policy.rsplit("/", 1)[-1]


# -- check against the paper's table ------------------------------------------------------------------------
def fmt_num(v):
    return f"{v:,.0f}" if fin(v) else "never"


def check_main_md(summary, levels):
    """Every number of analysis/tables/main.md must equal what the site shows. Returns a list of differences."""
    md = D.read_main_md()
    bad, seen = [], 0
    p = C.CLIP_STICKY
    for lv in levels:
        row = md.get(lv)
        if row is None:
            bad.append(f"{lv}: not in main.md")
            continue
        for arm in C.ARM_ORDER:
            s = summary.get((lv, arm, p))
            if arm not in row:
                if s:
                    bad.append(f"{lv} {arm}: in summary.csv, missing in main.md")
                continue
            if s is None:
                bad.append(f"{lv} {arm}: in main.md, missing in summary.csv")
                continue
            mine = (int(s["n_policies"]), fmt_num(s["median_clear_time_med"]), f'{s["mean_clear_share"]:.2f}',
                    fmt_num(s["median_fpc"]))
            seen += 1
            if mine != row[arm]:
                bad.append(f"{lv} {arm}: site {mine} vs main.md {row[arm]}")
        o = summary.get((lv, "ours", p), {})
        for tag in ("slow", "fast"):
            if f"r_{tag}" not in row:
                continue
            mine = (f'{o.get(f"fpc_ratio_vs_{tag}"):.3f}', f'{o.get(f"fpc_ratio_lo_vs_{tag}"):.3f}',
                    f'{o.get(f"fpc_ratio_hi_vs_{tag}"):.3f}', str(int(o.get(f"n_ours_vs_{tag}"))),
                    str(int(o.get(f"n_base_vs_{tag}"))))
            seen += 1
            if mine != row[f"r_{tag}"]:
                bad.append(f"{lv} ours/{tag}: site {mine} vs main.md {row[f'r_{tag}']}")
    print(f"check against analysis/tables/main.md: {seen} cells compared, {len(bad)} differences")
    return bad


def preflight(clips):
    """Stop before anything is written to docs/ if an input folder or table is missing."""
    miss = [str(C.TABLES / n) for n in ("summary.csv", "policies.csv", "failures.csv", "tape_noise.csv", "main.md")
            if not (C.TABLES / n).is_file()]
    miss += [f"{d}/" for d in (C.TEST, C.TRAIN, C.SEARCH) + ((C.STATES,) if clips else ()) if not d.is_dir()]
    if miss:
        sys.exit("stopped before writing to docs/: missing " + ", ".join(miss) + "\nThe site is built from "
                 "results/ (not in the repository; see README.md) and from the analysis tables.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-clips", action="store_true", help="skip the emulator (tape tests and clips)")
    ap.add_argument("--allow-mismatch", action="store_true", help="build even if main.md differs from the site")
    a = ap.parse_args()

    preflight(clips=not a.no_clips)
    S = D.read_summary()
    PL = D.read_policies()
    levels = D.order_levels({k[0] for k in S})
    arms = [k for k in C.ARM_ORDER if any(x[1] == k for x in S)]
    stickies = sorted({k[2] for k in S})
    bad = check_main_md(S, levels)
    for b in bad:
        print("  DIFFERENCE:", b)
    if bad and not a.allow_mismatch:
        sys.exit("stopped: the site would differ from analysis/tables/main.md (rebuild the tables, or "
                 "pass --allow-mismatch)")

    docs = C.DOCS

    # -- pooled summary, straight from summary.csv --------------------------------------------------------------
    summary = {}
    for (lv, arm, p), s in S.items():
        row = {"n": int(s["n_policies"]), "episodes": int(s["episodes_min"]), "fpc": rnd(s["median_fpc"]),
               "fpc_lo": rnd(s["median_fpc_lo"]), "fpc_hi": rnd(s["median_fpc_hi"]),
               "share": s["mean_clear_share"], "ct": rnd(s["median_clear_time_med"]),
               "no_clear": int(s["n_policies_no_clear"] or 0)}
        if arm == "ours":
            for tag in ("slow", "fast"):
                if fin(s.get(f"fpc_ratio_vs_{tag}")):
                    row[tag] = {"r": s[f"fpc_ratio_vs_{tag}"], "lo": s[f"fpc_ratio_lo_vs_{tag}"],
                                "hi": s[f"fpc_ratio_hi_vs_{tag}"], "n_ours": int(s[f"n_ours_vs_{tag}"]),
                                "n_base": int(s[f"n_base_vs_{tag}"]), "ct": s.get(f"ct_ratio_vs_{tag}"),
                                "ct_lo": s.get(f"ct_ratio_lo_vs_{tag}"), "ct_hi": s.get(f"ct_ratio_hi_vs_{tag}")}
                elif s.get(f"fpc_ratio_vs_{tag}") == float("inf") and fin(s.get(f"fpc_ratio_lo_vs_{tag}")):
                    # our median policy never clears and the baseline's does: the ratio is infinite, with a
                    # finite lower end (JSON has no infinity, so only the lower end and the counts are kept)
                    row[f"{tag}_inf"] = {"lo": s[f"fpc_ratio_lo_vs_{tag}"], "n_ours": int(s[f"n_ours_vs_{tag}"]),
                                         "n_base": int(s[f"n_base_vs_{tag}"])}
        summary[f"{lv}|{arm}|{p:g}"] = row

    # -- per-policy table (policies.csv) and per-episode files (results/test) ----------------------------------
    policies, missing, episodes_out = {}, [], {}
    for lv in levels:
        ep = {}
        for arm in arms:
            names = sorted({r["policy"] for p in stickies for r in PL.get((lv, arm, p), [])})
            plist, elist = [], []
            for nm in names:
                row = {"id": short_id(nm), "net": None, "seed": None, "by": {}}
                erow = {"id": short_id(nm), "by": {}}
                for p in stickies:
                    r = next((r for r in PL.get((lv, arm, p), []) if r["policy"] == nm), None)
                    if r is None:
                        continue
                    row["net"], row["seed"] = int(r["network"]), int(r["seed"])
                    row["by"][f"{p:g}"] = [rnd(r["fpc"]), r["clear_share"], rnd(r["median_clear_time"])]
                    f = D.test_file(nm, p)
                    if f.exists():
                        E = json.loads(f.read_text())["episodes"]
                        erow["by"][f"{p:g}"] = [e["frames"] if e["cleared"] else -e["frames"] for e in E]
                    else:
                        missing.append(str(f))
                plist.append(row)
                elist.append(erow)
            policies.setdefault(lv, {})[arm] = plist
            ep[arm] = elist
        episodes_out[lv] = ep
    if missing:
        sys.exit(f"stopped before writing to docs/: {len(missing)} per-episode test files listed in "
                 f"{C.TABLES / 'policies.csv'} are missing, for example {missing[0]}. Rebuild the tables "
                 "(analysis/collect.py) or import the missing tests.")

    (docs / "data" / "episodes").mkdir(parents=True, exist_ok=True)
    (docs / "clips").mkdir(parents=True, exist_ok=True)
    (C.CACHE / "clips").mkdir(parents=True, exist_ok=True)

    # -- clip selection ---------------------------------------------------------------------------------------
    p0 = C.CLIP_STICKY
    selection, jobs = {}, []
    for lv in levels:
        sel = {}
        for arm in arms:
            rs = PL.get((lv, arm, p0))
            if not rs:
                continue
            fpcs = [r["fpc"] if fin(r["fpc"]) else float("inf") for r in rs]
            i = D.lower_median_index(fpcs)
            r = rs[i]
            rank = sorted(range(len(rs)), key=lambda j: (fpcs[j], j)).index(i) + 1
            doc = D.episodes(r["policy"], p0)
            E = doc["episodes"]
            fr, cl = [e["frames"] for e in E], [e["cleared"] for e in E]
            sel[arm] = {"policy": short_id(r["policy"]), "fpc": rnd(r["fpc"]), "share": r["clear_share"],
                        "ct": rnd(r["median_clear_time"]), "episodes": len(E), "rank": rank, "of": len(rs),
                        "clips": {}, "_policy": r["policy"]}
            ck = D.checkpoint(r["policy"])
            chk = doc.get("check", {})
            no_clear = chk.get("known_goal") is None
            for kind, j in select_episodes(fr, cl).items():
                if j is None:
                    continue
                c = {"file": None, "episode": j, "frames": fr[j], "cleared": cl[j]}
                if ck is not None:
                    job = {"kind": "policy", "path": str(ck), "start": start_state(lv),
                           "goal": None if no_clear else chk["known_goal"], "no_clear": no_clear,
                           "name": f"{lv}-{arm}-{kind}", "sticky": p0, "seed": E[j]["seed"], "tail": C.TAIL_FRAMES,
                           "expect": {"frames": fr[j], "cleared": cl[j], "max_progress": E[j]["max_progress"]}}
                    stem = f"{lv}_{arm}_{kind}_{key_of(job)}"
                    job["out_mp4"] = str(docs / "clips" / f"{stem}.mp4")
                    job["out_json"] = str(C.CACHE / "clips" / f"{stem}.json")
                    c["file"], c["_job"] = f"clips/{stem}.mp4", job
                    jobs.append(job)
                sel[arm]["clips"][kind] = c
        selection[lv] = sel

    # -- tape tests (emulator) --------------------------------------------------------------------------------
    tapes, tjobs = {}, []
    for lv in levels:
        if "ours" not in selection[lv]:
            continue
        tp = D.fast_tape(selection[lv]["ours"]["_policy"])
        if tp is None:
            continue
        job = {"kind": "tape", "name": f"tape-{lv}", "path": str(tp), "start": start_state(lv), "goal": None,
               "sticky": p0, "episodes": C.TAPE_EPISODES, "base_seed": C.HARNESS_SEED}
        job["out_json"] = str(C.CACHE / f"tape_{lv}_{key_of(job)}.json")
        tjobs.append(job)
    if not a.no_clips:
        with ThreadPoolExecutor(C.WORKERS) as ex:
            list(ex.map(lambda j: uv_render("tape", j), [j for j in tjobs if not Path(j["out_json"]).exists()]))
    for job in tjobs:
        if Path(job["out_json"]).exists():
            tapes[job["name"][5:]] = (job, json.loads(Path(job["out_json"]).read_text()))
    tape_out = {}
    prev = docs / "data" / "site.json"
    if a.no_clips and len(tapes) < len(tjobs) and prev.exists():  # no cache: keep the tape data already built
        for lv, t in json.loads(prev.read_text()).get("tapes", {}).items():
            if lv in levels and lv not in tapes:
                for c in t["clips"].values():
                    c["_job"] = {"out_mp4": str(docs / c["file"])}
                tape_out[lv] = t
    for lv, (tj, t) in tapes.items():
        E = t["episodes"]
        fr, cl = [e["frames"] for e in E], [e["cleared"] for e in E]
        k = sum(cl)
        tape_out[lv] = {"tape": str(Path(tj["path"]).relative_to(C.RESULTS)), "goal": t["check"]["known_goal"],
                        "episodes": len(E), "clears": k, "share": k / len(E),
                        "fpc": rnd(sum(fr) / k) if k else None, "clips": {}}
        for kind, i in select_episodes(fr, cl).items():
            if i is None:
                continue
            job = {"kind": "tape", "path": tj["path"], "start": start_state(lv), "goal": None,
                   "name": f"{lv}-tape-{kind}", "sticky": p0, "seed": E[i]["seed"], "tail": C.TAIL_FRAMES,
                   "expect": {"frames": E[i]["frames"], "cleared": E[i]["cleared"],
                              "max_progress": E[i]["max_progress"]}}
            stem = f"{lv}_tape_{kind}_{key_of(job)}"
            job["out_mp4"] = str(docs / "clips" / f"{stem}.mp4")
            job["out_json"] = str(C.CACHE / "clips" / f"{stem}.json")
            tape_out[lv]["clips"][kind] = {"file": f"clips/{stem}.mp4", "episode": i, "frames": E[i]["frames"],
                                           "cleared": E[i]["cleared"], "_job": job}
            jobs.append(job)

    # -- clips (emulator) -------------------------------------------------------------------------------------
    if not a.no_clips:
        todo = [j for j in jobs if not Path(j["out_mp4"]).exists()]
        print(f"{len(jobs)} clips, {len(todo)} to film", flush=True)
        errors = []

        def run(job):
            fail = Path(job["out_json"].replace(".json", ".fail"))
            try:
                uv_render("clip", job)
                fail.unlink(missing_ok=True)
            except Exception as e:  # keep going; report at the end, and mark the clip as not reproduced
                fail.write_text(str(e).strip().splitlines()[-1])
                errors.append(str(e))
        with ThreadPoolExecutor(C.WORKERS) as ex:
            list(ex.map(run, todo))
        for e in errors:
            print("ERROR:", e)
        wanted = {Path(j["out_mp4"]).name for j in jobs} | {Path(j["out_mp4"]).with_suffix(".png").name for j in jobs}
        for f in (docs / "clips").iterdir():
            if f.name not in wanted:
                f.unlink()

    def finish(clips):
        for c in clips.values():
            job = c.pop("_job", None)
            # a clip gets its file name only after its replay matched the stored episode (render.py)
            ok = job is not None and Path(job["out_mp4"]).exists()
            c["ready"] = ok
            if job is not None and not ok and Path(job["out_json"].replace(".json", ".fail")).exists():
                c["unverified"] = True
            if ok:
                poster = Path(job["out_mp4"]).with_suffix(".png")
                if not poster.exists():  # a still from 1 s in, shown before the clip plays
                    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", "1", "-i", job["out_mp4"],
                                    "-frames:v", "1", str(poster)], check=True)
                c["poster"] = c["file"][:-4] + ".png"
    for lv in selection:
        for arm in selection[lv]:
            selection[lv][arm].pop("_policy")
            finish(selection[lv][arm]["clips"])
    for lv in tape_out:
        finish(tape_out[lv]["clips"])

    site = {"levels": [{"id": lv, "split": D.split(lv)} for lv in levels], "arms": arms,
            "arm_meta": {k: C.ARMS[k] for k in C.ARM_ORDER}, "tape_meta": C.TAPE, "stickies": stickies,
            "show": {"run_set": C.SHOW[0], "train_M": C.SHOW[1]}, "clip_sticky": p0, "ci_pct": D.ci_percent(),
            "summary": summary, "selection": selection, "tapes": tape_out, "fps": C.FPS,
            "failures": D.read_failures(), "searches": D.read_tape_noise(),
            "zero_shot": D.read_zero_shot(), "no_search": D.read_no_search(), "controls": D.read_controls(),
            "paper": D.read_paper_numbers()}
    curves = D.read_curves()
    site["curve_levels"] = [lv for lv in levels if lv in curves]
    # how often the test finish rate is above the median training rate at the end of training (Results page)
    pairs = [(curves[lv]["arms"][a]["rate"][-1][1], summary[f"{lv}|{a}|{p0:g}"]["share"])
             for lv in site["curve_levels"] for a in curves[lv]["arms"]]
    site["train_below_test"] = [sum(test > train for train, test in pairs), len(pairs)]
    (docs / "data" / "curves").mkdir(parents=True, exist_ok=True)
    for lv in site["curve_levels"]:
        (docs / "data" / "curves" / f"{lv}.json").write_text(json.dumps(curves[lv], separators=(",", ":")))
    (docs / "data" / "site.json").write_text(json.dumps(site, separators=(",", ":")))
    (docs / "data" / "policies.json").write_text(json.dumps(policies, separators=(",", ":")))
    for lv, ep in episodes_out.items():
        (docs / "data" / "episodes" / f"{lv}.json").write_text(json.dumps(ep, separators=(",", ":")))

    pages.write_all(docs, site, policies, D.read_record())
    (docs / "assets").mkdir(exist_ok=True)
    for f in (HERE / "static").iterdir():
        shutil.copy2(f, docs / "assets" / f.name)
    (docs / ".nojekyll").write_text("")
    total = sum(f.stat().st_size for f in docs.rglob("*") if f.is_file())
    print(f"site written to {docs} ({total / 1e6:.1f} MB): {len(levels)} levels, learners {', '.join(arms)}")


if __name__ == "__main__":
    main()
