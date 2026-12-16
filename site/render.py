"""Emulator work for the site: replay stored test episodes and film them, and test a search tape under noise.

Runs inside the `sml` project, from the repository root (build.py calls it as
`uv run --project . --extra rl python site/render.py ...`); paths in a job are relative to the repository root:
  render.py clip JOB.json    replay one stored test episode (same policy, start, noise seed) through the test
                             harness (sml.rl.perturb), check that it reproduces the stored outcome and frame count,
                             then replay the executed buttons with the screen on and encode an mp4.
  render.py tape JOB.json    run a search tape open loop for N episodes under sticky actions with the harness's
                             own seeds, and write the per-episode results.
JOB.json is written by build.py. Each command writes JOB["out_json"] (the result, with the check) last, so a
crash leaves no result and the next build redoes the job.
"""
import json
import subprocess
import sys
from pathlib import Path

import torch

from sml import emu as E
from sml.rl import perturb as P


def step_rendered(emu, mask):
    """Emu.step with the screen rendered (Emu.step ticks with rendering off)."""
    changed = mask ^ emu._held
    for i, name in enumerate(E.BUTTON_NAMES):
        if changed & (1 << i):
            (emu.pb.button_press if mask & (1 << i) else emu.pb.button_release)(name)
    emu._held = mask
    emu.pb.tick(1, True)


def load(job):
    art = {"kind": job["kind"], "path": job["path"], "name": job["name"], "start": job["start"],
           "goal": job.get("goal"), "no_clear": job.get("no_clear", False)}
    return P.load_artifact(art)


def encode(emu, start, trace, tail, out_mp4):
    tmp = str(out_mp4) + ".tmp.mp4"
    ff = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", "160x144", "-r", "60",
         "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryslow", "-tune", "animation", "-crf", "24",
         "-g", "120", "-pix_fmt", "yuv420p", "-movflags", "+faststart", tmp], stdin=subprocess.PIPE)
    emu.load(start)
    best = emu.progress
    for mask in list(trace) + [0] * tail:
        step_rendered(emu, int(mask))
        if emu.mem[E.GAME_STATE] == E.ST_PLAY:
            best = max(best, emu.progress)
        ff.stdin.write(emu.pb.screen.ndarray.tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    return best, tmp


def cmd_clip(job):
    torch.set_num_threads(1)
    loaded = load(job)
    env = loaded["env"]
    env.configure(sticky_p=job["sticky"], seed=job["seed"])
    rec = (P.run_policy(env, loaded["agent"]) if job["kind"] == "policy" else P.run_tape(env, loaded["trace"]))
    want = job["expect"]
    got = {"frames": rec["frames"], "cleared": rec["cleared"], "max_progress": rec["max_progress"]}
    if got != want:
        raise AssertionError(f"{job['name']}: replay does not reproduce the stored episode: {got} vs {want}")
    trace = list(env.trace)
    if len(trace) != rec["frames"]:
        raise AssertionError(f"trace length {len(trace)} != frames {rec['frames']}")
    best, tmp = encode(env.emu, env.start, trace, job["tail"], job["out_mp4"])
    if best < rec["max_progress"]:
        Path(tmp).unlink()
        raise AssertionError(f"filmed replay reached x {best}, the episode reached {rec['max_progress']}")
    Path(tmp).replace(job["out_mp4"])  # only a checked clip gets its final name
    out = {"job": {k: v for k, v in job.items() if k != "out_json"}, "replayed": got,
           "rendered_max_progress": best, "outcome": rec["outcome"], "check": "ok"}
    Path(job["out_json"]).write_text(json.dumps(out))
    print(f"{job['name']}: {rec['outcome']} at frame {rec['frames']} (reproduced)", flush=True)


def cmd_tape(job):
    loaded = load(job)
    eps = P.run_condition(loaded, f"sticky-p{job['sticky']:g}", job["episodes"], 0, job["base_seed"])
    out = {"job": {k: v for k, v in job.items() if k != "out_json"}, "check": loaded["check"],
           "episodes": eps}
    Path(job["out_json"]).write_text(json.dumps(out))
    print(f"tape {job['name']}: {sum(e['cleared'] for e in eps)}/{len(eps)} clears", flush=True)


if __name__ == "__main__":
    cmd, path = sys.argv[1], sys.argv[2]
    {"clip": cmd_clip, "tape": cmd_tape}[cmd](json.loads(Path(path).read_text()))
