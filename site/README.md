# Project site

The static site in `../docs/` (GitHub Pages: deploy from the branch, folder `/docs`) is built by `build.py`
from this repository's results and analysis tables. Plain HTML, CSS, and JavaScript; no framework, fonts, or
CDNs.

## Build

From the repository root, after the tables are current (`analysis/collect.py`, `analysis/make_tables.py`, and
`analysis/make_appendix_tables.py`):

    uv run --no-project python site/build.py              # data, tape tests, clips, pages
    uv run --no-project python site/build.py --no-clips   # data and pages only (no emulator, a few seconds)

The build needs `results/` (not in the repository) and the analysis tables. It stops before writing to
`docs/` if either is missing, or if a test file listed in `policies.csv` is missing. It also stops if a
number it would show differs from `analysis/tables/main.md` (override with `--allow-mismatch`). The full build films only clips that are missing (about 3 s each). The emulator steps run
as `uv run --project . --extra rl python site/render.py ...`, two at a time (`WORKERS` in `config.py`). They
need the game ROM, which the `sml` package finds through `SML_ROM` or a `roms/` folder; the ROM is never
copied into the site.

To preview: `cd docs && python -m http.server`, then open http://127.0.0.1:8000. The Explore page and the
training curves on the Results page read JSON with `fetch`, so they do not work from `file://`.

## Pages

The site summarizes the paper and shows results that the paper cannot show. It is meant to stay light on text.

- `index.html` (Method): the summary, the setting, the measures, the method diagram, one
  search's output, and the learners.
- `results.html`: the test results (one chart per finding, the time per finished run, the SpeedrunBench
  comparison, and the ablations), then the training curves as a separate part.
- `gameplay.html`: clips of every learner on every level, with the failure charts.
- `explore.html`: the results at every noise level, and the retry races.

Every count in the page text is computed from the tables or taken from the paper's numbers files.

## Sources

All paths are relative to the repository root and set in `config.py`.

- `analysis/tables/summary.csv`: the pooled numbers per level, learner, and noise level, with the ratios, their
  intervals, and the policy counts each ratio uses. The site shows these as they are.
- `analysis/tables/policies.csv`: one row per policy (the speed-reliability plane, the clip choice).
- `analysis/tables/failures.csv`: where failed test attempts ended (the charts on the Gameplay page).
- `analysis/tables/tape_noise.csv`: every search's fastest clear, its noise-free length, and its replays under
  noise (the search's noise-free time and the tape test on the Method and Results pages).
- `paper/tables/numbers*.tex`: the numbers that the paper's text quotes. The Results page uses them for results
  outside the site's own run set: the reference points, the runs of 80 M frames, and the ablations.
- `analysis/tables/record_<level>_s<seed>.json`: the paths of one search's first and fastest clears and of the
  plain search's clear (the search figure on the Method page; written by `analysis/fig_record.py`).
- `results/train/*/progress.jsonl`: the training logs (the training curves on the Results page). `data.py` smooths
  them as `analysis/fig_training.py` does.
- `analysis/common.py`: level order and split names.
- `results/test/`: per-episode test files (the races, and the seeds of the attempts the clips replay).
- `results/train/`: checkpoints and configs of the policies the clips show; `results/search/`: the search
  tapes and time-to-goal tables; `states/`: level start states.

Levels, learners, networks, and seeds come from the tables. New levels and seeds appear on the next build after
the tables are rebuilt; a learner or level without data is skipped.
`SHOW` in `config.py` picks the run set and training length (default: the main 40 M runs).

## What the build does

1. Reads the tables and writes `docs/data/site.json` (pooled numbers, clip choices, tape tests, failures,
   controls), `policies.json` (per policy), `episodes/<level>.json` (frames of every test attempt; negative =
   failed), and `curves/<level>.json` (training curves: the median and quartiles over runs).
2. Chooses clips by the rule printed on the Gameplay page: per learner and level at 25% sticky actions, the policy
   with the median frames per clear (lower median for an even count), then its finished run with the median
   time and its failed attempt with the median length.
3. Tests the search tape that the chosen "ours" policy restarted along (`restart_clears` in its config) for
   100 attempts with the test harness's own noise seeds (`site/cache/tape_*.json`), and chooses its clips by
   the same rule.
4. Replays each chosen attempt through `sml.rl.perturb` with its stored noise seed, checks that the outcome,
   frame count, and furthest position match the stored attempt, then replays the executed buttons with the
   screen on and encodes `docs/clips/*.mp4` (160x144, libx264 CRF 24, 60 fps, no audio; 1.5 s tail after the
   end) and a poster still. A clip that fails the check is not written.
5. Writes the four pages from `pages.py` and copies `static/` to `docs/assets/`.

`site/cache/` is not needed to serve the site. Without it, `--no-clips` keeps the tape data from the existing
`docs/data/site.json`, and the build reads the training logs again (about 12 s) to rebuild
`site/cache/curves_*.json`.
