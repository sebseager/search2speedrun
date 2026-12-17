# Search for Speed, Train for Reliability

Code, analysis, paper source, and website for *Search for Speed, Train for Reliability: Learning to Speedrun
under Input Noise*. A search without input noise finds fast clears of a *Super Mario Land* level, and PPO then
trains a policy under sticky actions with those clears as demonstrations.

- **Paper:** [paper.pdf](https://github.com/sebseager/search2speedrun/releases/download/v1.0/paper.pdf)
- **Website:** <https://sebseager.github.io/search2speedrun/>
- **Stored results:** [release v1.0](https://github.com/sebseager/search2speedrun/releases/tag/v1.0)

## Contents

```
sml/        the package: emulator wrapper, RL environment, search (rl/explore.py), PPO learner (rl/ppo.py),
            and noise test (rl/perturb.py)
scripts/    one launcher per stage; config.sh holds the paths; examples/ has Slurm and job-pool wrappers
tools/      build_states.py (start states), make_artifacts.py (policy list for the test), pretrained_only.py
            (zero-shot control), pack_results.sh
analysis/   tables and figures from results/
paper/      LaTeX source, tables, and figures
site/       generator for the website; docs/ is its output, served by GitHub Pages (see site/README.md)
tests/      unit tests
```

Not in the repository: `roms/` (your ROM), `states/` (start states built from it), and `results/` (run outputs).

## Setup

The code needs [uv](https://docs.astral.sh/uv/) and Python 3.11 or 3.12.

```
uv sync --extra rl --extra plots --extra dev
```

Put a Super Mario Land (World) ROM with sha1 `3a4ddb39b234a67ffb361ee7abc3d23e0a8b1c89` in `roms/`, or set
`SML_ROM` to its path. Then build the start states:

```
uv run python tools/build_states.py states --tas-movie PATH/muggv3-supermarioland.vbm
```

The states of 1-2, 2-1, and 2-2 are cut from the tool-assisted movie
[TASVideos 2091M](https://tasvideos.org/2091M), which must be downloaded separately.
Without `--tas-movie`, only the other seven states are built.

## Running the pipeline

Run from the repository root. `scripts/config.sh` sets the paths (`SML_ROM`, `SML_RESULTS`, and `SML_STATES`)
and the training device; override them in the shell or in `scripts/config.local.sh`. A launcher stops if its
output folder exists (`REPLACE=1` moves the old folder aside). Completed training/pretraining runs get
skipped, and `scripts/test.sh` skips existing test files. `DRY=1` prints the command without running it.
Each launcher's header lists its other settings.

| Stage | Command | Compute |
|---|---|---|
| Search (ours) | `scripts/search.sh LEVEL SEED` | 100 M frames, about 1.2 h on 16 cores |
| Plain search | `scripts/search_plain.sh LEVEL SEED` | 200 M frames, about 2 h on 16 cores |
| Pretraining | `scripts/pretrain.sh FOLD SEED` | 160 M frames, about 4 h on one GPU |
| Training | `scripts/train.sh ARM LEVEL NETWORK SEED [--frames 80M]` | 40 M frames, about 1 h on one GPU or 3 h on 14 cores |
| Test | `scripts/test.sh results/train/LEVEL/ARM/RUN ...` | 100 episodes per noise rate, 1 to 3 s per episode per core |

- **Levels:** development 1-1, 1-2, 2-1, 3-1, and 4-1; held-out 2-2, 3-2, 4-2, 1-3, and 3-3.
- **Search seeds:** 0 to 2 on development levels and 0 to 4 on held-out levels. Training uses the snapshot at
  100 M frames, so `SEARCH_FRAMES=100000000` is sufficient.
- **Pretraining:** `FOLD` is `no1-1`, `no1-2`, `no2-1`, `no3-1`, or `no4-1` (for training on that development
  level) or `all` (for the held-out levels). `SEED` is 0 or 1. Pretraining needs the searches with seed 0 on
  1-2, 2-1, and 4-1; the clears for 1-1 and 3-1 are in `data/pretrain_clears/`. `RECIPE=pfnn` and
  `RECIPE=loodemo` make the appendix's other networks (see the script's header).
- **Training:** `ARM` is `ours`, `slow_clear`, `fast_clear`, an ablation (`no_table`, `no_fast_restarts`,
  `no_gate`, `no_imitation`, or `fast_clear_no_restarts`), or the control `no_search`. `NETWORK` is 0 or 1 (the
  appendix also uses `none`, `nn0`, `lo0`, and `lo1`), and `SEED` is the learner seed (0 to 9). Learner seed s
  uses search seed s mod 3 on development levels and s mod 5 on held-out levels.
- **Test:** `STICKY` and `EPISODES` set the noise rates and the episode count. `MARK=20` tests the policy saved
  at 20 M frames. For the zero-shot control, run `uv run --extra rl python tools/pretrained_only.py LEVEL NETWORK`
  and then `MARK=0 STICKY=0.25 scripts/test.sh results/train/LEVEL/pretrained_only/net<NETWORK>-s0`. The tool
  needs the pretrained network and the run `results/train/LEVEL/ours/net0-s0`, as it copies test settings from there.

Outputs go to `results/`: `search/<level>/s<seed>/`, `search_plain/<level>/s<seed>/`, `pretrain/<network>/`,
`train/<level>/<arm>/<run>/`, and `test/<level>/<arm>/<run>/`. The search and the noise test are exactly
reproducible. PPO runs are not bitwise reproducible across devices or torch builds.

A small run of every stage takes about 20 minutes on 8 cores and writes to `minimal/`. It needs the start
states of 1-2 and 2-1, which only get built with `--tas-movie` (see Setup):

```
export SML_RESULTS=$PWD/minimal SEARCH_WORKERS=8 SNAP=10M
for L in 1-2 2-1 4-1; do SEARCH_FRAMES=10000000 scripts/search.sh $L 0; done
SEARCH_FRAMES=2000000 scripts/search_plain.sh 1-2 0
PRETRAIN_DEVICE=cpu scripts/pretrain.sh no1-2 0 --total-frames 100000
scripts/train.sh ours 1-2 0 0 --total-frames 100000
EPISODES=3 STICKY=0.25 scripts/test.sh minimal/train/1-2/ours/net0-s0
```

## Reproducing the tables, figures, and website

The analysis reads `results/`. The paper's stored results are attached to
[release v1.0](https://github.com/sebseager/search2speedrun/releases/tag/v1.0) as two archives:

- `results-analysis.tar.xz`: logs, configurations, test episodes, and search outputs. The tables and figures
  need only this archive.
- `results-policies.tar.part-*`: the final policy of every run and the pretrained networks. The website's clips
  and new tests need them.

Unpack them in the repository root, then run the analysis:

```
tar -xf results-analysis.tar.xz
cat results-policies.tar.part-* | tar -xf -
bash analysis/run_all.sh
```

`run_all.sh` rebuilds the derived tables (`analysis/tables/`), the paper's tables and figures (`paper/tables/`
and `paper/figures/`), and the paper (`paper/main.pdf`). The paper's text takes its numbers from
`paper/tables/numbers*.tex`. Building the paper needs a TeX distribution with `latexmk`, and
`PAPER=0 bash analysis/run_all.sh` skips that step. To rebuild the website, run
`uv run --no-project python site/build.py` (see `site/README.md`).

## Tests

```
uv run --extra rl --extra dev pytest
```

The full suite takes about 15 minutes. Tests that need the ROM, the start states, or a stored policy are
skipped when those are absent.

## License

The code is released under the MIT License (see `LICENSE`). The LaTeX style files in `paper/` (`icml2025.sty`,
`icml2025.bst`, `algorithm.sty`, `algorithmic.sty`, and `fancyhdr.sty`) are third-party files under their own
terms. *Super Mario Land* is the property of Nintendo, and the ROM is not distributed here.
