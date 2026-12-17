"""Control: test a pretrained network on a level with no training there (the paper's zero-shot check).

Writes results/train/<level>/pretrained_only/net<k>-s0/ckpt_0M.pt: the weights of the pretrained network that a
phase 2 run on the level starts from (pfast-no<level>-s<k> on a development level, pfast-all-s<k> otherwise),
with the test settings of a run of ours on the level (frame skip, frame cap). It therefore needs
results/pretrain/pfast-<fold>-s<k>/ckpt.pt and results/train/<level>/ours/net0-s0/config.json. Then
    MARK=0 STICKY=0.25 scripts/test.sh results/train/<level>/pretrained_only/net<k>-s0
tests it like any policy and writes results/test/<level>/pretrained_only/net<k>-s0@0M/.

Usage: uv run --extra rl python tools/pretrained_only.py LEVEL NETWORK   (NETWORK is 0 or 1)
"""
import json
import os
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("SML_RESULTS", REPO / "results"))
DEVELOPMENT = ("1-1", "1-2", "2-1", "3-1", "4-1")


def main(argv=None) -> int:
    args = argv or sys.argv[1:]
    if len(args) != 2:
        sys.exit("usage: uv run --extra rl python tools/pretrained_only.py LEVEL NETWORK   (NETWORK is 0 or 1)")
    level, k = args
    fold = f"no{level}" if level in DEVELOPMENT else "all"
    net = RESULTS / "pretrain" / f"pfast-{fold}-s{k}" / "ckpt.pt"
    template = RESULTS / "train" / level / "ours" / "net0-s0" / "config.json"
    for f in (net, template):
        if not f.exists():
            sys.exit(f"missing {f}")
    out = RESULTS / "train" / level / "pretrained_only" / f"net{k}-s0"
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(template.read_text())
    ck = torch.load(net, map_location="cpu", weights_only=True)
    torch.save({"model": ck["model"], "config": cfg, "frames": 0}, out / "ckpt_0M.pt")
    print(out / "ckpt_0M.pt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
