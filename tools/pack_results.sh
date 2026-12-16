#!/bin/bash
# Pack results/ into the two archives that are published with the repository (they are not in git).
#   bash tools/pack_results.sh [out_dir]      default out_dir: dist/
# results-analysis.tar.xz   everything the analysis and the website read: logs, configs, test episodes, search
#                           outputs. No network weights.
# results-policies.tar.part-*  the final policy of every run and the pretrained networks (ckpt.pt), for the
#                           website's clips and for new tests, in parts of at most 1.9 GB (a GitHub release
#                           asset must be under 2 GB). The checkpoints saved during training are left out.
# Unpack in the repository root; both unpack into results/:
#   tar -xf results-analysis.tar.xz
#   cat results-policies.tar.part-* | tar -xf -
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-dist}
[ -d results ] || { echo "no results/ folder here" >&2; exit 1; }
mkdir -p "$out"
own="--owner=0 --group=0 --numeric-owner"   # the archives do not record the local user
find results -type f ! -name '*.pt' | LC_ALL=C sort > "$out/analysis.list"
find results -type f -name 'ckpt.pt' | LC_ALL=C sort > "$out/policies.list"
tar $own -cf - -T "$out/analysis.list" | xz -T0 -6 > "$out/results-analysis.tar.xz"
rm -f "$out"/results-policies.tar.part-*
tar $own -cf - -T "$out/policies.list" | split -b 1900M - "$out/results-policies.tar.part-"
( cd "$out" && sha1sum results-analysis.tar.xz results-policies.tar.part-* > SHA1SUMS )
echo "$(wc -l < "$out/analysis.list") files in results-analysis.tar.xz, $(wc -l < "$out/policies.list") in results-policies.tar"
ls -lh "$out"/results-analysis.tar.xz "$out"/results-policies.tar.part-*
rm -f "$out/analysis.list" "$out/policies.list"
