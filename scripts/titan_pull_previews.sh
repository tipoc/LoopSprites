#!/usr/bin/env bash
# Run FROM THE LAPTOP: pull only the small previews (+ index, build log) of a titan dataset.
# The dataset itself stays on titan (training runs there; titan's uplink is slow).
# Incremental: only previews not yet downloaded are fetched, so it can be re-run while
# the build is still going.
#
#   bash scripts/titan_pull_previews.sh [name]        # default: mvp
set -euo pipefail
cd "$(dirname "$0")/.."
NAME=${1:-mvp}
DST=data/processed/$NAME/_preview
mkdir -p "$DST"

have=$(ls "$DST" 2>/dev/null | sort)
remote=$(ssh titan "ls LoopSprites/data/processed/$NAME/_preview 2>/dev/null" | sort)
new=$(comm -13 <(echo "$have") <(echo "$remote") | grep -v '^$' || true)
n=$(echo "$new" | grep -c . || true)
echo "== $NAME: $(echo "$remote" | grep -c .) previews on titan, $n new"
if [ "$n" -gt 0 ]; then
  scp -q $(echo "$new" | sed "s|^|titan:LoopSprites/data/processed/$NAME/_preview/|") "$DST/"
fi
scp -q "titan:LoopSprites/data/processed/$NAME/index.json" "data/processed/$NAME/" 2>/dev/null || true
scp -q "titan:LoopSprites/logs/$NAME/build.log" "data/processed/$NAME/" 2>/dev/null || true
tail -2 "data/processed/$NAME/build.log" 2>/dev/null || true
echo "== previews in $DST"
