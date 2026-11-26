#!/usr/bin/env bash
# Run FROM THE LAPTOP (Git Bash): sync code + Mixamo clips to titan, then start the
# dataset build there detached (survives ssh disconnect). Re-running resumes.
#
#   bash scripts/titan_dataset.sh                 # MVP: 30 chars
#   bash scripts/titan_dataset.sh --name v1 --n-chars 100 --jobs 12
#
# Progress:  ssh titan tail -f LoopSprites/logs/<name>/build.log
set -euo pipefail
cd "$(dirname "$0")/.."

NAME=mvp
for ((i = 1; i <= $#; i++)); do [[ "${!i}" == "--name" ]] && { j=$((i + 1)); NAME="${!j}"; }; done
BLENDER='~/tools/blender-5.1.1-linux-x64/blender'

echo "== sync code -> titan:~/LoopSprites"
ssh titan 'mkdir -p ~/LoopSprites/data/raw/mixamo ~/LoopSprites/logs'
scp -q -r blender src scripts pyproject.toml uv.lock .python-version titan:LoopSprites/
scp -q data/raw/mixamo/*.fbx titan:LoopSprites/data/raw/mixamo/

echo "== uv sync + launch '$NAME'"
ssh titan "bash -lc '
  export PATH=\$HOME/.local/bin:\$PATH
  cd ~/LoopSprites && find scripts -name \"*.sh\" -exec sed -i \"s/\r\$//\" {} + &&
  uv sync -q &&
  mkdir -p logs/$NAME &&
  PID=logs/$NAME/build.pid
  if [ -f \$PID ] && kill -0 \$(cat \$PID) 2>/dev/null; then
    echo \"build $NAME already running (pid \$(cat \$PID)) — not starting another\"; exit 0; fi
  setsid nohup uv run python -m loopsprites.build_dataset --name $NAME --blender $BLENDER $* \
    > logs/$NAME/build.log 2>&1 < /dev/null &
  echo \$! > \$PID
  sleep 5; tail -3 logs/$NAME/build.log
'"
echo "== started. Follow with:  ssh titan tail -f LoopSprites/logs/$NAME/build.log"
