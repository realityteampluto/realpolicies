#!/usr/bin/env bash
# Evaluate a Modal training checkpoint on this Mac against the public tasks, then render videos.
#
#   scripts/local_eval.sh RUN STEP [SEEDS] [MAX_STEPS]
#   scripts/local_eval.sh smolvla-base-v1 005000            # 2 tasks x seeds 0-3, full 1,200 steps
#   scripts/local_eval.sh smolvla-base-v1 005000 0 300      # quick look: seed 0, 300 steps
#
# Needs: .venv (lerobot 0.7.0), the participant bundle (RC_BUNDLE) for the engine and runner, modal CLI.
# Results land in local_evals/<RUN>-<STEP>/ (git-ignored): results.json, table.txt, journals/, videos/.
set -euo pipefail
RUN=${1:?run name}; STEP=${2:?checkpoint step, e.g. 005000}; SEEDS=${3:-0-3}; MAX_STEPS=${4:-0}
REPO=$(cd "$(dirname "$0")/.." && pwd)
BUNDLE=${RC_BUNDLE:-$HOME/Downloads/reality-check-practice}
PY="$REPO/.venv/bin/python"
WEIGHTS="$REPO/weights/$RUN-$STEP"
OUT="$REPO/local_evals/$RUN-$STEP"
ENGINE=http://127.0.0.1:8090; POLICY_PORT=${RC_POLICY_PORT:-8080}
mkdir -p "$OUT/journals" "$OUT/videos"

# 1. checkpoint -> offline snapshot with a local SmolVLM2 path
if [ ! -f "$WEIGHTS/policy/model.safetensors" ]; then
  TMP=$(mktemp -d)
  echo "== downloading runs/$RUN/checkpoints/$STEP from Modal"
  modal volume get rc-experiments "runs/$RUN/checkpoints/$STEP/pretrained_model" "$TMP"
  SRC=$(dirname "$(find "$TMP" -name config.json -maxdepth 3 | head -1)")
  "$PY" "$REPO/scripts/export_checkpoint.py" "$SRC" "$WEIGHTS" --vlm-path "$WEIGHTS/smolvlm2"
  rm -rf "$TMP"
fi

# 2. engine (native macOS MuJoCo); reuse one already on :8090
if ! curl -sf -m 2 $ENGINE/healthz >/dev/null; then
  echo "== starting engine"
  (cd "$BUNDLE/engine" && MUJOCO_GL=cgl nohup .venv/bin/python -m rc_engine > "$OUT/engine.log" 2>&1 &)
  for _ in $(seq 60); do curl -sf -m 2 $ENGINE/healthz >/dev/null && break; sleep 2; done
fi

# 3. policy server with this checkpoint (replaces whatever holds the port)
pkill -f "rc_sdk --manifest" 2>/dev/null || true; sleep 1
echo "== starting SmolVLA policy on :$POLICY_PORT"
(cd "$REPO" && RC_WEIGHTS_DIR="$WEIGHTS" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 RC_POLICY_PORT=$POLICY_PORT \
  PYTHONPATH="$REPO/rc_sdk:$REPO" nohup "$PY" -m rc_sdk --manifest manifest.json \
  --policy policy.smolvla_ft:SmolVLAPolicyFT > "$OUT/policy.log" 2>&1 &)
T0=$(date +%s)
until curl -sf -m 2 http://127.0.0.1:$POLICY_PORT/readyz | grep -q '"ready": *true'; do
  sleep 2
  if [ $(( $(date +%s) - T0 )) -gt 600 ] || ! pgrep -f "rc_sdk --manifest" >/dev/null; then
    echo "policy failed to load:"; tail -40 "$OUT/policy.log"; exit 1; fi
done
echo "   ready after $(( $(date +%s) - T0 )) s"

# 4. judged-settings practice run
echo "== evaluating seeds $SEEDS"
EXTRA=(); [ "$MAX_STEPS" != 0 ] && EXTRA=(--max-steps "$MAX_STEPS")
(cd "$BUNDLE/runner" && .venv/bin/python -m rc_runner.practice --engine $ENGINE \
  --policy http://127.0.0.1:$POLICY_PORT --tasks bolt_to_tray,bolt_and_nut_to_fixture --seeds "$SEEDS" \
  --judged --journal-dir "$OUT/journals" ${EXTRA[@]+"${EXTRA[@]}"} > "$OUT/results.json" 2> "$OUT/table.txt")
grep -v "^warmup" "$OUT/table.txt" | tail -22

# 5. videos (replays the logged actions; the engine is deterministic)
echo "== rendering videos"
for j in "$OUT"/journals/episode-*.jsonl; do
  "$PY" "$REPO/scripts/replay_video.py" "$j" "$OUT/videos/$(basename "$j" .jsonl).mp4" | tail -1
done
echo "done: $OUT"
