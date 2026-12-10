#!/usr/bin/env bash
set -euo pipefail

source /workspace/ml-vla-work/env.sh
ORIG_PATH="$PATH"
LOG="/workspace/ml-vla-work/setup_part3.log"
exec > >(tee "$LOG") 2>&1

echo "===== [1/2] Install ffmpeg into mlvla_sim ====="
/workspace/bin/micromamba install -y -r /workspace/mamba -n mlvla_sim --override-channels -c conda-forge ffmpeg
/workspace/mamba/envs/mlvla_sim/bin/ffmpeg -version | head -n 1

echo "===== [2/2] Run Base T1 & T2 Dev Episodes (with video) ====="
export PATH="/workspace/mamba/envs/mlvla_star/bin:$ORIG_PATH"
BF16_FLAG=$(python -c "import torch; print('--use_bf16' if torch.cuda.is_bf16_supported() else '')")
cd "$STAR_REPO"
CUDA_VISIBLE_DEVICES=0 python deployment/model_server/server_policy.py \
  --ckpt_path "$CKPT" --port 10093 $BF16_FLAG \
  > "$BASE_RUN/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

python - "$SERVER_PID" <<'PY'
import os, socket, sys, time
pid = int(sys.argv[1])
for i in range(180):
    os.kill(pid, 0)
    try:
        with socket.create_connection(("127.0.0.1", 10093), timeout=1):
            print(f"Policy server ready ({i*2}s)", flush=True)
            sys.exit(0)
    except OSError:
        time.sleep(2)
raise TimeoutError("Server timeout")
PY

export PATH="/workspace/mamba/envs/mlvla_sim/bin:$ORIG_PATH"
export DISPLAY=""
export XLA_PYTHON_CLIENT_PREALLOCATE=false
DEV_RUN="$BASE_RUN/dev-$(date +%Y%m%d-%H%M%S)"
for TASK in T1 T2; do
  if [ "$TASK" = T1 ]; then
    ENV_NAME=PutSpoonOnTableClothInScene-v0
    ROBOT=widowx
    SCENE=bridge_table_1_v1
    OVERLAY=bridge_real_eval_1.png
    ROBOT_X=0.147
    ROBOT_Y=0.028
  else
    ENV_NAME=PutEggplantInBasketScene-v0
    ROBOT=widowx_sink_camera_setup
    SCENE=bridge_table_1_v2
    OVERLAY=bridge_sink.png
    ROBOT_X=0.127
    ROBOT_Y=0.06
  fi
  mkdir -p "$DEV_RUN/$TASK"
  echo "--- Running Dev $TASK ---"
  python "$VLA_WORK/scripts/eval_dev.py" \
    --host 127.0.0.1 --port 10093 --ckpt-path "$CKPT" \
    --policy-setup widowx_bridge --robot "$ROBOT" \
    --env-name "$ENV_NAME" --scene-name "$SCENE" \
    --rgb-overlay-path "$SIMPLER_REPO/ManiSkill2_real2sim/data/real_inpainting/$OVERLAY" \
    --control-freq 5 --sim-freq 500 --max-episode-steps 120 \
    --robot-init-x-range "$ROBOT_X" "$ROBOT_X" 1 \
    --robot-init-y-range "$ROBOT_Y" "$ROBOT_Y" 1 \
    --robot-init-rot-quat-center 0 0 0 1 \
    --robot-init-rot-rpy-range 0 0 1 0 0 1 0 0 1 \
    --obj-variation-mode episode --obj-episode-range 0 1 \
    --logging-dir "$DEV_RUN/$TASK" \
    2>&1 | tee "$DEV_RUN/$TASK/eval.log"
done

echo "===== Dev outputs ====="
find "$DEV_RUN" -maxdepth 4 \( -name "summary.json" -o -name "*.mp4" \)
cat "$DEV_RUN/T1/summary.json" "$DEV_RUN/T2/summary.json"
echo "========== PART 3 ALL OK =========="
