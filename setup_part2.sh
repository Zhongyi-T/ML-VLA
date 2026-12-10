#!/usr/bin/env bash
set -euo pipefail

grep -q 'VK_ICD_FILENAMES="/workspace/ml-vla-work/nvidia_icd.json"' /workspace/ml-vla-work/env.sh || \
  echo 'export VK_ICD_FILENAMES="/workspace/ml-vla-work/nvidia_icd.json"' >> /workspace/ml-vla-work/env.sh

source /workspace/ml-vla-work/env.sh
ORIG_PATH="$PATH"
LOG="/workspace/ml-vla-work/setup_part2.log"
exec > >(tee "$LOG") 2>&1

echo "===== [1/5] Save SimplerEnv freeze ====="
export PATH="/workspace/mamba/envs/mlvla_sim/bin:$ORIG_PATH"
python -m pip freeze > "$VLA_WORK/runs/sim-env.freeze.txt"

echo "===== [2/5] Create & install mlvla_star ====="
if [ ! -x /workspace/mamba/envs/mlvla_star/bin/python ]; then
  /workspace/bin/micromamba create -y -r /workspace/mamba -n mlvla_star --override-channels -c conda-forge python=3.10 pip
fi
export PATH="/workspace/mamba/envs/mlvla_star/bin:$ORIG_PATH"
python --version
if ! python -c "import torch; assert torch.__version__.startswith('2.6.0')" 2>/dev/null; then
  python -m pip install --upgrade pip 'setuptools<81'
  python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
fi
cd "$STAR_REPO"
python -m pip install -r requirements.txt
python -m pip install 'huggingface_hub>=0.34,<1.0' msgpack 'opencv-python==4.10.0.84'
python -m pip install -e .
python -m pip freeze > "$VLA_WORK/runs/star-env.freeze.txt"

echo "===== [3/5] Download Base VLA & Qwen3-VL-4B + SHA256 ====="
python - <<'PY'
import json, os, hashlib
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(os.environ['VLA_WORK'])
items = [
    ('StarVLA/Qwen3VL-GR00T-Bridge-RT-1',
     '8ddb8116d5bd2953931619cfa9d60f278aeebceb',
     root/'models/Qwen3VL-GR00T-Bridge-RT-1',
     ['checkpoints/steps_20000_pytorch_model.pt', 'config.yaml',
      'config.json', 'dataset_statistics.json', 'README.md']),
    ('Qwen/Qwen3-VL-4B-Instruct',
     'ebb281ec70b05090aa6165b016eac8ec08e71b17',
     root/'models/Qwen3-VL-4B-Instruct', None),
]
for repo, revision, folder, allow in items:
    print(f'Downloading {repo} @ {revision} ...', flush=True)
    snapshot_download(repo_id=repo, revision=revision,
                      local_dir=str(folder), allow_patterns=allow)
    (folder/'download_manifest.json').write_text(json.dumps(
        {'repo_id': repo, 'revision': revision}, indent=2))

p = Path(os.environ['MODEL_DIR'])/'checkpoints/steps_20000_pytorch_model.pt'
h = hashlib.sha256()
with p.open('rb') as f:
    for block in iter(lambda: f.read(8*1024*1024), b''):
        h.update(block)
expected = '769d6c400d582a86ae8df8b0b445240ab679dbe77eeb72a4db71e43cd129c7c3'
assert h.hexdigest() == expected, f'SHA256 mismatch: {h.hexdigest()}'
print('Checkpoint SHA256 OK:', h.hexdigest(), flush=True)
PY

echo "===== [4/5] Prepare Base runtime config & strict load test ====="
python - <<'PY'
import os, shutil, torch
import numpy as np
from pathlib import Path
from PIL import Image
from omegaconf import OmegaConf
from deployment.model_server.policy_wrapper import PolicyServerWrapper

src = Path(os.environ['MODEL_DIR'])
run = Path(os.environ['BASE_RUN'])
(run/'checkpoints').mkdir(parents=True, exist_ok=True)
cfg = OmegaConf.load(src/'config.yaml')
cfg.framework.qwenvl.base_vlm = os.environ['BASE_VLM_DIR']
cfg.framework.qwenvl.attn_implementation = 'sdpa'
OmegaConf.save(cfg, run/'config.yaml')
shutil.copy2(src/'dataset_statistics.json', run/'dataset_statistics.json')
name = 'steps_20000_pytorch_model.pt'
dst = run/'checkpoints'/name
if not dst.exists():
    dst.symlink_to((src/'checkpoints'/name).resolve())

bf16_ok = torch.cuda.is_bf16_supported()
print('GPU:', torch.cuda.get_device_name(0), 'bf16_supported:', bf16_ok, flush=True)
policy = PolicyServerWrapper(os.environ['CKPT'], device='cuda', use_bf16=bf16_ok)
result = policy.predict_action(
    examples=[{'image': [Image.new('RGB', (224, 224))],
               'lang': 'put spoon on towel'}],
    unnorm_key='oxe_bridge')
a = np.asarray(result['actions'])
assert a.shape == (1, 16, 7), a.shape
assert np.isfinite(a).all(), 'Action contains NaN/Inf'
print('STRICT LOAD + ACTION SHAPE OK:', a.shape,
      'peak_vram_gb:', round(torch.cuda.max_memory_allocated()/1e9, 2), flush=True)
PY

echo "===== [5/5] Run Base T1 & T2 Dev Episodes (episode 0) ====="
cat > "$VLA_WORK/scripts/eval_dev.py" <<'PY'
import json
from pathlib import Path
import numpy as np
from simpler_env.evaluation.maniskill2_evaluator import maniskill2_evaluator
from examples.SimplerEnv.eval_files.custom_argparse import get_args
from examples.SimplerEnv.eval_files.model2simpler_interface import ModelClient
args = get_args()
model = ModelClient(policy_ckpt_path=args.ckpt_path,
                    policy_setup=args.policy_setup, host=args.host,
                    port=args.port, action_scale=args.action_scale)
results = maniskill2_evaluator(model, args)
assert len(results) == args.obj_episode_range[1] - args.obj_episode_range[0]
folder = Path(args.logging_dir)
folder.mkdir(parents=True, exist_ok=True)
record = {'task': args.env_name, 'checkpoint': args.ckpt_path,
          'episode_range': args.obj_episode_range,
          'success': [bool(x) for x in results],
          'success_rate': float(np.mean(results)),
          'purpose': 'development_only'}
(folder/'summary.json').write_text(json.dumps(record, indent=2))
print(record)
PY

BF16_FLAG=$(python -c "import torch; print('--use_bf16' if torch.cuda.is_bf16_supported() else '')")
cd "$STAR_REPO"
CUDA_VISIBLE_DEVICES=0 python deployment/model_server/server_policy.py \
  --ckpt_path "$CKPT" --port 10093 $BF16_FLAG \
  > "$BASE_RUN/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

echo "Waiting for policy server (PID=$SERVER_PID) on port 10093..."
python - "$SERVER_PID" <<'PY'
import os, socket, sys, time
pid = int(sys.argv[1])
for i in range(180):
    try:
        os.kill(pid, 0)
    except OSError:
        raise RuntimeError("Policy server exited early! Check runs/base/server.log")
    try:
        with socket.create_connection(("127.0.0.1", 10093), timeout=1):
            print(f"Policy server ready after {i*2}s!", flush=True)
            sys.exit(0)
    except OSError:
        time.sleep(2)
raise TimeoutError("Policy server did not start within 360s")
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
  echo "--- Running Dev $TASK ($ENV_NAME) ---"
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

echo "========== PART 2 ALL OK (BASE CLOSED-LOOP DONE!) =========="
