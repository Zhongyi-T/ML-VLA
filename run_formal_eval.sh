#!/usr/bin/env bash
set -euo pipefail

source /workspace/ml-vla-work/env.sh
ORIG_PATH="$PATH"

EVAL_DIR="$VLA_WORK/runs/formal_eval_b"
mkdir -p "$EVAL_DIR/videos"
LOG="$EVAL_DIR/formal_eval.log"
exec > >(tee -a "$LOG") 2>&1

INIT_STATES="$EVAL_DIR/eval_init_states.json"
BASE_CKPT="$CKPT"
FINAL_CKPT="$VLA_WORK/runs/finetune_action_head/checkpoints/final_pytorch_model.pt"
MODEL_SEED=42
PORT=10093

echo "===== [1/4] Freeze formal evaluation initial states (episodes 1-10, excluding dev ep 0) ====="
if [ ! -f "$INIT_STATES" ]; then
  python3 - "$INIT_STATES" "$SIMPLER_REPO" "$MODEL_SEED" <<'PY'
import json, sys
from pathlib import Path

out_path = Path(sys.argv[1])
simpler_repo = Path(sys.argv[2])
model_seed = int(sys.argv[3])

manifest = {
    "protocol": "B-class formal evaluation (2 models x 2 tasks x 10 episodes = 40 episodes)",
    "isolation_note": "Dev sanity check used episode 0 only; formal evaluation uses pre-frozen episodes 1-10.",
    "simpler_env_commit": "eddb5690749a1e34267807c0f7b5eede323918d7",
    "maniskill2_commit": "ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682",
    "starvla_commit": "3422b9f2387b6f682cf02802904a77b23ab13afd",
    "model_seed": model_seed,
    "control_mode": "arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos",
    "control_freq": 5,
    "sim_freq": 500,
    "max_episode_steps": 120,
    "policy_setup": "widowx_bridge",
    "unnorm_key": "oxe_bridge",
    "action_scale": 1.0,
    "tasks": [
        {
            "task_id": "T1",
            "simpler_task": "widowx_spoon_on_towel",
            "env_name": "PutSpoonOnTableClothInScene-v0",
            "robot": "widowx",
            "scene_name": "bridge_table_1_v1",
            "rgb_overlay_path": str(simpler_repo / "ManiSkill2_real2sim/data/real_inpainting/bridge_real_eval_1.png"),
            "robot_init_x": 0.147,
            "robot_init_y": 0.028,
            "robot_init_quat": [0.0, 0.0, 0.0, 1.0],
            "episodes": [{"episode_id": ep, "env_seed": 1000 + ep} for ep in range(1, 11)],
        },
        {
            "task_id": "T2",
            "simpler_task": "widowx_put_eggplant_in_basket",
            "env_name": "PutEggplantInBasketScene-v0",
            "robot": "widowx_sink_camera_setup",
            "scene_name": "bridge_table_1_v2",
            "rgb_overlay_path": str(simpler_repo / "ManiSkill2_real2sim/data/real_inpainting/bridge_sink.png"),
            "robot_init_x": 0.127,
            "robot_init_y": 0.06,
            "robot_init_quat": [0.0, 0.0, 0.0, 1.0],
            "episodes": [{"episode_id": ep, "env_seed": 2000 + ep} for ep in range(1, 11)],
        },
    ],
}
out_path.write_text(json.dumps(manifest, indent=2) + "\n")
print("Frozen init states saved ->", out_path)
PY
else
  echo "Using existing frozen init states: $INIT_STATES"
fi

echo "===== [2/4] Write seeded policy server & formal evaluate.py ====="
cat > "$VLA_WORK/scripts/serve_seeded_policy.py" <<'PY'
import argparse
import logging
import random
import numpy as np
import torch

from deployment.model_server.policy_wrapper import PolicyServerWrapper
from deployment.model_server.tools.websocket_policy_server import WebsocketPolicyServer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--port", type=int, default=10093)
    parser.add_argument("--model_seed", type=int, default=42)
    parser.add_argument("--use_bf16", action="store_true")
    parser.add_argument("--idle_timeout", type=int, default=3600)
    args = parser.parse_args()

    random.seed(args.model_seed)
    np.random.seed(args.model_seed)
    torch.manual_seed(args.model_seed)
    torch.cuda.manual_seed_all(args.model_seed)

    logging.basicConfig(level=logging.INFO, force=True)
    logging.info("Seeded policy server: model_seed=%d, ckpt=%s, use_bf16=%s",
                 args.model_seed, args.ckpt_path, args.use_bf16)

    wrapper = PolicyServerWrapper(
        ckpt_path=args.ckpt_path,
        device="cuda",
        use_bf16=args.use_bf16,
    )
    server = WebsocketPolicyServer(
        policy=wrapper,
        host="0.0.0.0",
        port=args.port,
        idle_timeout=args.idle_timeout,
        metadata=wrapper.metadata,
    )
    logging.info("Server ready on port %d | metadata=%s", args.port, wrapper.metadata)
    server.serve_forever()


if __name__ == "__main__":
    main()
PY

cat > "$VLA_WORK/scripts/evaluate.py" <<'PY'
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
from simpler_env.utils.env.env_builder import build_maniskill2_env
from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict
from simpler_env.utils.visualization import write_video
from examples.SimplerEnv.eval_files.model2simpler_interface import ModelClient


def run_single_episode(model, task_cfg, ep_cfg, protocol, video_dir: Path, model_label: str):
    ep_id = int(ep_cfg["episode_id"])
    env_seed = int(ep_cfg["env_seed"])
    env = None
    images = []
    success = False
    control_steps = 0
    exc_msg = ""
    video_rel = ""

    try:
        env = build_maniskill2_env(
            task_cfg["env_name"],
            obs_mode="rgbd",
            robot=task_cfg["robot"],
            sim_freq=int(protocol["sim_freq"]),
            control_mode=protocol["control_mode"],
            control_freq=int(protocol["control_freq"]),
            max_episode_steps=int(protocol["max_episode_steps"]),
            scene_name=task_cfg["scene_name"],
            camera_cfgs={"add_segmentation": True},
            rgb_overlay_path=task_cfg["rgb_overlay_path"],
        )
        env_reset_options = {
            "robot_init_options": {
                "init_xy": np.array([task_cfg["robot_init_x"], task_cfg["robot_init_y"]]),
                "init_rot_quat": np.array(task_cfg["robot_init_quat"]),
            },
            "obj_init_options": {
                "episode_id": ep_id,
            },
        }
        obs, _ = env.reset(seed=env_seed, options=env_reset_options)
        task_description = env.get_language_instruction()
        is_final_subtask = env.is_final_subtask()

        image = get_image_from_maniskill2_obs_dict(env, obs, camera_name=None)
        images.append(image)
        model.reset(task_description)

        predicted_terminated = False
        truncated = False
        last_info = {}

        while not (predicted_terminated or truncated):
            _, action = model.step(image, task_description)
            predicted_terminated = bool(action["terminate_episode"][0] > 0)
            if predicted_terminated and not is_final_subtask:
                predicted_terminated = False
                env.advance_to_next_subtask()

            obs, reward, done, truncated, info = env.step(
                np.concatenate([action["world_vector"], action["rot_axangle"], action["gripper"]])
            )
            last_info = info if isinstance(info, dict) else {}
            # Use SimplerEnv native success flag explicitly (not done/truncated alone)
            success = bool(last_info.get("success", False))
            control_steps += 1

            new_desc = env.get_language_instruction()
            if new_desc != task_description:
                task_description = new_desc
            is_final_subtask = env.is_final_subtask()

            image = get_image_from_maniskill2_obs_dict(env, obs, camera_name=None)
            images.append(image)

        status_tag = "success" if success else "fail"
        vname = f"{model_label}_{task_cfg['task_id']}_ep{ep_id:02d}_{status_tag}.mp4"
        vpath = video_dir / vname
        write_video(str(vpath), images, fps=int(protocol["control_freq"]))
        video_rel = f"videos/{vname}"

    except Exception as e:
        success = False
        exc_msg = f"{type(e).__name__}: {e}"
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass

    return {
        "model": model_label,
        "task_id": task_cfg["task_id"],
        "simpler_task": task_cfg["simpler_task"],
        "env_name": task_cfg["env_name"],
        "episode_id": ep_id,
        "env_seed": env_seed,
        "model_seed": int(protocol["model_seed"]),
        "success": int(bool(success)),
        "control_steps": control_steps,
        "max_episode_steps": int(protocol["max_episode_steps"]),
        "control_freq": int(protocol["control_freq"]),
        "exception": exc_msg,
        "video_file": video_rel,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-label", type=str, required=True, choices=["Base", "Final"])
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--init-states", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10093)
    args = parser.parse_args()

    protocol = json.loads(args.init_states.read_text())
    out_dir = args.output_dir
    video_dir = out_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"episodes_{args.model_label}.csv"

    fieldnames = [
        "model", "task_id", "simpler_task", "env_name", "episode_id",
        "env_seed", "model_seed", "success", "control_steps",
        "max_episode_steps", "control_freq", "exception", "video_file",
    ]

    done_keys = set()
    rows = []
    if out_csv.exists():
        with out_csv.open("r", newline="") as f:
            for r in csv.DictReader(f):
                rows.append(r)
                done_keys.add((r["task_id"], int(r["episode_id"])))
        print(f"[{args.model_label}] Found {len(rows)} completed episodes in {out_csv}, resuming...", flush=True)

    model = ModelClient(
        policy_ckpt_path=args.checkpoint,
        policy_setup=protocol["policy_setup"],
        unnorm_key=protocol["unnorm_key"],
        host=args.host,
        port=args.port,
        action_scale=float(protocol["action_scale"]),
    )

    for task_cfg in protocol["tasks"]:
        for ep_cfg in task_cfg["episodes"]:
            key = (task_cfg["task_id"], int(ep_cfg["episode_id"]))
            if key in done_keys:
                continue
            t0 = time.time()
            rec = run_single_episode(model, task_cfg, ep_cfg, protocol, video_dir, args.model_label)
            rows.append(rec)
            with out_csv.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(rows)
            print(
                f"[{args.model_label}] {rec['task_id']} ep{rec['episode_id']:02d} (seed={rec['env_seed']}) | "
                f"success={bool(rec['success'])} | steps={rec['control_steps']} | "
                f"time={time.time()-t0:.1f}s | exc={rec['exception'] or 'None'}",
                flush=True,
            )

    print(f"[{args.model_label}] Completed {len(rows)} episodes -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
PY

run_model_eval() {
  local LABEL="$1"
  local CKPT_PATH="$2"
  local CSV_FILE="$EVAL_DIR/episodes_${LABEL}.csv"

  if [ -f "$CSV_FILE" ] && [ "$(wc -l < "$CSV_FILE")" -ge 21 ]; then
    echo ">>> [$LABEL] Already completed 20 episodes in $CSV_FILE, skipping."
    return 0
  fi

  echo "===== [3/4] Independent-process formal eval for $LABEL ====="
  export PATH="/workspace/mamba/envs/mlvla_star/bin:$ORIG_PATH"
  local BF16_FLAG
  BF16_FLAG=$(python -c "import torch; print('--use_bf16' if torch.cuda.is_bf16_supported() else '')")
  cd "$STAR_REPO"
  CUDA_VISIBLE_DEVICES=0 python "$VLA_WORK/scripts/serve_seeded_policy.py" \
    --ckpt_path "$CKPT_PATH" --port "$PORT" --model_seed "$MODEL_SEED" $BF16_FLAG \
    > "$EVAL_DIR/server_${LABEL}.log" 2>&1 &
  local SERVER_PID=$!
  trap 'kill $SERVER_PID 2>/dev/null || true' RETURN

  python - "$SERVER_PID" "$PORT" <<'PY'
import os, socket, sys, time
pid, port = int(sys.argv[1]), int(sys.argv[2])
for i in range(180):
    os.kill(pid, 0)
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            print(f"Policy server ready on port {port} ({i*2}s)", flush=True)
            sys.exit(0)
    except OSError:
        time.sleep(2)
raise TimeoutError("Policy server timeout")
PY

  export PATH="/workspace/mamba/envs/mlvla_sim/bin:$ORIG_PATH"
  export DISPLAY=""
  export XLA_PYTHON_CLIENT_PREALLOCATE=false
  cd "$STAR_REPO"
  python "$VLA_WORK/scripts/evaluate.py" \
    --model-label "$LABEL" \
    --checkpoint "$CKPT_PATH" \
    --init-states "$INIT_STATES" \
    --output-dir "$EVAL_DIR" \
    --host 127.0.0.1 --port "$PORT"

  kill "$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  trap - RETURN
  sleep 3
}

run_model_eval "Base" "$BASE_CKPT"
run_model_eval "Final" "$FINAL_CKPT"

echo "===== [4/4] Aggregate episodes.csv & results.csv ====="
python3 - "$EVAL_DIR" <<'PY'
import csv, json, sys
from pathlib import Path

eval_dir = Path(sys.argv[1])
all_rows = []
for label in ["Base", "Final"]:
    with (eval_dir / f"episodes_{label}.csv").open("r", newline="") as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == 20, f"Expected 20 rows for {label}, got {len(rows)}"
        all_rows.extend(rows)

fieldnames = list(all_rows[0].keys())
with (eval_dir / "episodes.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(all_rows)

stats = {}
for label in ["Base", "Final"]:
    sub = [r for r in all_rows if r["model"] == label]
    t1 = [int(r["success"]) for r in sub if r["task_id"] == "T1"]
    t2 = [int(r["success"]) for r in sub if r["task_id"] == "T2"]
    t1_ok, t1_n = sum(t1), len(t1)
    t2_ok, t2_n = sum(t2), len(t2)
    t1_rate = 100.0 * t1_ok / t1_n
    t2_rate = 100.0 * t2_ok / t2_n
    b_score = (t1_rate + t2_rate) / 2.0
    stats[label] = {
        "model": label,
        "trained_module": "None (pretrained Base)" if label == "Base" else "action_model (DiT-B, qwen_vl_interface frozen)",
        "T1_success": t1_ok, "T1_episodes": t1_n, "T1_rate_pct": round(t1_rate, 1),
        "T2_success": t2_ok, "T2_episodes": t2_n, "T2_rate_pct": round(t2_rate, 1),
        "B_SimplerScore_pct": round(b_score, 1),
    }

res_fields = ["model", "trained_module", "T1_success", "T1_episodes", "T1_rate_pct",
              "T2_success", "T2_episodes", "T2_rate_pct", "B_SimplerScore_pct"]
with (eval_dir / "results.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=res_fields)
    w.writeheader()
    w.writerow(stats["Base"])
    w.writerow(stats["Final"])

delta_t1 = round(stats["Final"]["T1_rate_pct"] - stats["Base"]["T1_rate_pct"], 1)
delta_t2 = round(stats["Final"]["T2_rate_pct"] - stats["Base"]["T2_rate_pct"], 1)
delta_b = round(stats["Final"]["B_SimplerScore_pct"] - stats["Base"]["B_SimplerScore_pct"], 1)

summary = {
    "Base": stats["Base"],
    "Final": stats["Final"],
    "Delta_Final_minus_Base_pp": {"T1_pp": delta_t1, "T2_pp": delta_t2, "B_SimplerScore_pp": delta_b},
}
(eval_dir / "results_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("\n================ B-CLASS FORMAL RESULTS (40 EPISODES) ================")
print(f"Base  | T1: {stats['Base']['T1_success']}/10 ({stats['Base']['T1_rate_pct']}%) | "
      f"T2: {stats['Base']['T2_success']}/10 ({stats['Base']['T2_rate_pct']}%) | "
      f"B-SimplerScore: {stats['Base']['B_SimplerScore_pct']}%")
print(f"Final | T1: {stats['Final']['T1_success']}/10 ({stats['Final']['T1_rate_pct']}%) | "
      f"T2: {stats['Final']['T2_success']}/10 ({stats['Final']['T2_rate_pct']}%) | "
      f"B-SimplerScore: {stats['Final']['B_SimplerScore_pct']}%")
print(f"Delta (Final - Base) | T1: {delta_t1:+.1f} pp | T2: {delta_t2:+.1f} pp | B-SimplerScore: {delta_b:+.1f} pp")
print("======================================================================")
PY

echo "========== FORMAL EVAL 40 EPISODES ALL OK =========="
