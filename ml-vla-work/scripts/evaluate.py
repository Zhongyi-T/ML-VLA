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
