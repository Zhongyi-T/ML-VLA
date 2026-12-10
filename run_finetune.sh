#!/usr/bin/env bash
set -euo pipefail

source /workspace/ml-vla-work/env.sh
export PATH="/workspace/mamba/envs/mlvla_star/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0

FT_RUN="$VLA_WORK/runs/finetune_action_head"
mkdir -p "$FT_RUN/checkpoints"
LOG="$FT_RUN/train_log.txt"
exec > >(tee "$LOG") 2>&1

echo "===== [1/3] Build physically isolated Train (900 eps) & Val (100 eps) LeRobot views ====="
python - <<'PY'
import json, os, shutil
from pathlib import Path

root = Path(os.environ['VLA_WORK'])
src_data = Path(os.environ['BRIDGE_DIR']).resolve()
src_meta = src_data / 'meta'

train_ids = set(json.loads((root / 'runs/splits/train_episodes.json').read_text()))
val_ids = set(json.loads((root / 'runs/splits/val_episodes.json').read_text()))
assert train_ids.isdisjoint(val_ids), "Train/Val overlap!"
print(f"Split verified: train={len(train_ids)}, val={len(val_ids)}, overlap=0", flush=True)

all_ep_rows = [json.loads(l) for l in (src_meta / 'episodes.jsonl').read_text().splitlines() if l.strip()]
all_st_rows = []
if (src_meta / 'episodes_stats.jsonl').exists():
    all_st_rows = [json.loads(l) for l in (src_meta / 'episodes_stats.jsonl').read_text().splitlines() if l.strip()]
base_info = json.loads((src_meta / 'info.json').read_text())

vid_subdirs = [p for p in (src_data / 'videos/chunk-000').iterdir() if p.is_dir()]

def build_split_view(target_root: Path, ep_set: set):
    ds = target_root / 'bridge_orig_1.0.0_lerobot'
    if ds.exists():
        shutil.rmtree(ds)
    (ds / 'meta').mkdir(parents=True)
    (ds / 'data/chunk-000').mkdir(parents=True)
    for vd in vid_subdirs:
        (ds / 'videos/chunk-000' / vd.name).mkdir(parents=True)

    for ep in sorted(ep_set):
        pq_src = src_data / f'data/chunk-000/episode_{ep:06d}.parquet'
        assert pq_src.exists(), f'Missing {pq_src}'
        (ds / f'data/chunk-000/episode_{ep:06d}.parquet').symlink_to(pq_src)
        for vd in vid_subdirs:
            mp4_src = vd / f'episode_{ep:06d}.mp4'
            if mp4_src.exists():
                (ds / 'videos/chunk-000' / vd.name / f'episode_{ep:06d}.mp4').symlink_to(mp4_src)

    ep_rows = [r for r in all_ep_rows if int(r['episode_index']) in ep_set]
    ep_rows.sort(key=lambda r: int(r['episode_index']))
    (ds / 'meta/episodes.jsonl').write_text('\n'.join(json.dumps(r) for r in ep_rows) + '\n')

    if all_st_rows:
        st_rows = [r for r in all_st_rows if int(r['episode_index']) in ep_set]
        st_rows.sort(key=lambda r: int(r['episode_index']))
        (ds / 'meta/episodes_stats.jsonl').write_text('\n'.join(json.dumps(r) for r in st_rows) + '\n')

    info = dict(base_info)
    info['total_episodes'] = len(ep_rows)
    info['total_frames'] = sum(int(r['length']) for r in ep_rows)
    info['total_chunks'] = 1
    info['total_videos'] = len(ep_rows)
    (ds / 'meta/info.json').write_text(json.dumps(info, indent=2) + '\n')

    for extra in ['modality.json', 'tasks.jsonl']:
        if (src_meta / extra).exists():
            shutil.copy2(src_meta / extra, ds / 'meta' / extra)
    print(f"Built {ds}: episodes={info['total_episodes']}, frames={info['total_frames']}", flush=True)

build_split_view(root / 'data/OXE_LEROBOT_TRAIN', train_ids)
build_split_view(root / 'data/OXE_LEROBOT_VAL', val_ids)
PY

echo "===== [2/3] Write & run action-head fine-tuning script ====="
cat > "$VLA_WORK/scripts/train_action_head.py" <<'PY'
import copy
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from transformers import get_scheduler

from starVLA.dataloader.lerobot_datasets import collate_fn, get_vla_dataset
from starVLA.model.framework.base_framework import baseframework


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def evaluate_val(model, val_batches, eval_seed: int = 12345) -> float:
    model.qwen_vl_interface.eval()
    model.action_model.eval()
    losses = []
    # Save RNG state so validation never disturbs training randomness
    py_state = random.getstate()
    np_state = np.random.get_state()
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all()

    set_all_seeds(eval_seed)
    with torch.no_grad():
        for batch in val_batches:
            out = model.forward(batch)
            loss_val = float(out["action_loss"].detach().float().item())
            assert math.isfinite(loss_val), f"Non-finite val loss: {loss_val}"
            losses.append(loss_val)

    random.setstate(py_state)
    np.random.set_state(np_state)
    torch.set_rng_state(cpu_state)
    torch.cuda.set_rng_state_all(cuda_state)
    model.action_model.train()
    return float(np.mean(losses))


def main():
    root = Path(os.environ["VLA_WORK"])
    base_ckpt = Path(os.environ["CKPT"])
    out_dir = root / "runs/finetune_action_head"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Pre-committed hyperparameters
    seed = 42
    batch_size = 4
    grad_accum = 4  # effective global batch size = 16
    max_train_steps = 400
    eval_every = 100
    log_every = 20
    val_num_batches = 30  # 30 * 4 = 120 fixed val samples
    lr = 3e-5
    min_lr = 5e-6
    warmup_steps = 40
    weight_decay = 1e-8
    max_grad_norm = 1.0
    repeated_diffusion_steps = 4

    set_all_seeds(seed)
    device = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name(0)} | bf16_supported={torch.cuda.is_bf16_supported()}", flush=True)

    # 1. Build Train dataset first -> computes stats_gr00t.json STRICTLY from 900 train episodes
    train_cfg = OmegaConf.load(root / "runs/data-check.yaml")
    train_cfg.datasets.vla_data.data_mix = "bridge"
    train_cfg.datasets.vla_data.data_root_dir = str(root / "data/OXE_LEROBOT_TRAIN")
    train_cfg.datasets.vla_data.video_backend = "torchvision_av"
    train_cfg.datasets.vla_data.include_state = False

    print("Building TRAIN dataset (900 episodes)...", flush=True)
    train_dataset = get_vla_dataset(data_cfg=train_cfg.datasets.vla_data, mode="train", seed=seed)

    # Copy train-only stats_gr00t.json to VAL directory BEFORE loading VAL -> ZERO val leakage!
    train_stats_cache = root / "data/OXE_LEROBOT_TRAIN/bridge_orig_1.0.0_lerobot/meta/stats_gr00t.json"
    val_stats_cache = root / "data/OXE_LEROBOT_VAL/bridge_orig_1.0.0_lerobot/meta/stats_gr00t.json"
    assert train_stats_cache.exists(), f"Missing train stats cache: {train_stats_cache}"
    shutil.copy2(train_stats_cache, val_stats_cache)

    # Save matched inference dataset_statistics.json for Final (leaves Base untouched!)
    final_stats_path = out_dir / "dataset_statistics.json"
    train_dataset.save_dataset_statistics(final_stats_path)
    stats_json = json.loads(final_stats_path.read_text())
    assert "oxe_bridge" in stats_json, f"Expected oxe_bridge in stats, got {list(stats_json.keys())}"
    print(f"Saved train-only dataset_statistics.json -> {final_stats_path} (keys={list(stats_json.keys())})", flush=True)

    val_cfg = copy.deepcopy(train_cfg)
    val_cfg.datasets.vla_data.data_root_dir = str(root / "data/OXE_LEROBOT_VAL")
    print("Building VAL dataset (100 episodes, reusing train stats)...", flush=True)
    val_dataset = get_vla_dataset(data_cfg=val_cfg.datasets.vla_data, mode="train", seed=seed + 1000)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

    print(f"Pre-fetching {val_num_batches} fixed validation batches ({val_num_batches * batch_size} samples)...", flush=True)
    val_batches = []
    val_iter = iter(val_loader)
    for _ in range(val_num_batches):
        val_batches.append(next(val_iter))
    print(f"Pre-fetched {len(val_batches)} validation batches OK.", flush=True)

    # 2. Strict load Base checkpoint & freeze qwen_vl_interface
    print(f"Loading Base checkpoint strictly: {base_ckpt}", flush=True)
    model = baseframework.from_pretrained(str(base_ckpt))
    model.config.framework.action_model.repeated_diffusion_steps = repeated_diffusion_steps
    model = model.to(device)

    for p in model.qwen_vl_interface.parameters():
        p.requires_grad = False
    model.qwen_vl_interface.eval()
    model.action_model.train()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    frozen_count = total_params - trainable_count
    trainable_prefixes = sorted({n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad})
    frozen_prefixes = sorted({n.split(".")[0] for n, p in model.named_parameters() if not p.requires_grad})
    print(
        f"Parameters: total={total_params/1e6:.2f}M, trainable={trainable_count/1e6:.2f}M "
        f"({100.0*trainable_count/total_params:.2f}%), frozen={frozen_count/1e6:.2f}M",
        flush=True,
    )
    print(f"Trainable top modules: {trainable_prefixes} | Frozen top modules: {frozen_prefixes}", flush=True)
    assert trainable_prefixes == ["action_model"], f"Unexpected trainable modules: {trainable_prefixes}"

    # Save formal training config.yaml right away
    save_cfg = OmegaConf.load(root / "runs/base/config.yaml")
    save_cfg.framework.action_model.repeated_diffusion_steps = repeated_diffusion_steps
    save_cfg.datasets.vla_data.data_mix = "bridge"
    save_cfg.datasets.vla_data.data_root_dir = str(root / "data/OXE_LEROBOT_TRAIN")
    save_cfg.datasets.vla_data.video_backend = "torchvision_av"
    save_cfg.datasets.vla_data.include_state = False
    save_cfg.datasets.vla_data.per_device_batch_size = batch_size
    save_cfg.trainer.pretrained_checkpoint = str(base_ckpt)
    save_cfg.trainer.freeze_modules = "qwen_vl_interface"
    save_cfg.trainer.max_train_steps = max_train_steps
    save_cfg.trainer.num_warmup_steps = warmup_steps
    save_cfg.trainer.gradient_accumulation_steps = grad_accum
    save_cfg.trainer.learning_rate.action_model = lr
    save_cfg.trainer.learning_rate.base = lr
    save_cfg.trainer.scheduler_specific_kwargs.min_lr = min_lr
    OmegaConf.save(save_cfg, out_dir / "config.yaml")

    optimizer = torch.optim.AdamW(
        trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay, eps=1e-8
    )
    scheduler = get_scheduler(
        name="cosine_with_min_lr",
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max_train_steps,
        scheduler_specific_kwargs={"min_lr": min_lr},
    )

    # 3. Smoke test: 1 real batch forward + backward
    print("--- Smoke test: 1 real batch forward/backward ---", flush=True)
    train_iter = iter(train_loader)
    smoke_batch = next(train_iter)
    optimizer.zero_grad()
    smoke_out = model.forward(smoke_batch)
    smoke_loss = smoke_out["action_loss"]
    assert torch.isfinite(smoke_loss), f"Non-finite smoke loss: {smoke_loss}"
    smoke_loss.backward()

    frozen_with_grad = [n for n, p in model.qwen_vl_interface.named_parameters() if p.grad is not None]
    assert len(frozen_with_grad) == 0, f"Frozen backbone got grad: {frozen_with_grad[:5]}"
    am_grad_norms = [p.grad.detach().float().norm().item() for p in model.action_model.parameters() if p.grad is not None]
    assert len(am_grad_norms) > 0 and all(math.isfinite(x) for x in am_grad_norms), "Bad action_model gradients!"
    assert max(am_grad_norms) > 0, "Zero gradients on action_model!"
    print(
        f"SMOKE TEST PASSED! loss={smoke_loss.item():.5f}, action_model_grads={len(am_grad_norms)}, "
        f"peak_vram_gb={torch.cuda.max_memory_allocated()/1e9:.2f}",
        flush=True,
    )
    optimizer.zero_grad(set_to_none=True)

    # 4. Step 0 baseline validation loss
    metrics_file = out_dir / "train_metrics.jsonl"
    metrics_file.write_text("")
    val_loss_0 = evaluate_val(model, val_batches)
    print(f"[Eval] Step 0 (Base reference) | val_loss={val_loss_0:.5f}", flush=True)
    with metrics_file.open("a") as f:
        f.write(json.dumps({"step": 0, "val_loss": val_loss_0, "note": "base_reference"}) + "\n")

    # 5. Main training loop
    best_val_loss = float("inf")
    best_step = -1
    eval_history = [{"step": 0, "val_loss": val_loss_0, "note": "base_reference"}]
    running_losses = []
    t0 = time.time()

    train_iter = iter(train_loader)
    for step in range(1, max_train_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss_sum = 0.0
        for _ in range(grad_accum):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                batch = next(train_iter)
            out = model.forward(batch)
            loss = out["action_loss"] / grad_accum
            assert torch.isfinite(loss), f"Non-finite loss at step {step}"
            loss.backward()
            step_loss_sum += float(out["action_loss"].detach().float().item()) / grad_accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm).item())
        optimizer.step()
        scheduler.step()
        running_losses.append(step_loss_sum)

        if step % log_every == 0 or step == 1:
            avg_loss = float(np.mean(running_losses[-log_every:]))
            cur_lr = float(scheduler.get_last_lr()[0])
            elapsed = time.time() - t0
            print(
                f"[Train] Step {step:4d}/{max_train_steps} | loss={step_loss_sum:.5f} "
                f"(avg20={avg_loss:.5f}) | grad_norm={grad_norm:.3f} | lr={cur_lr:.2e} | elapsed={elapsed:.1f}s",
                flush=True,
            )
            with metrics_file.open("a") as f:
                f.write(json.dumps({
                    "step": step,
                    "train_loss": step_loss_sum,
                    "train_loss_avg20": avg_loss,
                    "grad_norm": grad_norm,
                    "lr": cur_lr,
                    "elapsed_s": round(elapsed, 1),
                }) + "\n")

        if step % eval_every == 0 or step == max_train_steps:
            val_loss = evaluate_val(model, val_batches)
            elapsed = time.time() - t0
            print(f"[Eval]  Step {step:4d}/{max_train_steps} | val_loss={val_loss:.5f} | elapsed={elapsed:.1f}s", flush=True)
            eval_history.append({"step": step, "val_loss": val_loss})
            with metrics_file.open("a") as f:
                f.write(json.dumps({"step": step, "val_loss": val_loss, "elapsed_s": round(elapsed, 1)}) + "\n")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_step = step
                print(f"  >>> New BEST trained checkpoint at step {best_step} (val_loss={best_val_loss:.5f}), saving...", flush=True)
                full_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save(full_sd, ckpt_dir / "final_pytorch_model.pt")
                delta_sd = {k: v.detach().cpu() for k, v in model.action_model.state_dict().items()}
                torch.save({
                    "base_model_repo": "StarVLA/Qwen3VL-GR00T-Bridge-RT-1",
                    "base_model_revision": "8ddb8116d5bd2953931619cfa9d60f278aeebceb",
                    "base_checkpoint": "checkpoints/steps_20000_pytorch_model.pt",
                    "trained_module": "action_model",
                    "best_step": best_step,
                    "best_val_loss": best_val_loss,
                    "action_model_state_dict": delta_sd,
                }, ckpt_dir / "final_action_head_only.pt")

    summary = {
        "base_checkpoint": "StarVLA/Qwen3VL-GR00T-Bridge-RT-1/checkpoints/steps_20000_pytorch_model.pt",
        "dataset_subset": "IPEC-COMMUNITY/bridge_orig_lerobot chunk-000 (900 train / 100 val complete episodes, seed=42)",
        "frozen_modules": ["qwen_vl_interface"],
        "trainable_modules": ["action_model"],
        "total_params": total_params,
        "trainable_params": trainable_count,
        "trainable_ratio_pct": round(100.0 * trainable_count / total_params, 2),
        "hyperparameters": {
            "seed": seed,
            "per_device_batch_size": batch_size,
            "grad_accum": grad_accum,
            "effective_batch_size": batch_size * grad_accum,
            "max_train_steps": max_train_steps,
            "lr": lr,
            "min_lr": min_lr,
            "warmup_steps": warmup_steps,
            "weight_decay": weight_decay,
            "max_grad_norm": max_grad_norm,
            "repeated_diffusion_steps": repeated_diffusion_steps,
        },
        "selection_rule": "Lowest mean action_loss on 30 fixed batches (120 samples) from 100 held-out val episodes among trained steps {100,200,300,400}",
        "base_step0_val_loss": val_loss_0,
        "best_step": best_step,
        "best_val_loss": best_val_loss,
        "eval_history": eval_history,
        "total_time_s": round(time.time() - t0, 1),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("===== TRAINING COMPLETE =====", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
PY

cd "$STAR_REPO"
python "$VLA_WORK/scripts/train_action_head.py"

echo "===== [3/3] Independent subprocess strict reload test on Final ====="
python - <<'PY'
import os, torch
import numpy as np
from pathlib import Path
from PIL import Image
from deployment.model_server.policy_wrapper import PolicyServerWrapper

root = Path(os.environ['VLA_WORK'])
final_ckpt = root / 'runs/finetune_action_head/checkpoints/final_pytorch_model.pt'
base_ckpt = Path(os.environ['CKPT'])

bf16_ok = torch.cuda.is_bf16_supported()
policy = PolicyServerWrapper(str(final_ckpt), device='cuda', use_bf16=bf16_ok)
res = policy.predict_action(
    examples=[{'image': [Image.new('RGB', (224, 224))], 'lang': 'put spoon on towel'}],
    unnorm_key='oxe_bridge',
)
a = np.asarray(res['actions'])
assert a.shape == (1, 16, 7) and np.isfinite(a).all(), f"Bad actions: {a.shape}"

base_sd = torch.load(base_ckpt, map_location='cpu')
final_sd = torch.load(final_ckpt, map_location='cpu')
vlm_diff = max((base_sd[k].float() - final_sd[k].float()).abs().max().item() for k in base_sd if k.startswith('qwen_vl_interface.'))
am_diff = max((base_sd[k].float() - final_sd[k].float()).abs().max().item() for k in base_sd if k.startswith('action_model.'))
print(f"INDEPENDENT RELOAD OK! action_shape={a.shape}, qwen_vlm_max_diff={vlm_diff:.2e}, action_model_max_diff={am_diff:.5f}", flush=True)
assert vlm_diff == 0.0, "Backbone changed unexpectedly!"
assert am_diff > 0.0, "Action model did not update!"
print(f"Final full ckpt size (GB): {final_ckpt.stat().st_size/1e9:.2f}")
delta_ckpt = root / 'runs/finetune_action_head/checkpoints/final_action_head_only.pt'
print(f"Final action-head-only size (GB): {delta_ckpt.stat().st_size/1e9:.2f}")
PY

echo "========== FINETUNE ALL OK =========="
