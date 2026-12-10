#!/usr/bin/env bash
set -euo pipefail

source /workspace/ml-vla-work/env.sh
export PATH="/workspace/mamba/envs/mlvla_star/bin:$PATH"
LOG="/workspace/ml-vla-work/setup_part4.log"
exec > >(tee "$LOG") 2>&1

echo "===== [1/4] Select best HF endpoint & download chunk-000 (1000 episodes, image_0 only) ====="
if curl -sI -m 5 https://huggingface.co/api/datasets/IPEC-COMMUNITY/bridge_orig_lerobot | grep -qE "HTTP/[0-9.]+ 200"; then
  unset HF_ENDPOINT
  echo "Using direct https://huggingface.co (avoids hf-mirror 429)"
else
  export HF_ENDPOINT="https://hf-mirror.com"
  echo "Direct HF unreachable, using https://hf-mirror.com with 429 retry"
fi

python - <<'PY'
import json, os, time
from pathlib import Path
from huggingface_hub import snapshot_download

p = Path(os.environ['BRIDGE_DIR'])
repo = 'IPEC-COMMUNITY/bridge_orig_lerobot'
rev = '0e9d76d07e9df3ea3eba257b2520d4913833fad2'

mod = json.loads((Path(os.environ['STAR_REPO'])/'examples/SimplerEnv/train_files/modality.json').read_text())
vid_keys = [v['original_key'] for v in mod.get('video', {}).values() if isinstance(v, dict) and 'original_key' in v]
if not vid_keys:
    vid_keys = ['observation.images.image_0']
print('Required video keys from modality.json:', vid_keys, flush=True)

patterns = ['meta/*', 'data/chunk-000/*'] + [f'videos/chunk-000/{k}/*' for k in vid_keys]
print('Download patterns:', patterns, flush=True)

for attempt in range(1, 11):
    try:
        snapshot_download(
            repo_id=repo, repo_type='dataset', revision=rev,
            local_dir=str(p), allow_patterns=patterns, max_workers=2
        )
        break
    except Exception as e:
        msg = str(e)
        if '429' in msg or 'Too Many Requests' in msg or 'Read timed out' in msg:
            wait = 90
            print(f'[Attempt {attempt}/10] Rate-limited or timeout, sleeping {wait}s then resuming...', flush=True)
            time.sleep(wait)
        else:
            raise
else:
    raise RuntimeError('Download failed after 10 retries')

(p/'download_manifest.json').write_text(json.dumps({
    'repo_id': repo, 'repo_type': 'dataset', 'revision': rev,
    'subset': 'chunk-000 (first 1000 complete episodes)',
    'video_keys': vid_keys,
    'status': 'download_completed'
}, indent=2))
print('Bridge chunk-000 download completed!', flush=True)
PY

echo "===== [2/4] Align subset metadata, modality.json & symlink ====="
mkdir -p "$VLA_WORK/data/OXE_LEROBOT"
python - <<'PY'
import json, os, shutil
from pathlib import Path

root = Path(os.environ['VLA_WORK'])
data = Path(os.environ['BRIDGE_DIR']).resolve()
meta = data/'meta'

# Backup original full metadata once so script stays idempotent
for fname in ['info.json', 'episodes.jsonl', 'episodes_stats.jsonl']:
    f = meta/fname
    bak = meta/(fname + '.full_backup')
    if f.exists() and not bak.exists():
        shutil.copy2(f, bak)

present_eps = set()
for pq_f in (data/'data/chunk-000').glob('episode_*.parquet'):
    present_eps.add(int(pq_f.stem.split('_')[-1]))
assert len(present_eps) > 0, 'No parquet files downloaded in chunk-000!'

# Filter episodes.jsonl to downloaded episodes
ep_rows = []
for line in (meta/'episodes.jsonl.full_backup').read_text().splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    if int(row['episode_index']) in present_eps:
        ep_rows.append(row)
ep_rows.sort(key=lambda r: int(r['episode_index']))
(meta/'episodes.jsonl').write_text('\n'.join(json.dumps(r) for r in ep_rows) + '\n')

# Filter episodes_stats.jsonl if present
if (meta/'episodes_stats.jsonl.full_backup').exists():
    st_rows = []
    for line in (meta/'episodes_stats.jsonl.full_backup').read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if int(row['episode_index']) in present_eps:
            st_rows.append(row)
    st_rows.sort(key=lambda r: int(r['episode_index']))
    (meta/'episodes_stats.jsonl').write_text('\n'.join(json.dumps(r) for r in st_rows) + '\n')

# Update info.json counts to match downloaded chunk-000 subset
info = json.loads((meta/'info.json.full_backup').read_text())
assert info['robot_type'] == 'widowx', info['robot_type']
assert info['features']['action']['shape'] == [7], info['features']['action']
assert info['features']['observation.state']['shape'] == [8], info['features']['observation.state']
info['total_episodes'] = len(ep_rows)
info['total_frames'] = sum(int(r['length']) for r in ep_rows)
info['total_chunks'] = 1
info['total_videos'] = len(ep_rows)
(meta/'info.json').write_text(json.dumps(info, indent=2) + '\n')

src = Path(os.environ['STAR_REPO'])/'examples/SimplerEnv/train_files/modality.json'
shutil.copy2(src, meta/'modality.json')

alias = root/'data/OXE_LEROBOT/bridge_orig_1.0.0_lerobot'
if not alias.exists():
    alias.symlink_to(data, target_is_directory=True)

print(f"Subset metadata & alias OK! episodes={info['total_episodes']}, frames={info['total_frames']}", flush=True)
PY

echo "===== [3/4] Verify StarVLA dataloader interface ====="
python - <<'PY'
import os
from pathlib import Path
from omegaconf import OmegaConf

root = Path(os.environ['VLA_WORK'])
cfg = OmegaConf.load(Path(os.environ['BASE_RUN'])/'config.yaml')
vla = cfg.datasets.vla_data
vla.data_mix = 'bridge'
vla.data_root_dir = str(root/'data/OXE_LEROBOT')
vla.video_backend = 'torchvision_av'
vla.include_state = False
OmegaConf.save(cfg, root/'runs/data-check.yaml')
PY
cd "$STAR_REPO"
python starVLA/dataloader/lerobot_datasets.py --config_yaml "$VLA_WORK/runs/data-check.yaml"

echo "===== [4/4] Export real sample & 90/10 episode-level split ====="
python - <<'PY'
import json, os, random
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import av

root = Path(os.environ['VLA_WORK'])
data = Path(os.environ['BRIDGE_DIR']).resolve()
info = json.loads((data/'meta/info.json').read_text())
report_dir = root/'runs/data_report'
split_dir = root/'runs/splits'
report_dir.mkdir(parents=True, exist_ok=True)
split_dir.mkdir(parents=True, exist_ok=True)

ep_ids = [int(json.loads(l)['episode_index']) for l in (data/'meta/episodes.jsonl').read_text().splitlines() if l.strip()]
rng = random.Random(42)
rng.shuffle(ep_ids)
n_val = max(1, int(round(len(ep_ids) * 0.1)))
val_ids = sorted(ep_ids[:n_val])
train_ids = sorted(ep_ids[n_val:])
assert set(train_ids).isdisjoint(val_ids)
assert len(train_ids) + len(val_ids) == len(ep_ids)
(split_dir/'train_episodes.json').write_text(json.dumps(train_ids))
(split_dir/'val_episodes.json').write_text(json.dumps(val_ids))
split_summary = {
    'seed': 42, 'ratio': '90/10', 'split_unit': 'complete_episode',
    'source_subset': 'chunk-000 (first 1000 episodes of IPEC-COMMUNITY/bridge_orig_lerobot)',
    'total_episodes': len(ep_ids), 'train_episodes': len(train_ids), 'val_episodes': len(val_ids),
    'overlap': 0
}
(split_dir/'split_summary.json').write_text(json.dumps(split_summary, indent=2))

pq_file = sorted((data/'data/chunk-000').glob('*.parquet'))[0]
table = pq.read_table(pq_file).to_pydict()
actions = np.asarray(table['action'], dtype=np.float32)
states = np.asarray(table['observation.state'], dtype=np.float32)

tasks_map = {}
tasks_path = data/'meta/tasks.jsonl'
if tasks_path.exists():
    for line in tasks_path.read_text().splitlines():
        if line.strip():
            obj = json.loads(line)
            tasks_map[obj['task_index']] = obj['task']
task_idx = int(table['task_index'][0]) if 'task_index' in table else 0
lang = tasks_map.get(task_idx, '<unknown>')

vid_candidates = sorted((data/'videos/chunk-000').rglob('*.mp4'))
img_saved = None
if vid_candidates:
    with av.open(str(vid_candidates[0])) as container:
        frame = next(container.decode(video=0))
        img = frame.to_image()
        img_path = report_dir/'sample_ep0_frame0.png'
        img.save(img_path)
        img_saved = {'path': str(img_path), 'size': list(img.size), 'mode': img.mode}

sample_info = {
    'dataset': 'IPEC-COMMUNITY/bridge_orig_lerobot',
    'revision': '0e9d76d07e9df3ea3eba257b2520d4913833fad2',
    'subset': 'chunk-000 (1000 complete episodes, image_0 view)',
    'robot_type': info.get('robot_type'),
    'fps': info.get('fps'),
    'total_episodes': info.get('total_episodes'),
    'total_frames': info.get('total_frames'),
    'sample_parquet': str(pq_file),
    'episode_length': int(actions.shape[0]),
    'language_instruction': lang,
    'action_shape': list(actions.shape),
    'action_min_per_dim': [round(float(x), 5) for x in actions.min(axis=0)],
    'action_max_per_dim': [round(float(x), 5) for x in actions.max(axis=0)],
    'action_first_3_steps': [[round(float(v), 5) for v in row] for row in actions[:3]],
    'state_shape': list(states.shape),
    'include_state_in_model': False,
    'normalization': 'official Bridge transform (continuous q99, gripper binary), unnorm_key=oxe_bridge',
    'image_sample': img_saved
}
(report_dir/'sample_inspection.json').write_text(json.dumps(sample_info, indent=2, ensure_ascii=False))
print(json.dumps(split_summary, indent=2))
print(json.dumps(sample_info, indent=2, ensure_ascii=False))
PY

echo "========== PART 4 ALL OK (PRE-FINETUNE 100% DONE!) =========="
