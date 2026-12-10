#!/usr/bin/env bash
set -euo pipefail

mkdir -p /workspace/ml-vla-work/{src,models,data,runs,scripts} /workspace/bin /workspace/mamba
rm -f /workspace/miniconda.sh
LOG="/workspace/ml-vla-work/setup_part1.log"
exec > >(tee "$LOG") 2>&1

echo "===== [1/5] Fetch CA cert & static micromamba ====="
CA_FILE="/workspace/ml-vla-work/cacert.pem"
if [ ! -s "$CA_FILE" ]; then
  curl -kL -f -o "$CA_FILE" https://curl.se/ca/cacert.pem
fi
export SSL_CERT_FILE="$CA_FILE"
export CURL_CA_BUNDLE="$CA_FILE"
export REQUESTS_CA_BUNDLE="$CA_FILE"
export GIT_SSL_CAINFO="$CA_FILE"
export MAMBA_SSL_VERIFY="$CA_FILE"
export MAMBA_ROOT_PREFIX="/workspace/mamba"

if [ ! -x /workspace/bin/micromamba ]; then
  curl -L -f -o /workspace/mm.tar.bz2 https://micro.mamba.pm/api/micromamba/linux-64/latest
  python3 -c "import tarfile; tarfile.open('/workspace/mm.tar.bz2','r:bz2').extract('bin/micromamba','/workspace',filter='data')"
  chmod +x /workspace/bin/micromamba
  rm -f /workspace/mm.tar.bz2
fi
/workspace/bin/micromamba --version

echo "===== [2/5] Write persistent env.sh ====="
cat > /workspace/ml-vla-work/env.sh <<EOF
export VLA_WORK="/workspace/ml-vla-work"
export HF_HOME="/workspace/hf_cache"
export PIP_CACHE_DIR="/workspace/pip_cache"
export HF_ENDPOINT="https://hf-mirror.com"
export MAMBA_ROOT_PREFIX="/workspace/mamba"
export MAMBA_SSL_VERIFY="$CA_FILE"
export PATH="/workspace/bin:\$PATH"
export SSL_CERT_FILE="$CA_FILE"
export CURL_CA_BUNDLE="$CA_FILE"
export REQUESTS_CA_BUNDLE="$CA_FILE"
export GIT_SSL_CAINFO="$CA_FILE"
export STAR_REPO="\$VLA_WORK/src/starVLA"
export SIMPLER_REPO="\$VLA_WORK/src/SimplerEnv"
export MODEL_DIR="\$VLA_WORK/models/Qwen3VL-GR00T-Bridge-RT-1"
export BASE_VLM_DIR="\$VLA_WORK/models/Qwen3-VL-4B-Instruct"
export BASE_RUN="\$VLA_WORK/runs/base"
export CKPT="\$BASE_RUN/checkpoints/steps_20000_pytorch_model.pt"
export BRIDGE_DIR="\$VLA_WORK/data/bridge_orig_lerobot"
export PYTHONPATH="\$STAR_REPO\${PYTHONPATH:+:\$PYTHONPATH}"
if [ ! -f /etc/vulkan/icd.d/nvidia_icd.json ] && [ ! -f /usr/share/vulkan/icd.d/nvidia_icd.json ] && [ -f /usr/lib/libGLX_nvidia.so.0 ]; then
  cat > "\$VLA_WORK/nvidia_icd.json" <<'ICD'
{"file_format_version":"1.0.0","ICD":{"library_path":"/usr/lib/libGLX_nvidia.so.0","api_version":"1.3.0"}}
ICD
  export VK_ICD_FILENAMES="\$VLA_WORK/nvidia_icd.json"
fi
EOF
source /workspace/ml-vla-work/env.sh
ls -la /usr/lib/libGLX_nvidia* /usr/lib/libvulkan* 2>&1 || true

echo "===== [3/5] Fetch pinned starVLA & SimplerEnv ====="
git config --global http.version HTTP/1.1
git config --global http.postBuffer 524288000

fetch_pin() {
  local dir="$1" url="$2" sha="$3"
  if [ -d "$dir/.git" ] && [ "$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)" = "$sha" ]; then
    echo "Already ready: $dir"
    return 0
  fi
  rm -rf "$dir" && mkdir -p "$dir"
  git -C "$dir" init
  git -C "$dir" remote add origin "$url"
  local ok=0
  for i in 1 2 3; do
    if git -C "$dir" fetch --depth 1 --progress origin "$sha"; then
      ok=1; break
    fi
    sleep 3
  done
  [ "$ok" -eq 1 ] || { echo "ERROR: git fetch failed for $url"; exit 1; }
  git -C "$dir" checkout --detach FETCH_HEAD
}

fetch_pin "$STAR_REPO" https://github.com/starVLA/starVLA.git 3422b9f2387b6f682cf02802904a77b23ab13afd
fetch_pin "$SIMPLER_REPO" https://github.com/simpler-env/SimplerEnv.git eddb5690749a1e34267807c0f7b5eede323918d7
fetch_pin "$SIMPLER_REPO/ManiSkill2_real2sim" https://github.com/simpler-env/ManiSkill2_real2sim.git ef7a4d4fdf4b69f2c2154db5b15b9ac8dfe10682

echo "===== [4/5] Create mlvla_sim (Python 3.10) ====="
if [ ! -x /workspace/mamba/envs/mlvla_sim/bin/python ]; then
  /workspace/bin/micromamba create -y -r /workspace/mamba -n mlvla_sim --override-channels -c conda-forge python=3.10 pip
fi
export PATH="/workspace/mamba/envs/mlvla_sim/bin:$PATH"
python --version
python -m pip install numpy==1.24.4
python -m pip install -e "$SIMPLER_REPO/ManiSkill2_real2sim"
python -m pip install -e "$SIMPLER_REPO"
python -m pip install tyro matplotlib mediapy websockets msgpack transforms3d 'opencv-python==4.10.0.84' numpy==1.24.4

echo "===== [5/5] Test SimplerEnv ====="
cd "$STAR_REPO"
python examples/SimplerEnv/eval_files/test_your_simplerEnv.py
python -m pip freeze > "$VLA_WORK/runs/sim-env.freeze.txt"
echo "========== PART 1 ALL OK =========="
