export VLA_WORK="/workspace/ml-vla-work"
export HF_HOME="/workspace/hf_cache"
export PIP_CACHE_DIR="/workspace/pip_cache"
export HF_ENDPOINT="https://hf-mirror.com"
export MAMBA_ROOT_PREFIX="/workspace/mamba"
export MAMBA_SSL_VERIFY="/workspace/ml-vla-work/cacert.pem"
export PATH="/workspace/bin:$PATH"
export SSL_CERT_FILE="/workspace/ml-vla-work/cacert.pem"
export CURL_CA_BUNDLE="/workspace/ml-vla-work/cacert.pem"
export REQUESTS_CA_BUNDLE="/workspace/ml-vla-work/cacert.pem"
export GIT_SSL_CAINFO="/workspace/ml-vla-work/cacert.pem"
export STAR_REPO="$VLA_WORK/src/starVLA"
export SIMPLER_REPO="$VLA_WORK/src/SimplerEnv"
export MODEL_DIR="$VLA_WORK/models/Qwen3VL-GR00T-Bridge-RT-1"
export BASE_VLM_DIR="$VLA_WORK/models/Qwen3-VL-4B-Instruct"
export BASE_RUN="$VLA_WORK/runs/base"
export CKPT="$BASE_RUN/checkpoints/steps_20000_pytorch_model.pt"
export BRIDGE_DIR="$VLA_WORK/data/bridge_orig_lerobot"
export PYTHONPATH="$STAR_REPO${PYTHONPATH:+:$PYTHONPATH}"
if [ ! -f /etc/vulkan/icd.d/nvidia_icd.json ] && [ ! -f /usr/share/vulkan/icd.d/nvidia_icd.json ] && [ -f /usr/lib/libGLX_nvidia.so.0 ]; then
  cat > "$VLA_WORK/nvidia_icd.json" <<'ICD'
{"file_format_version":"1.0.0","ICD":{"library_path":"/usr/lib/libGLX_nvidia.so.0","api_version":"1.3.0"}}
ICD
  export VK_ICD_FILENAMES="$VLA_WORK/nvidia_icd.json"
fi
export VK_ICD_FILENAMES="/workspace/ml-vla-work/nvidia_icd.json"
