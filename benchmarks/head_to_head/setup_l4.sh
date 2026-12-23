#!/bin/bash
# Colab L4 (22 GB GPU, 53 GB RAM, CUDA 13.0, torch 2.14.1+cu130 preinstalled): both engines in their own venv, plus both GGUFs.
# setup_l4.sh [WORKDIR]    default /content/h2h; about 90 GB of downloads
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); W=${1:-/content/h2h}; mkdir -p "$W/models"
command -v uv >/dev/null || pip install -q uv

python3 -m venv "$W/hf" && "$W/hf/bin/pip" install -q "huggingface_hub[hf_xet]"
# the exact files behind the published runs
"$W/hf/bin/hf" download unsloth/Qwen4-35B-A3B-GGUF --revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad \
  --include "*UD-IQ4_XS*" "Q8_0/*" --local-dir "$W/models"

uv venv "$W/ruskin" --python /usr/bin/python3 --system-site-packages
VIRTUAL_ENV="$W/ruskin" uv pip install -e "$HERE/../.." "datasets>=4.7.0,<5.0.0"

# Unsloth as its own Qwen4 notebooks install it: GitHub main, with its compiled kernels
export VIRTUAL_ENV="$W/unsloth" PATH="$W/unsloth/bin:$PATH"
uv venv "$VIRTUAL_ENV" --python /usr/bin/python3 --system-site-packages
uv pip install "unsloth[gguf]==2026.12.14" "unsloth_zoo==2026.12.11" flash-linear-attention bitsandbytes "datasets>=4.7.0,<5.0.0"
unsloth install-kernels
uv pip install --no-deps --upgrade "torchao>=0.16.0"
uv pip install transformers==5.27.0
uv pip install --no-deps trl==1.15.0
uv pip install --no-deps --reinstall \
  "unsloth @ git+https://github.com/unslothai/unsloth@a0175ec394ce7ea6064576508bca7b5dc0e53f01" \
  "unsloth_zoo @ git+https://github.com/unslothai/unsloth-zoo@4263ac9db95d2ccecdc84b7ccf89acd2ad8bc7b4"
python -c "import unsloth, fla, causal_conv1d, flash_attn; print('Unsloth', unsloth.__version__, 'with its fast kernels')"

T=$(find "$W/models" -name '*UD-IQ4_XS-00001-of-*.gguf' | head -1)
"$W/ruskin/bin/python" "$HERE/prepare_data.py" --tokenizer "$T" --out "$W/data"
"$W/ruskin/bin/python" "$HERE/make_plan.py" --tokenizer "$T" --train "$W/data/train.jsonl" --eval-loss "$W/data/eval_loss.jsonl" \
  --n-steps 120 --out "$W/plan_8k.json"
