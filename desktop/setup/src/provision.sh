# Piped to `bash -s` inside the private distro, as the `ruskin` user. Safe to run again at any point.
# Lines starting with "@@" are progress events; everything else goes to the setup log.
main() {
  set -euo pipefail
  local want="ruskin==$1 ruskinfer==$2" need_gpu=$3
  export UV_HTTP_TIMEOUT=120 UV_LINK_MODE=hardlink PATH=/usr/local/bin:/usr/bin:/bin
  local env=$HOME/env mark=$HOME/.provisioned
  # Closing setup can leave its last run finishing in here: wait for it rather than race it.
  exec 9>"$HOME/.setup.lock"; flock 9
  if [ "$(cat "$mark" 2>/dev/null)" != "$want" ]; then
    echo "@@packages"
    [ -x "$env/bin/python" ] || uv venv -q --clear --python /usr/bin/python3 "$env"
    export VIRTUAL_ENV=$env
    # CUDA 12 drivers need the cu126 torch build; PyPI's default is CUDA 13.
    local cuda=${RUSKIN_CUDA:-} # set only by tests
    [ -n "$cuda" ] || cuda=$(python3 - <<'PY'
import ctypes
for lib in ("/usr/lib/wsl/lib/libcuda.so.1", "libcuda.so.1"):
    try:
        v = ctypes.c_int(0)
        if ctypes.CDLL(lib).cuDriverGetVersion(ctypes.byref(v)) == 0:
            print(v.value // 1000)
            break
    except OSError:
        pass
PY
)
    echo "driver CUDA major: ${cuda:-none}"
    local try ok=
    for try in 1 2 3; do
      if { [ "${cuda:-13}" -ge 13 ] || uv pip install --index-url https://download.pytorch.org/whl/cu126 \
             "torch==2.14.1+cu126" "torchvision>=0.29,<0.30"; } && uv pip install $want; then ok=1; break; fi
      echo "attempt $try failed"; sleep $((try * 5))
    done
    [ -n "$ok" ]
    uv cache clean -q || true
    echo "$want" > "$mark"
  fi
  echo "@@test"
  "$env/bin/python" - "$need_gpu" <<'PY'
import sys, torch, ruskin, freetoken
ok = torch.cuda.is_available()
print("torch", torch.__version__, "cuda", ok)
if ok:
    x = torch.ones(256, 256, device="cuda")
    assert (x @ x)[0, 0].item() == 256
elif sys.argv[1] == "1":
    sys.exit("PyTorch cannot see the GPU")
PY
  "$env/bin/ruskin" --version
  "$env/bin/ruskinfer" --version
  du -sh "$env"
  echo "@@done"
}
