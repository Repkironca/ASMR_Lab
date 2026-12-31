#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
COLAB_BIN="${COLAB_BIN:-colab}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SESSION="${ASMR_SESSION:-asmr-vis-batch}"
ANCHORS_DIR="${ASMR_ANCHORS_DIR:-}"
SPEC_FILE="${ASMR_SPEC_FILE:?Set ASMR_SPEC_FILE}"
OUT_DIR="${ASMR_OUT_DIR:?Set ASMR_OUT_DIR}"
MODEL_ID="${ASMR_VIS_MODEL_ID:-Laxhar/noobai-XL-Vpred-1.0}"
ENV_FILE="$PROJECT_DIR/.env"

if [[ -z "${HF_TOKEN:-}" && -f "$ENV_FILE" ]]; then
  HF_TOKEN="$(grep -E '^HF_TOKEN=' "$ENV_FILE" | tail -n 1 | cut -d'=' -f2- | tr -d "\r\"'" | xargs || true)"
fi

[[ -f "$SPEC_FILE" ]] || { echo "錯誤：找不到 spec 檔 $SPEC_FILE" >&2; exit 1; }

TMP_WORK="$(mktemp -d)"
cleanup() {
  echo "[清理] 釋放 Colab GPU 資源 ($SESSION)..."
  timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
  rm -rf "$TMP_WORK"
}
trap cleanup EXIT

retry_cmd() {
  local dur="$1"; shift
  for ((a=1; a<=3; a++)); do
    if timeout --kill-after=15 "$dur" "$@"; then return 0; fi
    sleep 5
  done
  timeout --kill-after=15 "$dur" "$@"
}

echo "[1/5] 打包參考錨點圖與批次設定..."
if [[ -n "$ANCHORS_DIR" && -d "$ANCHORS_DIR" ]]; then
  tar -czf "$TMP_WORK/anchors.tar.gz" -C "$ANCHORS_DIR" .
else
  mkdir -p "$TMP_WORK/empty_anchors"
  tar -czf "$TMP_WORK/anchors.tar.gz" -C "$TMP_WORK/empty_anchors" .
fi
ls -lh "$TMP_WORK/anchors.tar.gz"

echo "[2/5] 申請 Colab GPU (A100 -> L4 -> T4)..."
timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 90 "$COLAB_BIN" new -s "$SESSION" --gpu A100; then
  timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
  if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 90 "$COLAB_BIN" new -s "$SESSION" --gpu L4; then
    timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
    retry_cmd 120 "$COLAB_BIN" new -s "$SESSION" --gpu T4
  fi
fi

echo "[3/5] 安裝依賴並上傳資產..."
cat > "$TMP_WORK/setup_vis.py" << 'PYEOF'
import os, subprocess, sys
for d in ("/content/vis_anchors", "/content/vis_out"):
    os.makedirs(d, exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "diffusers>=0.34.0", "transformers>=4.46.0", "accelerate", "safetensors", "pillow", "huggingface_hub", "sentencepiece", "protobuf"], check=True)
import diffusers, transformers, torch
print("VIS_DEPS_OK", diffusers.__version__, transformers.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
PYEOF
retry_cmd 420 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/setup_vis.py" --timeout 390

retry_cmd 180 "$COLAB_BIN" upload -s "$SESSION" "$TMP_WORK/anchors.tar.gz" "/content/anchors.tar.gz"
cat > "$TMP_WORK/unpack_anchors.py" << 'PYEOF'
import subprocess
subprocess.run("tar -xzf /content/anchors.tar.gz -C /content/vis_anchors && rm -f /content/anchors.tar.gz && ls -la /content/vis_anchors", shell=True, check=True)
PYEOF
retry_cmd 120 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/unpack_anchors.py" --timeout 90
retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SPEC_FILE" "/content/vis_spec.json"
retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/gen_visual_assets.py" "/content/gen_visual_assets.py"

cat > "$TMP_WORK/launch_vis.py" << 'PYEOF'
import os, subprocess, sys
out_d = "/content/vis_out"
for fn in ("done.flag", "gen.offset", "gen.log"):
    p = f"{out_d}/{fn}"
    if os.path.exists(p): os.remove(p)
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
cmd = [
    sys.executable, "-u", "/content/gen_visual_assets.py",
    "--spec", "/content/vis_spec.json",
    "--anchors-dir", "/content/vis_anchors",
    "--out-dir", out_d,
    "--model-id", env["MODEL_ID"],
    "--hf-token", env.get("HF_TOKEN", ""),
]
with open(f"{out_d}/gen.log", "w") as lf:
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
open(f"{out_d}/gen.pid", "w").write(str(proc.pid))
print("LAUNCHED_VIS", proc.pid)
PYEOF

cat > "$TMP_WORK/poll_vis.py" << 'PYEOF'
import os
out_d = "/content/vis_out"
pid = int(open(f"{out_d}/gen.pid").read().strip())
off_p = f"{out_d}/gen.offset"
log_p = f"{out_d}/gen.log"
off = int(open(off_p).read().strip()) if os.path.exists(off_p) else 0
if os.path.exists(log_p):
    with open(log_p, "r", encoding="utf-8", errors="replace") as f:
        f.seek(off); chunk = f.read(); new_off = f.tell()
    open(off_p, "w").write(str(new_off))
    if chunk: print(chunk, end="", flush=True)
alive = os.path.exists(f"/proc/{pid}")
if alive:
    try:
        for ln in open(f"/proc/{pid}/status"):
            if ln.startswith("State:") and "Z (zombie)" in ln:
                alive = False; break
    except Exception: pass
ok = os.path.exists(f"{out_d}/done.flag")
print(f"\nSTAGE_EXITED flag_ok={ok}" if not alive else "\nSTAGE_STILL_RUNNING")
PYEOF

echo "[4/5] 啟動影像批次生成..."
retry_cmd 120 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/launch_vis.py" --timeout 60 \
  --env "HF_TOKEN=${HF_TOKEN:-}" --env "MODEL_ID=$MODEL_ID"

cf=0
for ((i=1; i<=320; i++)); do
  sleep 15
  if po="$(timeout --kill-after=15 90 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/poll_vis.py" --timeout 60 2>&1)"; then
    cf=0
  else
    cf=$((cf+1))
    if (( cf >= 8 )); then echo "失聯過多，中止" >&2; exit 1; fi
    continue
  fi
  echo "$po" | grep -v "^STAGE_STILL_RUNNING$" || true
  if echo "$po" | grep -q "STAGE_EXITED flag_ok=True"; then break; fi
  if echo "$po" | grep -q "STAGE_EXITED flag_ok=False"; then echo "影像生成失敗" >&2; exit 1; fi
  if (( i == 320 )); then echo "影像生成逾時" >&2; exit 1; fi
done

echo "[5/5] 打包並下載生成影像至 $OUT_DIR..."
mkdir -p "$OUT_DIR"
cat > "$TMP_WORK/pack_vis.py" << 'PYEOF'
import subprocess
subprocess.run("tar -czf /content/vis_out.tar.gz -C /content/vis_out --exclude='gen.pid' --exclude='gen.offset' .", shell=True, check=True)
subprocess.run("ls -lh /content/vis_out.tar.gz", shell=True, check=True)
PYEOF
retry_cmd 180 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/pack_vis.py" --timeout 150
retry_cmd 360 "$COLAB_BIN" download -s "$SESSION" "/content/vis_out.tar.gz" "$TMP_WORK/vis_out.tar.gz"
tar -xzf "$TMP_WORK/vis_out.tar.gz" -C "$OUT_DIR"

timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
"$COLAB_BIN" usage
echo "PIPELINE_VISUALS_DONE"
