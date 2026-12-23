#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
COLAB_BIN="${COLAB_BIN:-colab}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DS_DIR="${ASMR_V5_DS_DIR:-$PROJECT_DIR/data/dataset_v5_pure_lick}"
MODEL_OUT="${ASMR_V5_MODEL_OUT:-$PROJECT_DIR/models/lora_lick_v5}"
BED_OUT="${ASMR_V5_BED_OUT:-$PROJECT_DIR/data/tmp/tw_5min_v5_bed}"
TRAIN_STEPS="${ASMR_TRAIN_STEPS:-1000}"
ENV_FILE="$PROJECT_DIR/.env"
SESSION="asmr-lora-v5"

if [[ -z "${HF_TOKEN:-}" && -f "$ENV_FILE" ]]; then
  HF_TOKEN="$(grep -E '^HF_TOKEN=' "$ENV_FILE" | tail -n 1 | cut -d'=' -f2- | tr -d "\r\"'" | xargs || true)"
fi
if [[ -z "${HF_TOKEN:-}" || "$HF_TOKEN" == "hf_your_token_here" ]]; then
  echo "錯誤：尚未設定有效的 HF_TOKEN。" >&2
  exit 1
fi
if [[ ! -f "$DS_DIR/metadata.jsonl" ]]; then
  echo "錯誤：找不到 v5 純舔耳資料集 $DS_DIR/metadata.jsonl" >&2
  exit 1
fi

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

echo "[1/6] 打包 v5 純舔耳資料集..."
tar -cf "$TMP_WORK/ds_v5.tar" -C "$(dirname "$DS_DIR")" "$(basename "$DS_DIR")/metadata.jsonl" "$(basename "$DS_DIR")/clips"
split -b 35M "$TMP_WORK/ds_v5.tar" "$TMP_WORK/v5_part_"
rm -f "$TMP_WORK/ds_v5.tar"
PART_CNT="$(ls -1 "$TMP_WORK"/v5_part_* | wc -l)"
echo "  打包完成：$PART_CNT 個分塊 (35MB)"

echo "[2/6] 申請 Colab GPU (G4 -> A100 -> L4 -> T4 high-mem -> T4)..."
timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 45 "$COLAB_BIN" new -s "$SESSION" --gpu G4; then
  timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
  if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 45 "$COLAB_BIN" new -s "$SESSION" --gpu A100 --high-mem; then
    timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
    if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 45 "$COLAB_BIN" new -s "$SESSION" --gpu L4; then
      timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
      if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 45 "$COLAB_BIN" new -s "$SESSION" --gpu T4 --high-mem; then
        timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
        retry_cmd 90 "$COLAB_BIN" new -s "$SESSION" --gpu T4
      fi
    fi
  fi
fi

echo "[3/6] 安裝依賴..."
cat > "$TMP_WORK/setup_v5.py" << 'PYEOF'
import subprocess, sys
subprocess.run("apt-get update -qq && apt-get install -y -qq ffmpeg", shell=True, check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "diffusers", "transformers", "accelerate", "peft", "sentencepiece", "protobuf", "torchsde", "soundfile", "scipy", "openai-whisper", "huggingface_hub"], check=True)
import diffusers, peft, torch, whisper
print("V5_DEPS_OK", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
PYEOF
retry_cmd 420 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/setup_v5.py" --timeout 390

echo "[4/6] 上傳資料集與腳本..."
cat > "$TMP_WORK/prep.py" << 'PYEOF'
import os
for d in ("/content/v5_parts", "/content/lora_v5_out"):
    os.makedirs(d, exist_ok=True)
print("DIRS_OK")
PYEOF
retry_cmd 60 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/prep.py" --timeout 45
for p in "$TMP_WORK"/v5_part_*; do
  bn="$(basename "$p")"
  echo "  上傳 $bn..."
  retry_cmd 180 "$COLAB_BIN" upload -s "$SESSION" "$p" "/content/v5_parts/$bn"
done
retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/step2_train_v3_and_gen20min.py" "/content/step2_train_v3_and_gen20min.py"
retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/step7_train_lora_v5.py" "/content/step7_train_lora_v5.py"

cat > "$TMP_WORK/unpack.py" << 'PYEOF'
import subprocess
subprocess.run("cat /content/v5_parts/v5_part_* | tar -xf - -C /content && rm -rf /content/v5_parts", shell=True, check=True)
print("UNPACK_OK")
PYEOF
retry_cmd 180 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/unpack.py" --timeout 150

cat > "$TMP_WORK/launch.py" << 'PYEOF'
import os, subprocess, sys
stage = os.environ["ASMR_STAGE"]
out_d = "/content/lora_v5_out"
for s in ("_ok.flag", ".offset"):
    p = f"{out_d}/stage_{stage}{s}"
    if os.path.exists(p): os.remove(p)
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["PYTHONPATH"] = "/content"
cmd = [sys.executable, "-u", "/content/step7_train_lora_v5.py", "--stage", stage, "--hf-token", env["HF_TOKEN"], "--steps", env.get("ASMR_TRAIN_STEPS", "1000"), "--lora-rank", "16", "--lr", "8e-5"]
with open(f"{out_d}/stage_{stage}.log", "w") as lf:
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
open(f"{out_d}/stage_{stage}.pid", "w").write(str(proc.pid))
print("LAUNCHED", stage, proc.pid)
PYEOF

cat > "$TMP_WORK/poll.py" << 'PYEOF'
import os
stage = os.environ["ASMR_STAGE"]
out_d = "/content/lora_v5_out"
pid = int(open(f"{out_d}/stage_{stage}.pid").read().strip())
off_p = f"{out_d}/stage_{stage}.offset"
log_p = f"{out_d}/stage_{stage}.log"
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
ok = os.path.exists(f"{out_d}/stage_{stage}_ok.flag")
print(f"\nSTAGE_EXITED[{stage}] flag_ok={ok}" if not alive else f"\nSTAGE_STILL_RUNNING[{stage}]")
PYEOF

run_stage() {
  local st="$1"; local mp="$2"
  echo "--- 啟動階段 [$st] ---"
  retry_cmd 120 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/launch.py" --timeout 60 --env "HF_TOKEN=$HF_TOKEN" --env "ASMR_STAGE=$st" --env "ASMR_TRAIN_STEPS=$TRAIN_STEPS"
  local cf=0
  for ((i=1; i<=mp; i++)); do
    sleep 25
    if po="$(timeout --kill-after=15 90 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/poll.py" --timeout 60 --env "ASMR_STAGE=$st" 2>&1)"; then
      cf=0
    else
      cf=$((cf+1))
      if (( cf >= 8 )); then echo "失聯過多，中止" >&2; exit 1; fi
      continue
    fi
    echo "$po" | grep -v "^STAGE_STILL_RUNNING\[$st\]$" || true
    if echo "$po" | grep -q "STAGE_EXITED\[$st\] flag_ok=True"; then return 0; fi
    if echo "$po" | grep -q "STAGE_EXITED\[$st\] flag_ok=False"; then echo "階段 $st 失敗" >&2; exit 1; fi
    if (( i == mp )); then echo "階段 $st 逾時" >&2; exit 1; fi
  done
}

echo "[5/6] 執行 LoRA v5 訓練、生成與 QC..."
run_stage train 260
run_stage generate 120
for r in 1 2 3; do
  run_stage qc 60
  cat > "$TMP_WORK/chk_f.py" << 'PYEOF'
import json
fl = json.loads(open("/content/lora_v5_out/flagged_chunks.json").read())
print("V5_FLAGGED_COUNT:", len(fl), fl)
PYEOF
  fi_out="$(retry_cmd 90 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/chk_f.py" --timeout 45)"
  echo "$fi_out"
  if echo "$fi_out" | grep -q "V5_FLAGGED_COUNT: 0"; then break; fi
  if (( r == 3 )); then break; fi
  run_stage regen 80
done
run_stage stitch 30

echo "[6/6] 下載 LoRA v5 權重與純濕潤舔耳床軌..."
mkdir -p "$MODEL_OUT/lora_ema" "$BED_OUT"
cat > "$TMP_WORK/pack_dl.py" << 'PYEOF'
import subprocess
subprocess.run("tar -czf /content/lora_v5_out/lora_ema.tar.gz -C /content/lora_v5_out lora_ema", shell=True, check=True)
print("PACK_OK")
PYEOF
retry_cmd 180 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/pack_dl.py" --timeout 150
retry_cmd 180 "$COLAB_BIN" download -s "$SESSION" "/content/lora_v5_out/lora_ema.tar.gz" "$TMP_WORK/lora_ema.tar.gz"
tar -xzf "$TMP_WORK/lora_ema.tar.gz" -C "$MODEL_OUT"
retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/lora_v5_out/train_metrics.json" "$MODEL_OUT/train_metrics.json"
retry_cmd 180 "$COLAB_BIN" download -s "$SESSION" "/content/lora_v5_out/bed_5min_v5_L.flac" "$BED_OUT/bed_5min_v5_L.flac"
retry_cmd 180 "$COLAB_BIN" download -s "$SESSION" "/content/lora_v5_out/bed_5min_v5_R.flac" "$BED_OUT/bed_5min_v5_R.flac"
retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/lora_v5_out/v5_bed_qc.json" "$BED_OUT/v5_bed_qc.json"

echo "LORA_V5_PIPELINE_DONE"
timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
"$COLAB_BIN" usage
