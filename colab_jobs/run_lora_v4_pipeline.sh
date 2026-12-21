#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
COLAB_BIN="${COLAB_BIN:-colab}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
TRAIN_DATASET_DIR="${ASMR_V4_DATASET_DIR:-$PROJECT_DIR/data/dataset_v4_asmr_train}"
DATASET_BASE="$(basename "$TRAIN_DATASET_DIR")"
DATASET_PARENT="$(dirname "$TRAIN_DATASET_DIR")"
MODEL_OUT_LOCAL="$PROJECT_DIR/models/lora_lick_v4"
BED_OUT_LOCAL="${ASMR_V4_BED_OUT:-$PROJECT_DIR/data/tmp/tw_5min_v2_bed}"
DEMO_OUT_LOCAL="$PROJECT_DIR/data/neural_demos"
TRAIN_STEPS="${ASMR_TRAIN_STEPS:-1400}"
ENV_FILE="$PROJECT_DIR/.env"
SESSION="asmr-v4-lick"

if [[ -z "${HF_TOKEN:-}" && -f "$ENV_FILE" ]]; then
  HF_TOKEN="$(grep -E '^HF_TOKEN=' "$ENV_FILE" | tail -n 1 | cut -d'=' -f2- | tr -d "\r\"'" | xargs || true)"
fi
if [[ -z "${HF_TOKEN:-}" || "$HF_TOKEN" == "hf_your_token_here" ]]; then
  echo "錯誤：尚未設定有效的 HF_TOKEN。" >&2
  exit 1
fi
if [[ ! -f "$TRAIN_DATASET_DIR/metadata.jsonl" ]]; then
  echo "錯誤：找不到訓練資料集 $TRAIN_DATASET_DIR/metadata.jsonl" >&2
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
  local dur="$1"
  shift
  local tries=3
  local delay=5
  for ((attempt=1; attempt<=tries; attempt++)); do
    if timeout --kill-after=15 "$dur" "$@"; then
      return 0
    fi
    echo "  [重試 $attempt/$tries] 等待 ${delay}s..." >&2
    sleep "$delay"
  done
  timeout --kill-after=15 "$dur" "$@"
}

echo "[1/7] 驗證 Colab CLI..."
timeout --kill-after=15 30 "$COLAB_BIN" whoami >/dev/null

echo "[2/7] 打包並分塊 $DATASET_BASE..."
tar -cf "$TMP_WORK/dataset_v4.tar" -C "$DATASET_PARENT" "$DATASET_BASE/metadata.jsonl" "$DATASET_BASE/clips"
split -b 35M "$TMP_WORK/dataset_v4.tar" "$TMP_WORK/train_part_"
rm -f "$TMP_WORK/dataset_v4.tar"

echo "[3/7] 申請 Colab GPU (G4 -> A100 -> L4 -> T4 high-mem -> T4)..."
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

echo "[4/7] 安裝雲端依賴..."
retry_cmd 300 "$COLAB_BIN" install -s "$SESSION" diffusers transformers accelerate peft sentencepiece protobuf torchsde soundfile scipy huggingface_hub openai-whisper
cat > "$TMP_WORK/prep.py" << 'PYEOF'
import os
for d in ("/content/train_parts", "/content/lora_v4_out/chunks", "/content/lora_v4_out/dl_parts"):
    os.makedirs(d, exist_ok=True)
from diffusers import StableAudioPipeline
from peft import LoraConfig, PeftModel
import whisper
print("PREP_V4_OK")
PYEOF
retry_cmd 90 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/prep.py" --timeout 60

echo "[5/7] 上傳資料集分塊與腳本..."
for part in "$TMP_WORK"/train_part_*; do
  bname="$(basename "$part")"
  echo "  上傳 $bname..."
  retry_cmd 150 "$COLAB_BIN" upload -s "$SESSION" "$part" "/content/train_parts/$bname"
done
cat > "$TMP_WORK/extract.py" << 'PYEOF'
import subprocess
subprocess.run("cat /content/train_parts/train_part_* | tar -xf - -C /content && rm -rf /content/train_parts", shell=True, check=True)
print("EXTRACT_V4_OK")
PYEOF
retry_cmd 240 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/extract.py" --timeout 180
retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/step2_train_v3_and_gen20min.py" "/content/step2_train_v3_and_gen20min.py"
retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/step6_train_lora_v4.py" "/content/step6_train_lora_v4.py"

cat > "$TMP_WORK/launch.py" << 'PYEOF'
import os, subprocess
stage = os.environ["ASMR_STAGE_NAME"]
ds = os.environ["ASMR_DATASET_BASE"]
out = "/content/lora_v4_out"
for suf in ("_ok.flag", ".offset"):
    p = f"{out}/stage_{stage}{suf}"
    if os.path.exists(p): os.remove(p)
env = os.environ.copy()
env["ASMR_DATASET_DIR"] = f"/content/{ds}"
env["ASMR_LORA_OUT_DIR"] = out
env["ASMR_STAGE"] = stage
env["PYTHONUNBUFFERED"] = "1"
with open(f"{out}/stage_{stage}.log", "w") as lf:
    proc = subprocess.Popen(["python3", "-u", "/content/step6_train_lora_v4.py", "--stage", stage], stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
open(f"{out}/stage_{stage}.pid", "w").write(str(proc.pid))
print(f"LAUNCHED[{stage}] PID={proc.pid}")
PYEOF

cat > "$TMP_WORK/poll.py" << 'PYEOF'
import os
stage = os.environ["ASMR_STAGE_NAME"]
out = "/content/lora_v4_out"
pid = int(open(f"{out}/stage_{stage}.pid").read().strip())
sf = f"{out}/stage_{stage}.offset"
lf = f"{out}/stage_{stage}.log"
off = int(open(sf).read().strip()) if os.path.exists(sf) else 0
if os.path.exists(lf):
    with open(lf, "r", encoding="utf-8", errors="replace") as f:
        f.seek(off); chunk = f.read(); new_off = f.tell()
    open(sf, "w").write(str(new_off))
    if chunk: print(chunk, end="", flush=True)
alive = os.path.exists(f"/proc/{pid}")
if alive:
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("State:") and "Z (zombie)" in line:
                alive = False; break
    except Exception: pass
ok = os.path.exists(f"{out}/stage_{stage}_ok.flag")
print(f"\nSTAGE_EXITED[{stage}] flag_ok={ok}" if not alive else f"\nSTAGE_STILL_RUNNING[{stage}]")
PYEOF

run_stage() {
  local st="$1"; local mp="$2"
  echo "--- 啟動 [$st] ---"
  retry_cmd 120 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/launch.py" --timeout 60 \
    --env "HF_TOKEN=$HF_TOKEN" --env "ASMR_TRAIN_STEPS=$TRAIN_STEPS" \
    --env "ASMR_DATASET_BASE=$DATASET_BASE" --env "ASMR_STAGE_NAME=$st"
  local fails=0
  for ((p=1; p<=mp; p++)); do
    sleep 30
    if pout="$(timeout --kill-after=15 90 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/poll.py" --timeout 60 --env "ASMR_STAGE_NAME=$st" 2>&1)"; then
      fails=0
    else
      fails=$((fails+1))
      echo "  [輪詢警告:$st] ($fails/8)..."
      (( fails >= 8 )) && { echo "連續失聯中止" >&2; exit 1; }
      continue
    fi
    echo "$pout" | grep -v "^STAGE_STILL_RUNNING\[$st\]$" || true
    echo "$pout" | grep -q "STAGE_EXITED\[$st\] flag_ok=True" && return 0
    echo "$pout" | grep -q "STAGE_EXITED\[$st\] flag_ok=False" && { echo "[$st] 異常結束" >&2; exit 1; }
  done
  echo "[$st] 逾時" >&2; exit 1
}

echo "[6/7] 執行 train -> generate -> qc -> regen -> stitch..."
run_stage "train" 260
run_stage "generate" 60
run_stage "qc" 25
for r in 1 2 3; do
  cat > "$TMP_WORK/chk_flag.py" << 'PYEOF'
import json, os
p = "/content/lora_v4_out/qc_flagged.json"
print("FLAG_COUNT=" + str(len(json.load(open(p))) if os.path.exists(p) else 0))
PYEOF
  fline="$(retry_cmd 60 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/chk_flag.py" --timeout 45)"
  fcnt="$(echo "$fline" | grep -oE 'FLAG_COUNT=[0-9]+' | tail -n 1 | cut -d= -f2 || echo 0)"
  if (( fcnt == 0 )); then break; fi
  echo "  第 $r 輪重生成 $fcnt 段含語音片段..."
  run_stage "regen_flagged" 25
  run_stage "qc" 15
done
run_stage "stitch" 10

echo "[7/7] 分塊下載 LoRA v4 權重與床軌..."
cat > "$TMP_WORK/pack_dl.py" << 'PYEOF'
import subprocess
subprocess.run("tar -cf /content/lora_v4_out/dl_bundle.tar -C /content/lora_v4_out lora_ema train_metrics.json bed_5min_v2_L.flac bed_5min_v2_R.flac test_rapid_ear_rubbing_30s.flac v4_bed_qc.json", shell=True, check=True)
subprocess.run("rm -f /content/lora_v4_out/dl_parts/* && split -b 20M /content/lora_v4_out/dl_bundle.tar /content/lora_v4_out/dl_parts/part_", shell=True, check=True)
import os
print("PARTS=" + ",".join(sorted(os.listdir("/content/lora_v4_out/dl_parts"))))
PYEOF
plist_out="$(retry_cmd 180 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/pack_dl.py" --timeout 120)"
parts_csv="$(echo "$plist_out" | grep -oE 'PARTS=[^[:space:]]+' | tail -n 1 | cut -d= -f2)"
mkdir -p "$TMP_WORK/dl" "$MODEL_OUT_LOCAL" "$BED_OUT_LOCAL" "$DEMO_OUT_LOCAL"
IFS=',' read -ra PARTS <<< "$parts_csv"
for pt in "${PARTS[@]}"; do
  echo "  下載 $pt..."
  retry_cmd 180 "$COLAB_BIN" download -s "$SESSION" "/content/lora_v4_out/dl_parts/$pt" "$TMP_WORK/dl/$pt"
done
cat "$TMP_WORK"/dl/part_* > "$TMP_WORK/dl_bundle.tar"
tar -xf "$TMP_WORK/dl_bundle.tar" -C "$TMP_WORK/dl"
rm -rf "$MODEL_OUT_LOCAL/lora_ema"
cp -r "$TMP_WORK/dl/lora_ema" "$MODEL_OUT_LOCAL/lora_ema"
cp "$TMP_WORK/dl/train_metrics.json" "$MODEL_OUT_LOCAL/train_metrics.json"
cp "$TMP_WORK/dl/bed_5min_v2_L.flac" "$BED_OUT_LOCAL/bed_5min_v2_L.flac"
cp "$TMP_WORK/dl/bed_5min_v2_R.flac" "$BED_OUT_LOCAL/bed_5min_v2_R.flac"
cp "$TMP_WORK/dl/v4_bed_qc.json" "$BED_OUT_LOCAL/v4_bed_qc.json"
cp "$TMP_WORK/dl/test_rapid_ear_rubbing_30s.flac" "$DEMO_OUT_LOCAL/test_rapid_ear_rubbing_30s.flac"
echo "LORA_V4_PIPELINE_DONE"
