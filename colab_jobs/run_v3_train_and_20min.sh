#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
COLAB_BIN="${COLAB_BIN:-colab}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
TRAIN_DATASET_DIR="${ASMR_TRAIN_DATASET_DIR:-$PROJECT_DIR/data/dataset_v3_lick_train}"
DATASET_BASE="$(basename "$TRAIN_DATASET_DIR")"
DATASET_PARENT="$(dirname "$TRAIN_DATASET_DIR")"
MODEL_NAME="${ASMR_MODEL_NAME:-lora_lick_v3}"
MODEL_OUT_LOCAL="$PROJECT_DIR/models/$MODEL_NAME"
DEMO_OUT_LOCAL="$PROJECT_DIR/data/neural_demos"
TRAIN_STEPS="${ASMR_TRAIN_STEPS:-900}"
REUSE_SESSION="${ASMR_REUSE_SESSION:-0}"
START_STAGE="${ASMR_START_STAGE:-train}"
ENV_FILE="$PROJECT_DIR/.env"
SESSION="asmr-v3-20min"

if [[ -z "${HF_TOKEN:-}" && -f "$ENV_FILE" ]]; then
  HF_TOKEN="$(grep -E '^HF_TOKEN=' "$ENV_FILE" | tail -n 1 | cut -d'=' -f2- | tr -d "\r\"'" | xargs || true)"
fi
if [[ -z "${HF_TOKEN:-}" || "$HF_TOKEN" == "hf_your_token_here" ]]; then
  echo "錯誤：尚未設定有效的 HF_TOKEN。" >&2
  exit 1
fi
if [[ "$START_STAGE" == "train" && ! -f "$TRAIN_DATASET_DIR/metadata.jsonl" ]]; then
  echo "錯誤：找不到訓練資料集 $TRAIN_DATASET_DIR/metadata.jsonl" >&2
  exit 1
fi
if [[ "$START_STAGE" == "generate" && ! -f "$MODEL_OUT_LOCAL/lora_ema/adapter_model.safetensors" ]]; then
  echo "錯誤：START_STAGE=generate 但找不到本機權重 $MODEL_OUT_LOCAL/lora_ema/adapter_model.safetensors" >&2
  exit 1
fi

echo "[1/7] 驗證 Colab CLI 登入狀態..."
if ! timeout --kill-after=15 30 "$COLAB_BIN" whoami >/dev/null 2>&1; then
  echo "尚未登入 Colab CLI。" >&2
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
    echo "  [重試 $attempt/$tries] 指令逾時或斷線，等待 ${delay}s..." >&2
    sleep "$delay"
  done
  timeout --kill-after=15 "$dur" "$@"
}

if [[ "$REUSE_SESSION" == "1" ]]; then
  echo "[2-5/7] 沿用現有 Colab session ($SESSION)，清理舊程序後重啟 ($START_STAGE)..."
  cat > "$TMP_WORK/reuse_prep.py" << 'PYEOF'
import glob, os, signal, time
ds_base = os.environ.get("ASMR_DATASET_BASE", "dataset_v3_lick_train")
start_stage = os.environ.get("ASMR_START_STAGE", "train")
if start_stage == "train":
    meta = f"/content/{ds_base}/metadata.jsonl"
    if not os.path.exists(meta):
        raise FileNotFoundError(f"Missing dataset metadata on remote VM: {meta}")
for pf in glob.glob("/content/lora_v3_out/*.pid"):
    try:
        old_pid = int(open(pf).read().strip())
        os.kill(old_pid, signal.SIGKILL)
        print(f"Killed previous PID {old_pid} ({pf})")
    except Exception:
        pass
time.sleep(3)
os.makedirs("/content/lora_v3_out/flac_parts", exist_ok=True)
for pat in (
    "/content/lora_v3_out/stage_*.offset",
    "/content/lora_v3_out/stage_*.log",
    "/content/lora_v3_out/stage_*.pid",
    "/content/lora_v3_out/stage_*_ok.flag",
    "/content/lora_v3_out/flac_parts/*",
):
    for p in glob.glob(pat):
        if os.path.isfile(p):
            os.remove(p)
print("REUSE_PREP_OK")
PYEOF
  retry_cmd 90 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/reuse_prep.py" --timeout 60 --env "ASMR_DATASET_BASE=$DATASET_BASE" --env "ASMR_START_STAGE=$START_STAGE"
else
  if [[ "$START_STAGE" == "train" ]]; then
    echo "[2/7] 打包並分塊準備 $DATASET_BASE (20MB parts)..."
    tar -cf "$TMP_WORK/dataset_v3.tar" -C "$DATASET_PARENT" "$DATASET_BASE/metadata.jsonl" "$DATASET_BASE/clips"
    split -b 20M "$TMP_WORK/dataset_v3.tar" "$TMP_WORK/train_part_"
    rm -f "$TMP_WORK/dataset_v3.tar"
  fi

  echo "[3/7] 申請 Colab GPU (依序嘗試 G4 -> A100 -> L4 -> T4 high-mem -> T4)..."
  timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
  if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 45 "$COLAB_BIN" new -s "$SESSION" --gpu G4; then
    echo "G4 暫時無配額，嘗試 A100 (--high-mem)..."
    timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
    if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 45 "$COLAB_BIN" new -s "$SESSION" --gpu A100 --high-mem; then
      echo "A100 暫時無配額，嘗試 L4..."
      timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
      if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 45 "$COLAB_BIN" new -s "$SESSION" --gpu L4; then
        echo "L4 暫時無配額，嘗試 T4 (--high-mem)..."
        timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
        if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 45 "$COLAB_BIN" new -s "$SESSION" --gpu T4 --high-mem; then
          echo "T4 high-mem 暫時無配額，改開標準 T4..."
          timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
          retry_cmd 90 "$COLAB_BIN" new -s "$SESSION" --gpu T4
        fi
      fi
    fi
  fi

  echo "[4/7] 安裝依賴並驗證匯入..."
  retry_cmd 300 "$COLAB_BIN" install -s "$SESSION" diffusers transformers accelerate peft sentencepiece protobuf torchsde soundfile scipy huggingface_hub openai-whisper
  cat > "$TMP_WORK/prep_dirs.py" << 'PYEOF'
import os
os.makedirs("/content/train_parts", exist_ok=True)
os.makedirs("/content/lora_v3_out/flac_parts", exist_ok=True)
os.makedirs("/content/lora_v3_out/chunks", exist_ok=True)
from diffusers import StableAudioPipeline
from peft import LoraConfig, PeftModel
import whisper
print("PREP_V3_OK")
PYEOF
  retry_cmd 90 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/prep_dirs.py" --timeout 60

  if [[ "$START_STAGE" == "train" ]]; then
    echo "[5/7] 上傳分塊並解壓至 /content/$DATASET_BASE..."
    for part in "$TMP_WORK"/train_part_*; do
      bname="$(basename "$part")"
      echo "  上傳分塊 $bname..."
      retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$part" "/content/train_parts/$bname"
    done

    cat > "$TMP_WORK/extract_train.py" << 'PYEOF'
import subprocess
subprocess.run("cat /content/train_parts/train_part_* | tar -xf - -C /content && rm -rf /content/train_parts", shell=True, check=True)
print("Extracted dataset_v3 OK")
PYEOF
    retry_cmd 240 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/extract_train.py" --timeout 180
  fi
fi

echo "[6/7] 上傳隔離階段控制腳本並執行訓練／生成／QC／縫合..."
retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/step2_train_v3_and_gen20min.py" "/content/step2_train_v3_and_gen20min.py"

cat > "$TMP_WORK/launch_stage.py" << 'PYEOF'
import os, subprocess
ds_base = os.environ.get("ASMR_DATASET_BASE", "dataset_v3_lick_train")
stage = os.environ["ASMR_STAGE_NAME"]
out_dir = "/content/lora_v3_out"
for suffix in ("_ok.flag", ".offset"):
    p = f"{out_dir}/stage_{stage}{suffix}"
    if os.path.exists(p):
        os.remove(p)
env = os.environ.copy()
env["ASMR_DATASET_DIR"] = f"/content/{ds_base}"
env["ASMR_LORA_OUT_DIR"] = out_dir
env["ASMR_STAGE"] = stage
env["PYTHONUNBUFFERED"] = "1"
with open(f"{out_dir}/stage_{stage}.log", "w") as logf:
    proc = subprocess.Popen(
        ["python3", "-u", "/content/step2_train_v3_and_gen20min.py", "--stage", stage],
        stdout=logf,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
with open(f"{out_dir}/stage_{stage}.pid", "w") as pidf:
    pidf.write(str(proc.pid))
print(f"LAUNCHED_STAGE[{stage}]_PID:", proc.pid)
PYEOF

cat > "$TMP_WORK/poll_stage.py" << 'PYEOF'
import os
stage = os.environ["ASMR_STAGE_NAME"]
out_dir = "/content/lora_v3_out"
pid = int(open(f"{out_dir}/stage_{stage}.pid").read().strip())
state_file = f"{out_dir}/stage_{stage}.offset"
log_file = f"{out_dir}/stage_{stage}.log"
offset = int(open(state_file).read().strip()) if os.path.exists(state_file) else 0
if os.path.exists(log_file):
    with open(log_file, "r", encoding="utf-8", errors="replace") as f:
        f.seek(offset)
        chunk = f.read()
        new_off = f.tell()
    with open(state_file, "w") as sf:
        sf.write(str(new_off))
    if chunk:
        print(chunk, end="", flush=True)
alive = os.path.exists(f"/proc/{pid}")
if alive:
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("State:") and "Z (zombie)" in line:
                alive = False
                break
    except Exception:
        pass
flag_ok = os.path.exists(f"{out_dir}/stage_{stage}_ok.flag")
if not alive:
    print(f"\nSTAGE_EXITED[{stage}] flag_ok={flag_ok}")
else:
    print(f"\nSTAGE_STILL_RUNNING[{stage}]")
PYEOF

run_stage_bg() {
  local stage_name="$1"
  local max_polls="$2"
  echo "--- 啟動階段 [$stage_name] (max_polls=$max_polls) ---"
  retry_cmd 120 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/launch_stage.py" --timeout 60 \
    --env "HF_TOKEN=$HF_TOKEN" --env "ASMR_TRAIN_STEPS=$TRAIN_STEPS" \
    --env "ASMR_DATASET_BASE=$DATASET_BASE" --env "ASMR_STAGE_NAME=$stage_name"

  local consec_fail=0
  for ((p=1; p<=max_polls; p++)); do
    sleep 30
    if poll_out="$(timeout --kill-after=15 90 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/poll_stage.py" --timeout 60 --env "ASMR_STAGE_NAME=$stage_name" 2>&1)"; then
      consec_fail=0
    else
      consec_fail=$((consec_fail + 1))
      echo "  [輪詢警告:$stage_name] 暫時無法連線 (${consec_fail}/8)..."
      if (( consec_fail >= 8 )); then
        echo "階段 [$stage_name] 連續失聯 8 次，中止。" >&2
        exit 1
      fi
      continue
    fi
    echo "$poll_out" | grep -v "^STAGE_STILL_RUNNING\[$stage_name\]$" || true
    if echo "$poll_out" | grep -q "STAGE_EXITED\[$stage_name\] flag_ok=True"; then
      echo "--- 階段 [$stage_name] 成功完成！ ---"
      return 0
    elif echo "$poll_out" | grep -q "STAGE_EXITED\[$stage_name\] flag_ok=False"; then
      echo "階段 [$stage_name] 程序異常結束（未寫入成功標記），中止。" >&2
      exit 1
    fi
    if (( p == max_polls )); then
      echo "階段 [$stage_name] 超過輪詢上限時間。" >&2
      exit 1
    fi
  done
}

mkdir -p "$MODEL_OUT_LOCAL" "$DEMO_OUT_LOCAL" "$TMP_WORK/dl_parts"

if [[ "$START_STAGE" == "train" ]]; then
  run_stage_bg train 360

  echo "[6a/7] 立即備份下載 LoRA EMA 權重與訓練紀錄至本機 $MODEL_OUT_LOCAL..."
  cat > "$TMP_WORK/pack_lora.py" << 'PYEOF'
import subprocess
subprocess.run("tar -czf /content/lora_v3_out/lora_ema.tar.gz -C /content/lora_v3_out lora_ema", shell=True, check=True)
print("PACK_LORA_OK")
PYEOF
  retry_cmd 120 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/pack_lora.py" --timeout 90
  retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/lora_v3_out/lora_ema.tar.gz" "$TMP_WORK/lora_ema.tar.gz"
  retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/lora_v3_out/train_metrics.json" "$MODEL_OUT_LOCAL/train_metrics.json"
  tar -xzf "$TMP_WORK/lora_ema.tar.gz" -C "$MODEL_OUT_LOCAL"
  echo "LoRA EMA 權重已安全下載備份至 $MODEL_OUT_LOCAL/lora_ema！"
elif [[ "$START_STAGE" == "generate" ]]; then
  echo "[6a/7] 上傳本機 LoRA EMA 權重至 Colab..."
  tar -czf "$TMP_WORK/lora_ema_up.tar.gz" -C "$MODEL_OUT_LOCAL" lora_ema
  retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$TMP_WORK/lora_ema_up.tar.gz" "/content/lora_v3_out/lora_ema_up.tar.gz"
  if [[ -f "$MODEL_OUT_LOCAL/train_metrics.json" ]]; then
    retry_cmd 90 "$COLAB_BIN" upload -s "$SESSION" "$MODEL_OUT_LOCAL/train_metrics.json" "/content/lora_v3_out/train_metrics.json"
  fi
  cat > "$TMP_WORK/unpack_lora.py" << 'PYEOF'
import subprocess
subprocess.run("tar -xzf /content/lora_v3_out/lora_ema_up.tar.gz -C /content/lora_v3_out && rm -f /content/lora_v3_out/lora_ema_up.tar.gz", shell=True, check=True)
print("UNPACK_LORA_OK")
PYEOF
  retry_cmd 120 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/unpack_lora.py" --timeout 60
fi

run_stage_bg generate 160

cat > "$TMP_WORK/check_flagged.py" << 'PYEOF'
import json
flagged = json.loads(open("/content/lora_v3_out/qc_flagged.json").read())
print("FLAGGED_COUNT:", len(flagged))
print("FLAGGED_IDS:", flagged)
PYEOF

for round in 1 2 3; do
  run_stage_bg qc 60
  qc_info="$("$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/check_flagged.py" --timeout 30)"
  echo "$qc_info"
  if echo "$qc_info" | grep -q "FLAGGED_COUNT: 0"; then
    echo "Whisper 零人聲複檢全數通過！"
    break
  fi
  if (( round == 3 )); then
    echo "已完成 3 輪獨立行程 QC 複檢。"
    break
  fi
  run_stage_bg regen_flagged 60
done

run_stage_bg stitch 40

echo "[7/7] 打包並分片下載 20 分鐘生成音檔與倒數床軌..."
cat > "$TMP_WORK/pack_outputs.py" << 'PYEOF'
import glob, os, subprocess
for p in glob.glob("/content/lora_v3_out/flac_parts/*"):
    if os.path.isfile(p):
        os.remove(p)
subprocess.run("split -b 18M /content/lora_v3_out/asmr_20min_raw.flac /content/lora_v3_out/flac_parts/raw_part_", shell=True, check=True)
parts = sorted(glob.glob("/content/lora_v3_out/flac_parts/raw_part_*"))
with open("/content/lora_v3_out/flac_parts_manifest.txt", "w") as f:
    for p in parts:
        f.write(os.path.basename(p) + "\n")
print("FLAC_PARTS:", len(parts))
PYEOF
retry_cmd 180 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/pack_outputs.py" --timeout 150

retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/lora_v3_out/asmr_20min_qc.json" "$DEMO_OUT_LOCAL/asmr_20min_qc.json"
retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/lora_v3_out/countdown_bed_L.flac" "$DEMO_OUT_LOCAL/countdown_bed_L.flac"
retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/lora_v3_out/countdown_bed_R.flac" "$DEMO_OUT_LOCAL/countdown_bed_R.flac"
retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/lora_v3_out/flac_parts_manifest.txt" "$TMP_WORK/flac_parts_manifest.txt"

while IFS= read -r pname; do
  [[ -z "$pname" ]] && continue
  echo "  下載 FLAC 分片 $pname..."
  retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/lora_v3_out/flac_parts/$pname" "$TMP_WORK/dl_parts/$pname"
done < "$TMP_WORK/flac_parts_manifest.txt"

cat "$TMP_WORK"/dl_parts/raw_part_* > "$DEMO_OUT_LOCAL/asmr_20min_raw.flac"

timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
"$COLAB_BIN" usage
