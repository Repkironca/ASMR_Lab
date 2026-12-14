#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
COLAB_BIN="${COLAB_BIN:-colab}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MODEL_NAME="${ASMR_MODEL_NAME:-lora_binaural_v1}"
LORA_DIR="$PROJECT_DIR/models/$MODEL_NAME/lora_ema"
DEMO_OUT_LOCAL="$PROJECT_DIR/data/neural_demos"
ENV_FILE="$PROJECT_DIR/.env"
SESSION="asmr-infer-10min"

if [[ -z "${HF_TOKEN:-}" && -f "$ENV_FILE" ]]; then
  HF_TOKEN="$(grep -E '^HF_TOKEN=' "$ENV_FILE" | tail -n 1 | cut -d'=' -f2- | tr -d "\r\"'" | xargs || true)"
fi
if [[ -z "${HF_TOKEN:-}" || "$HF_TOKEN" == "hf_your_token_here" ]]; then
  echo "錯誤：尚未設定有效的 HF_TOKEN。" >&2
  exit 1
fi
if [[ ! -f "$LORA_DIR/adapter_model.safetensors" ]]; then
  echo "錯誤：找不到訓練好的 LoRA 權重 $LORA_DIR/adapter_model.safetensors" >&2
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

echo "[2/7] 打包並分塊準備 lora_ema 權重 (20MB parts)..."
tar -cf "$TMP_WORK/lora_ema.tar" -C "$PROJECT_DIR/models/$MODEL_NAME" lora_ema
split -b 20M "$TMP_WORK/lora_ema.tar" "$TMP_WORK/lora_part_"
rm -f "$TMP_WORK/lora_ema.tar"

echo "[3/7] 申請 Colab GPU (優先 A100，失敗自動切換 L4)..."
timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
if ! retry_cmd 180 "$COLAB_BIN" new -s "$SESSION" --gpu A100; then
  echo "A100 暫時無法配額，改開 L4 GPU..."
  retry_cmd 180 "$COLAB_BIN" new -s "$SESSION" --gpu L4
fi

echo "[4/7] 安裝 diffusers / peft / torchsde / whisper 依賴並驗證匯入..."
retry_cmd 300 "$COLAB_BIN" install -s "$SESSION" diffusers transformers accelerate peft sentencepiece protobuf torchsde soundfile scipy huggingface_hub openai-whisper
cat > "$TMP_WORK/prep_dirs.py" << 'PYEOF'
import os
os.makedirs("/content/lora_parts", exist_ok=True)
os.makedirs("/content/lora_out_v2/flac_parts", exist_ok=True)
from diffusers import StableAudioPipeline, CosineDPMSolverMultistepScheduler
from peft import PeftModel
import whisper
_ = CosineDPMSolverMultistepScheduler()
print("PREP_DIRS_AND_IMPORTS_OK")
PYEOF
retry_cmd 90 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/prep_dirs.py" --timeout 60

echo "[5/7] 上傳 LoRA 權重分塊並解壓..."
for part in "$TMP_WORK"/lora_part_*; do
  bname="$(basename "$part")"
  echo "  上傳權重分塊 $bname..."
  retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$part" "/content/lora_parts/$bname"
done

cat > "$TMP_WORK/extract_lora.py" << 'PYEOF'
import subprocess
subprocess.run("cat /content/lora_parts/lora_part_* | tar -xf - -C /content && rm -rf /content/lora_parts", shell=True, check=True)
print("Extracted lora_ema OK")
PYEOF
retry_cmd 120 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/extract_lora.py" --timeout 90

echo "[6/7] 啟動背景空間路由 10 分鐘神經生成 + 24 段 Whisper QC..."
retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/step3_infer_10min_spatial.py" "/content/step3_infer_10min_spatial.py"

cat > "$TMP_WORK/launch_infer.py" << 'PYEOF'
import os, subprocess
env = os.environ.copy()
env["ASMR_LORA_DIR"] = "/content/lora_ema"
env["ASMR_LORA_OUT_DIR"] = "/content/lora_out_v2"
env["PYTHONUNBUFFERED"] = "1"
with open("/content/lora_out_v2/infer.log", "w") as logf:
    proc = subprocess.Popen(
        ["python3", "-u", "/content/step3_infer_10min_spatial.py"],
        stdout=logf,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
with open("/content/lora_out_v2/infer.pid", "w") as pidf:
    pidf.write(str(proc.pid))
print("INFER_LAUNCHED_PID:", proc.pid)
PYEOF
retry_cmd 120 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/launch_infer.py" --timeout 60 --env "HF_TOKEN=$HF_TOKEN"

cat > "$TMP_WORK/poll_infer.py" << 'PYEOF'
import os
pid = int(open("/content/lora_out_v2/infer.pid").read().strip())
state_file = "/content/lora_out_v2/last_offset.txt"
offset = int(open(state_file).read().strip()) if os.path.exists(state_file) else 0
if os.path.exists("/content/lora_out_v2/infer.log"):
    with open("/content/lora_out_v2/infer.log", "r", encoding="utf-8", errors="replace") as f:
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
done_file = os.path.exists("/content/lora_out_v2/asmr_10min_raw.flac") and os.path.exists("/content/lora_out_v2/asmr_10min_qc.json")
if not alive:
    print(f"\nINFER_PROCESS_EXITED done_files={done_file}")
else:
    print("\nINFER_STILL_RUNNING")
PYEOF

max_polls=90
consec_fail=0
for ((p=1; p<=max_polls; p++)); do
  sleep 30
  if poll_out="$(timeout --kill-after=15 90 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/poll_infer.py" --timeout 60 2>&1)"; then
    consec_fail=0
  else
    consec_fail=$((consec_fail + 1))
    echo "  [輪詢警告] 暫時無法連線 (${consec_fail}/8)..."
    if (( consec_fail >= 8 )); then
      echo "連續失聯 8 次，中止。" >&2
      exit 1
    fi
    continue
  fi
  echo "$poll_out" | grep -v "^INFER_STILL_RUNNING$" || true
  if echo "$poll_out" | grep -q "INFER_PROCESS_EXITED done_files=True"; then
    echo "空間路由 10 分鐘神經生成已順利完成！"
    break
  elif echo "$poll_out" | grep -q "INFER_PROCESS_EXITED done_files=False"; then
    echo "推論程序結束但找不到輸出檔案。" >&2
    exit 1
  fi
  if (( p == max_polls )); then
    echo "超過輪詢上限時間。" >&2
    exit 1
  fi
done

echo "[7/7] 下載 10 分鐘空間路由原始音檔與 QC 報告..."
mkdir -p "$DEMO_OUT_LOCAL" "$TMP_WORK/dl_parts"
cat > "$TMP_WORK/pack_outputs.py" << 'PYEOF'
import glob, os, subprocess
subprocess.run("split -b 18M /content/lora_out_v2/asmr_10min_raw.flac /content/lora_out_v2/flac_parts/raw_part_", shell=True, check=True)
parts = sorted(glob.glob("/content/lora_out_v2/flac_parts/raw_part_*"))
with open("/content/lora_out_v2/flac_parts_manifest.txt", "w") as f:
    for p in parts:
        f.write(os.path.basename(p) + "\n")
print("FLAC_PARTS:", len(parts))
PYEOF
retry_cmd 180 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/pack_outputs.py" --timeout 120

retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/lora_out_v2/asmr_10min_qc.json" "$DEMO_OUT_LOCAL/asmr_10min_qc.json"
retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/lora_out_v2/flac_parts_manifest.txt" "$TMP_WORK/flac_parts_manifest.txt"

while IFS= read -r pname; do
  [[ -z "$pname" ]] && continue
  echo "  下載 FLAC 分片 $pname..."
  retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/lora_out_v2/flac_parts/$pname" "$TMP_WORK/dl_parts/$pname"
done < "$TMP_WORK/flac_parts_manifest.txt"

cat "$TMP_WORK"/dl_parts/raw_part_* > "$DEMO_OUT_LOCAL/asmr_10min_raw.flac"

timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
"$COLAB_BIN" usage
