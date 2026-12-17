#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
COLAB_BIN="${COLAB_BIN:-colab}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RAW_DS_DIR="${ASMR_TW_RAW_DIR:-$PROJECT_DIR/data/dataset_tw_whisper_raw}"
SCRIPT_JSON="${ASMR_TW_SCRIPT_JSON:-$PROJECT_DIR/data/tmp/tw_3min_script.json}"
LORA_LOCAL_DIR="${ASMR_LORA_DIR:-$PROJECT_DIR/models/lora_lick_v3/lora_ema}"
F5_MODEL_OUT="$PROJECT_DIR/models/f5tts_tw_vtuber"
VOICES_OUT_LOCAL="$PROJECT_DIR/data/tmp/tw_3min_voices"
BED_OUT_LOCAL="$PROJECT_DIR/data/tmp/tw_3min_bed"
ENV_FILE="$PROJECT_DIR/.env"
SESSION="asmr-tw-f5tts"

if [[ -z "${HF_TOKEN:-}" && -f "$ENV_FILE" ]]; then
  HF_TOKEN="$(grep -E '^HF_TOKEN=' "$ENV_FILE" | tail -n 1 | cut -d'=' -f2- | tr -d "\r\"'" | xargs || true)"
fi
if [[ -z "${HF_TOKEN:-}" || "$HF_TOKEN" == "hf_your_token_here" ]]; then
  echo "錯誤：尚未設定有效的 HF_TOKEN。" >&2
  exit 1
fi
if [[ ! -f "$RAW_DS_DIR/manifest.jsonl" ]]; then
  echo "錯誤：找不到單耳微語資料集 $RAW_DS_DIR/manifest.jsonl" >&2
  exit 1
fi
if [[ ! -f "$SCRIPT_JSON" ]]; then
  echo "錯誤：找不到台詞腳本 $SCRIPT_JSON" >&2
  exit 1
fi
if [[ ! -f "$LORA_LOCAL_DIR/adapter_model.safetensors" ]]; then
  echo "錯誤：找不到本機 LoRA v3 權重 $LORA_LOCAL_DIR/adapter_model.safetensors" >&2
  exit 1
fi

echo "[1/8] 驗證 Google Colab CLI 登入狀態..."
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
    echo "  [重試 $attempt/$tries] 等待 ${delay}s..." >&2
    sleep "$delay"
  done
  timeout --kill-after=15 "$dur" "$@"
}

echo "[2/8] 打包台語微語資料集與 LoRA v3 權重 (20MB 分塊)..."
DS_BASE="$(basename "$RAW_DS_DIR")"
DS_PARENT="$(dirname "$RAW_DS_DIR")"
tar -cf "$TMP_WORK/tw_raw.tar" -C "$DS_PARENT" "$DS_BASE/manifest.jsonl" "$DS_BASE/clips"
split -b 20M "$TMP_WORK/tw_raw.tar" "$TMP_WORK/tw_part_"
rm -f "$TMP_WORK/tw_raw.tar"

tar -czf "$TMP_WORK/lora_ema.tar.gz" -C "$(dirname "$LORA_LOCAL_DIR")" lora_ema

echo "[3/8] 申請 Colab GPU (依序嘗試 G4 -> A100 -> L4 -> T4 high-mem -> T4)..."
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

echo "[4/8] 安裝 F5-TTS、Whisper、Diffusers 等雲端依賴..."
cat > "$TMP_WORK/setup_f5.py" << 'PYEOF'
import os, subprocess, sys
subprocess.run("apt-get update -qq && apt-get install -y -qq ffmpeg", shell=True, check=True)
if not os.path.exists("/content/F5-TTS/.git"):
    subprocess.run("git clone --depth 1 https://github.com/SWivid/F5-TTS.git /content/F5-TTS", shell=True, check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", "/content/F5-TTS"], check=True)
subprocess.run(
    [
        sys.executable, "-m", "pip", "install", "-q",
        "openai-whisper", "diffusers", "transformers", "accelerate", "peft",
        "sentencepiece", "protobuf", "torchsde", "soundfile", "scipy",
        "huggingface_hub", "pypinyin", "safetensors",
    ],
    check=True,
)
subprocess.run(
    [
        sys.executable, "-c",
        "import sys; sys.path.insert(0, '/content/F5-TTS/src'); "
        "import f5_tts, whisper, diffusers, pypinyin, safetensors; "
        "print('COLAB_TW_F5_SETUP_OK', getattr(f5_tts, '__file__', 'namespace'))"
    ],
    check=True,
)
print("SETUP_SUBPROCESS_VERIFIED_OK")
PYEOF
retry_cmd 420 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/setup_f5.py" --timeout 390

echo "[5/8] 上傳資料集分塊、LoRA v3 權重與控制腳本..."
cat > "$TMP_WORK/prep_dirs.py" << 'PYEOF'
import os
for d in ("/content/tw_parts", "/content/lora_v3_out", "/content/tw_3min_out"):
    os.makedirs(d, exist_ok=True)
print("DIRS_OK")
PYEOF
retry_cmd 60 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/prep_dirs.py" --timeout 45

for part in "$TMP_WORK"/tw_part_*; do
  bname="$(basename "$part")"
  echo "  上傳資料集分塊 $bname..."
  retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$part" "/content/tw_parts/$bname"
done
retry_cmd 180 "$COLAB_BIN" upload -s "$SESSION" "$TMP_WORK/lora_ema.tar.gz" "/content/lora_v3_out/lora_ema.tar.gz"
retry_cmd 90 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_JSON" "/content/tw_3min_script.json"
retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/step2_train_v3_and_gen20min.py" "/content/step2_train_v3_and_gen20min.py"
retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/step5_train_tw_f5tts.py" "/content/step5_train_tw_f5tts.py"

cat > "$TMP_WORK/unpack_up.py" << 'PYEOF'
import subprocess
subprocess.run("cat /content/tw_parts/tw_part_* | tar -xf - -C /content && rm -rf /content/tw_parts", shell=True, check=True)
subprocess.run("tar -xzf /content/lora_v3_out/lora_ema.tar.gz -C /content/lora_v3_out && rm -f /content/lora_v3_out/lora_ema.tar.gz", shell=True, check=True)
print("UNPACK_OK")
PYEOF
retry_cmd 180 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/unpack_up.py" --timeout 150

cat > "$TMP_WORK/launch_stage.py" << 'PYEOF'
import os, subprocess, sys
stage = os.environ["ASMR_STAGE_NAME"]
out_dir = "/content/tw_3min_out"
for suf in ("_ok.flag", ".offset"):
    p = f"{out_dir}/stage_{stage}{suf}"
    if os.path.exists(p):
        os.remove(p)
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
prev_pp = env.get("PYTHONPATH", "")
env["PYTHONPATH"] = "/content/F5-TTS/src:/content" + (f":{prev_pp}" if prev_pp else "")
with open(f"{out_dir}/stage_{stage}.log", "w") as logf:
    proc = subprocess.Popen(
        [sys.executable, "-u", "/content/step5_train_tw_f5tts.py", "--stage", stage],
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
out_dir = "/content/tw_3min_out"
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
    --env "HF_TOKEN=$HF_TOKEN" --env "ASMR_STAGE_NAME=$stage_name"

  local consec_fail=0
  for ((p=1; p<=max_polls; p++)); do
    sleep 25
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
      echo "--- 階段 [$stage_name] 完成！ ---"
      return 0
    elif echo "$poll_out" | grep -q "STAGE_EXITED\[$stage_name\] flag_ok=False"; then
      echo "階段 [$stage_name] 異常結束，中止。" >&2
      exit 1
    fi
    if (( p == max_polls )); then
      echo "階段 [$stage_name] 超過輪詢上限時間。" >&2
      exit 1
    fi
  done
}

echo "[6/8] 執行 Whisper 台灣繁體聽寫 -> F5-TTS 微調 -> 下載備份權重..."
run_stage_bg transcribe 80
run_stage_bg train_f5 180

mkdir -p "$F5_MODEL_OUT/refs" "$VOICES_OUT_LOCAL" "$BED_OUT_LOCAL" "$TMP_WORK/ckpt_dl"
cat > "$TMP_WORK/split_ckpt.py" << 'PYEOF'
import glob, os, subprocess
os.makedirs("/content/tw_3min_out/ckpt_parts", exist_ok=True)
for p in glob.glob("/content/tw_3min_out/ckpt_parts/*"):
    os.remove(p)
subprocess.run("split -b 35M /content/tw_3min_out/f5tts_tw_vtuber_ema_fp16.safetensors /content/tw_3min_out/ckpt_parts/ckpt_part_", shell=True, check=True)
parts = sorted(glob.glob("/content/tw_3min_out/ckpt_parts/ckpt_part_*"))
with open("/content/tw_3min_out/ckpt_parts_manifest.txt", "w") as f:
    for p in parts:
        f.write(os.path.basename(p) + "\n")
subprocess.run("tar -czf /content/tw_3min_out/refs.tar.gz -C /content/tw_3min_out refs", shell=True, check=True)
print("CKPT_PARTS:", len(parts))
PYEOF
retry_cmd 180 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/split_ckpt.py" --timeout 150
retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/tw_3min_out/ckpt_parts_manifest.txt" "$TMP_WORK/ckpt_parts_manifest.txt"
retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/tw_3min_out/vocab.txt" "$F5_MODEL_OUT/vocab.txt"
retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/tw_3min_out/selected_refs.json" "$F5_MODEL_OUT/selected_refs.json"
retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/tw_3min_out/train_metrics.json" "$F5_MODEL_OUT/train_metrics.json"
retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/tw_3min_out/refs.tar.gz" "$TMP_WORK/refs.tar.gz"
tar -xzf "$TMP_WORK/refs.tar.gz" -C "$F5_MODEL_OUT"

while IFS= read -r cpname; do
  [[ -z "$cpname" ]] && continue
  echo "  下載 F5-TTS 權重分片 $cpname..."
  retry_cmd 180 "$COLAB_BIN" download -s "$SESSION" "/content/tw_3min_out/ckpt_parts/$cpname" "$TMP_WORK/ckpt_dl/$cpname"
done < "$TMP_WORK/ckpt_parts_manifest.txt"
cat "$TMP_WORK"/ckpt_dl/ckpt_part_* > "$F5_MODEL_OUT/f5tts_tw_vtuber_ema_fp16.safetensors"
echo "F5-TTS 微調權重已備份至 $F5_MODEL_OUT"

echo "[7/8] 執行台V耳語 3 分鐘生成與閉環 Whisper 回測 QC..."
run_stage_bg gen_voices 80

cat > "$TMP_WORK/check_vflag.py" << 'PYEOF'
import json
fl = json.loads(open("/content/tw_3min_out/voice_flagged.json").read())
print("VOICE_FLAGGED_COUNT:", len(fl))
print("VOICE_FLAGGED:", fl)
PYEOF

for round in 1 2 3; do
  run_stage_bg qc_voices 50
  vinfo="$("$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/check_vflag.py" --timeout 30)"
  echo "$vinfo"
  if echo "$vinfo" | grep -q "VOICE_FLAGGED_COUNT: 0"; then
    echo "Whisper 回測台V語音 QC 全數通過！"
    break
  fi
  if (( round == 3 )); then
    echo "已完成 2 輪失敗句重抽，保留最佳候選。"
    break
  fi
  run_stage_bg regen_voices 50
done

echo "[8/8] 使用既有 LoRA v3 生成 3 分鐘無對話雙耳舔耳床軌 + QC + 下載成品..."
run_stage_bg gen_bed 60

cat > "$TMP_WORK/check_bflag.py" << 'PYEOF'
import json
fl = json.loads(open("/content/tw_3min_out/bed_qc_flagged.json").read())
print("BED_FLAGGED_COUNT:", len(fl))
print("BED_FLAGGED:", fl)
PYEOF

for round in 1 2 3; do
  run_stage_bg qc_bed 40
  binfo="$("$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/check_bflag.py" --timeout 30)"
  echo "$binfo"
  if echo "$binfo" | grep -q "BED_FLAGGED_COUNT: 0"; then
    echo "3 分鐘舔耳床軌 Whisper 零人聲複檢全數通過！"
    break
  fi
  if (( round == 3 )); then
    echo "已完成 2 輪床軌重抽。"
    break
  fi
  run_stage_bg regen_bed 40
done

run_stage_bg stitch_bed 30

cat > "$TMP_WORK/pack_voices.py" << 'PYEOF'
import subprocess
subprocess.run("tar -czf /content/tw_3min_out/voices.tar.gz -C /content/tw_3min_out/voices .", shell=True, check=True)
print("PACK_VOICES_OK")
PYEOF
retry_cmd 120 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/pack_voices.py" --timeout 90
retry_cmd 180 "$COLAB_BIN" download -s "$SESSION" "/content/tw_3min_out/voices.tar.gz" "$TMP_WORK/voices.tar.gz"
tar -xzf "$TMP_WORK/voices.tar.gz" -C "$VOICES_OUT_LOCAL"

retry_cmd 180 "$COLAB_BIN" download -s "$SESSION" "/content/tw_3min_out/bed_3min_L.flac" "$BED_OUT_LOCAL/bed_3min_L.flac"
retry_cmd 180 "$COLAB_BIN" download -s "$SESSION" "/content/tw_3min_out/bed_3min_R.flac" "$BED_OUT_LOCAL/bed_3min_R.flac"
retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/tw_3min_out/bed_3min_qc.json" "$BED_OUT_LOCAL/bed_3min_qc.json"

timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
"$COLAB_BIN" usage
