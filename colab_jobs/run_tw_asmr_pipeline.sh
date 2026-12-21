#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
COLAB_BIN="${COLAB_BIN:-colab}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
RAW_DS_DIR="${ASMR_TW_RAW_DIR:-$PROJECT_DIR/data/dataset_tw_whisper_raw}"
SCRIPT_JSON="${ASMR_TW_SCRIPT_JSON:-$PROJECT_DIR/data/tmp/tw_5min_script.json}"
REFS_LOCAL_DIR="${ASMR_REFS_DIR:-$PROJECT_DIR/data/tmp/curated_refs}"
LORA_LOCAL_DIR="${ASMR_LORA_DIR:-$PROJECT_DIR/models/lora_lick_v3/lora_ema}"
F5_MODEL_OUT="${ASMR_F5_MODEL_OUT:-$PROJECT_DIR/models/f5tts_tw_vtuber_v2}"
VOICES_OUT_LOCAL="${ASMR_VOICES_OUT:-$PROJECT_DIR/data/tmp/tw_5min_voices}"
BED_OUT_LOCAL="${ASMR_BED_OUT:-$PROJECT_DIR/data/tmp/tw_5min_bed}"
BED_SEC="${ASMR_BED_SEC:-302.0}"
BED_PREFIX="${ASMR_BED_PREFIX:-bed_5min}"
SKIP_TRAIN="${ASMR_SKIP_TRAIN:-0}"
SKIP_BED="${ASMR_SKIP_BED:-0}"
ENV_FILE="$PROJECT_DIR/.env"
SESSION="asmr-tw-f5tts-v3"

if [[ -z "${HF_TOKEN:-}" && -f "$ENV_FILE" ]]; then
  HF_TOKEN="$(grep -E '^HF_TOKEN=' "$ENV_FILE" | tail -n 1 | cut -d'=' -f2- | tr -d "\r\"'" | xargs || true)"
fi
if [[ -z "${HF_TOKEN:-}" || "$HF_TOKEN" == "hf_your_token_here" ]]; then
  echo "錯誤：尚未設定有效的 HF_TOKEN。" >&2
  exit 1
fi
if (( SKIP_TRAIN == 1 )); then
  for req in "$F5_MODEL_OUT/f5tts_tw_vtuber_ema_fp16.safetensors" "$F5_MODEL_OUT/vocab.txt" "$F5_MODEL_OUT/selected_refs.json" "$F5_MODEL_OUT/refs/ref_gentle.wav"; do
    if [[ ! -f "$req" ]]; then
      echo "錯誤：ASMR_SKIP_TRAIN=1 找不到既有微調模型檔 $req" >&2
      exit 1
    fi
  done
elif [[ ! -f "$RAW_DS_DIR/manifest.jsonl" ]]; then
  echo "錯誤：找不到單耳微語資料集 $RAW_DS_DIR/manifest.jsonl" >&2
  exit 1
fi
if [[ ! -f "$SCRIPT_JSON" ]]; then
  echo "錯誤：找不到腳本 $SCRIPT_JSON" >&2
  exit 1
fi
if (( SKIP_BED == 0 )) && [[ ! -f "$LORA_LOCAL_DIR/adapter_model.safetensors" ]]; then
  echo "錯誤：找不到本機 LoRA 權重 $LORA_LOCAL_DIR/adapter_model.safetensors" >&2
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

echo "[2/8] 打包雲端素材 (SKIP_TRAIN=$SKIP_TRAIN)..."
DS_BASE="$(basename "$RAW_DS_DIR")"
DS_PARENT="$(dirname "$RAW_DS_DIR")"
if (( SKIP_BED == 0 )); then
  tar -cf "$TMP_WORK/lora_ema.tar" -C "$(dirname "$LORA_LOCAL_DIR")" lora_ema
  split -b 20M "$TMP_WORK/lora_ema.tar" "$TMP_WORK/lora_part_"
  rm -f "$TMP_WORK/lora_ema.tar"
fi
HAS_REFS_OVERRIDE=0
if (( SKIP_TRAIN == 1 )); then
  split -b 25M "$F5_MODEL_OUT/f5tts_tw_vtuber_ema_fp16.safetensors" "$TMP_WORK/ckpt_up_part_"
  tar -czf "$TMP_WORK/refs_up.tar.gz" -C "$F5_MODEL_OUT" refs
else
  tar -cf "$TMP_WORK/tw_raw.tar" -C "$DS_PARENT" "$DS_BASE/manifest.jsonl" "$DS_BASE/clips"
  split -b 20M "$TMP_WORK/tw_raw.tar" "$TMP_WORK/tw_part_"
  rm -f "$TMP_WORK/tw_raw.tar"
  if [[ -d "$REFS_LOCAL_DIR" && -f "$REFS_LOCAL_DIR/selected_refs_override.json" ]]; then
    tar -czf "$TMP_WORK/curated_refs.tar.gz" -C "$REFS_LOCAL_DIR" .
    HAS_REFS_OVERRIDE=1
  fi
fi

echo "[3/8] 申請 Colab GPU (G4 -> A100 -> L4 -> T4 high-mem -> T4)..."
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

echo "[5/8] 上傳資產、TW-G2P、LoRA v3 權重與腳本..."
cat > "$TMP_WORK/prep_dirs.py" << 'PYEOF'
import os
for d in ("/content/tw_parts", "/content/lora_v3_out", "/content/tw_out", "/content/tw_out/ckpt_parts", "/content/curated_refs"):
    os.makedirs(d, exist_ok=True)
print("DIRS_OK")
PYEOF
retry_cmd 60 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/prep_dirs.py" --timeout 45

if (( SKIP_TRAIN == 1 )); then
  for part in "$TMP_WORK"/ckpt_up_part_*; do
    bname="$(basename "$part")"
    echo "  上傳既有微調權重分片 $bname..."
    retry_cmd 180 "$COLAB_BIN" upload -s "$SESSION" "$part" "/content/tw_out/ckpt_parts/$bname"
  done
  retry_cmd 90 "$COLAB_BIN" upload -s "$SESSION" "$F5_MODEL_OUT/vocab.txt" "/content/tw_out/vocab.txt"
  retry_cmd 90 "$COLAB_BIN" upload -s "$SESSION" "$F5_MODEL_OUT/selected_refs.json" "/content/tw_out/selected_refs.json"
  retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$TMP_WORK/refs_up.tar.gz" "/content/tw_out/refs_up.tar.gz"
else
  for part in "$TMP_WORK"/tw_part_*; do
    bname="$(basename "$part")"
    echo "  上傳資料集分塊 $bname..."
    retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$part" "/content/tw_parts/$bname"
  done
  if (( HAS_REFS_OVERRIDE == 1 )); then
    retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$TMP_WORK/curated_refs.tar.gz" "/content/curated_refs/curated_refs.tar.gz"
  fi
fi
if (( SKIP_BED == 0 )); then
  for part in "$TMP_WORK"/lora_part_*; do
    bname="$(basename "$part")"
    echo "  上傳 LoRA 分塊 $bname..."
    retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$part" "/content/lora_v3_out/$bname"
  done
fi
retry_cmd 90 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_JSON" "/content/tw_script.json"
retry_cmd 90 "$COLAB_BIN" upload -s "$SESSION" "$PROJECT_DIR/src/tw_g2p.py" "/content/tw_g2p.py"
retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/step2_train_v3_and_gen20min.py" "/content/step2_train_v3_and_gen20min.py"
retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/step5_train_tw_f5tts.py" "/content/step5_train_tw_f5tts.py"

cat > "$TMP_WORK/unpack_up.py" << 'PYEOF'
import glob, json, os, subprocess
if glob.glob("/content/tw_parts/tw_part_*"):
    subprocess.run("cat /content/tw_parts/tw_part_* | tar -xf - -C /content && rm -rf /content/tw_parts", shell=True, check=True)
if glob.glob("/content/tw_out/ckpt_parts/ckpt_up_part_*"):
    subprocess.run("cat /content/tw_out/ckpt_parts/ckpt_up_part_* > /content/tw_out/f5tts_tw_vtuber_ema_fp16.safetensors && rm -rf /content/tw_out/ckpt_parts/*", shell=True, check=True)
if os.path.exists("/content/tw_out/refs_up.tar.gz"):
    subprocess.run("tar -xzf /content/tw_out/refs_up.tar.gz -C /content/tw_out && rm -f /content/tw_out/refs_up.tar.gz", shell=True, check=True)
if os.path.exists("/content/tw_out/selected_refs.json"):
    refs = json.loads(open("/content/tw_out/selected_refs.json", encoding="utf-8").read())
    for tier, info in refs.items():
        info["path"] = f"/content/tw_out/refs/ref_{tier}.wav"
    open("/content/tw_out/selected_refs.json", "w", encoding="utf-8").write(json.dumps(refs, indent=2, ensure_ascii=False))
if glob.glob("/content/lora_v3_out/lora_part_*"):
    subprocess.run("cat /content/lora_v3_out/lora_part_* | tar -xf - -C /content/lora_v3_out && rm -f /content/lora_v3_out/lora_part_*", shell=True, check=True)
if os.path.exists("/content/curated_refs/curated_refs.tar.gz"):
    subprocess.run("tar -xzf /content/curated_refs/curated_refs.tar.gz -C /content/curated_refs && rm -f /content/curated_refs/curated_refs.tar.gz", shell=True, check=True)
print("UNPACK_OK")
PYEOF
retry_cmd 180 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/unpack_up.py" --timeout 150

cat > "$TMP_WORK/launch_stage.py" << 'PYEOF'
import os, subprocess, sys
stage = os.environ["ASMR_STAGE_NAME"]
out_dir = os.environ["ASMR_OUT_DIR"]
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
out_dir = os.environ["ASMR_OUT_DIR"]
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

COLAB_OUT_DIR="/content/tw_out"
COLAB_DATASET_DIR="/content/$DS_BASE"

run_stage_bg() {
  local stage_name="$1"
  local max_polls="$2"
  echo "--- 啟動階段 [$stage_name] (max_polls=$max_polls) ---"
  retry_cmd 120 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/launch_stage.py" --timeout 60 \
    --env "HF_TOKEN=$HF_TOKEN" \
    --env "ASMR_STAGE_NAME=$stage_name" \
    --env "ASMR_OUT_DIR=$COLAB_OUT_DIR" \
    --env "ASMR_DATASET_DIR=$COLAB_DATASET_DIR" \
    --env "ASMR_SCRIPT_PATH=/content/tw_script.json" \
    --env "ASMR_REFS_OVERRIDE_DIR=/content/curated_refs" \
    --env "ASMR_BED_SEC=$BED_SEC" \
    --env "ASMR_BED_PREFIX=$BED_PREFIX"

  local consec_fail=0
  for ((p=1; p<=max_polls; p++)); do
    sleep 25
    if poll_out="$(timeout --kill-after=15 90 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/poll_stage.py" --timeout 60 --env "ASMR_STAGE_NAME=$stage_name" --env "ASMR_OUT_DIR=$COLAB_OUT_DIR" 2>&1)"; then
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

mkdir -p "$F5_MODEL_OUT/refs" "$VOICES_OUT_LOCAL" "$BED_OUT_LOCAL" "$TMP_WORK/ckpt_dl"
if (( SKIP_TRAIN == 0 )); then
  echo "[6/8] 執行 Whisper 聽寫建表 (TW-G2P) -> F5-TTS 微調 -> 下載備份權重..."
  run_stage_bg transcribe 80
  run_stage_bg train_f5 180

  cat > "$TMP_WORK/split_ckpt.py" << 'PYEOF'
import glob, os, subprocess
os.makedirs("/content/tw_out/ckpt_parts", exist_ok=True)
for p in glob.glob("/content/tw_out/ckpt_parts/*"):
    os.remove(p)
subprocess.run("split -b 35M /content/tw_out/f5tts_tw_vtuber_ema_fp16.safetensors /content/tw_out/ckpt_parts/ckpt_part_", shell=True, check=True)
parts = sorted(glob.glob("/content/tw_out/ckpt_parts/ckpt_part_*"))
with open("/content/tw_out/ckpt_parts_manifest.txt", "w") as f:
    for p in parts:
        f.write(os.path.basename(p) + "\n")
subprocess.run("tar -czf /content/tw_out/refs.tar.gz -C /content/tw_out refs", shell=True, check=True)
print("CKPT_PARTS:", len(parts))
PYEOF
  retry_cmd 180 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/split_ckpt.py" --timeout 150
  retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "$COLAB_OUT_DIR/ckpt_parts_manifest.txt" "$TMP_WORK/ckpt_parts_manifest.txt"
  retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "$COLAB_OUT_DIR/vocab.txt" "$F5_MODEL_OUT/vocab.txt"
  retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "$COLAB_OUT_DIR/selected_refs.json" "$F5_MODEL_OUT/selected_refs.json"
  retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "$COLAB_OUT_DIR/train_metrics.json" "$F5_MODEL_OUT/train_metrics.json"
  retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "$COLAB_OUT_DIR/refs.tar.gz" "$TMP_WORK/refs.tar.gz"
  tar -xzf "$TMP_WORK/refs.tar.gz" -C "$F5_MODEL_OUT"

  while IFS= read -r cpname; do
    [[ -z "$cpname" ]] && continue
    echo "  下載 F5-TTS 權重分片 $cpname..."
    retry_cmd 180 "$COLAB_BIN" download -s "$SESSION" "$COLAB_OUT_DIR/ckpt_parts/$cpname" "$TMP_WORK/ckpt_dl/$cpname"
  done < "$TMP_WORK/ckpt_parts_manifest.txt"
  cat "$TMP_WORK"/ckpt_dl/ckpt_part_* > "$F5_MODEL_OUT/f5tts_tw_vtuber_ema_fp16.safetensors"
  echo "F5-TTS 微調權重已備份至 $F5_MODEL_OUT"
else
  echo "[6/8] 跳過訓練，已載入本機既有 F5-TTS 微調權重 ($F5_MODEL_OUT)..."
fi

echo "[7/8] 執行事件近耳氣音生成與閉環 Whisper 回測 QC..."
run_stage_bg gen_voices 90

cat > "$TMP_WORK/check_vflag.py" << 'PYEOF'
import json
fl = json.loads(open("/content/tw_out/voice_flagged.json").read())
print("VOICE_FLAGGED_COUNT:", len(fl))
print("VOICE_FLAGGED:", fl)
PYEOF

for round in 1 2 3; do
  run_stage_bg qc_voices 50
  vinfo="$(retry_cmd 90 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/check_vflag.py" --timeout 45)"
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

if (( SKIP_BED == 0 )); then
  echo "[8/8] 使用既有 LoRA 生成 ${BED_SEC}s 無對話雙耳舔耳床軌 + QC + 下載成品..."
  run_stage_bg gen_bed 90

  cat > "$TMP_WORK/check_bflag.py" << 'PYEOF'
import json
fl = json.loads(open("/content/tw_out/bed_qc_flagged.json").read())
print("BED_FLAGGED_COUNT:", len(fl))
print("BED_FLAGGED:", fl)
PYEOF

  for round in 1 2 3; do
    run_stage_bg qc_bed 50
    binfo="$(retry_cmd 90 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/check_bflag.py" --timeout 45)"
    echo "$binfo"
    if echo "$binfo" | grep -q "BED_FLAGGED_COUNT: 0"; then
      echo "舔耳床軌 Whisper 零人聲複檢全數通過！"
      break
    fi
    if (( round == 3 )); then
      echo "已完成 2 輪床軌重抽。"
      break
    fi
    run_stage_bg regen_bed 50
  done

  run_stage_bg stitch_bed 30
fi

cat > "$TMP_WORK/pack_voices.py" << 'PYEOF'
import subprocess
subprocess.run("tar -czf /content/tw_out/voices.tar.gz -C /content/tw_out/voices .", shell=True, check=True)
print("PACK_VOICES_OK")
PYEOF
retry_cmd 120 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/pack_voices.py" --timeout 90
retry_cmd 180 "$COLAB_BIN" download -s "$SESSION" "$COLAB_OUT_DIR/voices.tar.gz" "$TMP_WORK/voices.tar.gz"
tar -xzf "$TMP_WORK/voices.tar.gz" -C "$VOICES_OUT_LOCAL"

if (( SKIP_BED == 0 )); then
  retry_cmd 180 "$COLAB_BIN" download -s "$SESSION" "$COLAB_OUT_DIR/${BED_PREFIX}_L.flac" "$BED_OUT_LOCAL/${BED_PREFIX}_L.flac"
  retry_cmd 180 "$COLAB_BIN" download -s "$SESSION" "$COLAB_OUT_DIR/${BED_PREFIX}_R.flac" "$BED_OUT_LOCAL/${BED_PREFIX}_R.flac"
  retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "$COLAB_OUT_DIR/${BED_PREFIX}_qc.json" "$BED_OUT_LOCAL/${BED_PREFIX}_qc.json"
fi

timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
"$COLAB_BIN" usage
