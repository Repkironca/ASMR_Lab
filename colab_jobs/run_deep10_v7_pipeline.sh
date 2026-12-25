#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
COLAB_BIN="${COLAB_BIN:-colab}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DS_DIR="${ASMR_V7_DS_DIR:-$PROJECT_DIR/data/dataset_v7_pure_deep10}"
MODEL_OUT="${ASMR_V7_MODEL_OUT:-$PROJECT_DIR/models/lora_deep10_v7}"
BED_OUT="${ASMR_V7_BED_OUT:-$PROJECT_DIR/data/tmp/tw_5min_v7_bed}"
ACT1_L="${ASMR_V7_ACT1_L:-$PROJECT_DIR/data/tmp/tw_5min_v6_bed/bed_5min_v6_L.flac}"
ACT1_R="${ASMR_V7_ACT1_R:-$PROJECT_DIR/data/tmp/tw_5min_v6_bed/bed_5min_v6_R.flac}"
MODE="${ASMR_V7_MODE:-stage_a}" # stage_a (vae_check + train + probes) | stage_b (generate 12 chunks + stitch)
TRAIN_STEPS="${ASMR_TRAIN_STEPS:-1500}"
GUIDANCE="${ASMR_V7_CFG:-5.0}"
ENV_FILE="$PROJECT_DIR/.env"
SESSION="asmr-deep10-v7"

if [[ -z "${HF_TOKEN:-}" && -f "$ENV_FILE" ]]; then
  HF_TOKEN="$(grep -E '^HF_TOKEN=' "$ENV_FILE" | tail -n 1 | cut -d'=' -f2- | tr -d "\r\"'" | xargs || true)"
fi
if [[ -z "${HF_TOKEN:-}" || "$HF_TOKEN" == "hf_your_token_here" ]]; then
  echo "錯誤：尚未設定有效的 HF_TOKEN。" >&2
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

if [[ "$MODE" == "stage_a" ]]; then
  [[ -f "$DS_DIR/metadata.jsonl" ]] || { echo "錯誤：找不到 v7 資料集 $DS_DIR/metadata.jsonl" >&2; exit 1; }
  echo "[1/5] 打包 v7 純極深耳道資料集..."
  tar -cf "$TMP_WORK/ds_v7.tar" -C "$(dirname "$DS_DIR")" "$(basename "$DS_DIR")/metadata.jsonl" "$(basename "$DS_DIR")/clips"
  split -b 35M "$TMP_WORK/ds_v7.tar" "$TMP_WORK/v7_part_"
  rm -f "$TMP_WORK/ds_v7.tar"
  echo "  打包完成：$(ls -1 "$TMP_WORK"/v7_part_* | wc -l) 個分塊"
else
  [[ -f "$MODEL_OUT/lora_ema/adapter_model.safetensors" ]] || { echo "錯誤：找不到 LoRA v7 權重 $MODEL_OUT/lora_ema" >&2; exit 1; }
  echo "[1/5] 打包既有 LoRA v7 權重 (25MB 分塊) 與 Act1 淺舔開頭..."
  tar -czf "$TMP_WORK/lora_ema_up.tar.gz" -C "$MODEL_OUT" lora_ema
  split -b 25M "$TMP_WORK/lora_ema_up.tar.gz" "$TMP_WORK/lora_part_"
  rm -f "$TMP_WORK/lora_ema_up.tar.gz"
  echo "  LoRA 分塊數：$(ls -1 "$TMP_WORK"/lora_part_* | wc -l)"
  if [[ -f "$ACT1_L" && -f "$ACT1_R" ]]; then
    if command -v ffmpeg >/dev/null 2>&1; then
      ffmpeg -y -v error -i "$ACT1_L" -t 82 -c:a flac "$TMP_WORK/act1_L.flac"
      ffmpeg -y -v error -i "$ACT1_R" -t 82 -c:a flac "$TMP_WORK/act1_R.flac"
    else
      cp "$ACT1_L" "$TMP_WORK/act1_L.flac"
      cp "$ACT1_R" "$TMP_WORK/act1_R.flac"
    fi
  fi
fi

echo "[2/5] 申請 Colab GPU (A100 high-mem -> A100 -> L4 -> G4 -> T4 high-mem -> T4)..."
timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 45 "$COLAB_BIN" new -s "$SESSION" --gpu A100 --high-mem; then
  timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
  if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 45 "$COLAB_BIN" new -s "$SESSION" --gpu A100; then
    timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
    if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 45 "$COLAB_BIN" new -s "$SESSION" --gpu L4; then
      timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
      if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 45 "$COLAB_BIN" new -s "$SESSION" --gpu G4; then
        timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
        if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 45 "$COLAB_BIN" new -s "$SESSION" --gpu T4 --high-mem; then
          timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
          retry_cmd 90 "$COLAB_BIN" new -s "$SESSION" --gpu T4
        fi
      fi
    fi
  fi
fi

echo "[3/5] 安裝依賴並上傳資產..."
cat > "$TMP_WORK/setup_v7.py" << 'PYEOF'
import os, subprocess, sys
for d in ("/content/v7_parts", "/content/deep10_v7_out"):
    os.makedirs(d, exist_ok=True)
subprocess.run("apt-get update -qq && apt-get install -y -qq ffmpeg", shell=True, check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "diffusers", "transformers", "accelerate", "peft", "sentencepiece", "protobuf", "torchsde", "soundfile", "scipy", "openai-whisper", "huggingface_hub"], check=True)
import diffusers, peft, torch, whisper
print("V7_DEPS_OK", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
PYEOF
retry_cmd 420 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/setup_v7.py" --timeout 390

if [[ "$MODE" == "stage_a" ]]; then
  for p in "$TMP_WORK"/v7_part_*; do
    bn="$(basename "$p")"
    echo "  上傳 $bn..."
    retry_cmd 180 "$COLAB_BIN" upload -s "$SESSION" "$p" "/content/v7_parts/$bn"
  done
  cat > "$TMP_WORK/unpack.py" << 'PYEOF'
import subprocess
subprocess.run("cat /content/v7_parts/v7_part_* | tar -xf - -C /content && rm -rf /content/v7_parts", shell=True, check=True)
print("UNPACK_OK")
PYEOF
  retry_cmd 180 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/unpack.py" --timeout 150
else
  cat > "$TMP_WORK/mk_lp.py" << 'PYEOF'
import os
os.makedirs("/content/lora_parts", exist_ok=True)
PYEOF
  retry_cmd 60 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/mk_lp.py" --timeout 45
  for p in "$TMP_WORK"/lora_part_*; do
    bn="$(basename "$p")"
    echo "  上傳 $bn..."
    retry_cmd 180 "$COLAB_BIN" upload -s "$SESSION" "$p" "/content/lora_parts/$bn"
  done
  if [[ -f "$TMP_WORK/act1_L.flac" && -f "$TMP_WORK/act1_R.flac" ]]; then
    retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$TMP_WORK/act1_L.flac" "/content/deep10_v7_out/act1_L.flac"
    retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$TMP_WORK/act1_R.flac" "/content/deep10_v7_out/act1_R.flac"
  fi
  cat > "$TMP_WORK/unpack_lora.py" << 'PYEOF'
import subprocess
subprocess.run("cat /content/lora_parts/lora_part_* | tar -xzf - -C /content/deep10_v7_out && rm -rf /content/lora_parts", shell=True, check=True)
print("UNPACK_LORA_OK")
PYEOF
  retry_cmd 120 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/unpack_lora.py" --timeout 90
fi

retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/step2_train_v3_and_gen20min.py" "/content/step2_train_v3_and_gen20min.py"
retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/step8_train_deep10_v7.py" "/content/step8_train_deep10_v7.py"

cat > "$TMP_WORK/launch.py" << 'PYEOF'
import os, subprocess, sys
stage = os.environ["ASMR_STAGE"]
out_d = "/content/deep10_v7_out"
for s in ("_ok.flag", ".offset"):
    p = f"{out_d}/stage_{stage}{s}"
    if os.path.exists(p): os.remove(p)
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["PYTHONPATH"] = "/content"
cmd = [
    sys.executable, "-u", "/content/step8_train_deep10_v7.py",
    "--stage", stage,
    "--hf-token", env["HF_TOKEN"],
    "--steps", env.get("ASMR_TRAIN_STEPS", "1500"),
    "--lora-rank", "32",
    "--lora-alpha", "64",
    "--lr", "1.5e-4",
    "--guidance-scale", env.get("ASMR_V7_CFG", "5.0"),
]
if os.path.exists(f"{out_d}/act1_L.flac") and os.path.exists(f"{out_d}/act1_R.flac"):
    cmd += ["--act1-l", f"{out_d}/act1_L.flac", "--act1-r", f"{out_d}/act1_R.flac"]
if env.get("ASMR_V7_SEED_OVERRIDES"):
    cmd += ["--seed-overrides", env["ASMR_V7_SEED_OVERRIDES"]]
with open(f"{out_d}/stage_{stage}.log", "w") as lf:
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
open(f"{out_d}/stage_{stage}.pid", "w").write(str(proc.pid))
print("LAUNCHED", stage, proc.pid)
PYEOF

cat > "$TMP_WORK/poll.py" << 'PYEOF'
import os
stage = os.environ["ASMR_STAGE"]
out_d = "/content/deep10_v7_out"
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
  local extra_env=()
  if [[ -n "${ASMR_V7_SEED_OVERRIDES:-}" ]]; then
    extra_env+=(--env "ASMR_V7_SEED_OVERRIDES=$ASMR_V7_SEED_OVERRIDES")
  fi
  retry_cmd 120 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/launch.py" --timeout 60 --env "HF_TOKEN=$HF_TOKEN" --env "ASMR_STAGE=$st" --env "ASMR_TRAIN_STEPS=$TRAIN_STEPS" --env "ASMR_V7_CFG=$GUIDANCE" "${extra_env[@]}"
  local cf=0
  for ((i=1; i<=mp; i++)); do
    sleep 20
    if po="$(timeout --kill-after=15 90 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/poll.py" --timeout 60 --env "ASMR_STAGE=$st" 2>&1)"; then
      cf=0
    else
      cf=$((cf+1))
      if (( cf >= 8 )); then echo "失聯過多，中止" >&2; return 1; fi
      continue
    fi
    echo "$po" | grep -v "^STAGE_STILL_RUNNING\[$st\]$" || true
    if echo "$po" | grep -q "STAGE_EXITED\[$st\] flag_ok=True"; then return 0; fi
    if echo "$po" | grep -q "STAGE_EXITED\[$st\] flag_ok=False"; then echo "階段 $st 失敗" >&2; return 1; fi
    if (( i == mp )); then echo "階段 $st 逾時" >&2; return 1; fi
  done
}

if [[ "$MODE" == "stage_a" ]]; then
  echo "[4/5] 執行 Gate #0 VAE 驗證與 LoRA v7 訓練＋38s 探針..."
  mkdir -p "$MODEL_OUT/lora_ema" "$MODEL_OUT/vae_check" "$MODEL_OUT/probes"
  if [[ -f "$MODEL_OUT/vae_check/vae_check_report.json" ]] && grep -q '"vae_pass": true' "$MODEL_OUT/vae_check/vae_check_report.json"; then
    echo "  Gate #0 VAE 驗證已於本機通過 (vae_check_report.json)，直接進入訓練！"
  else
    VAE_RC=0
    run_stage vae_check 60 || VAE_RC=$?
    echo "  下載 VAE 驗證報告與音檔..."
    for fn in vae_check_report.json vae_orig_0.flac vae_recon_0.flac vae_orig_1.flac vae_recon_1.flac; do
      "$COLAB_BIN" download -s "$SESSION" "/content/deep10_v7_out/$fn" "$MODEL_OUT/vae_check/$fn" >/dev/null 2>&1 || true
    done
    if (( VAE_RC != 0 )); then
      echo "GATE_0_VAE_FAILED: 已下載 VAE 報告至 $MODEL_OUT/vae_check，立即中止訓練。" >&2
      exit 2
    fi
  fi

  run_stage train 540

  echo "[5/5] 下載 LoRA v7 權重、訓練指標與 9 段 38s 探針..."
  cat > "$TMP_WORK/pack_a.py" << 'PYEOF'
import subprocess
subprocess.run("tar -czf /content/deep10_v7_out/lora_ema.tar.gz -C /content/deep10_v7_out lora_ema", shell=True, check=True)
subprocess.run("tar -czf /content/deep10_v7_out/probes.tar.gz -C /content/deep10_v7_out probes", shell=True, check=True)
print("PACK_A_OK")
PYEOF
  retry_cmd 180 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/pack_a.py" --timeout 150
  retry_cmd 240 "$COLAB_BIN" download -s "$SESSION" "/content/deep10_v7_out/lora_ema.tar.gz" "$TMP_WORK/lora_ema.tar.gz"
  rm -rf "$MODEL_OUT/lora_ema"
  tar -xzf "$TMP_WORK/lora_ema.tar.gz" -C "$MODEL_OUT"
  retry_cmd 180 "$COLAB_BIN" download -s "$SESSION" "/content/deep10_v7_out/probes.tar.gz" "$TMP_WORK/probes.tar.gz"
  tar -xzf "$TMP_WORK/probes.tar.gz" -C "$MODEL_OUT"
  retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/deep10_v7_out/probe_metrics.json" "$MODEL_OUT/probe_metrics.json"
  retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/deep10_v7_out/train_metrics.json" "$MODEL_OUT/train_metrics.json"
  echo "DEEP10_V7_STAGE_A_DONE"
else
  echo "[4/5] 執行 12 段純極深耳道床軌生成、QC 與縫合 (cfg=$GUIDANCE)..."
  mkdir -p "$BED_OUT"
  run_stage generate 200
  for r in 1 2 3; do
    run_stage qc 60
    cat > "$TMP_WORK/chk_f.py" << 'PYEOF'
import json
fl = json.loads(open("/content/deep10_v7_out/flagged_chunks.json").read())
print("V7_FLAGGED_COUNT:", len(fl), fl)
PYEOF
    fi_out="$(retry_cmd 90 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/chk_f.py" --timeout 45)"
    echo "$fi_out"
    if echo "$fi_out" | grep -q "V7_FLAGGED_COUNT: 0"; then break; fi
    if (( r == 3 )); then break; fi
    run_stage regen 120
  done
  run_stage stitch 30

  echo "[5/5] 下載 5 分鐘床軌與 QC 報告..."
  retry_cmd 180 "$COLAB_BIN" download -s "$SESSION" "/content/deep10_v7_out/bed_5min_v7_L.flac" "$BED_OUT/bed_5min_v7_L.flac"
  retry_cmd 180 "$COLAB_BIN" download -s "$SESSION" "/content/deep10_v7_out/bed_5min_v7_R.flac" "$BED_OUT/bed_5min_v7_R.flac"
  retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/deep10_v7_out/v7_bed_qc.json" "$BED_OUT/v7_bed_qc.json"
  echo "DEEP10_V7_STAGE_B_DONE"
fi

timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
"$COLAB_BIN" usage
