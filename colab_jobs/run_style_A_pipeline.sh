#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
COLAB_BIN="${COLAB_BIN:-colab}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MODE="${ASMR_MODE:?Set ASMR_MODE=train_lick|train_tools|train_rapid_rub|gen_batch}"
SESSION="${ASMR_SESSION:-asmr-sa-pipe}"
DS_DIR="${ASMR_DS_DIR:-}"
LORA_DIR="${ASMR_LORA_DIR:-}"
OUT_DIR="${ASMR_OUT_DIR:?Set ASMR_OUT_DIR}"
TRAIN_STEPS="${ASMR_TRAIN_STEPS:-800}"
MID_PROBE_STEP="${ASMR_MID_PROBE_STEP:-500}"
INFER_STEPS="${ASMR_INFER_STEPS:-50}"
BATCH_SPEC_FILE="${ASMR_BATCH_SPEC_FILE:-}"
ENV_FILE="$PROJECT_DIR/.env"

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

if [[ "$MODE" == "train_lick" || "$MODE" == "train_tools" || "$MODE" == "train_rapid_rub" ]]; then
  [[ -f "$DS_DIR/metadata.jsonl" ]] || { echo "錯誤：找不到資料集 $DS_DIR/metadata.jsonl" >&2; exit 1; }
  echo "[1/5] 打包訓練資料集 (25MB 分塊)..."
  tar -cf "$TMP_WORK/ds.tar" -C "$(dirname "$DS_DIR")" "$(basename "$DS_DIR")/metadata.jsonl" "$(basename "$DS_DIR")/clips"
  split -b 25M "$TMP_WORK/ds.tar" "$TMP_WORK/ds_part_"
  rm -f "$TMP_WORK/ds.tar"
  DS_BASE="$(basename "$DS_DIR")"
  echo "  分塊數：$(ls -1 "$TMP_WORK"/ds_part_* | wc -l)"
else
  [[ -f "$LORA_DIR/adapter_model.safetensors" ]] || { echo "錯誤：找不到 LoRA 權重 $LORA_DIR" >&2; exit 1; }
  [[ -f "$BATCH_SPEC_FILE" ]] || { echo "錯誤：找不到批次設定 $BATCH_SPEC_FILE" >&2; exit 1; }
  echo "[1/5] 打包 LoRA 權重 (25MB 分塊) 與批次設定..."
  tar -czf "$TMP_WORK/lora.tar.gz" -C "$(dirname "$LORA_DIR")" "$(basename "$LORA_DIR")"
  split -b 25M "$TMP_WORK/lora.tar.gz" "$TMP_WORK/lora_part_"
  rm -f "$TMP_WORK/lora.tar.gz"
  LORA_BASE="$(basename "$LORA_DIR")"
  echo "  LoRA 分塊數：$(ls -1 "$TMP_WORK"/lora_part_* | wc -l)"
fi

echo "[2/5] 申請 Colab GPU (A100 high-mem -> A100 -> L4 -> G4 -> T4 high-mem -> T4)..."
timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 90 "$COLAB_BIN" new -s "$SESSION" --gpu A100 --high-mem; then
  timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
  if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 90 "$COLAB_BIN" new -s "$SESSION" --gpu A100; then
    timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
    if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 90 "$COLAB_BIN" new -s "$SESSION" --gpu L4; then
      timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
      if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 90 "$COLAB_BIN" new -s "$SESSION" --gpu G4; then
        timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
        if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 90 "$COLAB_BIN" new -s "$SESSION" --gpu T4 --high-mem; then
          timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
          retry_cmd 120 "$COLAB_BIN" new -s "$SESSION" --gpu T4
        fi
      fi
    fi
  fi
fi

echo "[3/5] 安裝依賴並上傳資產..."
cat > "$TMP_WORK/setup_env.py" << 'PYEOF'
import os, subprocess, sys
for d in ("/content/upload_parts", "/content/pipeline_out", "/content/lora_in"):
    os.makedirs(d, exist_ok=True)
subprocess.run("apt-get update -qq && apt-get install -y -qq ffmpeg", shell=True, check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "diffusers", "transformers", "accelerate", "peft", "sentencepiece", "protobuf", "torchsde", "soundfile", "scipy", "openai-whisper", "huggingface_hub"], check=True)
import diffusers, peft, torch, whisper
print("PIPE_DEPS_OK", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
PYEOF
retry_cmd 420 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/setup_env.py" --timeout 390

if [[ "$MODE" == "train_lick" || "$MODE" == "train_tools" || "$MODE" == "train_rapid_rub" ]]; then
  for p in "$TMP_WORK"/ds_part_*; do
    bn="$(basename "$p")"
    echo "  上傳 $bn..."
    retry_cmd 180 "$COLAB_BIN" upload -s "$SESSION" "$p" "/content/upload_parts/$bn"
  done
  cat > "$TMP_WORK/unpack_ds.py" << 'PYEOF'
import subprocess
subprocess.run("cat /content/upload_parts/ds_part_* | tar -xf - -C /content && rm -rf /content/upload_parts", shell=True, check=True)
print("UNPACK_DS_OK")
PYEOF
  retry_cmd 180 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/unpack_ds.py" --timeout 150
  REMOTE_DS="/content/$DS_BASE"
  REMOTE_LORA=""
else
  for p in "$TMP_WORK"/lora_part_*; do
    bn="$(basename "$p")"
    echo "  上傳 $bn..."
    retry_cmd 180 "$COLAB_BIN" upload -s "$SESSION" "$p" "/content/upload_parts/$bn"
  done
  cat > "$TMP_WORK/unpack_lora.py" << 'PYEOF'
import subprocess
subprocess.run("cat /content/upload_parts/lora_part_* | tar -xzf - -C /content/lora_in && rm -rf /content/upload_parts", shell=True, check=True)
print("UNPACK_LORA_OK")
PYEOF
  retry_cmd 120 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/unpack_lora.py" --timeout 90
  retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$BATCH_SPEC_FILE" "/content/batch_spec.json"
  REMOTE_DS="/content/dataset"
  REMOTE_LORA="/content/lora_in/$LORA_BASE"
fi

retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/step2_train_v3_and_gen20min.py" "/content/step2_train_v3_and_gen20min.py"
retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/step9_style_A_pipeline.py" "/content/step9_style_A_pipeline.py"

cat > "$TMP_WORK/launch.py" << 'PYEOF'
import base64, os, subprocess, sys
stage = os.environ["ASMR_STAGE"]
out_d = "/content/pipeline_out"
for s in ("_ok.flag", ".offset"):
    p = f"{out_d}/stage_{stage}{s}"
    if os.path.exists(p): os.remove(p)
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["PYTHONPATH"] = "/content"
cmd = [
    sys.executable, "-u", "/content/step9_style_A_pipeline.py",
    "--stage", stage,
    "--dataset-dir", env["REMOTE_DS"],
    "--out-dir", out_d,
    "--hf-token", env["HF_TOKEN"],
    "--steps", env["TRAIN_STEPS"],
    "--mid-probe-step", env["MID_PROBE_STEP"],
    "--lora-rank", "32",
    "--lora-alpha", "64",
    "--lr", "1.5e-4",
    "--infer-steps", env["INFER_STEPS"],
]
if env.get("REMOTE_LORA"):
    cmd += ["--lora-dir", env["REMOTE_LORA"]]
if stage == "gen_batch" and os.path.exists("/content/batch_spec.json"):
    b64 = base64.b64encode(open("/content/batch_spec.json", "rb").read()).decode("ascii")
    cmd += ["--batch-spec", "b64:" + b64]
with open(f"{out_d}/stage_{stage}.log", "w") as lf:
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
open(f"{out_d}/stage_{stage}.pid", "w").write(str(proc.pid))
print("LAUNCHED", stage, proc.pid)
PYEOF

cat > "$TMP_WORK/poll.py" << 'PYEOF'
import os
stage = os.environ["ASMR_STAGE"]
out_d = "/content/pipeline_out"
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

echo "[4/5] 啟動階段 [$MODE]..."
retry_cmd 120 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/launch.py" --timeout 60 \
  --env "HF_TOKEN=$HF_TOKEN" --env "ASMR_STAGE=$MODE" --env "REMOTE_DS=$REMOTE_DS" \
  --env "REMOTE_LORA=$REMOTE_LORA" --env "TRAIN_STEPS=$TRAIN_STEPS" \
  --env "MID_PROBE_STEP=$MID_PROBE_STEP" --env "INFER_STEPS=$INFER_STEPS"

cf=0
for ((i=1; i<=540; i++)); do
  sleep 20
  if po="$(timeout --kill-after=15 90 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/poll.py" --timeout 60 --env "ASMR_STAGE=$MODE" 2>&1)"; then
    cf=0
  else
    cf=$((cf+1))
    if (( cf >= 8 )); then echo "失聯過多，中止" >&2; exit 1; fi
    continue
  fi
  echo "$po" | grep -v "^STAGE_STILL_RUNNING\[$MODE\]$" || true
  if echo "$po" | grep -q "STAGE_EXITED\[$MODE\] flag_ok=True"; then break; fi
  if echo "$po" | grep -q "STAGE_EXITED\[$MODE\] flag_ok=False"; then echo "階段 $MODE 失敗" >&2; exit 1; fi
  if (( i == 540 )); then echo "階段 $MODE 逾時" >&2; exit 1; fi
done

echo "[5/5] 下載產出至 $OUT_DIR..."
mkdir -p "$OUT_DIR"
if [[ "$MODE" == "train_lick" || "$MODE" == "train_tools" || "$MODE" == "train_rapid_rub" ]]; then
  cat > "$TMP_WORK/pack_train.py" << 'PYEOF'
import os, subprocess
subprocess.run("tar -czf /content/pipeline_out/lora_ema.tar.gz -C /content/pipeline_out lora_ema", shell=True, check=True)
subprocess.run("tar -czf /content/pipeline_out/probes.tar.gz -C /content/pipeline_out probes", shell=True, check=True)
mid = os.environ.get("MID_PROBE_STEP", "")
if mid and os.path.isdir(f"/content/pipeline_out/lora_ema_step{mid}"):
    subprocess.run(f"tar -czf /content/pipeline_out/lora_ema_mid.tar.gz -C /content/pipeline_out lora_ema_step{mid}", shell=True, check=True)
print("PACK_TRAIN_OK")
PYEOF
  retry_cmd 180 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/pack_train.py" --timeout 150 --env "MID_PROBE_STEP=$MID_PROBE_STEP"
  retry_cmd 300 "$COLAB_BIN" download -s "$SESSION" "/content/pipeline_out/lora_ema.tar.gz" "$TMP_WORK/lora_ema.tar.gz"
  rm -rf "$OUT_DIR/lora_ema"
  tar -xzf "$TMP_WORK/lora_ema.tar.gz" -C "$OUT_DIR"
  if retry_cmd 300 "$COLAB_BIN" download -s "$SESSION" "/content/pipeline_out/lora_ema_mid.tar.gz" "$TMP_WORK/lora_ema_mid.tar.gz" 2>/dev/null; then
    tar -xzf "$TMP_WORK/lora_ema_mid.tar.gz" -C "$OUT_DIR"
  fi
  retry_cmd 240 "$COLAB_BIN" download -s "$SESSION" "/content/pipeline_out/probes.tar.gz" "$TMP_WORK/probes.tar.gz"
  tar -xzf "$TMP_WORK/probes.tar.gz" -C "$OUT_DIR"
  retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/pipeline_out/probe_metrics.json" "$OUT_DIR/probe_metrics.json"
  retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/pipeline_out/train_metrics.json" "$OUT_DIR/train_metrics.json"
else
  cat > "$TMP_WORK/pack_gen.py" << 'PYEOF'
import subprocess
subprocess.run("tar -czf /content/pipeline_out/chunks.tar.gz -C /content/pipeline_out chunks", shell=True, check=True)
print("PACK_GEN_OK")
PYEOF
  retry_cmd 180 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/pack_gen.py" --timeout 150
  retry_cmd 360 "$COLAB_BIN" download -s "$SESSION" "/content/pipeline_out/chunks.tar.gz" "$TMP_WORK/chunks.tar.gz"
  tar -xzf "$TMP_WORK/chunks.tar.gz" -C "$OUT_DIR"
  retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/pipeline_out/batch_meta.json" "$OUT_DIR/batch_meta.json"
fi

timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
"$COLAB_BIN" usage
echo "PIPELINE_${MODE}_DONE"
