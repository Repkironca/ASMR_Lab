#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
COLAB_BIN="${COLAB_BIN:-colab}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
LORA_DIR="${ASMR_V6_LORA_DIR:-$PROJECT_DIR/models/lora_lick_v6/lora_ema}"
OUT_DIR="${ASMR_V6_PROBE_OUT:-$PROJECT_DIR/data/tmp/v6_probe}"
ENV_FILE="$PROJECT_DIR/.env"
SESSION="asmr-v6-probe"

if [[ -z "${HF_TOKEN:-}" && -f "$ENV_FILE" ]]; then
  HF_TOKEN="$(grep -E '^HF_TOKEN=' "$ENV_FILE" | tail -n 1 | cut -d'=' -f2- | tr -d "\r\"'" | xargs || true)"
fi
if [[ -z "${HF_TOKEN:-}" || "$HF_TOKEN" == "hf_your_token_here" ]]; then
  echo "錯誤：尚未設定有效的 HF_TOKEN。" >&2
  exit 1
fi
if [[ ! -f "$LORA_DIR/adapter_model.safetensors" ]]; then
  echo "錯誤：找不到 LoRA v6 權重：$LORA_DIR/adapter_model.safetensors" >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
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

echo "[1/4] 打包 LoRA v6 權重..."
tar -czf "$TMP_WORK/lora_ema.tar.gz" -C "$(dirname "$LORA_DIR")" "$(basename "$LORA_DIR")"

echo "[2/4] 申請 Colab GPU (G4 -> A100 -> L4 -> T4 high-mem -> T4)..."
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

echo "[3/4] 安裝依賴並上傳權重與探針腳本..."
cat > "$TMP_WORK/setup_p.py" << 'PYEOF'
import os, subprocess, sys
os.makedirs("/content/probe_out", exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "diffusers", "transformers", "accelerate", "peft", "sentencepiece", "protobuf", "torchsde", "soundfile", "scipy", "huggingface_hub"], check=True)
import diffusers, peft, torch
print("PROBE_DEPS_OK", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
PYEOF
retry_cmd 360 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/setup_p.py" --timeout 330
retry_cmd 180 "$COLAB_BIN" upload -s "$SESSION" "$TMP_WORK/lora_ema.tar.gz" "/content/lora_ema.tar.gz"
retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/step2_train_v3_and_gen20min.py" "/content/step2_train_v3_and_gen20min.py"
retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/probe_lora_v6.py" "/content/probe_lora_v6.py"

cat > "$TMP_WORK/run_p.py" << 'PYEOF'
import os, subprocess, sys
subprocess.run("tar -xzf /content/lora_ema.tar.gz -C /content", shell=True, check=True)
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
env["PYTHONPATH"] = "/content"
cmd = [sys.executable, "-u", "/content/probe_lora_v6.py", "--lora-dir", "/content/lora_ema", "--out-dir", "/content/probe_out", "--hf-token", env["HF_TOKEN"]]
subprocess.run(cmd, env=env, check=True)
PYEOF
retry_cmd 600 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/run_p.py" --timeout 570 --env "HF_TOKEN=$HF_TOKEN"

echo "[4/4] 下載 6 段探針音檔與數據..."
for fn in probe_L_cfg20.flac probe_L_cfg30.flac probe_L_cfg40.flac probe_L_cfg50.flac probe_R_cfg25.flac probe_R_cfg35.flac probe_metrics.json; do
  retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/probe_out/$fn" "$OUT_DIR/$fn"
done

echo "V6_PROBE_PIPELINE_DONE"
timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
"$COLAB_BIN" usage
