#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
COLAB_BIN="${COLAB_BIN:-colab}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
DATASET_NAME="${ASMR_DATASET_NAME:-dataset_raw}"
RAW_DATASET_DIR="$PROJECT_DIR/data/$DATASET_NAME"
VAE_OUT_LOCAL="$PROJECT_DIR/data/vae_ab_test"
WHISPER_OUT_LOCAL="$PROJECT_DIR/data/whisper_audit.jsonl"
ENV_FILE="$PROJECT_DIR/.env"
SESSION="asmr-l4-audit"

if [[ -z "${HF_TOKEN:-}" && -f "$ENV_FILE" ]]; then
  HF_TOKEN="$(grep -E '^HF_TOKEN=' "$ENV_FILE" | tail -n 1 | cut -d'=' -f2- | tr -d "\r\"'" | xargs || true)"
fi

if [[ -z "${HF_TOKEN:-}" || "$HF_TOKEN" == "hf_your_token_here" ]]; then
  echo "錯誤：尚未在 .env 設定有效的 HF_TOKEN。" >&2
  exit 1
fi

if [[ ! -f "$RAW_DATASET_DIR/metadata.jsonl" ]]; then
  echo "錯誤：找不到資料集 $RAW_DATASET_DIR/metadata.jsonl" >&2
  exit 1
fi

echo "[1/7] 驗證 Google Colab CLI 登入狀態..."
if ! "$COLAB_BIN" whoami >/dev/null 2>&1; then
  echo "尚未登入 Colab CLI，請先執行：wsl -d Ubuntu -- ~/.local/bin/colab sessions" >&2
  exit 1
fi

TMP_WORK="$(mktemp -d)"
cleanup() {
  echo "[清理] 釋放 Colab GPU 資源 ($SESSION)..."
  "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
  rm -rf "$TMP_WORK"
}
trap cleanup EXIT

echo "[2/7] 打包並分塊準備 $DATASET_NAME（每塊 15MB，避免單一請求過大）..."
tar -cf "$TMP_WORK/dataset_pack.tar" -C "$PROJECT_DIR/data" "$DATASET_NAME/metadata.jsonl" "$DATASET_NAME/clips"
split -b 15M "$TMP_WORK/dataset_pack.tar" "$TMP_WORK/ds_part_"
rm -f "$TMP_WORK/dataset_pack.tar"

echo "[3/7] 開啟 Colab L4 GPU ($SESSION)..."
"$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
"$COLAB_BIN" new -s "$SESSION" --gpu L4

echo "[4/7] 安裝 diffusers / whisper 依賴（不重裝 PyTorch）..."
"$COLAB_BIN" install -s "$SESSION" diffusers soundfile scipy huggingface_hub openai-whisper
echo 'import os; os.makedirs("/content/ds_parts", exist_ok=True); os.makedirs("/content/vae_ab_out", exist_ok=True); os.makedirs("/content/whisper_out", exist_ok=True)' | "$COLAB_BIN" exec -s "$SESSION" --timeout 0

echo "[5/7] 上傳分塊並解壓至 /content/$DATASET_NAME..."
for part in "$TMP_WORK"/ds_part_*; do
  bname="$(basename "$part")"
  echo "  上傳分塊 $bname..."
  "$COLAB_BIN" upload -s "$SESSION" "$part" "/content/ds_parts/$bname"
done
cat > "$TMP_WORK/extract_ds.py" << PYEOF
import subprocess
subprocess.run("cat /content/ds_parts/ds_part_* | tar -xf - -C /content && rm -rf /content/ds_parts", shell=True, check=True)
print("Extracted $DATASET_NAME OK")
PYEOF
"$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/extract_ds.py" --timeout 60

echo "[6/7] 執行 Stable Audio Open Stereo VAE 盲測 + Whisper turbo 全量聽寫掃描..."
"$COLAB_BIN" exec -s "$SESSION" -f "$SCRIPT_DIR/step1_vae_ab_test.py" --timeout 0 --env "HF_TOKEN=$HF_TOKEN" --env "ASMR_CLIPS_DIR=/content/$DATASET_NAME/clips" --env "ASMR_METADATA_PATH=/content/$DATASET_NAME/metadata.jsonl"
"$COLAB_BIN" exec -s "$SESSION" -f "$SCRIPT_DIR/step1b_whisper_audit.py" --timeout 0 --env "ASMR_CLIPS_DIR=/content/$DATASET_NAME/clips" --env "ASMR_METADATA_PATH=/content/$DATASET_NAME/metadata.jsonl"

echo "[7/7] 下載盲測音檔與 Whisper 掃描報告..."
mkdir -p "$VAE_OUT_LOCAL"
"$COLAB_BIN" download -s "$SESSION" "/content/vae_ab_out/vae_metrics.json" "$VAE_OUT_LOCAL/vae_metrics.json"
for idx in 1 2 3; do
  "$COLAB_BIN" download -s "$SESSION" "/content/vae_ab_out/vae_ab_orig_${idx}.flac" "$VAE_OUT_LOCAL/vae_ab_orig_${idx}.flac"
  "$COLAB_BIN" download -s "$SESSION" "/content/vae_ab_out/vae_ab_recon_${idx}.flac" "$VAE_OUT_LOCAL/vae_ab_recon_${idx}.flac"
done
"$COLAB_BIN" download -s "$SESSION" "/content/whisper_out/whisper_audit.jsonl" "$WHISPER_OUT_LOCAL"

echo "=== VAE 盲測指標 ==="
cat "$VAE_OUT_LOCAL/vae_metrics.json"
echo ""
echo "=== 完成並檢查剩餘額度 ==="
"$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
"$COLAB_BIN" usage
