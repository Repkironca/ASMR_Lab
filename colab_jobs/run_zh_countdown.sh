#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
COLAB_BIN="${COLAB_BIN:-colab}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SCRIPT_JSON="${ASMR_COUNTDOWN_SCRIPT:-$PROJECT_DIR/data/tmp/countdown_script.json}"
OUT_LOCAL="${ASMR_COUNTDOWN_OUT:-$PROJECT_DIR/data/tmp/countdown_voices}"
TTS_MODEL="${ASMR_TTS_MODEL:-Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice}"
ENV_FILE="$PROJECT_DIR/.env"
SESSION="asmr-l4-tts"

if [[ -z "${HF_TOKEN:-}" && -f "$ENV_FILE" ]]; then
  HF_TOKEN="$(grep -E '^HF_TOKEN=' "$ENV_FILE" | tail -n 1 | cut -d'=' -f2- | tr -d "\r\"'" | xargs || true)"
fi
if [[ ! -f "$SCRIPT_JSON" ]]; then
  echo "錯誤：找不到腳本 $SCRIPT_JSON" >&2
  exit 1
fi

echo "[1/6] 驗證 Google Colab CLI 登入狀態..."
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

echo "[2/6] 開啟 Colab GPU ($SESSION，優先 L4 失敗自動切換 T4)..."
timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
if ! COLAB_CLI_RETRIES=1 timeout --kill-after=10 45 "$COLAB_BIN" new -s "$SESSION" --gpu L4; then
  echo "L4 暫時無法配置，自動切換至 T4 GPU..."
  timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
  retry_cmd 90 "$COLAB_BIN" new -s "$SESSION" --gpu T4
fi

echo "[3/6] 安裝 sox + qwen-tts 依賴..."
cat > "$TMP_WORK/setup_env.py" << 'PYEOF'
import subprocess
subprocess.run("apt-get update -qq && apt-get install -y -qq sox libsox-fmt-all", shell=True, check=True)
subprocess.run("pip install -q -U qwen-tts soundfile scipy transformers accelerate huggingface_hub", shell=True, check=True)
import qwen_tts
print("QWEN_TTS_SETUP_OK")
PYEOF
retry_cmd 420 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/setup_env.py" --timeout 390

echo "[4/6] 上傳中文耳語腳本與合成程式..."
retry_cmd 90 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_JSON" "/content/countdown_script.json"
retry_cmd 90 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/step4_gen_zh_countdown.py" "/content/step4_gen_zh_countdown.py"

echo "[5/6] 在背景執行 Qwen3-TTS 中文倒數耳語生成 (sdpa) 並即時輪詢日誌..."
cat > "$TMP_WORK/launch_tts.py" << 'PYEOF'
import os, subprocess
env = os.environ.copy()
env["PYTHONUNBUFFERED"] = "1"
if os.path.exists("/content/countdown_voices.tar.gz"):
    os.remove("/content/countdown_voices.tar.gz")
with open("/content/tts.log", "w") as logf:
    proc = subprocess.Popen(
        ["python3", "-u", "/content/step4_gen_zh_countdown.py"],
        stdout=logf,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
with open("/content/tts.pid", "w") as pidf:
    pidf.write(str(proc.pid))
if os.path.exists("/content/tts.offset"):
    os.remove("/content/tts.offset")
print("LAUNCHED_TTS_PID:", proc.pid)
PYEOF
retry_cmd 90 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/launch_tts.py" --timeout 60 --env "ASMR_TTS_MODEL=$TTS_MODEL" --env "HF_TOKEN=${HF_TOKEN:-}"

cat > "$TMP_WORK/poll_tts.py" << 'PYEOF'
import os, subprocess
pid = int(open("/content/tts.pid").read().strip())
state_file = "/content/tts.offset"
offset = int(open(state_file).read().strip()) if os.path.exists(state_file) else 0
if os.path.exists("/content/tts.log"):
    with open("/content/tts.log", "r", encoding="utf-8", errors="replace") as f:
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
report_ok = os.path.exists("/content/countdown_voices/countdown_voice_report.json")
if not alive:
    if report_ok:
        subprocess.run("tar -czf /content/countdown_voices.tar.gz -C /content countdown_voices", shell=True, check=True)
    print(f"\nTTS_EXITED report_ok={report_ok}")
else:
    print("\nTTS_STILL_RUNNING")
PYEOF

for ((p=1; p<=60; p++)); do
  sleep 20
  if poll_out="$(timeout --kill-after=15 60 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/poll_tts.py" --timeout 45 2>&1)"; then
    :
  else
    echo "  [輪詢警告] 連線逾時 ($p/60)..."
    continue
  fi
  echo "$poll_out" | grep -v "^TTS_STILL_RUNNING$" || true
  if echo "$poll_out" | grep -q "TTS_EXITED report_ok=True"; then
    echo "Qwen3-TTS 中文倒數耳語生成並打包完成！"
    break
  elif echo "$poll_out" | grep -q "TTS_EXITED report_ok=False"; then
    echo "TTS 程序異常結束（找不到 countdown_voice_report.json），中止。" >&2
    exit 1
  fi
  if (( p == 60 )); then
    echo "TTS 超過輪詢上限時間。" >&2
    exit 1
  fi
done

echo "[6/6] 下載倒數語音包並關閉 VM..."
mkdir -p "$OUT_LOCAL"
retry_cmd 120 "$COLAB_BIN" download -s "$SESSION" "/content/countdown_voices.tar.gz" "$TMP_WORK/countdown_voices.tar.gz"
tar -xzf "$TMP_WORK/countdown_voices.tar.gz" -C "$(dirname "$OUT_LOCAL")"

timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
"$COLAB_BIN" usage
