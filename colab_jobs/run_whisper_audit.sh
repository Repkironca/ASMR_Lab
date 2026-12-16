#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
COLAB_BIN="${COLAB_BIN:-colab}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PACK_DIR="${ASMR_PACK_DIR:-$PROJECT_DIR/data/tmp/whisper_pack_16k}"
PACK_BASE="$(basename "$PACK_DIR")"
PACK_PARENT="$(dirname "$PACK_DIR")"
WHISPER_OUT_LOCAL="${ASMR_WHISPER_OUT_LOCAL:-$PROJECT_DIR/data/whisper_audit_v2.jsonl}"
WHISPER_LANG="${ASMR_WHISPER_LANG:-auto}"
SESSION="asmr-l4-whisper"

if [[ ! -f "$PACK_DIR/metadata.jsonl" ]]; then
  echo "錯誤：找不到 16kHz 打包檔 $PACK_DIR/metadata.jsonl" >&2
  exit 1
fi
mkdir -p "$(dirname "$WHISPER_OUT_LOCAL")"

echo "[1/6] 驗證 Google Colab CLI 登入狀態..."
if ! timeout --kill-after=15 30 "$COLAB_BIN" whoami >/dev/null 2>&1; then
  echo "尚未登入 Colab CLI，請先執行：wsl -d Ubuntu -- ~/.local/bin/colab sessions" >&2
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

echo "[2/6] 打包 16kHz OGG 輕量包 $PACK_BASE..."
tar -cf "$TMP_WORK/whisper_pack.tar" -C "$PACK_PARENT" "$PACK_BASE/metadata.jsonl" "$PACK_BASE/clips"
split -b 20M "$TMP_WORK/whisper_pack.tar" "$TMP_WORK/wp_part_"
rm -f "$TMP_WORK/whisper_pack.tar"

echo "[3/6] 開啟 Colab GPU ($SESSION，優先 L4 失敗自動切換 T4)..."
timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
if ! timeout --kill-after=15 90 "$COLAB_BIN" new -s "$SESSION" --gpu L4; then
  echo "L4 暫時無法配置，自動切換至 T4 GPU..."
  timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
  retry_cmd 90 "$COLAB_BIN" new -s "$SESSION" --gpu T4
fi

echo "[4/6] 安裝 Whisper 依賴..."
retry_cmd 180 "$COLAB_BIN" install -s "$SESSION" openai-whisper soundfile scipy
cat > "$TMP_WORK/prep.py" << 'PYEOF'
import os
os.makedirs("/content/wp_parts", exist_ok=True)
os.makedirs("/content/whisper_out", exist_ok=True)
print("PREP_OK")
PYEOF
retry_cmd 90 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/prep.py" --timeout 60

echo "[5/6] 上傳 OGG 分塊並啟動背景 Whisper turbo 掃描 (language=$WHISPER_LANG)..."
for part in "$TMP_WORK"/wp_part_*; do
  bname="$(basename "$part")"
  echo "  上傳分塊 $bname..."
  retry_cmd 90 "$COLAB_BIN" upload -s "$SESSION" "$part" "/content/wp_parts/$bname"
done

cat > "$TMP_WORK/extract_and_launch.py" << 'PYEOF'
import os, subprocess
subprocess.run("cat /content/wp_parts/wp_part_* | tar -xf - -C /content && rm -rf /content/wp_parts", shell=True, check=True)
pack_base = os.environ.get("ASMR_PACK_BASE", "whisper_pack_16k")
env = os.environ.copy()
env["ASMR_CLIPS_DIR"] = f"/content/{pack_base}/clips"
env["ASMR_METADATA_PATH"] = f"/content/{pack_base}/metadata.jsonl"
env["ASMR_WHISPER_OUT"] = "/content/whisper_out/whisper_audit_v2.jsonl"
env["PYTHONUNBUFFERED"] = "1"
with open("/content/whisper_out/whisper.log", "w") as logf:
    proc = subprocess.Popen(
        ["python3", "-u", "/content/step1b_whisper_audit.py"],
        stdout=logf,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
with open("/content/whisper_out/whisper.pid", "w") as pidf:
    pidf.write(str(proc.pid))
print("WHISPER_LAUNCHED_PID:", proc.pid)
PYEOF
retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/step1b_whisper_audit.py" "/content/step1b_whisper_audit.py"
retry_cmd 150 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/extract_and_launch.py" --timeout 120 --env "ASMR_PACK_BASE=$PACK_BASE" --env "ASMR_WHISPER_LANG=$WHISPER_LANG"

cat > "$TMP_WORK/poll_whisper.py" << 'PYEOF'
import os
pid = int(open("/content/whisper_out/whisper.pid").read().strip())
state_file = "/content/whisper_out/last_offset.txt"
offset = int(open(state_file).read().strip()) if os.path.exists(state_file) else 0
if os.path.exists("/content/whisper_out/whisper.log"):
    with open("/content/whisper_out/whisper.log", "r", encoding="utf-8", errors="replace") as f:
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
done_file = os.path.exists("/content/whisper_out/whisper_audit_v2.jsonl")
if not alive:
    print(f"\nWHISPER_EXITED done={done_file}")
else:
    print("\nWHISPER_RUNNING")
PYEOF

consec_fail=0
for ((p=1; p<=120; p++)); do
  sleep 20
  if poll_out="$(timeout --kill-after=15 60 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/poll_whisper.py" --timeout 45 2>&1)"; then
    consec_fail=0
  else
    consec_fail=$((consec_fail + 1))
    echo "  [輪詢警告] 暫時無法連線 (${consec_fail}/6)..."
    if (( consec_fail >= 6 )); then
      echo "連續失聯超過上限，中止。" >&2
      exit 1
    fi
    continue
  fi
  echo "$poll_out" | grep -v "^WHISPER_RUNNING$" || true
  if echo "$poll_out" | grep -q "WHISPER_EXITED done=True"; then
    echo "Whisper turbo 全量掃描順利完成！"
    break
  elif echo "$poll_out" | grep -q "WHISPER_EXITED done=False"; then
    echo "Whisper 程序結束但找不到結果檔。" >&2
    exit 1
  fi
done

echo "[6/6] 下載 Whisper 掃描結果並關閉 VM..."
retry_cmd 90 "$COLAB_BIN" download -s "$SESSION" "/content/whisper_out/whisper_audit_v2.jsonl" "$WHISPER_OUT_LOCAL"
timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
"$COLAB_BIN" usage
