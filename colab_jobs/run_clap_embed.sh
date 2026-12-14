#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
COLAB_BIN="${COLAB_BIN:-colab}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
PACK_DIR="${ASMR_PACK_DIR:-$PROJECT_DIR/data/tmp/clap_pack_48k}"
LIB_DIR="${ASMR_LIB_DIR:-$PROJECT_DIR/data/master_library}"
CLAP_BATCH="${ASMR_CLAP_BATCH:-32}"
PACK_PARENT="$(dirname "$PACK_DIR")"
PACK_BASE="$(basename "$PACK_DIR")"
SESSION="asmr-t4-clap"

if [[ ! -f "$PACK_DIR/metadata.jsonl" ]] || [[ ! -f "$PACK_DIR/candidate_bank.json" ]]; then
  echo "錯誤：找不到 48kHz 打包檔 $PACK_DIR/metadata.jsonl 或 candidate_bank.json" >&2
  exit 1
fi

mkdir -p "$LIB_DIR"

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

echo "[2/6] 打包 48kHz OGG 輕量包 $PACK_BASE..."
tar -cf "$TMP_WORK/clap_pack.tar" -C "$PACK_PARENT" "$PACK_BASE/metadata.jsonl" "$PACK_BASE/candidate_bank.json" "$PACK_BASE/clips"
split -b 25M "$TMP_WORK/clap_pack.tar" "$TMP_WORK/cp_part_"
rm -f "$TMP_WORK/clap_pack.tar"

echo "[3/6] 開啟 Colab T4 GPU ($SESSION)..."
timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
retry_cmd 120 "$COLAB_BIN" new -s "$SESSION" --gpu T4

echo "[4/6] 檢查環境與 CLAP 依賴..."
cat > "$TMP_WORK/check_env.py" << 'PYEOF'
import os
os.makedirs("/content/cp_parts", exist_ok=True)
os.makedirs("/content/clap_out", exist_ok=True)
missing = []
for pkg in ("torch", "soundfile", "transformers"):
    try:
        __import__(pkg)
    except Exception:
        missing.append(pkg)
try:
    from transformers import ClapModel, ClapProcessor
except Exception:
    if "transformers" not in missing:
        missing.append("transformers")
print("MISSING:", ",".join(missing))
PYEOF
env_out="$(retry_cmd 90 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/check_env.py" --timeout 60)"
echo "$env_out"
if echo "$env_out" | grep -q "MISSING: [^[:space:]]"; then
  echo "  安裝缺少依賴..."
  retry_cmd 180 "$COLAB_BIN" install -s "$SESSION" transformers soundfile torch
fi

echo "[5/6] 上傳 OGG 分塊並啟動背景 CLAP 特徵提取..."
for part in "$TMP_WORK"/cp_part_*; do
  bname="$(basename "$part")"
  echo "  上傳分塊 $bname..."
  retry_cmd 90 "$COLAB_BIN" upload -s "$SESSION" "$part" "/content/cp_parts/$bname"
done

cat > "$TMP_WORK/extract_and_launch.py" << PYEOF
import os, subprocess
subprocess.run("cat /content/cp_parts/cp_part_* | tar -xf - -C /content && rm -rf /content/cp_parts", shell=True, check=True)
env = os.environ.copy()
env["ASMR_CLAP_PACK_DIR"] = "/content/${PACK_BASE}"
env["ASMR_CLAP_OUT_DIR"] = "/content/clap_out"
env["ASMR_CLAP_BATCH"] = "${CLAP_BATCH}"
env["PYTHONUNBUFFERED"] = "1"
with open("/content/clap_out/clap.log", "w") as logf:
    proc = subprocess.Popen(
        ["python3", "-u", "/content/step_clap_embed.py"],
        stdout=logf,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
with open("/content/clap_out/clap.pid", "w") as pidf:
    pidf.write(str(proc.pid))
print("CLAP_LAUNCHED_PID:", proc.pid)
PYEOF
retry_cmd 120 "$COLAB_BIN" upload -s "$SESSION" "$SCRIPT_DIR/step_clap_embed.py" "/content/step_clap_embed.py"
retry_cmd 150 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/extract_and_launch.py" --timeout 120

cat > "$TMP_WORK/poll_clap.py" << 'PYEOF'
import os
pid = int(open("/content/clap_out/clap.pid").read().strip())
state_file = "/content/clap_out/last_offset.txt"
offset = int(open(state_file).read().strip()) if os.path.exists(state_file) else 0
if os.path.exists("/content/clap_out/clap.log"):
    with open("/content/clap_out/clap.log", "r", encoding="utf-8", errors="replace") as f:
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
done_file = os.path.exists("/content/clap_out/clap_embeddings.npz") and os.path.exists("/content/clap_out/clap_zeroshot.jsonl")
if not alive:
    print(f"\nCLAP_EXITED done={done_file}")
else:
    print("\nCLAP_RUNNING")
PYEOF

consec_fail=0
for ((p=1; p<=120; p++)); do
  sleep 15
  if poll_out="$(timeout --kill-after=15 60 "$COLAB_BIN" exec -s "$SESSION" -f "$TMP_WORK/poll_clap.py" --timeout 45 2>&1)"; then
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
  echo "$poll_out" | grep -v "^CLAP_RUNNING$" || true
  if echo "$poll_out" | grep -q "CLAP_EXITED done=True"; then
    echo "CLAP 嵌入提取完成！"
    break
  elif echo "$poll_out" | grep -q "CLAP_EXITED done=False"; then
    echo "CLAP 程序結束但找不到結果檔。" >&2
    exit 1
  fi
done

echo "[6/6] 下載 CLAP 嵌入與猜測結果並關閉 VM..."
retry_cmd 90 "$COLAB_BIN" download -s "$SESSION" "/content/clap_out/clap_embeddings.npz" "$LIB_DIR/clap_embeddings.npz"
retry_cmd 90 "$COLAB_BIN" download -s "$SESSION" "/content/clap_out/clap_zeroshot.jsonl" "$LIB_DIR/clap_zeroshot.jsonl"
timeout --kill-after=10 30 "$COLAB_BIN" stop -s "$SESSION" >/dev/null 2>&1 || true
"$COLAB_BIN" usage
