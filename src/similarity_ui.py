"""Standalone local Web UI server for ASMR_Lab sliding-window audio similarity verifier."""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import threading
import urllib.parse
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import soundfile as sf

from .config_loader import get_ffmpeg_exe
from .similarity_checker import SUPPORTED_MEDIA_EXTS, compare_target_against_refs

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UI_HTML_PATH = Path(__file__).resolve().parent / "ui" / "similarity.html"

_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


def _resolve_repo_path(raw: str) -> Path:
    p = Path(raw)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    return p.resolve()


def _gather_presets() -> dict[str, Any]:
    targets: list[dict[str, Any]] = []
    for folder_rel, prefix in [("data/neural_demos", "純神經"), ("data/demos", "剪接對照")]:
        folder = PROJECT_ROOT / folder_rel
        if not folder.exists():
            continue
        for f in sorted(folder.glob("*.flac")) + sorted(folder.glob("*.wav")):
            try:
                dur = round(float(sf.info(str(f)).duration), 2)
            except Exception:
                dur = 0.0
            targets.append(
                {
                    "label": f"[{prefix}] {f.name}",
                    "path": f.relative_to(PROJECT_ROOT).as_posix(),
                    "duration_sec": dur,
                }
            )

    ref_dirs: list[dict[str, Any]] = []
    for rel, label in [
        ("data/audio", "全部原始 Training Data"),
        ("data/dataset_v2_train/clips", "淨化長窗訓練切片"),
        ("data/dataset_v2_clean/clips", "去人聲純淨切片"),
    ]:
        d = PROJECT_ROOT / rel
        if d.exists():
            cnt = sum(1 for p in d.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_MEDIA_EXTS)
            if cnt > 0:
                ref_dirs.append({"label": label, "path": rel, "count": cnt})

    return {"targets": targets, "ref_dirs": ref_dirs}


def _browse_directory(raw_dir: str | None) -> dict[str, Any]:
    target_dir = _resolve_repo_path(raw_dir) if raw_dir else PROJECT_ROOT
    if not target_dir.exists() or not target_dir.is_dir():
        target_dir = PROJECT_ROOT

    entries: list[dict[str, Any]] = []
    dirs: list[Path] = []
    files: list[Path] = []
    for item in sorted(target_dir.iterdir(), key=lambda x: x.name.lower()):
        if item.name.startswith(".") and item.name not in (".env",):
            continue
        if item.is_dir():
            dirs.append(item)
        elif item.is_file() and item.suffix.lower() in SUPPORTED_MEDIA_EXTS:
            files.append(item)

    for d in dirs:
        entries.append({"name": d.name, "path": str(d), "is_dir": True, "size_mb": 0.0})
    for f in files:
        entries.append(
            {
                "name": f.name,
                "path": str(f),
                "is_dir": False,
                "size_mb": round(f.stat().st_size / (1024**2), 2),
            }
        )

    parent = str(target_dir.parent) if target_dir.parent != target_dir else ""
    return {"current_dir": str(target_dir), "parent_dir": parent, "entries": entries}


def _render_wav_slice(path_str: str, start_sec: float, dur_sec: float) -> bytes:
    src = _resolve_repo_path(path_str)
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"找不到音訊：{src}")
    start_s = max(0.0, float(start_sec))
    dur_s = max(0.5, min(60.0, float(dur_sec)))

    if src.suffix.lower() in (".flac", ".wav", ".ogg"):
        try:
            info = sf.info(str(src))
            sr = int(info.samplerate)
            i0 = min(int(info.frames), int(round(start_s * sr)))
            n_read = min(int(info.frames) - i0, int(round(dur_s * sr)))
            if n_read > 0:
                with sf.SoundFile(str(src), mode="r") as f:
                    f.seek(i0)
                    arr = f.read(frames=n_read, dtype="float32", always_2d=True)
                buf = io.BytesIO()
                sf.write(buf, arr, sr, format="WAV", subtype="PCM_16")
                return buf.getvalue()
        except Exception:
            pass

    ffmpeg_exe = get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-v",
        "error",
        "-ss",
        f"{start_s:.3f}",
        "-t",
        f"{dur_s:.3f}",
        "-i",
        str(src),
        "-vn",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-f",
        "wav",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"無法擷取試聽切片：{src.name}")
    return proc.stdout


def _run_job_thread(job_id: str, params: dict[str, Any]) -> None:
    def _progress(pct: float, msg: str) -> None:
        with _JOBS_LOCK:
            if job_id in _JOBS:
                _JOBS[job_id]["progress_pct"] = round(float(pct), 1)
                _JOBS[job_id]["message"] = msg

    try:
        target = _resolve_repo_path(params["target"])
        refs = [_resolve_repo_path(r) for r in params["refs"]]
        res = compare_target_against_refs(
            target_path=target,
            ref_paths=refs,
            window_pct=float(params.get("window_pct", 2.0)),
            hop_ratio=float(params.get("hop_ratio", 0.5)),
            copy_hash_thr=float(params.get("copy_hash_thr", 45.0)),
            copy_mel_thr=float(params.get("copy_mel_thr", 65.0)),
            progress_cb=_progress,
        )
        with _JOBS_LOCK:
            _JOBS[job_id] = {
                "status": "done",
                "progress_pct": 100.0,
                "message": "比對完成",
                "result": res,
            }
    except Exception as exc:
        with _JOBS_LOCK:
            _JOBS[job_id] = {
                "status": "error",
                "progress_pct": 100.0,
                "message": f"發生錯誤：{exc}",
                "error": str(exc),
            }


class SimilarityUIHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the standalone audio similarity web UI and APIs."""

    server_version = "ASMR_Lab_SimilarityUI/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            html = UI_HTML_PATH.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if path == "/api/presets":
            self._send_json(_gather_presets())
            return

        if path == "/api/browse":
            raw_dir = qs.get("dir", [None])[0]
            self._send_json(_browse_directory(raw_dir))
            return

        if path.startswith("/api/job/"):
            job_id = path.split("/api/job/", 1)[1]
            with _JOBS_LOCK:
                job = _JOBS.get(job_id)
            if not job:
                self._send_json({"error": "Job not found"}, status=HTTPStatus.NOT_FOUND)
            else:
                self._send_json(job)
            return

        if path == "/api/audio_slice":
            try:
                raw_path = qs.get("path", [""])[0]
                start_s = float(qs.get("start", ["0"])[0])
                dur_s = float(qs.get("dur", ["6"])[0])
                wav_bytes = _render_wav_slice(raw_path, start_s, dur_s)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(wav_bytes)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            return

        self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/api/analyze":
            self._send_json({"error": "Not found"}, status=HTTPStatus.NOT_FOUND)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            if not payload.get("target") or not payload.get("refs"):
                raise ValueError("缺少 target 或 refs 參數")

            job_id = uuid.uuid4().hex[:12]
            with _JOBS_LOCK:
                _JOBS[job_id] = {"status": "running", "progress_pct": 1.0, "message": "初始化工作..."}
            th = threading.Thread(target=_run_job_thread, args=(job_id, payload), daemon=True)
            th.start()
            self._send_json({"job_id": job_id}, status=HTTPStatus.ACCEPTED)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)


def main() -> None:
    parser = argparse.ArgumentParser(description="啟動 ASMR_Lab 音訊抄襲檢驗器獨立 Web UI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="啟動伺服器但不自動開啟瀏覽器")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), SimilarityUIHandler)
    url = f"http://{args.host}:{args.port}/"
    print(f"ASMR_Lab Similarity UI running at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
