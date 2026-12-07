"""Double-click launcher. Everything it writes stays in this project directory."""
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
if VENV_PYTHON.exists() and Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
    # Double-clicking start.py may use the global Python; relaunch inside the project venv.
    os.execv(str(VENV_PYTHON), [str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]])
LOGS = ROOT / "logs"
LOGS.mkdir(exist_ok=True)
MARKER = LOGS / "app-process.json"

# Streamlit 1.67 can start its Uvicorn worker with the base interpreter on Windows.
# Put this venv's packages on PYTHONPATH so that worker does not import the
# mismatched global pandas/numpy combination.
SITE_PACKAGES = ROOT / ".venv" / "Lib" / "site-packages"
os.environ["PYTHONPATH"] = os.pathsep.join(
    part for part in (str(SITE_PACKAGES), os.environ.get("PYTHONPATH", "")) if part
)


def healthy(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=1) as response:
            return response.read().strip() == b"ok"
    except OSError:
        return False


def main():
    port = None
    if MARKER.exists():
        saved = json.loads(MARKER.read_text(encoding="utf-8"))
        if healthy(saved["port"]):
            port = saved["port"]
    if port is None:
        for candidate in range(8514, 8524):
            with socket.socket() as probe:
                try:
                    probe.bind(("127.0.0.1", candidate))
                except OSError:
                    continue
            port = candidate
            break
        if port is None:
            raise SystemExit("8514–8523 端口均被占用，请先关闭之前的本项目服务。")
        with (LOGS / "app.log").open("a", encoding="utf-8") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "streamlit", "run", str(ROOT / "app.py"), "--server.headless=true", "--server.address=127.0.0.1", f"--server.port={port}"],
                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
            )
        MARKER.write_text(json.dumps({"pid": process.pid, "port": port, "project": str(ROOT)}, ensure_ascii=False), encoding="utf-8")
        for _ in range(100):
            if healthy(port):
                break
            if process.poll() is not None:
                raise SystemExit("应用未能启动，请查看 logs/app.log。")
            time.sleep(.2)
        else:
            raise SystemExit("启动等待较久，请查看 logs/app.log 后重试。")
    url = f"http://127.0.0.1:{port}"
    print(url)
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)


if __name__ == "__main__":
    main()
