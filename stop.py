import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
marker = ROOT / "logs" / "app-process.json"
if not marker.exists():
    print("没有找到本项目的运行记录。")
    raise SystemExit(0)
saved = json.loads(marker.read_text(encoding="utf-8"))
pid = int(saved["pid"])
command = ("[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; "
           f"Get-CimInstance Win32_Process -Filter 'ProcessId = {pid}' | "
           "Select-Object ExecutablePath,CommandLine | ConvertTo-Json -Compress")
result = subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True)
details = json.loads(result.stdout.decode("utf-8-sig").strip() or "null")
if details:
    expected = (ROOT / ".venv" / "Scripts" / "python.exe").resolve()
    actual = Path(details.get("ExecutablePath") or "").resolve()
    if actual != expected or str(ROOT / "app.py").casefold() not in details.get("CommandLine", "").casefold():
        raise SystemExit("运行信息与本项目不符，已保留该进程。")
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], check=True)
marker.unlink(missing_ok=True)
print("养爬搭子已经停止，照护数据仍保存在 data 文件夹。")
