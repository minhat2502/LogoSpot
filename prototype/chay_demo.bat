@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Khong tim thay .venv\Scripts\python.exe trong thu muc prototype.
  echo Can cai moi truong theo README.md truoc khi chay demo.
  pause
  exit /b 1
)
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
".venv\Scripts\python.exe" -u -c "import pathlib,sys; p=pathlib.Path(sys.argv[1]); code=p.read_text(encoding='utf-8').rsplit('# === PYTHON DEMO ===',1)[1]; exec(compile(code,str(p),'exec'))" "%~f0"
if errorlevel 1 (
  echo.
  echo Demo chua khoi dong duoc. Xem thong bao o tren.
  pause
  exit /b 1
)
exit /b 0
# === PYTHON DEMO ===
import datetime
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser

HERE = Path.cwd()
URL = "http://127.0.0.1:8000"
SHA256 = "98ab54dc3de2800f97aef354b54209bdca8df72b671d9c5027466e49d7e0cdf4"
WEIGHTS = HERE.parent / "training/logospot_v6/08_v6_1_E6_E7_test_SAHI/checkpoint_prototype/e7_seed2026_best.pt"
LOG = HERE / "ket_qua/demo_server.log"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def health():
    try:
        with opener.open(URL + "/api/health", timeout=2) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        try:
            return json.load(error)
        except (ValueError, OSError):
            return {"error": "Cổng 8000 trả về dữ liệu không hợp lệ."}
    except (OSError, ValueError):
        return None


def ready(data):
    return (isinstance(data, dict) and data.get("ok") is True
            and data.get("status") == "ready" and data.get("n_classes") == 52
            and data.get("sha256") == SHA256
            and "RTX 3060" in str(data.get("device", "")))


def open_browser():
    print("Mô hình đã sẵn sàng. Mở " + URL, flush=True)
    if not webbrowser.open(URL):
        print("Không tự mở được trình duyệt. Bạn mở địa chỉ trên bằng tay.")


def main():
    print("LogoSpot — demo GPU bằng môi trường .venv", flush=True)
    print("Không cần kích hoạt venv hoặc chạy Docker.", flush=True)
    with socket.socket() as sock:
        sock.settimeout(1)
        occupied = sock.connect_ex(("127.0.0.1", 8000)) == 0
    if occupied:
        print("Cổng 8000 đang được dùng. Đang kiểm tra server hiện có…", flush=True)
        data = None
        for _ in range(15):
            data = health()
            if ready(data):
                print("Dùng lại server LogoSpot đang chạy; không tạo server thứ hai.")
                open_browser()
                return 0
            time.sleep(1)
        print("Server trên cổng 8000 chưa phải LogoSpot E7 GPU sẵn sàng.")
        print("Chi tiết:", data)
        print("Hãy kiểm tra/đóng server cũ rồi bấm lại chay_demo.bat. Không tự tắt tiến trình khác.")
        return 1
    if not WEIGHTS.is_file():
        print("Không tìm thấy checkpoint E7:", WEIGHTS)
        return 1
    env = os.environ.copy()
    env.update(LOGOSPOT_WEIGHTS=str(WEIGHTS), LOGOSPOT_SHA256=SHA256,
               LOGOSPOT_DEVICE="0", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    env.pop("LOGOSPOT_SKIP_LOAD", None)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    child = None
    try:
        with LOG.open("ab", buffering=0) as log:
            log.write(("\n=== Demo " + datetime.datetime.now().astimezone().isoformat() + " ===\n").encode("utf-8"))
            child = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "app:app", "--host", "127.0.0.1",
                 "--port", "8000", "--workers", "1"],
                cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            print("Đang nạp checkpoint và khởi động GPU (tối đa 120 giây)…", flush=True)
            deadline = time.monotonic() + 120
            data = None
            while time.monotonic() < deadline:
                if child.poll() is not None:
                    raise RuntimeError("Server đã thoát trước khi sẵn sàng.")
                data = health()
                if ready(data):
                    open_browser()
                    print("Giữ cửa sổ này trong lúc demo. Nhấn Ctrl+C để dừng.", flush=True)
                    return child.wait()
                if isinstance(data, dict) and data.get("error"):
                    raise RuntimeError("Không nạp được mô hình: " + str(data["error"]))
                time.sleep(0.5)
            raise RuntimeError("Hết thời gian đợi /api/health. Kết quả cuối: " + str(data))
    except KeyboardInterrupt:
        print("\nĐang dừng server do cửa sổ này khởi động…", flush=True)
        return 0
    except Exception as error:
        print("Lỗi:", error, flush=True)
        print("Nhật ký:", LOG, flush=True)
        try:
            print(LOG.read_text(encoding="utf-8", errors="replace")[-5000:])
        except OSError:
            pass
        return 1
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


raise SystemExit(main())
