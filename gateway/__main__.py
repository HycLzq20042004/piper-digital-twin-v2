import argparse
import json
import os
import threading
import time
import urllib.request
import webbrowser

import uvicorn

URL = "http://127.0.0.1:8080"
AUTO_START_OPTIONS = {
    "headless": True,
    "accept_replay": False,
    "auto_collect": False,
    "task_preset": "cloth_folding",
    "cloth_asset": "tshirt_flat",
    "shirt_material": "heavy",
    "visual_preset": "studio_clean",
}


def gateway_status():
    try:
        with urllib.request.urlopen(URL + "/api/status", timeout=0.5) as response:
            return json.load(response)
    except (OSError, ValueError):
        return None


def gateway_pid():
    data = gateway_status()
    return data.get("gateway_pid") if data else None


def ensure_auto_started():
    data = gateway_status()
    if not data or data.get("state") not in ("offline", "exited"):
        return
    req = urllib.request.Request(
        URL + "/api/sim/start",
        data=json.dumps(AUTO_START_OPTIONS).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=3.0):
            pass
    except OSError:
        pass


def open_when_ready():
    for _ in range(100):
        if gateway_pid() == os.getpid():
            webbrowser.open(URL)
            return
        time.sleep(0.1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--open", action="store_true")
    parser.add_argument("--auto-start", action="store_true")
    args = parser.parse_args()
    if args.auto_start:
        os.environ["PIPER_AUTO_START"] = "1"
    if args.open and gateway_pid():
        if args.auto_start:
            ensure_auto_started()
        webbrowser.open(URL)
    else:
        if args.open:
            threading.Thread(target=open_when_ready, daemon=True).start()
        uvicorn.run(
            "gateway.app:app", host="127.0.0.1", port=8080, access_log=False, timeout_graceful_shutdown=2
        )
