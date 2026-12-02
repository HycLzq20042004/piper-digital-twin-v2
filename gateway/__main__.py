import argparse
import json
import os
import threading
import time
import urllib.request
import webbrowser

import uvicorn

URL = "http://127.0.0.1:8080"


def gateway_pid():
    try:
        with urllib.request.urlopen(URL + "/api/status", timeout=0.5) as response:
            return json.load(response).get("gateway_pid")
    except (OSError, ValueError):
        return None


def open_when_ready():
    for _ in range(100):
        if gateway_pid() == os.getpid():
            webbrowser.open(URL)
            return
        time.sleep(0.1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    if args.open and gateway_pid():
        webbrowser.open(URL)
    else:
        if args.open:
            threading.Thread(target=open_when_ready, daemon=True).start()
        uvicorn.run(
            "gateway.app:app", host="127.0.0.1", port=8080, access_log=False, timeout_graceful_shutdown=2
        )
