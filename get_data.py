#!/usr/bin/env python3
from pathlib import Path
from datetime import datetime
import subprocess
import platform
import time
import requests
import sys


# =========================
# CONFIG
# =========================
WIFI_SSID = "ESP32S3_MAIN"
WIFI_PASSWORD = "12345678"   # None if open network
ESP_URL = "http://192.168.4.1/data"
SAVE_DIR = Path("./esp_data")

CONNECT_WAIT_SEC = 5


# =========================
# WIFI CONNECT
# =========================

def connect_wifi_linux(ssid: str, password: str | None):
    cmd = ["nmcli", "device", "wifi", "connect", ssid]
    if password:
        cmd += ["password", password]
    subprocess.run(cmd, check=True)


def connect_wifi_windows(ssid: str):
    subprocess.run(
        ["netsh", "wlan", "connect", f"name={ssid}"],
        check=True,
        shell=True
    )


def connect_wifi_macos(ssid: str, password: str | None):
    interface = "en0"
    if password:
        cmd = ["networksetup", "-setairportnetwork", interface, ssid, password]
    else:
        cmd = ["networksetup", "-setairportnetwork", interface, ssid]
    subprocess.run(cmd, check=True)


def connect_wifi(ssid: str, password: str | None):
    system = platform.system().lower()

    if system == "linux":
        connect_wifi_linux(ssid, password)
    elif system == "windows":
        connect_wifi_windows(ssid)
    elif system == "darwin":
        connect_wifi_macos(ssid, password)
    else:
        raise RuntimeError("Unsupported OS")


# =========================
# WIFI DISCONNECT
# =========================

def disconnect_wifi():
    system = platform.system().lower()

    try:
        if system == "linux":
            subprocess.run(["nmcli", "networking", "off"], check=True)
            time.sleep(2)
            subprocess.run(["nmcli", "networking", "on"], check=True)

        elif system == "windows":
            subprocess.run(
                ["netsh", "wlan", "disconnect"],
                check=True,
                shell=True
            )

        elif system == "darwin":
            interface = "en0"
            subprocess.run(["networksetup", "-setairportpower", interface, "off"], check=True)
            time.sleep(2)
            subprocess.run(["networksetup", "-setairportpower", interface, "on"], check=True)

        else:
            print("Disconnect not supported on this OS")

    except Exception as e:
        print(f"Failed to disconnect Wi-Fi: {e}")


# =========================
# DOWNLOAD DATA
# =========================

def download_esp_data(url: str, save_dir: Path) -> Path:
    save_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%d%m%y_%H-%M-%S")
    file_path = save_dir / f"{timestamp}_espdata.csv"

    response = requests.get(url, timeout=10)
    response.raise_for_status()

    file_path.write_text(response.text, encoding="utf-8")
    return file_path


# =========================
# MAIN
# =========================

def main():
    try:
        print(f"Connecting to ESP32 Wi-Fi: {WIFI_SSID}")
        connect_wifi(WIFI_SSID, WIFI_PASSWORD)

        print(f"Waiting {CONNECT_WAIT_SEC} seconds...")
        time.sleep(CONNECT_WAIT_SEC)

        print("Downloading data...")
        saved_file = download_esp_data(ESP_URL, SAVE_DIR)

        print(f"Saved to: {saved_file.resolve()}")

    except Exception as e:
        print(f"Error: {e}")

    finally:
        print("Disconnecting from ESP32 Wi-Fi...")
        disconnect_wifi()
        print("Done.")


if __name__ == "__main__":
    main()