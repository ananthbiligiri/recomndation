"""Does everything: copies your files, installs, checks, then starts the API and the test screen."""
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOTS = [HERE.parent, HERE.parent.parent, Path.home() / "Documents" / "mnemonicx"]
PY = HERE / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def stop(message):
    print(f"\nSTOPPED: {message}")
    sys.exit(1)


def find(*places):
    return next((r / p for r in ROOTS for p in places if (r / p).exists()), None)


def setting(name):
    """Reads one line of .env without printing it."""
    f = HERE / ".env"
    for line in f.read_text(encoding="utf-8-sig").splitlines() if f.is_file() else []:
        if line.strip().startswith(name + "="):
            return line.split("=", 1)[1].strip()
    return ""


def free_port(p):
    while True:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", p)):
                return p
        p += 1


def copy_files():
    if not (HERE / "outapes_model.pt").is_file() and not setting("MODEL_PATH"):
        src = find("training/outapes_model.pt", "fashion_api_simple/outapes_model.pt")
        if not src:
            stop("outapes_model.pt was not found. Copy it from your training folder into this folder.")
        shutil.copy(src, HERE)
        print("Copied outapes_model.pt")
    if not setting("QDRANT_URL"):
        src = find("fashion_api_simple/.env")
        if src:
            shutil.copy(src, HERE / ".env")
            print("Copied your Qdrant settings")
        else:
            print("No Qdrant settings found, so outfits will come without products. Fill in .env to add them.")
    if not (HERE / "product_images.json").is_file():
        src = find("fashion_api_simple/product_images.json")
        if src:
            shutil.copy(src, HERE)
            print("Copied product_images.json")


def main():
    os.chdir(HERE)
    print("1/4  Your files")
    copy_files()
    print("\n2/4  Libraries")
    done = HERE / "venv" / "installed.txt"
    if not done.is_file():
        print("Installing. The first time takes several minutes.")
        if not PY.is_file():
            subprocess.run([sys.executable, "-m", "venv", "venv"], check=True)
        if subprocess.run([PY, "-m", "pip", "install", "-r", "requirements.txt"]).returncode:
            stop("The libraries did not install. Check your internet connection and start again.")
        done.write_text("ok")

    env = dict(os.environ, PYTHONWARNINGS="ignore", PYTHONIOENCODING="utf-8")
    images = find("retrival/images", "retrieval/images")
    if images and not setting("IMAGES_DIR"):
        env.setdefault("IMAGES_DIR", str(images))

    print("\n3/4  Check")
    checked = HERE / "venv" / "checked.txt"
    if setting("QDRANT_URL") and not checked.is_file():
        code = subprocess.run([PY, "check_setup.py"], env=env).returncode
        if code == 3 and input("Add the search index to Qdrant now? Your products don't change. (y/n) ").strip().lower() == "y":
            code = subprocess.run([PY, "check_setup.py", "--create-index"], env=env).returncode
        if code:
            print("Products are not ready yet. The API still starts, but outfits come without photos.")
        else:
            checked.write_text("ok")

    print("\n4/4  Starting")
    port, screen = free_port(8000), free_port(8501)
    url = f"http://localhost:{port}"
    running = [subprocess.Popen([PY, "-m", "uvicorn", "api:app", "--port", str(port)], env=env)]
    try:
        for _ in range(300):
            if running[0].poll() is not None:
                stop("The API did not start. The reason is shown above.")
            try:
                urllib.request.urlopen(url + "/health", timeout=2).read()
                break
            except OSError:
                time.sleep(1)
        else:
            stop("The API took too long to start.")
        running.append(subprocess.Popen([PY, "-m", "streamlit", "run", "streamlit_app.py", "--server.port", str(screen), "--server.headless", "true", "--server.address", "localhost",
                                         "--browser.gatherUsageStats", "false"], env=dict(env, API_URL=url)))
        time.sleep(4)
        print(f"\nREADY\n  Test screen: http://localhost:{screen}\n  API:         {url}/docs\nKeep this window open. Press Ctrl+C to stop.\n", flush=True)
        webbrowser.open(f"http://localhost:{screen}")
        while all(p.poll() is None for p in running):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in running:
            p.terminate()


if __name__ == "__main__":
    main()
