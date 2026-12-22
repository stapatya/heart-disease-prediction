import subprocess
import sys
import time

backend = subprocess.Popen([
    sys.executable, "-m", "uvicorn",
    "main:app",
    "--host", "127.0.0.1",
    "--port", "8000"
])

time.sleep(3)

try:
    subprocess.run([
        sys.executable, "-m", "streamlit",
        "run", "app.py",
        "--server.address=0.0.0.0",
        "--server.port=8501"
    ], check=True)
finally:
    backend.terminate()
    backend.wait()