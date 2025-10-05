from flask import Flask
import subprocess
import os
import socket
import time

app = Flask(__name__)

def is_port_open(port, host="0.0.0.0"):
    """Return True if something is listening on the given port (localhost check)."""
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except Exception:
        return False

@app.route("/")
def run_streamlit():
    # Use PORT env if set (deployment), fallback to 8501 for local dev
    port = int(os.environ.get("PORT", 8501))

    # If Streamlit already running on that port, don't start another process
    if is_port_open(port, "127.0.0.1") or is_port_open(port, "0.0.0.0"):
        return f"Streamlit is already running on port {port}"

    # Start Streamlit as a headless subprocess
    try:
        subprocess.Popen(
            [
                "streamlit", "run", "career_stream_predictor.py",
                "--server.port", str(port),
                "--server.address", "0.0.0.0",
                "--server.headless", "true"
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        # brief wait to give process a chance to bind the port (optional)
        for _ in range(10):
            if is_port_open(port, "127.0.0.1") or is_port_open(port, "0.0.0.0"):
                return f"Streamlit started and is available on port {port}"
            time.sleep(0.3)
        return f"Streamlit process started (port {port}) — it may take a few seconds to become available."
    except Exception as e:
        return f"Failed to start Streamlit: {e}", 500

if __name__ == "__main__":
    # Flask listens on deployment PORT (fallback 8080 locally)
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)
