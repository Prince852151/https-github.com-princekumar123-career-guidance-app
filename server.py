from flask import Flask
import subprocess
import os

app = Flask(__name__)

@app.route("/")
def run_streamlit():
    port = int(os.environ.get("PORT", 8501))

    # Check if Streamlit already running
    try:
        # Start Streamlit as a subprocess in headless mode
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
        return f"Streamlit app is starting on port {port}"
    except Exception as e:
        return f"Failed to start Streamlit: {e}"

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)
