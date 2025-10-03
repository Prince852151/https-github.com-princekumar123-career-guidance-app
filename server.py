from flask import Flask
import subprocess
import os

app = Flask(__name__)

@app.route("/")
def run_streamlit():
    port = int(os.environ.get("PORT", 8501))
    
    # Start Streamlit as a subprocess
    subprocess.Popen(
        [
            "streamlit", "run", "career_stream_predictor.py",
            "--server.port", str(port),
            "--server.address", "0.0.0.0"
        ]
    )
    return f"Streamlit app is running on port {port}"

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
