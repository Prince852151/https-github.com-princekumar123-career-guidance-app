# debug_joblib.py
import joblib, traceback, os
p = "trained_career_model.pkl"
print("LOAD with joblib from:", os.path.abspath(p))
try:
    m = joblib.load(p)
    print("joblib.load OK:", type(m))
    # Optionally print keys if it's a dict
    if isinstance(m, dict):
        print("Keys in loaded dict:", list(m.keys()))
except Exception as e:
    print("joblib.load EXC:", repr(e))
    traceback.print_exc()
