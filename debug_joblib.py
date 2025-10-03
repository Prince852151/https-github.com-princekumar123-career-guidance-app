import joblib, traceback, os
p = "trained_career_model.pkl"
print("LOAD with joblib from:", os.path.abspath(p))
try:
    m = joblib.load(p)
    print("joblib.load OK:", type(m))
except Exception as e:
    print("joblib.load EXC:", repr(e))
    traceback.print_exc()
