# debug_load.py
import os, pickle, traceback

p = "trained_career_model.pkl"
print("ABS:", os.path.abspath(p), "EXISTS:", os.path.exists(p), "SIZE:", os.path.getsize(p))
try:
    with open(p, "rb") as f:
        head = f.read(32)
    print("HEAD (32 bytes):", head)
except Exception as e:
    print("READ ERR:", e)

try:
    print("\nTrying plain pickle.load() ...")
    with open(p, "rb") as f:
        obj = pickle.load(f)
    print("pickle.load OK:", type(obj))
except Exception as e:
    print("pickle.load EXC:", repr(e))
    traceback.print_exc()
