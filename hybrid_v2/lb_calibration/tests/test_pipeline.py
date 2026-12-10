import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.chdir(os.path.join(os.path.dirname(__file__), ".."))
from pipeline import build, max_log_diff
def test_reproduces_all_stages():
    A1, A2, A3 = build()
    for A, p in ((A1, "expected/final_v5.csv"), (A2, "expected/final_dirs2.csv"), (A3, "expected/final_dirs3.csv")):
        assert max_log_diff(A, p) < 1e-9
if __name__ == "__main__":
    test_reproduces_all_stages(); print("OK")
