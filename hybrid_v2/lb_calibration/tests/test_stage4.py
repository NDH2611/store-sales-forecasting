import os
import sys

CAL_DIR = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, CAL_DIR)
os.chdir(CAL_DIR)

from stage4 import build_all4  # noqa: E402
from pipeline import max_log_diff  # noqa: E402


def test_reproduces_all_4_stages():
    a1, a2, a3, a4 = build_all4()
    for frame, ref_path in (
        (a1, "expected/final_v5.csv"),
        (a2, "expected/final_dirs2.csv"),
        (a3, "expected/final_dirs3.csv"),
        (a4, "expected/final_dirs4.csv"),
    ):
        assert max_log_diff(frame, ref_path) < 1e-9


if __name__ == "__main__":
    test_reproduces_all_4_stages()
    print("OK")
