"""Project-wide settings for P8 (graph AML on Elliptic)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "elliptic"
CLEAN = ROOT / "data" / "clean"
FIG = ROOT / "figures"
REPORT = ROOT / "report"
MODELS = ROOT / "models"

SEED = 42
GCN_SEEDS = [42, 43, 44, 45, 46]

TRAIN_STEPS = range(1, 35)      # 1-34 (train)
FIT_STEPS = range(1, 30)        # 1-29 (fit during tuning)
VAL_STEPS = range(30, 35)       # 30-34 (validation block)
TEST_STEPS = range(35, 50)      # 35-49 (test)
SHUTDOWN_STEP = 43              # dark-market closure
TOP_K = 50                      # alerts reviewed per step
N_BOOT = 1000

for p in (CLEAN, FIG, REPORT, MODELS):
    p.mkdir(parents=True, exist_ok=True)
