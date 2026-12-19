"""
overnight.py — unattended overnight batch.

  1. Keep Windows awake for the duration (self-reverting; no permanent power change).
  2. Generate the no-aug training set if missing (prep_noaug_train.py) -- the
     expensive ECG re-processing that enables the 55s-augmentation ablation.
  3. Run the FULL 5-factor x 5-seed ablation, RESUMABLE via ablation_seeds.csv.

Safe to relaunch at any time: step 2 is skipped if the file exists, step 3 skips
any (seed, config) already in the CSV. So even if the machine is interrupted,
re-running this script continues from where it stopped.
"""
import os
import sys
import subprocess

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

# 1. Suppress idle sleep while THIS process is alive (auto-reverts on exit; also
#    covers battery, unlike powercfg -ac). Belt-and-suspenders with the powercfg
#    changes made alongside this script.
if sys.platform == "win32":
    try:
        import ctypes
        ES_CONTINUOUS = 0x80000000
        ES_SYSTEM_REQUIRED = 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        print("Sleep suppression ON (reverts automatically when this process exits).", flush=True)
    except Exception as e:
        print(f"(could not set sleep suppression: {e})", flush=True)

# 2. No-aug dataset (expensive ECG re-processing) if not already present.
FIXEDCROP = "data/processed_train_dataset_fixedcrop.npz"
have_noaug = os.path.exists(FIXEDCROP)
if not have_noaug:
    print("\n=== [1/2] Generating no-aug dataset (prep_noaug_train.py) ===", flush=True)
    try:
        subprocess.run([sys.executable, "-u", "prep_noaug_train.py"], check=True)  # -u: live log output
        have_noaug = os.path.exists(FIXEDCROP)
    except Exception as e:
        print(f"no-aug prep FAILED ({e}); ablation will skip the no_random_aug factor.", flush=True)
else:
    print("no-aug dataset already present; skipping prep.", flush=True)

# 3. Full ablation, resumable.
from ablation import ABLATIONS, run_multiseed
configs = ABLATIONS if have_noaug else [c for c in ABLATIONS if c.name != "no_random_aug"]
SEEDS = [42, 0, 1, 2, 3]
print(f"\n=== [2/2] Ablation: {len(configs)} factors x {len(SEEDS)} seeds "
      f"({[c.name for c in configs]}) ===", flush=True)
run_multiseed(configs, epochs=10, seeds=SEEDS)
print("\n=== OVERNIGHT BATCH COMPLETE ===", flush=True)
