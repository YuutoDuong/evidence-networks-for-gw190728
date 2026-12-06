"""Where things are.

ROOT is this repository; every script builds its output paths from it.  SCALAR_ENV is a checkout of
https://github.com/YuutoDuong/reanalysis-for-gw190728, whose package scalar_env (the cloud waveform
model, priors and data handling of the nested-sampling analysis) this code imports.  RUNS is the
folder that analysis ran in: outdir/<label>/ with its posteriors and the *.json result files that
08, 09 and the checks compare with.  Set them with the environment variables of the same names.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCALAR_ENV = Path(os.environ.get("SCALAR_ENV", ROOT.parent / "reanalysis-for-gw190728"))
RUNS = Path(os.environ.get("RUNS", SCALAR_ENV))
sys.path.insert(0, str(SCALAR_ENV))
