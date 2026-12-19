"""The training CLI must reject non-finite learning rates before creating files."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest


@pytest.mark.parametrize("lr, ok", [("nan", False), ("inf", False),
                                     ("-inf", False), ("0", True), ("0.01", True)])
def test_cli_learning_rate_is_finite(tmp_path, lr, ok):
    root = Path(__file__).resolve().parent
    for name in ("train.py", "data.py", "augment.py"):
        shutil.copyfile(root / name, tmp_path / name)
    shutil.copytree(root / "nn", tmp_path / "nn", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "data").mkdir()
    x = np.arange(40, dtype=np.uint8).reshape(10, 2, 2)
    y = np.arange(len(x), dtype=np.uint8) % 2
    np.savez(tmp_path / "data" / "mnist.npz", x_train=x[:8], y_train=y[:8],
             x_test=x[8:], y_test=y[8:])
    result = subprocess.run(
        [sys.executable, "train.py", f"--lr={lr}", "--epochs", "1", "--val-size", "2",
         "--batch-size", "2", "--hidden", "3", "--no-batchnorm", "--out", "local.npz"],
        cwd=tmp_path, text=True, capture_output=True,
    )
    checkpoint = tmp_path / "local.npz"
    history = tmp_path / "local_history.json"
    if not ok:
        assert result.returncode == 2, result.stdout + result.stderr
        assert "--lr must be finite" in result.stderr
        assert not checkpoint.exists() and not history.exists()
    else:
        assert result.returncode == 0, result.stderr
        with np.load(checkpoint, allow_pickle=False) as model:
            assert all(np.isfinite(model[key]).all() for key in model.files
                       if model[key].dtype.kind in "f")
        report = json.loads(history.read_text())
        assert np.isfinite(report["history"]["train_loss"]).all()
