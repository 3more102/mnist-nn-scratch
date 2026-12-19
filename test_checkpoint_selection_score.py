"""Check the selected checkpoint's score through the two public CLIs."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize("val_size, split", [(0, "train"), (4, "val")])
def test_checkpoint_selection_measures_the_saved_endpoint(tmp_path, val_size, split):
    root = Path(__file__).resolve().parent
    for name in ("train.py", "evaluate.py", "data.py", "augment.py"):
        shutil.copyfile(root / name, tmp_path / name)
    shutil.copytree(root / "nn", tmp_path / "nn", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "data").mkdir()
    rng = np.random.default_rng(123)
    x = rng.integers(0, 256, (22, 4, 4), dtype=np.uint8)
    y = (x[:, 0, :].astype(int).sum(axis=1) > x[:, -1, :].astype(int).sum(axis=1))
    y = y.astype(np.uint8)
    np.savez(tmp_path / "data" / "mnist.npz", x_train=x[:16], y_train=y[:16],
             x_test=x[16:], y_test=y[16:])

    def run(*args):
        return subprocess.run([sys.executable, *args], cwd=tmp_path, check=True,
                              capture_output=True, text=True).stdout

    training = run("train.py", "--epochs", "2", "--val-size", str(val_size),
                   "--seed", "0", "--batch-size", "4", "--hidden", "5",
                   "--no-batchnorm", "--dropout", "0.75", "--out", "local.npz")
    evaluation = run("evaluate.py", "--split", split, "--checkpoint", "local.npz")

    selected = re.search(rf"^best {split} ([\d.]+)% at epoch (\d+)$", training, re.M)
    observed = re.search(rf"^{split} accuracy ([\d.]+)%", evaluation, re.M)
    assert selected and observed, (training, evaluation)
    assert float(selected[1]) == float(observed[1])
    assert "test accuracy" in training
