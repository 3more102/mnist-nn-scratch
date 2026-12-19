"""Regression tests for labels loaded from a local MNIST NPZ cache."""
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from data import load


def write_cache(path, train, test):
    train_x = np.arange(4 * len(train), dtype=np.uint8).reshape(-1, 2, 2)
    test_x = np.arange(4 * len(test), dtype=np.uint8).reshape(-1, 2, 2)
    np.savez(path, x_train=train_x, y_train=train, x_test=test_x, y_test=test)


@pytest.mark.parametrize("split", ["train", "test"])
@pytest.mark.parametrize("bad", [
    np.array([0, 1.75, 0, 1]),
    np.array([0, -1, 0, 1], dtype=np.int16),
    np.array([0, 2**63, 0, 1], dtype=np.uint64),
])
def test_label_ids_are_valid_before_conversion(tmp_path, split, bad):
    clean = np.array([0, 1, 0, 1], dtype=np.uint8)
    path = tmp_path / "mnist.npz"
    write_cache(path, bad if split == "train" else clean, bad if split == "test" else clean)
    with pytest.raises(ValueError, match=rf"{split} labels .* nonnegative int64"):
        load(str(path), val_size=1)


def test_int_labels_round_trip_and_test_only_class_is_retained(tmp_path):
    path = tmp_path / "mnist.npz"
    train = np.array([0, 1, 0, 1], dtype=np.int16)
    test = np.array([2, 0], dtype=np.uint64)
    write_cache(path, train, test)
    split = load(str(path), val_size=1)
    assert split["num_classes"] == 3
    np.testing.assert_array_equal(np.sort(np.r_[split["y_train"], split["y_val"]]),
                                  np.sort(train))
    np.testing.assert_array_equal(split["y_test"], test)
    assert all(split[key].dtype == np.int64 for key in ("y_train", "y_val", "y_test"))


def test_train_cli_does_not_train_on_silently_truncated_labels(tmp_path):
    root = Path(__file__).resolve().parent
    for name in ("train.py", "data.py", "augment.py"):
        shutil.copyfile(root / name, tmp_path / name)
    shutil.copytree(root / "nn", tmp_path / "nn", ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "data").mkdir()
    write_cache(tmp_path / "data" / "mnist.npz", np.array([0., 1.75, 0., 1.]),
                np.array([0, 1], dtype=np.uint8))
    run = subprocess.run(
        [sys.executable, "train.py", "--epochs", "1", "--batch-size", "2", "--val-size", "0",
         "--hidden", "3", "--no-batchnorm", "--out", "local.npz"],
        cwd=tmp_path, text=True, capture_output=True,
    )
    assert run.returncode != 0 and "train labels" in run.stderr, run.stdout
    assert not (tmp_path / "local.npz").exists()
