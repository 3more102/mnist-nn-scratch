"""Cache destinations should support str and pathlib.Path alike."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from data import MIRRORS, download


class CachePathTests(TestCase):
    @staticmethod
    def fetch(_url, filename):
        Path(filename).write_bytes(b"cached bytes")

    def test_relative_filename(self):
        with TemporaryDirectory() as tmp:
            original = os.getcwd()
            try:
                os.chdir(tmp)
                with patch("data.urllib.request.urlretrieve", side_effect=self.fetch):
                    self.assertEqual(download("mnist.npz"), "mnist.npz")
                self.assertEqual(Path("mnist.npz").read_bytes(), b"cached bytes")
                self.assertFalse(Path("mnist.npz.part").exists())
            finally:
                os.chdir(original)

    def test_nested_pathlike_cache_and_reuse(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "mnist.npz"
            with patch("data.urllib.request.urlretrieve", side_effect=self.fetch) as fetch:
                self.assertEqual(download(path), path)
                self.assertEqual(download(path), path)
                fetch.assert_called_once()
            self.assertEqual(path.read_bytes(), b"cached bytes")

    def test_failed_mirror_leaves_no_partial_file(self):
        def fetch_then_fail(url, filename):
            Path(filename).write_bytes(b"incomplete")
            raise OSError("fake network error")

        with TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "mnist.npz")
            with patch("data.urllib.request.urlretrieve", side_effect=fetch_then_fail) as fetch:
                with self.assertRaisesRegex(RuntimeError, "fake network error"):
                    download(path)
                self.assertEqual(fetch.call_count, len(MIRRORS))
            self.assertEqual(list(Path(tmp).iterdir()), [])
