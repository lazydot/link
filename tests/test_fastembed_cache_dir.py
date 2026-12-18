"""fastembed models must live somewhere a reboot does not empty."""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mcp_package"))

from link_core.semantic import fastembed_cache_dir  # noqa: E402


class FastembedCacheDirTests(unittest.TestCase):
    def test_an_explicit_path_wins(self):
        with mock.patch.dict(os.environ, {"FASTEMBED_CACHE_PATH": "/models", "XDG_CACHE_HOME": "/xdg"}):
            self.assertEqual(fastembed_cache_dir(), "/models")

    def test_xdg_cache_home_is_respected(self):
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": "/xdg"}):
            os.environ.pop("FASTEMBED_CACHE_PATH", None)
            self.assertEqual(Path(fastembed_cache_dir()), Path("/xdg/link/fastembed"))

    def test_the_default_is_under_the_home_cache_not_temp(self):
        with mock.patch.dict(os.environ, {}):
            os.environ.pop("FASTEMBED_CACHE_PATH", None)
            os.environ.pop("XDG_CACHE_HOME", None)
            self.assertEqual(Path(fastembed_cache_dir()), Path.home() / ".cache" / "link" / "fastembed")


if __name__ == "__main__":
    unittest.main()
