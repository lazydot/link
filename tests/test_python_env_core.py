"""A virtual environment is not "externally managed" (PEP 668), and setup hints must work inside one.

The EXTERNALLY-MANAGED marker sits in the base interpreter's stdlib, which `sysconfig` still reports from inside a venv.
A venv built from a Debian or Homebrew python (every `uv tool install` and `pipx install` of Link) was therefore
reported as unmanageable, and `lnk semantic --setup` provisioned a second venv (~/.link-mcp-venv) that the plain `lnk`
never used. A uv tool environment also has no pip, so the `-m pip install` hint could only fail there.
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mcp_package"))
sys.path.insert(0, str(ROOT))

import link as link_cli  # noqa: E402
from link_core.mcp_verify import python_is_externally_managed  # noqa: E402


class ExternallyManagedTests(unittest.TestCase):
    def test_a_venv_is_never_externally_managed(self):
        with mock.patch.object(sys, "prefix", "/venv"), mock.patch.object(sys, "base_prefix", "/usr"):
            self.assertFalse(python_is_externally_managed())

    def test_the_base_interpreter_follows_the_marker(self):
        with tempfile.TemporaryDirectory() as temp:
            stdlib = Path(temp)
            with mock.patch.object(sys, "prefix", "/usr"), mock.patch.object(sys, "base_prefix", "/usr"), \
                    mock.patch("link_core.mcp_verify.sysconfig.get_path", return_value=str(stdlib)):
                self.assertFalse(python_is_externally_managed())
                (stdlib / "EXTERNALLY-MANAGED").write_text("", encoding="utf-8")
                self.assertTrue(python_is_externally_managed())


class ExtrasHintTests(unittest.TestCase):
    def test_without_pip_the_hint_uses_uv(self):
        with mock.patch.object(link_cli.importlib.util, "find_spec", return_value=None), \
                mock.patch.object(link_cli.shutil, "which", return_value="/usr/bin/uv"):
            hint = link_cli._extras_install_hint("link-mcp[semantic]")
        self.assertTrue(hint.startswith("uv pip install --python "))
        self.assertIn("link-mcp[semantic]", hint)

    def test_with_pip_the_hint_is_pip(self):
        with mock.patch.object(link_cli.importlib.util, "find_spec", return_value=object()):
            hint = link_cli._extras_install_hint("link-mcp[semantic]")
        self.assertIn("-m pip install", hint)

    def test_without_pip_or_uv_it_falls_back_to_pip(self):
        with mock.patch.object(link_cli.importlib.util, "find_spec", return_value=None), \
                mock.patch.object(link_cli.shutil, "which", return_value=None):
            self.assertIn("-m pip install", link_cli._extras_install_hint("link-mcp[semantic]"))


if __name__ == "__main__":
    unittest.main()
