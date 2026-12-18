"""A workspace remembers its embedding model.

Embedding model choice used to live only in environment variables, so the CLI, the session hooks, the MCP server and
any plugin could each end up on a different model (and re-embed the index on every switch). `.link-semantic.json`
makes the choice a property of the workspace.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mcp_package"))

from link_core import semantic  # noqa: E402

ENV_KEYS = ("LINK_SEMANTIC_MODEL", "LINK_SEMANTIC_PROVIDER", "LINK_RERANK")


class WorkspaceConfigTests(unittest.TestCase):
    def setUp(self):
        self._env = mock.patch.dict(os.environ, {}, clear=False)
        self._env.start()
        for key in ENV_KEYS:
            os.environ.pop(key, None)
        semantic._adopted_roots.clear()
        self.addCleanup(self._env.stop)
        self.addCleanup(semantic._adopted_roots.clear)

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            semantic.save_semantic_config(root, provider="fastembed", model="org/model", rerank=False)
            config = semantic.load_semantic_config(root)
        self.assertEqual(config, {"provider": "fastembed", "model": "org/model", "rerank": False})

    def test_a_missing_or_broken_file_is_an_empty_config(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.assertEqual(semantic.load_semantic_config(root), {})
            (root / semantic.SEMANTIC_CONFIG_NAME).write_text("{not json", encoding="utf-8")
            self.assertEqual(semantic.load_semantic_config(root), {})
            (root / semantic.SEMANTIC_CONFIG_NAME).write_text("[1]", encoding="utf-8")
            self.assertEqual(semantic.load_semantic_config(root), {})

    def test_adopting_sets_the_defaults_for_the_process(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            semantic.save_semantic_config(root, provider="fastembed", model="org/model", rerank=False)
            semantic.adopt_semantic_config(root)
        self.assertEqual(os.environ["LINK_SEMANTIC_MODEL"], "org/model")
        self.assertEqual(os.environ["LINK_SEMANTIC_PROVIDER"], "fastembed")
        self.assertEqual(os.environ["LINK_RERANK"], "off")
        self.assertEqual(semantic.semantic_model_name(), "org/model")

    def test_an_environment_variable_wins_over_the_workspace(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            semantic.save_semantic_config(root, provider="fastembed", model="org/model")
            os.environ["LINK_SEMANTIC_MODEL"] = "other/model"
            semantic.adopt_semantic_config(root)
        self.assertEqual(os.environ["LINK_SEMANTIC_MODEL"], "other/model")

    def test_a_workspace_without_a_config_changes_nothing(self):
        with tempfile.TemporaryDirectory() as temp:
            semantic.adopt_semantic_config(Path(temp))
        for key in ENV_KEYS:
            self.assertNotIn(key, os.environ)

    def test_status_reports_where_the_model_came_from(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.assertEqual(semantic.build_semantic_status(root, memory_count=0)["model_source"], "default")
            semantic.save_semantic_config(root, provider="fastembed", model="org/model")
            semantic._adopted_roots.clear()
            for key in ENV_KEYS:
                os.environ.pop(key, None)
            payload = semantic.build_semantic_status(root, memory_count=0)
        self.assertEqual(payload["model"], "org/model")
        self.assertEqual(payload["model_source"], "workspace")


if __name__ == "__main__":
    unittest.main()
