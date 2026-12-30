import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import localcode as lc
import localcode_providers as p


class Providers(unittest.TestCase):
    def test_config(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "providers.json"
            self.assertEqual(p.read_providers(path), {})
            path.write_text('{"local":{"kind":"ollama","url":"http://localhost:11434"}}')
            self.assertFalse(p.read_providers(path)["local"].managed)
        for url in ("http://remote", "https://user:pass@localhost", "ftp://localhost"):
            with self.assertRaises(ValueError):
                p.Provider("ollama", url, True)

    def test_catalog_survives_offline_and_requires_unambiguous_names(self):
        one, two, down = Mock(), Mock(), Mock()
        one.models.return_value = {"same": {}, "code": {}}
        two.models.return_value = {"same": {}}
        down.models.side_effect = OSError("offline")
        models, errors = p.catalog({"a": one, "b": two, "c": down})
        self.assertEqual(errors, {"c": "offline"})
        self.assertIsNone(p.resolve("same", models))
        self.assertEqual(p.resolve("code", models), "a::code")
        self.assertEqual(p.resolve("b::same", models), "b::same")

    def test_release_only_previous_then_load(self):
        a, b = Mock(managed=True), Mock(managed=True)
        a.loaded.return_value = {"old", "unrelated"}
        b.loaded.return_value = set()
        p.prepare({"a": a, "b": b}, "b::new", "a::old", 8192, True)
        a.change.assert_called_once_with("old", False)
        b.change.assert_called_once_with("new", True, 8192)
        a.change.side_effect = ValueError("busy")
        with self.assertRaisesRegex(ValueError, "busy"):
            p.prepare({"a": a, "b": b}, "b::new", "a::old", 8192, True)
        self.assertEqual(b.change.call_count, 1)

    def test_busy_router(self):
        router = p.Provider("llama", "http://localhost:8080/v1", True)
        with patch.object(p.Provider, "request", return_value=[{"is_processing": True}]) as call:
            with self.assertRaisesRegex(ValueError, "busy"):
                router.change("qwen", False)
            call.assert_called_once_with("/slots?model=qwen")

    def test_router_context(self):
        models = [{"id": "code", "context_length": 1048576, "status": {"args": ["--ctx-size", "131072"]}}]
        with patch.object(lc, "openai_models", return_value=models):
            self.assertEqual(lc.openai_context("code"), 131072)

    def test_settings_scoped_to_provider(self):
        with patch.object(lc, "ACTIVE", "a"), patch.object(lc, "save_state") as save, \
                patch.object(lc, "load_state", return_value={}):
            lc.save_context("same", 4096)
            save.assert_called_once_with(context={"a::same": 4096})

    def test_router_waits_and_reports_failure(self):
        router = p.Provider("llama", "http://localhost:8080/v1", True)
        with patch.object(p.Provider, "request") as request:
            request.side_effect = [{"success": True}, {"data": [{"id": "m", "status": {"value": "failed"}}]}]
            with self.assertRaisesRegex(ValueError, "Router"):
                router.change("m", True)

    def test_ollama_unload(self):
        endpoint = p.Provider("ollama", "http://localhost:11434", True)
        with patch.object(p.Provider, "request", side_effect=[{}, {"models": []}]) as request:
            endpoint.change("old", False)
            self.assertEqual(request.call_args_list[0].args[1], {"model": "old", "stream": False, "keep_alive": 0})
