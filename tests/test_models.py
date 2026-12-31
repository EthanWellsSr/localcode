import hashlib
import io
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import localcode_models as m


def gguf(limit=128000):
    key = b"example.context_length"
    return struct.pack("<4sIQQQ", b"GGUF", 3, 1, 1, len(key)) + key + struct.pack("<II", 4, limit)


class ModelTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ini = self.root / "models.ini"
        self.before = b"version = 1\n[old]\nmodel = /existing.gguf\n"
        self.ini.write_bytes(self.before)
        self.router = Mock(kind="llama", managed=True)
        self.router.models.return_value = {"old": {}}
        self.router.loaded.return_value = set()
        self.router.request.return_value = {"data": [{"id": "demo"}]}
        self.lib = m.Library(self.router, self.root, self.ini)
        self.blob = gguf()
        self.sha = hashlib.sha256(self.blob).hexdigest()
        self.spec = [("https://huggingface.co/example/demo/model.gguf", len(self.blob), self.sha)]

    def install(self):
        folder = self.lib.folder("demo")
        folder.mkdir()
        file = folder / "model.gguf"
        file.write_bytes(self.blob)
        self.assertEqual(self.lib.register("demo", [file], m.profile()), 128000)
        self.router.models.return_value["demo"] = {"status": {"value": "unloaded"}}
        return file

    def test_complete_shards_only(self):
        def item(name):
            return {"rfilename": name, "size": 123, "lfs": {"sha256": self.sha}}
        names = ["x-00001-of-00002.gguf", "x-00002-of-00002.gguf", "mmproj.gguf",
                 "../oops.gguf", "y-00001-of-00004.gguf", "z.gguf"]
        with patch.object(m, "metadata", return_value={"sha": "a"*40, "siblings": list(map(item, names))}):
            result = m.variants("publisher/model")
            self.assertEqual(list(result), ["z.gguf", names[0]])
            self.assertEqual(m.total(result[names[0]]), 246)
            self.assertIn("a"*40, result["z.gguf"][0][0])
        with self.assertRaises(ValueError):
            m.variants("../repo")

    def test_resume_and_verify(self):
        part = self.root / (self.sha + ".part")
        part.write_bytes(self.blob[:4])
        response = io.BytesIO(self.blob[4:])
        response.status = 206
        response.headers = {"Content-Range": f"bytes 4-{len(self.blob)-1}/{len(self.blob)}"}
        with patch.object(m.urllib.request, "urlopen", return_value=response) as request:
            files = m.download(self.spec, self.root, Mock())
            self.assertEqual(request.call_args.args[0].get_header("Range"), "bytes=4-")
            self.assertEqual(files[0].read_bytes(), self.blob)
            self.assertFalse(part.exists())
            self.assertEqual(files, m.download(self.spec, self.root, Mock()))
            request.assert_called_once()

    def test_corrupt_download_is_not_installed(self):
        with patch.object(m.urllib.request, "urlopen", return_value=io.BytesIO(b"X"*len(self.blob))):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                m.download(self.spec, self.root, Mock())
        self.assertFalse((self.root / "model.gguf").exists())

    def test_preserve_custom_and_delete_only_owned_files(self):
        f = self.install()
        other = f.with_name("other.txt")
        other.touch()
        self.assertEqual(self.lib.managed(), ["demo"])
        self.lib.edit("demo", m.profile(32768))
        self.assertIn("ctx-size = 32768", self.ini.read_text())
        self.router.request.return_value = {"data": []}
        self.lib.edit("demo")
        self.assertFalse(f.exists())
        self.assertTrue(other.is_file())
        self.assertTrue(self.ini.read_bytes().startswith(self.before))
        with self.assertRaises(ValueError):
            self.lib.edit("old")

    def test_busy_and_modified_presets_protected(self):
        f = self.install()
        self.router.models.return_value["demo"]["status"]["value"] = "loaded"
        with self.assertRaisesRegex(ValueError, "Unload"):
            self.lib.edit("demo")
        self.router.models.return_value["demo"]["status"]["value"] = "unloaded"
        self.ini.write_bytes(self.ini.read_bytes() + b"temp = 1\n")
        with self.assertRaisesRegex(ValueError, "edited"):
            self.lib.edit("demo")
        self.assertTrue(f.exists())

    def test_refresh_failure_rolls_back(self):
        self.router.request.side_effect = OSError("offline")
        with self.assertRaises(OSError):
            self.install()
        self.assertEqual(self.ini.read_bytes(), self.before)
        self.assertTrue((self.root / "demo/model.gguf").exists())

    def test_cancel(self):
        choose = Mock(side_effect=[0, 4, 0, 0, 0, 0])
        with patch.object(m, "Library", return_value=self.lib), patch.object(m, "download") as dl, \
                patch.object(m, "variants", return_value={"model.gguf": self.spec}):
            m.manage("download owner/repo demo", {"router": self.router}, choose, report=Mock())
        dl.assert_not_called()
        self.assertEqual(self.ini.read_bytes(), self.before)

    def test_benchmark_respects_context(self):
        self.router.loaded.return_value = {"old"}
        self.router.request.side_effect = [[{"is_processing": False, "n_ctx": 4096}], {"tokens": [1, 2]},
                                           {"timings": dict(prompt_n=3840, prompt_per_second=25,
                                                            predicted_n=128, predicted_per_second=12)}]
        m.benchmark(self.router, "old", [8192], Mock())
        data = self.router.request.call_args.args[1]
        self.assertEqual(len(data["prompt"]), 3840)
        self.assertFalse(data["cache_prompt"])
        self.assertEqual(data["n_predict"], 128)

    def test_settings_preserve_current_choices(self):
        self.install()
        self.lib.edit("demo", m.profile(128000, "q4_0", "auto", "0"))
        before = self.ini.read_bytes()

        def choose(items, start=0, **kwargs):
            return 1 if kwargs.get("confirm") else start

        with patch.object(m, "Library", return_value=self.lib):
            m.manage("settings demo", {"router": self.router}, choose, report=Mock())
        self.assertEqual(self.ini.read_bytes(), before)

    def test_benchmark_does_not_evict_multiple_models(self):
        self.router.loaded.return_value = {"one", "two"}
        with self.assertRaisesRegex(ValueError, "Multiple"):
            m.benchmark(self.router, "old", [1005])
        self.router.change.assert_not_called()
