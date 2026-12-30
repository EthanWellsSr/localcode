import io
import json
import os
import unittest
import urllib.error
from contextlib import redirect_stdout
from unittest.mock import patch

import tools


class WebSearchTest(unittest.TestCase):
    def setUp(self):
        self.tools = tools.Tools(".", auto=True)
        for context in (patch.dict(os.environ, LOCALCODE_SEARCH_PROVIDER="searxng",
                                   LOCALCODE_SEARXNG_URL="http://127.0.0.1:8888/", BRAVE_API_KEY="",
                                   OLLAMA_API_KEY=""), redirect_stdout(io.StringIO())):
            context.__enter__()
            self.addCleanup(context.__exit__, None, None, None)
        network = patch("tools.urllib.request.urlopen")
        self.open = network.start()
        self.addCleanup(network.stop)
        self.response = self.open.return_value.__enter__.return_value
        self.item = {"title": "Docs", "url": "https://example.org/docs", "content": "Some text"}
        self.response.read.return_value = json.dumps({"results": [self.item]}).encode()

    def search(self):
        return self.tools.call("web_search", {"query": "a & b", "count": 3})

    def test_plan_search_cache_expiry_and_clear(self):
        self.tools.plan = True
        with patch("tools.time.monotonic", return_value=1) as clock:
            result = self.search()
            self.assertIn("https://example.org/docs", result)
            self.assertIn("Some text", result)
            req = self.open.call_args.args[0]
            self.assertEqual(req.full_url, "http://127.0.0.1:8888/search?q=a+%26+b&format=json")
            self.assertEqual(result, self.search())
            self.open.assert_called_once()
            clock.return_value = 302
            self.search()
            self.tools.forget()
            self.search()
            self.assertEqual(self.open.call_count, 3)

    def test_denial_and_invalid_queries(self):
        with patch.object(self.tools, "confirm", return_value=False):
            self.assertIn("denied", self.search())
        self.assertIn("Error", self.tools.web_search("   "))
        self.open.assert_not_called()

    def test_brave(self):
        os.environ["LOCALCODE_SEARCH_PROVIDER"] = "brave"
        self.assertIn("BRAVE_API_KEY", self.search())
        self.open.assert_not_called()
        os.environ["BRAVE_API_KEY"] = "sample"
        data = {"web": {"results": [dict(self.item, content=None, description="Brave snippet")]}}
        self.response.read.return_value = json.dumps(data).encode()
        self.assertIn("Brave snippet", self.search())
        req = self.open.call_args.args[0]
        self.assertEqual(req.host, "api.search.brave.com")
        self.assertEqual(req.unredirected_hdrs["X-subscription-token"], "sample")

    def test_ollama(self):
        os.environ.update(LOCALCODE_SEARCH_PROVIDER="ollama", OLLAMA_API_KEY="sample")
        self.assertIn("Docs", self.search())
        req = self.open.call_args.args[0]
        self.assertEqual(req.full_url, "https://ollama.com/api/web_search")
        self.assertEqual(json.loads(req.data), {"query": "a & b", "max_results": 3})
        self.assertEqual(req.unredirected_hdrs["Authorization"], "Bearer sample")

    def test_results_filtered_and_bounded(self):
        data = {"results": [None, {"url": "file:///private"}, self.item, self.item,
                            dict(self.item, url="https://example.org/more")]}
        result = tools.search_results(data, "searxng", 2)
        self.assertEqual(result.count("Docs"), 2)
        self.assertNotIn("file:", result)
        self.assertEqual(tools.search_results(data, "searxng", 1).count("Docs"), 1)

    def test_failed_search_is_not_cached(self):
        for data in (b"<html>Access denied</html>", b'{"results":[],"unresponsive_engines":[["test","CAPTCHA"]]}'):
            self.response.read.return_value = data
            self.assertIn("Error", self.search())
        self.assertFalse(self.tools.search_cache)

    def test_search_page_and_challenge(self):
        self.assertIn("web_search", self.tools.web_fetch("https://www.google.com/search?q=test"))
        self.open.assert_not_called()
        self.response.headers.get_content_type.return_value = "text/html"
        self.response.headers.get_content_charset.return_value = "utf-8"
        self.response.geturl.return_value = "https://example.org/"
        self.response.read.return_value = b"<title>Just a moment...</title>"
        self.assertIn("CAPTCHA", self.tools.web_fetch("https://example.org/"))
        self.response.read.return_value = b"<title>Docs</title><p>How a CAPTCHA works.</p>"
        self.assertIn("Fetched", self.tools.web_fetch("https://example.org/"))

    def test_rate_limit(self):
        self.open.side_effect = urllib.error.HTTPError("https://example.org/", 429, "busy", {}, io.BytesIO())
        self.assertIn("web_search", self.tools.web_fetch("https://example.org/"))
