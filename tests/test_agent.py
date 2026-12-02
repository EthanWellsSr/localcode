import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import localcode
from localcode import Agent, Tools


class FakeOllama:
    """Stands in for localcode.ollama: records each /api/chat payload and replays scripted replies."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.payloads = []

    def __call__(self, path, payload=None, stream=False):
        if path != "/api/chat":
            return {"models": []}
        self.payloads.append(payload)
        reply = self.replies.pop(0)
        if isinstance(reply, str):
            reply = {"message": {"content": reply}}
        return iter([reply, {"done": True, "eval_count": 5, "eval_duration": 10**9, "prompt_eval_count": 10}])


class AgentTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "shop.py").write_text("def total(order):\n    return sum(order)\n")
        self.real = localcode.ollama, localcode.gpu_share, localcode.print_diff
        localcode.gpu_share = lambda model: None
        localcode.print_diff = lambda *a, **k: None

    def tearDown(self):
        localcode.ollama, localcode.gpu_share, localcode.print_diff = self.real
        self.tmp.cleanup()

    def run_agent(self, agent, text):
        with redirect_stdout(io.StringIO()):
            return agent.run(text)

    def test_map_goes_with_the_request_and_the_prefix_stays_the_same(self):
        fake = localcode.ollama = FakeOllama(["first answer", "second answer"])
        agent = Agent("m", Tools(self.root, auto_approve=True))
        self.run_agent(agent, "explain total")
        self.run_agent(agent, "anything else?")
        first, second = (p["messages"] for p in fake.payloads)
        self.assertEqual(first[0], second[0])  # system prompt unchanged
        self.assertEqual(first[1], second[1])  # first request sent the same way again
        self.assertIn("Repository map", first[1]["content"])
        self.assertTrue(first[1]["content"].endswith("explain total"))
        self.assertNotIn("Repository map", first[0]["content"])
        self.assertNotIn("context", second[-1])
        self.assertEqual(agent.messages[1]["content"], "explain total")  # history keeps the user's own words

    def test_verify_nudge_after_source_edit(self):
        edit = {"message": {"content": "", "tool_calls": [{"function": {"name": "edit_file", "arguments": {
            "path": "shop.py", "old_string": "sum(order)", "new_string": "sum(order) * 2"}}}]}}
        fake = localcode.ollama = FakeOllama([edit, "done", "still done"])
        agent = Agent("m", Tools(self.root, auto_approve=True))
        self.run_agent(agent, "double the total")
        self.assertEqual(len(fake.payloads), 3)
        self.assertEqual(fake.payloads[2]["messages"][-1]["content"], localcode.VERIFY_PROMPT)

    def test_malformed_tool_call_is_resent(self):
        bad = {"error": "error parsing tool call: raw='{\"path\": \"shop.py\"]', err=invalid character"}
        fake = localcode.ollama = FakeOllama([bad, "answer"])
        agent = Agent("m", Tools(self.root, auto_approve=True))
        self.assertIsNone(self.run_agent(agent, "read shop.py"))
        self.assertIn("could not be parsed", fake.payloads[1]["messages"][-1]["content"])


if __name__ == "__main__":
    unittest.main()


class OscillationTest(AgentTest):
    def test_flip_flop_edits_are_flagged_then_stopped(self):
        def edit(old, new):
            return {"message": {"content": "", "tool_calls": [{"function": {"name": "edit_file", "arguments": {
                "path": "shop.py", "old_string": old, "new_string": new}}}]}}
        a, b = "sum(order)", "sum(order) + 1"
        fake = localcode.ollama = FakeOllama([edit(a, b), edit(b, a), edit(a, b), edit(b, a), "done"])
        agent = Agent("m", Tools(self.root, auto_approve=True))
        self.assertFalse(self.run_agent(agent, "change total"))
        notes = [m["content"] for m in agent.messages if m.get("role") == "tool" and "undoing your" in m["content"]]
        self.assertEqual(len(notes), 3)
        self.assertEqual(len(fake.payloads), 4)
