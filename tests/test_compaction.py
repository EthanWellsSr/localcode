import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import localcode
from localcode import Agent
from tools import Tools


def call(name, **arguments):
    return {"message": {"content": "", "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}}


class CountingOllama:
    """Stands in for localcode.ollama. Streams scripted replies and reports a prompt token count of a quarter of the
    request's bytes, as Ollama would; answers summary requests (no tools, not streamed) with a fixed summary."""

    def __init__(self, replies, summary="Goal: read the six files. Done: read a.txt. Next: answer."):
        self.replies = list(replies)
        self.summary = summary
        self.payloads = []
        self.summaries = 0

    def __call__(self, path, payload=None, stream=False):
        if path != "/api/chat":
            return {"models": []}
        self.payloads.append(payload)
        tokens = (len(json.dumps(payload["messages"])) + len(json.dumps(payload.get("tools", [])))) // 4
        if not stream:
            self.summaries += 1
            return {"message": {"content": self.summary}, "prompt_eval_count": tokens, "eval_count": 20}
        reply = self.replies.pop(0)
        if isinstance(reply, str):
            reply = {"message": {"content": reply}}
        return iter([reply, {"done": True, "eval_count": 5, "eval_duration": 10**9, "prompt_eval_count": tokens}])


class ThinkingSummaryOllama(CountingOllama):
    """A thinking model: /api/show reports on/off levels, and the first summary comes back empty."""

    def __call__(self, path, payload=None, stream=False):
        if path == "/api/show":
            return {"thinking": {"values": [True, False], "default": True}}
        if path == "/api/chat" and not stream and self.summaries == 0:
            self.payloads.append(payload)
            self.summaries += 1
            return {"message": {"content": "", "thinking": "..." * 100}, "prompt_eval_count": 10, "eval_count": 4096}
        return super().__call__(path, payload, stream)


class CompactionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        words = " ".join(f"word{i}" for i in range(1300))  # about 9 KB, about 2,300 tokens
        for name in "abcdef":
            (self.root / f"{name}.txt").write_text(words)
        self.real = localcode.ollama, localcode.gpu_share, localcode.NUM_CTX
        localcode.gpu_share = lambda model: None
        localcode.set_context(16000)  # compacts past 13,600 tokens: after the sixth file

    def tearDown(self):
        localcode.ollama, localcode.gpu_share = self.real[:2]
        localcode.set_context(self.real[2])
        self.tmp.cleanup()

    def run_agent(self, agent, text):
        out = io.StringIO()
        with redirect_stdout(out):
            result = agent.run(text)
        return result, out.getvalue()

    def test_summary_turns_thinking_off_and_retries_an_empty_one(self):
        fake = localcode.ollama = ThinkingSummaryOllama([
            *[call("bash", command=f"cat {name}.txt") for name in "abcdef"], "done"])
        agent = Agent("m", Tools(self.root, auto_approve=True))  # no thinking level saved: the model's default
        result, output = self.run_agent(agent, "read the six files")
        self.assertIsNone(result)
        summary_requests = [p for p in fake.payloads if not p["stream"]]
        self.assertEqual(len(summary_requests), 2)
        self.assertTrue(all(p["think"] is False for p in summary_requests))
        self.assertEqual(summary_requests[1]["options"]["num_predict"], 2 * localcode.SUMMARY_MAX_OUTPUT)
        self.assertIn("compacted the conversation", output)

    def test_summary_replaces_the_history_once(self):
        fake = localcode.ollama = CountingOllama([
            *[call("bash", command=f"cat {name}.txt") for name in "abcdef"], call("list_dir", path="."), "done"])
        agent = Agent("m", Tools(self.root, auto_approve=True))
        result, output = self.run_agent(agent, "read the six files")
        self.assertIsNone(result)
        self.assertEqual(fake.summaries, 1)  # the small list_dir step afterwards didn't compact again
        self.assertIn("compacted the conversation", output)
        summary_request = next(p for p in fake.payloads if not p["stream"])
        self.assertNotIn("tools", summary_request)
        self.assertEqual(summary_request["messages"][-1]["content"], localcode.SUMMARY_PROMPT)
        # The history now holds: system prompt, the request, the summary, then the latest steps word for word.
        self.assertEqual(agent.messages[1]["content"], "read the six files")
        self.assertTrue(agent.messages[2]["content"].startswith(localcode.SUMMARY_INTRO))
        self.assertIn("Done: read a.txt", agent.messages[2]["content"])
        sent = json.dumps(fake.payloads[-1]["messages"])
        self.assertNotIn("cat d.txt", sent)  # earlier steps were summarized
        self.assertIn("cat e.txt", sent)
        self.assertIn("cat f.txt", sent)
        self.assertLess(agent.estimate_tokens(agent.messages), 0.85 * 16000)

    def test_history_keeps_everything_for_export(self):
        localcode.ollama = CountingOllama([
            *[call("bash", command=f"cat {name}.txt") for name in "abcdef"], "done"])
        agent = Agent("m", Tools(self.root, auto_approve=True))
        self.run_agent(agent, "read the six files")
        history = json.dumps(agent.history())
        self.assertIn("cat a.txt", history)
        self.assertNotIn(localcode.SUMMARY_INTRO[:40], history)
        self.assertEqual(sum(m is agent.request_starts[0] for m in agent.history()), 1)

    def test_no_compaction_below_the_threshold(self):
        fake = localcode.ollama = CountingOllama([call("bash", command="cat a.txt"), "done"])
        agent = Agent("m", Tools(self.root, auto_approve=True))
        self.run_agent(agent, "read a.txt")
        self.assertEqual(fake.summaries, 0)
        self.assertGreater(agent.ctx_used, 0)
        self.assertIsNotNone(agent.bytes_per_token)

    def test_refuses_when_the_compacted_request_still_does_not_fit(self):
        localcode.set_context(3000)  # the system prompt, tools and one file are already too much
        localcode.ollama = CountingOllama([call("bash", command="cat a.txt"), "done"])
        agent = Agent("m", Tools(self.root, auto_approve=True))
        result, output = self.run_agent(agent, "read a.txt")
        self.assertIs(result, False)
        self.assertIn("even after compacting", output)


class CompactedHistoryTest(unittest.TestCase):
    def exchange(self, n):
        return [{"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": "list_dir", "arguments": {"path": f"d{n}"}}}]},
                {"role": "tool", "content": f"result {n}", "tool_name": "list_dir"}]

    def test_mid_request_keeps_the_request_and_latest_steps(self):
        system, old, request = {"role": "system", "content": "s"}, {"role": "user", "content": "old"}, \
            {"role": "user", "content": "new"}
        messages = [system, old, {"role": "assistant", "content": "ok"}, request,
                    *self.exchange(1), *self.exchange(2), *self.exchange(3)]
        result = localcode.compacted_history(messages, request, "sum")
        self.assertEqual(result[:2], [system, request])
        self.assertTrue(localcode.is_summary(result[2]))
        self.assertEqual(result[3:], messages[6:])  # the last two steps

    def test_at_request_start_the_summary_comes_first(self):
        system, old, request = {"role": "system", "content": "s"}, {"role": "user", "content": "old"}, \
            {"role": "user", "content": "new"}
        messages = [system, old, {"role": "assistant", "content": "ok"}, request]
        result = localcode.compacted_history(messages, request, "sum")
        self.assertEqual(result[0], system)
        self.assertTrue(localcode.is_summary(result[1]))
        self.assertEqual(result[2:], [request])


class NoStepCapTest(unittest.TestCase):
    def test_long_tasks_are_not_cut_off(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        real = localcode.ollama, localcode.gpu_share
        self.addCleanup(lambda: setattr(localcode, "ollama", real[0]) or setattr(localcode, "gpu_share", real[1]))
        localcode.gpu_share = lambda model: None
        replies = [call("glob", pattern=f"*{i}*") for i in range(60)] + ["done"]
        fake = localcode.ollama = CountingOllama(replies)
        agent = Agent("m", Tools(Path(tmp.name), auto_approve=True))
        with redirect_stdout(io.StringIO()):
            self.assertIsNone(agent.run("look around"))
        self.assertEqual(len(fake.payloads), 61)


class ContextSizeTest(unittest.TestCase):
    def setUp(self):
        self.real = localcode.load_state, localcode.NUM_CTX_OVERRIDE

    def tearDown(self):
        localcode.load_state, localcode.NUM_CTX_OVERRIDE = self.real

    def test_saved_size_then_default_capped_at_the_model_maximum(self):
        localcode.NUM_CTX_OVERRIDE = None
        localcode.load_state = lambda: {"context": {"a": 65536}}
        self.assertEqual(localcode.context_for("a", 262144), 65536)
        self.assertEqual(localcode.context_for("b", 262144), 131072)
        self.assertEqual(localcode.context_for("b", 40960), 40960)
        self.assertEqual(localcode.context_for("b", None), 131072)

    def test_environment_wins(self):
        localcode.NUM_CTX_OVERRIDE = 32768
        localcode.load_state = lambda: {"context": {"a": 65536}}
        self.assertEqual(localcode.context_for("a", 262144), 32768)

    def test_options_stop_at_the_model_maximum_and_include_it(self):
        self.assertEqual(localcode.context_options(262144), [32768, 65536, 131072, 262144])
        self.assertEqual(localcode.context_options(40960), [32768, 40960])
        self.assertEqual(localcode.context_options(None), [32768, 65536, 131072])

    def test_picker_returns_the_chosen_size(self):
        rows = []

        def chooser(shown, start, title):
            rows.extend(shown)
            self.assertIn("(current)", shown[start])
            return 2

        self.assertEqual(localcode.pick_context("m", 65536, 262144, chooser=chooser), 131072)
        self.assertTrue(rows[3].startswith("256k tokens  · model maximum"))
        self.assertIsNone(localcode.pick_context("m", 65536, 262144, chooser=lambda *a: None))


class LiveSpeedTest(unittest.TestCase):
    def test_speed_needs_a_few_tokens_first(self):
        self.assertIsNone(localcode.live_speed(1, 1.0))
        self.assertIsNone(localcode.live_speed(10, 0.1))
        self.assertEqual(localcode.live_speed(64, 0.5), 128)

    def test_status_is_reported_after_each_reply(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        real = localcode.ollama, localcode.gpu_share
        self.addCleanup(lambda: setattr(localcode, "ollama", real[0]) or setattr(localcode, "gpu_share", real[1]))
        localcode.gpu_share = lambda model: None
        localcode.ollama = CountingOllama(["done"])
        agent = Agent("m", Tools(Path(tmp.name), auto_approve=True))
        seen = []
        agent.on_status = lambda: seen.append((agent.ctx_used, agent.last_speed))
        with redirect_stdout(io.StringIO()):
            agent.run("hi")
        self.assertGreaterEqual(len(seen), 2)  # once as the request goes out, again with Ollama's numbers
        self.assertEqual(seen[-1][1], 5.0)
        self.assertGreater(seen[-1][0], 0)


if __name__ == "__main__":
    unittest.main()
