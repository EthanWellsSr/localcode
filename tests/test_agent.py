import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import localcode
import tools
from localcode import Agent
from tools import Tools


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
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            reply = {"message": {"content": reply}}
        return iter([reply, {"done": True, "eval_count": 5, "eval_duration": 10**9, "prompt_eval_count": 10}])


class AgentTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "shop.py").write_text("def total(order):\n    return sum(order)\n")
        self.real = localcode.ollama, localcode.gpu_share, tools.print_diff
        localcode.gpu_share = lambda model: None
        tools.print_diff = lambda *a, **k: None

    def tearDown(self):
        localcode.ollama, localcode.gpu_share, tools.print_diff = self.real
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
        self.assertEqual(fake.payloads[2]["messages"][-1]["content"], tools.VERIFY_PROMPT)

    def test_malformed_tool_call_is_resent(self):
        bad = {"error": "error parsing tool call: raw='{\"path\": \"shop.py\"]', err=invalid character"}
        fake = localcode.ollama = FakeOllama([bad, "answer"])
        agent = Agent("m", Tools(self.root, auto_approve=True))
        self.assertIsNone(self.run_agent(agent, "read shop.py"))
        self.assertIn("could not be parsed", fake.payloads[1]["messages"][-1]["content"])

    def test_rejected_call_with_words_before_it_is_repaired(self):
        # gpt-oss sometimes writes words before the arguments; Ollama then rejects the request outright.
        error = RuntimeError("Ollama: error parsing tool call: raw='Let's read total.{\"path\":\"shop.py\",\"symbol\":"
                             "\"total\"}', err=invalid character 'L' looking for beginning of value")
        fake = localcode.ollama = FakeOllama([error, "answer"])
        agent = Agent("m", Tools(self.root, auto_approve=True))
        self.assertIsNone(self.run_agent(agent, "read total"))
        self.assertEqual(len(fake.payloads), 2)
        self.assertTrue(any(m.get("role") == "tool" and "return sum(order)" in m["content"] for m in agent.messages))

    def test_other_tool_call_parser_errors_are_resent(self):
        # Gemma 4's parser in Ollama reports malformed calls in its own words.
        bad = {"error": "expected '{' in tool call"}
        fake = localcode.ollama = FakeOllama([bad, "answer"])
        agent = Agent("m", Tools(self.root, auto_approve=True))
        self.assertIsNone(self.run_agent(agent, "read shop.py"))
        self.assertIn("could not be parsed", fake.payloads[1]["messages"][-1]["content"])
        self.assertIn("expected '{' in tool call", fake.payloads[1]["messages"][-1]["content"])

    def test_raw_tool_call_markup_is_not_an_answer(self):
        # gemma4:26b once wrote its call as template text, which ended the task as if it were the answer.
        leaked = "bash\npython3 -m shopkit.cli stock products.json\n<channel|><|tool_response>"
        fake = localcode.ollama = FakeOllama([leaked, "answer"])
        agent = Agent("m", Tools(self.root, auto_approve=True))
        self.assertIsNone(self.run_agent(agent, "run the cli"))
        self.assertEqual(len(fake.payloads), 2)
        self.assertIn("raw tool-call markup", fake.payloads[1]["messages"][-1]["content"])

    def test_gemma_invalid_arguments_error_is_resent(self):
        bad = {"error": "invalid arguments in call to tool \"edit_file\": invalid character 'o' after object "
                        "key:value pair\nrepair failed to produce valid JSON arguments"}
        fake = localcode.ollama = FakeOllama([bad, "answer"])
        agent = Agent("m", Tools(self.root, auto_approve=True))
        self.assertIsNone(self.run_agent(agent, "change total"))
        self.assertIn("could not be parsed", fake.payloads[1]["messages"][-1]["content"])

    def test_xml_tool_call_parser_error_is_resent(self):
        # qwen3.5 writes XML-style calls; Ollama's parser reported a cut-off one this way, which ended the task.
        fake = localcode.ollama = FakeOllama([{"error": "XML syntax error on line 8: unexpected EOF"}, "answer"])
        agent = Agent("m", Tools(self.root, auto_approve=True))
        self.assertIsNone(self.run_agent(agent, "change total"))
        self.assertIn("XML syntax error", fake.payloads[1]["messages"][-1]["content"])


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


def calls(*pairs):
    return {"message": {"content": "", "tool_calls": [
        {"function": {"name": name, "arguments": args}} for name, args in pairs]}}


class FirstStepTest(AgentTest):
    def test_announced_step_gets_one_nudge(self):
        fake = localcode.ollama = FakeOllama(["I'll start by listing the files in the repository.",
                                              calls(("list_dir", {})), "It's a shop."])
        agent = Agent("m", Tools(self.root, auto_approve=True))
        self.run_agent(agent, "what is this project?")
        self.assertEqual(len(fake.payloads), 3)
        self.assertEqual(fake.payloads[1]["messages"][-1]["content"], localcode.ANNOUNCE_PROMPT)

    def test_plain_answer_is_not_nudged(self):
        fake = localcode.ollama = FakeOllama(["It's a shop. Let me know if you need more."])
        self.run_agent(Agent("m", Tools(self.root, auto_approve=True)), "what is this project?")
        self.assertEqual(len(fake.payloads), 1)

    def test_identical_calls_in_one_message_run_once_and_do_not_stop_the_task(self):
        empty = calls(("read_file", {}), ("read_file", {}))
        fake = localcode.ollama = FakeOllama([empty, empty, calls(("read_file", {"path": "shop.py"})), "done"])
        agent = Agent("m", Tools(self.root, auto_approve=True))
        self.assertIsNone(self.run_agent(agent, "read shop.py"))
        results = [m["content"] for m in fake.payloads[1]["messages"] if m["role"] == "tool"]
        self.assertIn('read_file({"path": "shop.py"})', results[0])
        self.assertIn("same call as one above", results[1])


class RunawayTest(AgentTest):
    def test_detects_loops_but_not_ordinary_text(self):
        self.assertTrue(localcode.runaway("intro\n" + "I should check the router again.\n" * 200))
        prose = " ".join(f"line {i} says something different about item {i * 7}." for i in range(300))
        self.assertFalse(localcode.runaway(prose))

    def test_repeating_reply_is_stopped_and_retried(self):
        loop = [{"message": {"thinking": "Wait, let me check the router once more. " * 3}}] * 200
        class Looping(FakeOllama):
            def __call__(self, path, payload=None, stream=False):
                if path == "/api/chat" and not self.payloads:
                    self.payloads.append(payload)
                    return iter(loop)
                return super().__call__(path, payload, stream)
        fake = localcode.ollama = Looping(["The answer."])
        agent = Agent("m", Tools(self.root, auto_approve=True))
        self.assertIsNone(self.run_agent(agent, "explain"))
        self.assertIn("started repeating itself", fake.payloads[1]["messages"][-1]["content"])


class PlacementTest(AgentTest):
    def test_num_gpu_is_sent_when_set(self):
        fake = localcode.ollama = FakeOllama(["answer"])
        saved, localcode.NUM_GPU = localcode.NUM_GPU, 999
        try:
            self.run_agent(Agent("m", Tools(self.root, auto_approve=True)), "hi")
        finally:
            localcode.NUM_GPU = saved
        self.assertEqual(fake.payloads[0]["options"]["num_gpu"], 999)

    def test_no_num_gpu_by_default(self):
        fake = localcode.ollama = FakeOllama(["answer"])
        saved, localcode.NUM_GPU = localcode.NUM_GPU, None
        try:
            self.run_agent(Agent("m", Tools(self.root, auto_approve=True)), "hi")
        finally:
            localcode.NUM_GPU = saved
        self.assertNotIn("num_gpu", fake.payloads[0]["options"])

    def test_nearly_fitting_model_gets_the_num_gpu_hint(self):
        localcode.ollama = FakeOllama(["answer"])
        localcode.gpu_share = lambda model: 0.97
        saved, localcode.NUM_GPU = localcode.NUM_GPU, None
        out = io.StringIO()
        try:
            with redirect_stdout(out):
                Agent(localcode.DEFAULT_MODEL, Tools(self.root, auto_approve=True)).run("hi")
        finally:
            localcode.NUM_GPU = saved
        self.assertIn("LOCALCODE_NUM_GPU=999", out.getvalue())
