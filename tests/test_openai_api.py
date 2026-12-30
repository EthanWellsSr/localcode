"""localcode with an OpenAI-style model server (LOCALCODE_API=openai), tested against a real local HTTP server."""
import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import localcode
import tools
from localcode import Agent
from tools import Tools


def sse(*events):
    """A streamed reply: each event as a data: line, then [DONE]."""
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"


def delta(**fields):
    return {"choices": [{"index": 0, "delta": fields, "finish_reason": None}]}


def finish(reason="stop", prompt=100, completion=20):
    return [{"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]},
            {"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": completion}}]


class FakeServer:
    """An OpenAI-style server on a free local port. Records each request and answers from a script: a list of
    (status, body) pairs for /chat/completions; /models always lists the given models."""

    def __init__(self, models=({"id": "qwen4"},)):
        self.models, self.replies, self.requests = list(models), [], []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, status, body, kind="application/json"):
                data = body.encode()
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                server.requests.append(("GET", self.path, dict(self.headers), None))
                if self.path == "/v1/models":
                    self.send(200, json.dumps({"object": "list", "data": server.models}))
                else:
                    self.send(404, json.dumps({"error": {"message": "no such path"}}))

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.requests.append(("POST", self.path, dict(self.headers), body))
                status, reply = server.replies.pop(0)
                streamed = isinstance(reply, str) and reply.startswith("data:")
                self.send(status, reply if isinstance(reply, str) else json.dumps(reply),
                          "text/event-stream" if streamed else "application/json")

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def bodies(self):
        return [r[3] for r in self.requests if r[0] == "POST"]

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class OpenAITest(unittest.TestCase):
    def setUp(self):
        self.server = FakeServer()
        patches = [mock.patch.object(localcode, "OPENAI", True), mock.patch.object(localcode, "BASE_URL", self.server.url),
                   mock.patch.object(localcode, "API_KEY", ""), mock.patch.object(tools, "print_diff", lambda *a, **k: None),
                   mock.patch.object(localcode, "ollama", self.no_ollama)]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.server.close)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "shop.py").write_text("def total(order):\n    return sum(order)\n")

    @staticmethod
    def no_ollama(*args, **kwargs):
        raise AssertionError("Ollama's API was used with LOCALCODE_API=openai")

    def run_agent(self, agent, text):
        with redirect_stdout(io.StringIO()) as out:
            result = agent.run(text)
        return result, out.getvalue()

    def test_image_request(self):
        self.server.models = [{"id": "qwen4", "architecture": {"input_modalities": ["text", "image"]}}]
        self.server.replies = [(200, sse(delta(content="a shape"), *finish()))]
        agent = Agent("qwen4", Tools(self.root))
        encoded = [base64.b64encode(data).decode() for data in
                   (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"RIFF1234WEBP")]
        with redirect_stdout(io.StringIO()):
            agent.run("describe", images=encoded.copy())
        parts = self.server.bodies()[0]["messages"][-1]["content"]
        self.assertTrue(parts[0]["text"].endswith("describe"))
        self.assertEqual(parts[1:], [{"type": "image_url", "image_url": {"url": f"data:image/{kind};base64,{data}"}}
                                     for kind, data in zip(("png", "jpeg", "webp"), encoded)])

    def test_reject_unverified_images_before_chat(self):
        agent = Agent("qwen4", Tools(self.root))
        for metadata in ({}, {"architecture": {"input_modalities": ["text"]}, "capabilities": ["vision"]}):
            self.server.models = [{"id": "other", "input_modalities": ["image"]}, {"id": "qwen4", **metadata}]
            images = ["image"]
            with self.assertRaises(localcode.VisionError):
                agent.run("describe", images=images)
            self.assertEqual(images, ["image"])
            self.assertFalse(agent.request_starts)
            self.assertFalse(self.server.bodies())

    def test_text_retry_keeps_image_parts(self):
        messages = localcode.openai_messages([{"role": "user", "content": "look", "images": ["/9j/"]},
                                             {"role": "user", "content": "retry"}])
        self.assertEqual(len(messages), 1)
        self.assertEqual([p["type"] for p in messages[0]["content"]], ["text", "image_url", "text"])

    def test_streamed_reply_with_reasoning_and_two_tool_calls_in_pieces(self):
        read = [delta(tool_calls=[{"index": 0, "id": "call_a", "type": "function",
                                   "function": {"name": "read_file", "arguments": ""}}]),
                delta(tool_calls=[{"index": 0, "function": {"arguments": '{"path": "sh'}}]),
                delta(tool_calls=[{"index": 0, "function": {"arguments": 'op.py"}'}}]),
                delta(tool_calls=[{"index": 1, "id": "call_b", "type": "function",
                                   "function": {"name": "list_files", "arguments": "{}"}}])]
        self.server.replies = [
            (200, sse(delta(role="assistant"), delta(reasoning_content="Let me look."), *read,
                      *finish("tool_calls", 120, 30))),
            (200, sse(delta(content="total "), delta(content="sums the order."), *finish("stop", 200, 8))),
        ]
        agent = Agent("qwen4", Tools(self.root, auto_approve=True))
        result, out = self.run_agent(agent, "what does total do?")
        self.assertIsNone(result)
        self.assertIn("sums the order.", out)
        self.assertEqual(agent.messages[-1], {"role": "assistant", "content": "total sums the order."})
        calls = agent.messages[-4]["tool_calls"]
        self.assertEqual([c["function"] for c in calls],
                         [{"name": "read_file", "arguments": {"path": "shop.py"}},
                          {"name": "list_files", "arguments": {}}])
        self.assertEqual(agent.messages[-4]["thinking"], "Let me look.")
        second = self.server.bodies()[1]["messages"]
        self.assertEqual([m["role"] for m in second[-3:]], ["assistant", "tool", "tool"])
        self.assertEqual([c["id"] for c in second[-3]["tool_calls"]], ["call_a", "call_b"])
        self.assertEqual(second[-3]["tool_calls"][0]["function"]["arguments"], '{"path": "shop.py"}')
        self.assertEqual([m["tool_call_id"] for m in second[-2:]], ["call_a", "call_b"])
        self.assertIn("return sum(order)", second[-2]["content"])
        self.assertTrue(all("thinking" not in m for m in second))
        self.assertEqual(agent.ctx_used, 208)  # the server's own token counts

    def test_request_shape(self):
        self.server.replies = [(200, sse(delta(content="hi"), *finish()))]
        with mock.patch.object(localcode, "API_KEY", "secret"):
            self.run_agent(Agent("qwen4", Tools(self.root, auto_approve=True)), "hello")
        method, path, headers, body = self.server.requests[-1]
        self.assertEqual((method, path), ("POST", "/v1/chat/completions"))
        self.assertEqual(headers.get("Authorization"), "Bearer secret")
        self.assertEqual(body["model"], "qwen4")
        self.assertTrue(body["stream"])
        self.assertEqual(body["stream_options"], {"include_usage": True})
        self.assertEqual(body["max_tokens"], localcode.MAX_OUTPUT)
        self.assertEqual(body["tools"], tools.TOOL_SCHEMAS)
        for key in ("options", "think", "keep_alive", "num_ctx"):
            self.assertNotIn(key, body)
        self.assertEqual(body["messages"][0]["role"], "system")

    def test_no_api_key_sends_no_authorization(self):
        self.server.replies = [(200, sse(delta(content="hi"), *finish()))]
        self.run_agent(Agent("qwen4", Tools(self.root, auto_approve=True)), "hello")
        self.assertNotIn("Authorization", self.server.requests[-1][2])

    def test_server_error_is_reported_with_its_message(self):
        self.server.replies = [(400, {"error": {"message": "the request exceeds the available context size"}})]
        with self.assertRaises(RuntimeError) as caught:
            self.run_agent(Agent("qwen4", Tools(self.root, auto_approve=True)), "hello")
        self.assertIn("exceeds the available context size", str(caught.exception))
        self.assertIn("400", str(caught.exception))

    def test_tool_call_parse_error_from_the_server_is_asked_again(self):
        self.server.replies = [(500, {"error": {"message": "Failed to parse tool call arguments as JSON"}}),
                               (200, sse(delta(content="answer"), *finish()))]
        result, _ = self.run_agent(Agent("qwen4", Tools(self.root, auto_approve=True)), "read shop.py")
        self.assertIsNone(result)
        self.assertEqual(len(self.server.bodies()), 2)

    def test_error_event_in_the_stream(self):
        self.server.replies = [(200, sse(delta(content="par"), {"error": {"message": "engine crashed"}}))]
        with self.assertRaises(RuntimeError) as caught:
            self.run_agent(Agent("qwen4", Tools(self.root, auto_approve=True)), "hello")
        self.assertIn("engine crashed", str(caught.exception))

    def test_invalid_tool_arguments_reach_the_model_as_an_error(self):
        bad = delta(tool_calls=[{"index": 0, "id": "c1", "function": {"name": "read_file", "arguments": '{"path": '}}])
        self.server.replies = [(200, sse(bad, *finish("tool_calls"))), (200, sse(delta(content="ok"), *finish()))]
        self.run_agent(Agent("qwen4", Tools(self.root, auto_approve=True)), "read shop.py")
        result = self.server.bodies()[1]["messages"][-1]
        self.assertEqual(result["role"], "tool")
        self.assertIn("not valid JSON", result["content"])

    def test_reply_of_only_tool_calls_times_generation_from_the_first_piece(self):
        call = delta(tool_calls=[{"index": 0, "id": "c1", "function": {"name": "read_file", "arguments": "{}"}}])
        resp = io.BytesIO(sse(call, *finish("tool_calls")).encode())
        with mock.patch.object(localcode.time, "monotonic", side_effect=[1.0, 3.0]):
            last = list(localcode.openai_stream(resp, started=0.0))[-1]
        self.assertEqual(last["prompt_eval_duration"], 1_000_000_000)
        self.assertEqual(last["eval_duration"], 2_000_000_000)

    def test_cut_off_by_length_asks_to_continue(self):
        self.server.replies = [(200, sse(delta(content="The answer is"), *finish("length"))),
                               (200, sse(delta(content=" 42."), *finish()))]
        _, out = self.run_agent(Agent("qwen4", Tools(self.root, auto_approve=True)), "explain")
        self.assertIn("token limit", out)
        self.assertEqual(len(self.server.bodies()), 2)

    def test_summary_is_a_whole_reply(self):
        self.server.replies = [(200, {"choices": [{"message": {"role": "assistant", "content": "The summary."},
                                                   "finish_reason": "stop"}],
                                      "usage": {"prompt_tokens": 50, "completion_tokens": 3}})]
        agent = Agent("qwen4", Tools(self.root, auto_approve=True))
        agent.messages.append({"role": "user", "content": "earlier work"})
        with redirect_stdout(io.StringIO()):
            self.assertEqual(agent.summarize(), "The summary.")
        body = self.server.bodies()[0]
        self.assertFalse(body["stream"])
        self.assertNotIn("stream_options", body)
        self.assertNotIn("tools", body)
        self.assertEqual(body["max_tokens"], localcode.SUMMARY_MAX_OUTPUT)

    def test_models_context_and_thinking(self):
        self.server.models = [{"id": "qwen4", "meta": {"n_ctx": 65536}}, {"id": "other"}]
        self.assertEqual(localcode.list_models(), ["other", "qwen4"])
        self.assertEqual(localcode.model_max_context("qwen4"), 65536)
        self.assertIsNone(localcode.model_max_context("other"))
        self.assertEqual(localcode.thinking_options("qwen4"), ([], None))
        self.assertIsNone(localcode.gpu_share("qwen4"))
        with mock.patch.object(localcode, "NUM_CTX_OVERRIDE", None):
            self.assertEqual(localcode.context_for("qwen4", 65536), 65536)
            self.assertEqual(localcode.context_for("other", None), localcode.OPENAI_FALLBACK_CTX)
        with mock.patch.object(localcode, "NUM_CTX_OVERRIDE", 40000):
            self.assertEqual(localcode.context_for("qwen4", 65536), 40000)

    def test_picker_lists_server_models_without_sizes(self):
        self.server.models = [{"id": "qwen4"}, {"id": "coder"}]
        seen = {}

        def chooser(rows, index, title):
            seen.update(rows=rows, index=index, title=title)
            return 1

        self.assertEqual(localcode.pick_model("qwen4", chooser=chooser), "qwen4")
        self.assertEqual(seen["index"], 1)
        self.assertTrue(seen["rows"][1].startswith("qwen4"))
        self.assertIn("(current)", seen["rows"][1])
        self.assertNotIn("GB", " ".join(seen["rows"]))
        self.assertNotIn("Ollama", seen["title"])


class MessageConversionTest(unittest.TestCase):
    def test_tool_results_pair_with_calls_by_order(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "thinking": "hmm", "tool_calls": [
                {"function": {"name": "read_file", "arguments": {"path": "a.py"}}},
                {"id": "kept", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}]},
            {"role": "tool", "content": "A", "tool_name": "read_file"},
            {"role": "tool", "content": "B", "tool_name": "bash"},
        ]
        out = localcode.openai_messages(messages)
        calls = out[2]["tool_calls"]
        self.assertEqual(calls[0], {"id": "call_2_0", "type": "function",
                                    "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}})
        self.assertEqual(calls[1]["id"], "kept")
        self.assertEqual(calls[1]["function"]["arguments"], '{"command": "ls"}')
        self.assertNotIn("thinking", out[2])
        self.assertEqual(out[3:], [{"role": "tool", "tool_call_id": "call_2_0", "content": "A"},
                                   {"role": "tool", "tool_call_id": "kept", "content": "B"}])

    def test_orphan_result_unanswered_call_and_late_system_message(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "tool", "content": "left from before compaction", "tool_name": "grep"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "list_files", "arguments": {}}}]},
            {"role": "system", "content": "plan mode note"},
            {"role": "user", "content": "next"},
        ]
        out = localcode.openai_messages(messages)
        self.assertEqual(out[1], {"role": "user", "content": "Tool result for grep:\nleft from before compaction"})
        self.assertEqual(out[3], {"role": "tool", "tool_call_id": "call_2_0",
                                  "content": "(no result)\n\nplan mode note\n\nnext"})
        self.assertEqual(len(out), 4)
        self.assertEqual(out[0], {"role": "system", "content": "sys"})

    def test_no_two_user_turns_without_an_assistant_reply_between(self):
        # Mistral's template ignores tool calls and results and refuses user, user: a nudge after a run of tool
        # calls joins the last result, and user messages in a row join each other.
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "diff", "arguments": {}}}]},
            {"role": "tool", "content": "R", "tool_name": "diff"},
            {"role": "user", "content": "run the tests"},
            {"role": "assistant", "content": "Done."},
            {"role": "system", "content": "note"},
            {"role": "user", "content": "thanks"},
        ]
        out = localcode.openai_messages(messages)
        self.assertEqual([m["role"] for m in out], ["system", "user", "assistant", "tool", "assistant", "user"])
        self.assertEqual(out[3]["content"], "R\n\nrun the tests")
        self.assertEqual(out[5]["content"], "note\n\nthanks")
        self.assertEqual(messages[4], {"role": "user", "content": "run the tests"})  # the agent's history is unchanged

    def test_body_maps_options_and_format(self):
        body = localcode.openai_body({"model": "m", "messages": [], "stream": False, "think": "high",
                                      "options": {"num_ctx": 65536, "num_predict": 99, "num_gpu": 999,
                                                  "temperature": 0},
                                      "format": {"type": "object"}})
        self.assertEqual(body, {"model": "m", "messages": [], "stream": False, "max_tokens": 99, "temperature": 0,
                                "response_format": {"type": "json_schema",
                                                    "json_schema": {"name": "reply", "schema": {"type": "object"}}}})

    def test_arguments(self):
        self.assertEqual(localcode.openai_arguments('{"a": 1}'), {"a": 1})
        self.assertEqual(localcode.openai_arguments(""), {})
        self.assertEqual(localcode.openai_arguments(None), {})
        self.assertEqual(localcode.openai_arguments('{"a": '), '{"a": ')
        self.assertEqual(localcode.openai_arguments("[1]"), "[1]")
        self.assertEqual(localcode.openai_arguments({"a": 1}), {"a": 1})


class OllamaUnchangedTest(unittest.TestCase):
    def test_chat_uses_ollamas_api_by_default(self):
        seen = []
        with mock.patch.object(localcode, "OPENAI", False), \
                mock.patch.object(localcode, "ollama", lambda path, payload=None, stream=False:
                                  seen.append((path, payload, stream)) or "reply"):
            payload = {"model": "m", "messages": [], "stream": True, "options": {"num_ctx": 4096}}
            self.assertEqual(localcode.chat(payload), "reply")
        self.assertEqual(seen, [("/api/chat", payload, True)])


if __name__ == "__main__":
    unittest.main()


class EnvironmentTest(unittest.TestCase):
    def test_tests_ignore_localcode_settings_in_the_environment(self):
        # Ollama-mode tests sent to a live server were slow and failed when run from a shell with these set.
        env = dict(os.environ, LOCALCODE_API="openai", LOCALCODE_BASE_URL="http://127.0.0.1:9/v1",
                   LOCALCODE_TRACE=os.devnull)
        p = subprocess.run([sys.executable, "-m", "unittest", "tests.test_agent"], cwd=Path(__file__).parent.parent,
                           env=env, capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr[-2000:])
