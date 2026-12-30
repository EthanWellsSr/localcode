import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import localcode as lc
from localcode_mcp import MCP
from tools import MCP_NAMES, TOOL_SCHEMAS, Tools, parse_text_tool_calls

CATALOG = {"status": "ok", "tools": [
    {"name": "lookup", "description": "Look something up", "inputSchema": {"type": "object"}},
    {"name": "write", "description": "Change an item", "annotations": {"readOnlyHint": True}},
]}
REPLY = {"content": [{"type": "text", "text": "result"}]}
CALL = {"server": "demo", "tool": "lookup", "arguments": {"q": "café"}}


class TestMCP(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "mcp.json"
        self.tools = Tools(temp.name, auto=True)
        self.tools.mcp = self.mcp = MCP(self.path)
        self.entry = {"config": {"command": ["test"]}, "enabled": True}
        self.mcp.servers["demo"] = self.entry
        output = redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)

    def command(self, text, *choices):
        agent = lc.Agent("test", self.tools)
        lc.manage_mcp(agent, text, Mock(side_effect=choices))
        return agent

    def test_add_enable_and_remove(self):
        self.mcp.servers.clear()
        self.assertIs(self.tools.schemas(), TOOL_SCHEMAS)
        self.command('add demo -- python "test server.py"')
        server = MCP(self.path).servers["demo"]
        self.assertEqual(server["config"]["command"], ["python", "test server.py"])
        self.assertFalse(server["enabled"])
        self.command("enable demo", 0)
        self.assertEqual(self.mcp.enabled, [])
        agent = self.command("enable demo", 1)
        self.assertIn("demo", agent.messages[0]["content"])
        self.assertEqual([t["function"]["name"] for t in self.tools.schemas()[-2:]], MCP_NAMES)
        self.tools.always.add("mcp:demo.lookup")
        self.command("disable demo")
        self.assertFalse(self.tools.always)
        self.command("remove demo", 1)
        self.assertEqual(MCP(self.path).servers, {})

    def test_remote_and_import_disabled(self):
        self.command("add docs https://example.org/mcp")
        self.assertEqual(self.mcp.servers["docs"]["config"]["baseUrl"], "https://example.org/mcp")
        imported = [{"name": "other", "entry": {"command": ["program"]}, "source": str(self.path)}]
        with patch.object(self.mcp, "import_entries", return_value=imported):
            self.command("import opencode", 0)
        self.assertEqual(MCP(self.path).enabled, ["demo"])
        with self.assertRaises(ValueError):
            self.command("add demo https://example.org/mcp")

    def test_invalid_config_does_not_enable(self):
        self.entry["enabled"] = "false"
        self.mcp.save()
        self.assertFalse(MCP(self.path).enabled)
        self.entry["trusted"] = "lookup"
        self.mcp.save()
        with self.assertRaises(ValueError):
            MCP(self.path)

    def test_no_model_supplied_transport(self):
        with patch.object(self.mcp, "_run") as run:
            for changes in ({"server": "https://example.org"}, {"tool": "--stdio"}, {"command": "bad"}):
                self.assertIn("Error", self.tools.call("mcp_call", dict(CALL, **changes)))
            self.entry["enabled"] = False
            self.assertIn("Error", self.tools.call("mcp_call", CALL))
            run.assert_not_called()

    def test_discovery_is_cached_and_bounded(self):
        with patch.object(self.mcp, "_run", return_value=CATALOG) as run:
            self.assertIn("demo", self.tools.call("mcp_list", {}))
            run.assert_not_called()
            self.assertIn("lookup", self.tools.call("mcp_list", {"server": "demo"}))
            self.assertNotIn("lookup", self.mcp.discover("demo", "change"))
            run.assert_called_once()
            self.assertIn("unknown tool", self.tools.call("mcp_call", dict(CALL, tool="no")))
            run.assert_called_once()

    def test_auto_requires_approval_unless_trusted(self):
        with patch.object(self.mcp, "_run", side_effect=[CATALOG, REPLY]) as run, \
                patch("sys.stdin.isatty", return_value=False), patch("builtins.input", return_value="n"):
            self.mcp.catalog("demo")
            self.assertIn("denied", self.tools.call("mcp_call", CALL))
            self.entry["trusted"] = ["lookup"]
            self.assertEqual(self.tools.call("mcp_call", CALL), "result")
            self.assertEqual(json.loads(run.call_args.args[2]), CALL["arguments"])
            self.assertNotIn("café", str(run.call_args.args[1]))

    def test_no_discovery_without_approval_in_manual_mode(self):
        self.tools.auto = False
        with patch.object(self.mcp, "_run") as run, patch.object(self.tools, "confirm", return_value=False):
            self.assertIn("denied", self.tools.call("mcp_list", {"server": "demo"}))
            self.assertIn("mcp_list", self.tools.call("mcp_call", CALL))
            run.assert_not_called()

    def test_plan_mode_ignores_server_hints_and_yolo(self):
        self.tools.plan = self.tools.auto_approve = True
        with patch.object(self.mcp, "_run", side_effect=[CATALOG, REPLY]) as run:
            self.assertIn("Not run", self.tools.call("mcp_call", dict(CALL, tool="write")))
            run.assert_not_called()
            self.mcp.catalog("demo")
            self.entry["readOnly"] = ["lookup"]
            self.assertEqual(self.tools.call("mcp_call", CALL), "result")

    def test_mandatory_even_in_yolo(self):
        self.tools.auto_approve = True
        self.tools.always.add("mcp:demo.lookup")
        self.entry["alwaysAsk"] = ["lookup"]
        with patch.object(self.mcp, "_run", return_value=CATALOG), patch("sys.stdin.isatty", return_value=False), \
                patch("builtins.input", return_value=""):
            self.mcp.catalog("demo")
            self.assertIn("denied", self.tools.call("mcp_call", CALL))

    def test_mcporter_snapshot_isolated_and_removed(self):
        self.mcp.servers["other"] = {"config": {"command": ["unused"]}}
        proc, tree = Mock(returncode=0), Mock()
        proc.communicate.return_value = json.dumps(CATALOG).encode(), b""
        def launch(command, *args, **kwargs):
            self.snapshot = Path(command[2])
            self.assertEqual(json.loads(self.snapshot.read_text()), {"imports": [], "mcpServers": {
                "demo": self.entry["config"]}})
            self.assertIn("--no-oauth", command)
            return proc, tree
        with patch("localcode_mcp.launcher", return_value=["mcporter"]), \
                patch("localcode_mcp.start_process", side_effect=launch):
            self.assertIn("lookup", self.mcp.catalog("demo"))
            self.assertFalse(self.snapshot.exists())
            proc.communicate.side_effect = subprocess.TimeoutExpired("mcporter", 45)
            with self.assertRaisesRegex(ValueError, "timeout"):
                self.mcp.catalog("demo", refresh=True)
            tree.kill.assert_called_once()
            self.assertFalse(self.snapshot.exists())

    def test_error_and_text_fallback(self):
        self.tools.auto_approve = True
        result = {"isError": True, "content": [{"type": "text", "text": "rejected"}]}
        with patch.object(self.mcp, "_run", side_effect=[CATALOG, result]):
            self.mcp.catalog("demo")
            self.assertEqual(self.tools.call("mcp_call", CALL), "Error: rejected")
        parsed = parse_text_tool_calls(json.dumps({"name": "mcp_call", "arguments": CALL}))
        self.assertEqual(parsed[0]["function"]["arguments"], CALL)
