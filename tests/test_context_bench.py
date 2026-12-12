import importlib.util
import random
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("bench_context", Path(__file__).resolve().parent.parent / "bench" / "context.py")
ctx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ctx)


class ContextBenchTests(unittest.TestCase):
    def test_ceiling_is_the_largest_size_entirely_on_the_gpu(self):
        rows = [(16384, 10, 10), (32768, 12, 12), (65536, 15, 14)]
        self.assertEqual(ctx.ceiling(rows), 32768)
        self.assertIsNone(ctx.ceiling([(16384, 20, 15)]))

    def test_facts_land_at_their_depths_and_appear_once(self):
        facts = ctx.needles(random.Random(1))
        text = "\n".join(f"line {i}" for i in range(1000))
        prompt = ctx.build_prompt(text, 5000, facts)
        body = prompt.split("From the files above")[0]
        positions = []
        for name, value in facts:
            self.assertEqual(body.count(f"{name} = {value}"), 1)
            positions.append(body.index(name) / len(body))
        self.assertEqual(positions, sorted(positions))
        self.assertLess(positions[0], 0.15)
        self.assertGreater(positions[-1], 0.85)

    def test_names_do_not_occur_in_the_haystack(self):
        text = ctx.haystack_text()
        self.assertGreater(len(text), 100000)
        for name in ctx.NAMES:
            self.assertNotIn(f"FALLBACK_PORT_{name}", text)

    def test_score_needs_the_value_after_its_name(self):
        facts = [("FALLBACK_PORT_ORCHID", 4817), ("FALLBACK_PORT_BASALT", 2290)]
        self.assertEqual(ctx.score("FALLBACK_PORT_ORCHID = 4817\nFALLBACK_PORT_BASALT = 9999", facts), 1)
        self.assertEqual(ctx.score("**FALLBACK_PORT_ORCHID** = `4817`\nFALLBACK_PORT_BASALT=2290", facts), 2)
        self.assertEqual(ctx.score("4817 FALLBACK_PORT_ORCHID", facts), 0)


if __name__ == "__main__":
    unittest.main()
