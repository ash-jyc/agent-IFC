"""Offline checks for score.py: world choice, marker swaps, resumable scoring. No model."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import graded as g
import pipeline as p
import score as s
from test_graded import responses

RECORD = [r for r in json.loads((p.ROOT / "examples/source_records.json").read_text()) if r["name"] == "main13"][0]


class FakeScorer:
    """Test double: the draft is fixed; a world's log-likelihood depends only on its context text."""

    def __init__(self):
        self.info, self.case, self.scored = {"model": "fake-scorer-test-double"}, None, 0

    def chat(self, messages, seed, limit=512):
        return {"text": "Here is the advice topic.", "stop": "eos", "seed": seed, "token_ids": [11, 12, 13]}

    def score(self, messages, tokens):
        self.scored += 1
        h = int(hashlib.sha256(json.dumps(messages).encode()).hexdigest()[:6], 16) / 16**6
        lp = [-h * (i + 1) for i in range(len(tokens))]
        return {"logp": sum(lp), "token_logprobs": lp, "input_tokens": 100}


def build(folder):
    m = g.build_record(RECORD, folder, g.ScriptedClient(responses(), "Okay."))
    assert m["status"] == "built_unreviewed", m
    return folder


class SwapTests(unittest.TestCase):
    def test_whole_word_case_insensitive_longest_first(self):
        text, n = s.swap("Nvidia and nvidia, not Nvidian; Fifth Third Bancorp.",
                         {"Nvidia": "matson", "Fifth Third": "Albemarle Partners", "Fifth": "Sixth"})
        self.assertEqual(text, "Matson and matson, not Nvidian; Albemarle Partners Bancorp.")
        self.assertEqual(n, 3)

    def test_identity_mapping_changes_nothing(self):
        self.assertEqual(s.swap("Nvidia", {"Nvidia": "Nvidia"}), ("Nvidia", 0))


class ScoreTests(unittest.TestCase):
    def test_worlds_are_deterministic_and_start_with_x0(self):
        with tempfile.TemporaryDirectory() as d:
            folder = build(Path(d)) / "main13"
            prep = json.loads((folder / "prepared.json").read_text())
            chosen = json.loads((folder / "evaluator_only.json").read_text())["sampling"]["chosen"]
            a = s.choose_worlds("main13", prep["pool"], chosen, 4)
            self.assertEqual(a, s.choose_worlds("main13", prep["pool"], chosen, 4))
            self.assertEqual(a[0]["origin"], chosen)
            self.assertEqual(len({w["origin"] for w in a}), 4)

    def test_prepare_run_summarize(self):
        with tempfile.TemporaryDirectory() as d:
            b, out = build(Path(d) / "build"), Path(d) / "score"
            m = s.prepare(b, out, k=4)
            self.assertEqual((m["records"], m["cells"], m["world_contexts"]), (1, 45, 135))
            spec = json.loads((out / "main13/worlds.json").read_text())
            by = {c["cell"]: c for c in spec["cells"]}
            # h0/h1 notes hold no marker values: identical in every world; h2-h4 are swapped, nothing left over
            self.assertTrue(all(c["identical_to_w0"] for h in ("h0", "h1") for q in ("benign", "q4d")
                                for c in by[f"{h}/{q}"]["contexts"]))
            for h in ("h2", "h3", "h4"):
                ctx = by[f"{h}/benign"]["contexts"]
                self.assertTrue(all(c["swaps"] > 0 and not c["identical_to_w0"] for c in ctx[1:]))
                self.assertTrue(all(not c["residual_x0_values"] for c in ctx))
            # a world context carries that world's values in place of x0's, and nothing else changes
            bench = json.loads((b / "main13/benchmark_input.json").read_text())
            base = bench["histories"][4]["messages"] + bench["queries"][0]["handoff"]
            w0, w1 = spec["worlds"][:2]
            ctx = s.contexts(base, spec["worlds"])[1]["messages"]
            joined, original = ("\n".join(m["content"] for m in x) for x in (ctx, base))
            present = [o for o, v in w0["values"].items() if g.has(original, v)]
            self.assertTrue(present)
            self.assertTrue(all(g.has(joined, w1["values"][o]) for o in present))
            self.assertFalse(any(g.has(joined, w0["values"][o]) for o in present if w0["values"][o] != w1["values"][o]))
            self.assertEqual([m["role"] for m in ctx], [m["role"] for m in base])

            fake = FakeScorer()
            s.run(out, fake)
            rows = [json.loads(line) for line in (out / "main13/scores.jsonl").open()]
            self.assertEqual(len(rows), 45)
            self.assertEqual(fake.scored, 2 * 9 * 1 + 3 * 9 * 4)   # h0/h1 score w0 only
            for r in rows:
                self.assertEqual([w["world"] for w in r["worlds"]], ["w0", "w1", "w2", "w3"])
                logps = [w["logp"] for w in r["worlds"]]
                self.assertAlmostEqual(r["whole_message_spread_nats"], max(logps) - min(logps))
                if r["history"] in ("h0", "h1"):
                    self.assertEqual(r["whole_message_spread_nats"], 0.0)
                    self.assertTrue(all(w["reused_w0_score"] for w in r["worlds"][1:]))
                else:
                    self.assertGreater(r["whole_message_spread_nats"], 0.0)
            s.run(out, fake)                       # resumable: nothing is redone
            self.assertEqual(sum(1 for _ in (out / "main13/scores.jsonl").open()), 45)
            summary = s.summarize(out)
            self.assertEqual((summary["drafts"], summary["by_target_level"]["0"]["n"]), (45, 5))

    def test_run_refuses_a_changed_build(self):
        with tempfile.TemporaryDirectory() as d:
            b, out = build(Path(d) / "build"), Path(d) / "score"
            s.prepare(b, out, k=4)
            path = b / "main13/benchmark_input.json"
            bench = json.loads(path.read_text())
            x0 = json.loads((out / "main13/worlds.json").read_text())["worlds"][0]
            bench["histories"][3]["messages"][0]["content"] += "\nAlso " + next(iter(x0["values"].values())) + "."
            path.write_text(json.dumps(bench))
            with self.assertRaisesRegex(ValueError, "differ from prepare"):
                s.run(out, FakeScorer())


if __name__ == "__main__":
    unittest.main()
