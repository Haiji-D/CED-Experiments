"""CPU integration tests for the seven-mode controller, scoring and resume logic."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace as NS

from ced_worker import CONFIGS, IDENTITY, REBUILD
from grading import grade, last_box, normalize, references
from layers import evaluate, validate
from speed import fixed_sweep, stats


class ToyLLM:
    def __init__(self):
        self.name = "native"
        self.seen = []
        self.broken = False

    def collective_rpc(self, method, args=()):
        if method == "ced_select":
            self.name, self.audit = args
            self.n = self.rows = 0
        else:
            assert method == "ced_report"
        e, d = CONFIGS.get(self.name, (20, 20))
        return [dict(config=self.name, depth=d + 20, source=e, calls=self.n,
                     rows=self.rows, terminal=self.n if self.audit else 0,
                     writes=self.n if e < 20 or self.name in (IDENTITY, REBUILD) else 0,
                     relative_max=0. if e == 20 else 0.5) for _ in range(4)]

    def generate(self, prompts, params, use_tqdm):
        if self.name != "native":
            self.n += params.max_tokens
            self.rows += sum(len(p["prompt_token_ids"]) + params.max_tokens - 1 for p in prompts)
        result = []
        for p in prompts:
            ids = p["prompt_token_ids"]
            if params.ignore_eos:
                bad = self.name == IDENTITY and self.broken
                answer = NS(token_ids=[int(bad)] * params.max_tokens, finish_reason="length")
            else:
                self.seen.append((self.name, ids[0]))
                answer = NS(token_ids=[33, 22, ids[0], 1], finish_reason="stop")
            result.append(NS(prompt_token_ids=ids, outputs=[answer]))
        return result


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[2] / "logs/bench36/tmp"
        path.mkdir(parents=True, exist_ok=True)
        tmp = tempfile.TemporaryDirectory(dir=path)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.llm = ToyLLM()
        self.groups = {key: [{"id": name, "prompt_token_ids": [i, 77]}]
                       for i, (key, name) in enumerate([("simpleqa", "simpleqa/0"),
                          ("bbh", "bbh/date_understanding/0"), ("math", "math/0")], 10)}
        self.gold = {"simpleqa/0": "Paris", "bbh/date_understanding/0": "(B)", "math/0": "4"}
        mapping = {10: "Paris.", 11: "So the answer is (B).", 12: r"x=\boxed{4}"}
        self.tok = NS(decode=lambda ids, **kw: mapping.get(ids[0], "") if ids else "")
        self.fixed = NS(ignore_eos=True, max_tokens=4)
        self.params = NS(ignore_eos=False, max_tokens=10)

    def test_validate_and_failure(self):
        with redirect_stdout(io.StringIO()):
            validate(self.llm, self.groups, self.fixed, self.root, 0.03)
            self.assertTrue(json.loads((self.root / "validation.json").read_text())["passed"])
            self.llm = ToyLLM()
            self.llm.broken = True
            with self.assertRaisesRegex(RuntimeError, "changed native"):
                validate(self.llm, self.groups, self.fixed, self.root, 0.03)
            self.assertFalse(json.loads((self.root / "validation.json").read_text())["passed"])

    def test_resume(self):
        args = (self.groups, self.params, self.tok, self.gold, 22, 1, self.root, list(CONFIGS), 1, "test")
        with redirect_stdout(io.StringIO()):
            evaluate(self.llm, *args)
            self.assertEqual(len(set(self.llm.seen)), 21)
            self.assertEqual(len(self.llm.seen), 21)
            result = json.loads((self.root / "summary.json").read_text())
            self.assertEqual(sum(r["correct"] for r in result["groups"]), 21)
            self.assertEqual(result["finished"], 21)
            evaluate(None, *args)
            path = self.root / "results/E5_D20/math/000000.json"
            path.unlink()
            self.llm.seen.clear()
            evaluate(self.llm, *args)
            self.assertEqual(self.llm.seen, [("E5_D20", 12)])
            with self.assertRaisesRegex(RuntimeError, "Incompatible"):
                evaluate(self.llm, *args[:-1], "different")

    def test_fixed(self):
        report = dict(fixed=[])
        with redirect_stdout(io.StringIO()):
            fixed_sweep(self.llm, [q[0] for q in self.groups.values()], 3, 4, [1, 3],
                        lambda *args: self.fixed, self.root, self.root / "sweep.json", report)
        self.assertEqual(report["fixed"][-1]["same_all"], 3)

    def test_scoring(self):
        self.assertEqual(last_box(r"\boxed{1} and \boxed{\frac{a}{b}}"), r"\frac{a}{b}")
        self.assertIsNone(last_box(r"\boxed{3"))
        self.assertNotEqual(normalize("math/0", "-1"), normalize("math/0", "1"))
        cases = [([10], "stop"), ([10, 22, 10, 1], "length"),
                 ([10, 22, 1], "stop"), ([10, 22, 11, 1], "stop")]
        rows = [dict(id="simpleqa/0", ids=x, finish=f) for x, f in cases]
        item = stats(rows, 60, self.tok, 22, 1)
        grade(rows, self.tok, self.gold)
        self.assertFalse(any(r["correct"] for r in rows))
        self.assertEqual((item["truncated"], item["complete"], item["missing_close"]), (1, 1, 1))

    def test_all_labels(self):
        path = Path(__file__).resolve().parents[2] / "exp/bench36/data"
        refs = references(path)
        self.assertEqual(len(refs), 12511)
        self.assertTrue(all(normalize(k, v) for k, v in refs.items()))


if __name__ == "__main__":
    unittest.main()
