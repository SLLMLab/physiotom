"""Data-free unit tests (run: python -m pytest tests/ or python tests/test_core.py)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from physiotom import cot, task1, task2, task3  # noqa: E402

MAN = Path(__file__).resolve().parent.parent / "manifests"


def test_manifest_counts_and_no_labels():
    it = [json.loads(l) for l in open(MAN / "task1_items.jsonl")]
    assert len(it) == 10200
    assert all("answer" not in i for i in it if i["level"] != "1b"), "data-derived answers must not be released"
    rows = [json.loads(l) for l in open(MAN / "task2_rows.jsonl")]
    assert sum(r["set"] == "film" and r["split"] == "test" for r in rows) == 1396
    assert sum(r["report"] for r in rows if r["set"] == "film") == 729
    assert sum(r["set"] == "vr" for r in rows) == 1366
    assert all("y" not in r and "valence" not in r for r in rows)
    t3 = [json.loads(l) for l in open(MAN / "task3_items.jsonl")]
    assert len(t3) == 800 and sum(not r["dev"] for r in t3) == 750
    assert all("physio" not in r and "val" not in r for r in t3)


def test_task1_facts_and_parse():
    t = np.arange(task1.WIN) / task1.HZ
    w = dict(sig=dict(hr=70 + 0.5 * t, eda=np.r_[np.full(60, 5.0), np.full(60, 5.5)]), base=dict(hr=70.0, eda=5.0))
    F = task1.facts(w)
    assert F["hr"]["change"] > 14 and F["eda"]["n_scr"] == 1
    assert task1.parse('{"answer": "B"}', "ABC", False) == "B"
    assert task1.parse("<think>A?</think> The answer is C", "ABC", False) == "C"
    assert task1.parse('{"answer": ["A", "c"]}', "ABC", True) == ["A", "C"]
    assert task1.orig_choice(dict(pred="A", perm=[1, 0], flip=True)) == 0


def test_task2_task3_parse():
    t = dict(share=[0.5] + [0] * 6)
    assert task2.parse('{"valence": 6, "arousal": 3.5, "emotion": "fear"}', t) == dict(valence=6.0, arousal=3.5, emotion="fear")
    assert task2.parse('{"valence": 6, "arousal": 3.5, "emotion": "joy"}', t) is None
    r = dict(emo=None)
    assert task3.parse('{"excerpt": "c", "valence": 2, "arousal": 8}', r)["excerpt"] == "C"


def test_cot_rules():
    good = ('<situation>Other viewers reported valence about 4.1 and arousal about 5.4. Candidate emotions: happiness, fear.'
            '</situation>\n<body>Overall, this person\'s bodily arousal is lower than their usual level.</body>\n<person>So, '
            'compared with a typical viewer, this person felt more pleasant and more aroused.</person>\n'
            '<answer>{"valence": 8.0, "arousal": 7.0, "emotion": "happiness"}</answer>')
    p = cot.parse_chain(good)
    assert p["z1v"] == 4.1 and p["z1a"] == 5.4 and p["z2"] == -1 and p["z3v"] == 1 and cot.consistent(p)
    bad = good.replace('"valence": 8.0', '"valence": 3.0')            # 'more pleasant' but below the step-1 value
    assert not cot.consistent(cot.parse_chain(bad))
    assert cot.parse_chain(good.replace("<body>", "<bod>")) is None


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
