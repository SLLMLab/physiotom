"""Checksums of a build, to confirm that a local rebuild from the raw datasets reproduces the benchmark.

manifests/checksums.json holds, per item, the SHA-256 of the item's canonical text prompt (Task 1: text format, full
signal set, usual level shown, original option order; Task 2: Track A, k = all, no images; Task 3: no images) and, per
task x dataset, one SHA-256 over all answers. Neither reveals a signal value or a label. Prompt hashes are exact: a
different numerical library version can change a rounded digit somewhere; `verify` lists such items so you can judge
whether the difference matters.
"""
import hashlib
import json
from collections import defaultdict

from . import task1 as T1
from . import task2 as T2
from . import task3 as T3


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def fingerprints(cfg):
    fp = dict(task1={}, task2={}, task3={}, labels={})
    lab = defaultdict(list)
    if (cfg.built / "task1.pkl").exists():
        B = T1.load(cfg)
        for it in B["items"]:
            if it["level"] == "1b":
                txt = it["question"]
            else:
                r = T1.render(it, B["store"], sigset="full", fmt="text", base=True, rot=0, spread=B["spread"])
                txt = r["system"] + "\n" + "\n".join(c["text"] for c in r["content"])
            fp["task1"][str(it["iid"])] = sha(txt)
            lab[f"task1/{it['ds']}"].append(f"{it['iid']}:{it.get('answer')}:{it.get('answer_set')}")
    if (cfg.built / "task2.pkl").exists():
        for t in T2.load(cfg):
            m = T2.prompt(t, "A_ctx_phys_mem", False)
            fp["task2"][str(t["i"])] = sha(m[0]["content"] + "\n" + m[1]["content"][-1]["text"] + f"|img={t['img'] is not None}")
            y = t["y"]
            lab[f"task2/{t['ds']}"].append(f"{t['i']}:{y['valence']:.4f}:{y['arousal']:.4f}:{y['emotion']}")
    if (cfg.built / "task3.pkl").exists():
        for r in T3.load(cfg):
            m = T3.prompt(cfg, r, False)
            fp["task3"][f"{r['set']}:{r['id']}"] = sha("".join(c["text"] for c in m[1]["content"]))
            lab[f"task3/{r['ds']}"].append(f"{r['set']}:{r['id']}:{r['gold']}:{r['val']:.4f}:{r['aro']:.4f}:{r['emo']}")
    fp["labels"] = {k: sha("\n".join(sorted(v))) for k, v in lab.items()}
    return fp


def write(cfg):
    fp = fingerprints(cfg)
    json.dump(fp, open(cfg.manifests / "checksums.json", "w"), indent=0, sort_keys=True)
    return fp


def verify(cfg):
    ref = json.load(open(cfg.manifests / "checksums.json"))
    fp = fingerprints(cfg)
    ok_all, n_built, n_ref = True, 0, 0
    for task in ("task1", "task2", "task3"):
        n_ref += len(ref[task])
        n_built += len(fp[task])
        R, F = ref[task], fp[task]
        if not F:
            print(f"{task}: not built")
            continue
        same = [k for k in F if R.get(k) == F[k]]
        diff = [k for k in F if k in R and R[k] != F[k]]
        print(f"{task}: built {len(F)} / {len(R)} items; prompt identical {len(same)}, different {len(diff)}"
              + (f" (e.g. {', '.join(diff[:5])})" if diff else ""))
        ok_all &= not diff
    for k in sorted(ref["labels"]):
        if k in fp["labels"]:
            good = fp["labels"][k] == ref["labels"][k]
            print(f"  labels {k}: {'identical' if good else 'DIFFERENT'}")
            ok_all &= good
        else:
            print(f"  labels {k}: not built")
    if not ok_all:
        print("verification: differences found (see above)")
    elif n_built == n_ref:
        print(f"verification: all {n_ref} items built and identical to the release")
    else:
        print(f"verification: the {n_built} built items are identical to the release; {n_ref - n_built} items are not built "
              f"(their datasets or stimulus frames are not configured)")
    return ok_all
