"""Theory-of-Mind chain-of-thought (ToM-CoT) data for empathic inference (Task 2), built without any model or human
annotation: every intermediate mental state has a verifiable target.

Chain (one tag per step, then the answer)
  <situation>  1 situational empathy: how would a typical viewer feel? valence / arousal (1-9) and 2-4 candidate emotions
               target z1 = the other viewers' mean report of the clip (and their most common emotions)
  <body>       2 body perception: is this person's bodily arousal higher than, the same as, or lower than THEIR OWN usual
               level? (and, with facial EMG, which muscle is more active). Body only, no emotion words.
               target z2 = signal-processing direction: mean of z(HR), z(EDA) (z = level vs. the person's usual level in
               units of the person's spread over clips), >= +0.5 higher, <= -0.5 lower, else same
  <person>     3 perspective taking: from this person's rating habit (k = all) and today's body, did this person feel
               more / equally / less pleasant and aroused than a typical viewer?
               target z3 = sign(y - n) per dimension, "same" when |y - n| < 1
  <answer>     4 calibrated conclusion: {"valence": y, "arousal": y, "emotion": one of the candidates} (= the person's
               own report)
Settings: Track A (norm given) / B (not given) x k = 0 / all (history given), as in Task 2.

Leakage rule: training examples for a test cell k (subject group k // 2, clip half k % 2) come only from rows whose
subject group != k // 2 AND clip half != k % 2 (no shared person, no shared clip). The VR rows and the report rows are
never in a training file unless --include-report is given.

Optional rewriting: --rewrite-url / --rewrite-model paraphrase every template chain into natural language through any
OpenAI-compatible endpoint (N variants); each variant is re-parsed with the same rules as the consistency reward and
discarded if any step disagrees with its target.

Output (ms-swift / LLaMA-Factory style JSONL): {"id", "messages": [system, user, assistant], "images": [paths],
"targets": {...}, "meta": {...}}; frames are written once to <work>/cot/frames/.
"""
import json
import re

import numpy as np

from . import task2 as T2

EMO = T2.EMO
SYSTEM = ("You are an empathizer. Your task is to judge how ONE particular person felt while watching the video below. "
          "Reason in four steps, writing each step inside its tag, then give the answer.")
STEPS = ("<situation> Step 1, situational empathy: how would a typical viewer feel watching this? Give valence and arousal "
         "(1-9) and 2-4 candidate emotions. </situation>\n"
         "<body> Step 2, body perception: is this person's bodily arousal higher than, the same as, or lower than their own "
         "usual level? If facial-muscle activity is given, which muscle is more active? Describe the body only; do not name "
         "emotions. </body>\n"
         "<person> Step 3, perspective taking: from this person's earlier reports and today's body, did this person feel "
         "more, equally or less pleasant, and more, equally or less aroused, than a typical viewer? Re-rank the candidates. "
         "</person>\n"
         "<answer> Step 4, calibrated conclusion: depart from step 1 only when step 3 gives enough reason. Output JSON "
         '{"valence": 1-9, "arousal": 1-9' + '{emo}' + "}. </answer>")
QUAD = {(1, 1): ["amusement", "excitement"], (1, 0): ["contentment", "relaxation"], (0, 1): ["fear", "anger", "disgust"],
        (0, 0): ["sadness", "boredom"]}
WORD = {1: "higher", 0: "the same", -1: "lower"}


def three(v, thr):
    return 1 if v >= thr else -1 if v <= -thr else 0


def body_direction(body):
    """z2: arousal direction (+1 / 0 / -1) from HR / EDA; face: zygomaticus minus corrugator direction or None"""
    zs = [body[k]["z"] for k in ("hr", "eda") if body and k in body]
    aro = three(float(np.mean(zs)), 0.5) if zs else 0
    face = None
    if body and "emg_zygo" in body and "emg_coru" in body:
        face = three(body["emg_zygo"]["z"] - body["emg_coru"]["z"], 0.5)
    return aro, face


def candidates(t, nv, na):
    if t["share"] is not None:
        order = [EMO[k] for k in np.argsort(-np.asarray(t["share"]), kind="stable") if t["share"][k] > 0][:3]
        order = order or ["neutral"]
        rep = [e for e in (t["y"]["emotion"] or []) if e in order]
        if not rep and t["y"]["emotion"]:
            order.append(t["y"]["emotion"][0])                        # keep the person's report among the candidates
        return order
    return QUAD[(int(nv >= 5), int(na >= 5))]


def habit(rows, t):
    """this person's mean deviation from the other viewers on their OTHER clips (the k = all information)"""
    oth = [r for r in rows if r["ds"] == t["ds"] and r["subj"] == t["subj"] and r["stim"] != t["stim"]]
    if not oth:
        return 0.0, 0.0, 0
    return (float(np.mean([r["y"]["valence"] - r["nv"] for r in oth])), float(np.mean([r["y"]["arousal"] - r["na"] for r in oth])),
            len(oth))


def user_prompt(t, track, k_all, nimg):
    s = f"<situation input> A person watched {t['what']}, alone."
    if nimg:
        s += " The images are 8 frames sampled evenly from the video, in order; no audio."
    if track == "A":
        s += f" Other viewers of this video reported on average valence {t['nv']:.1f} and arousal {t['na']:.1f} (1-9)."
        if t["share"] is not None:
            s += " Their emotions: " + ", ".join(f"{e} {round(100 * p)}%" for e, p in zip(EMO, t["share"]) if p > 0) + "."
    s += ("\n\n<body input> This person's physiology during the last 30 s, relative to THIS person's usual level:\n"
          + (t["reading"] or "(not available)"))
    if k_all:
        s += "\n\n<history input> This person's own reports on other videos of the study (one line per video):\n" + \
             "\n".join(f"- {m}" for m in t["mem"])
    emo = (', "emotion": one of ' + "/".join(EMO)) if t["share"] is not None else ""
    return s + "\n\n" + STEPS.replace("{emo}", emo)


def chain(t, rows, track, k_all):
    """-> (assistant text, targets)"""
    nv, na = t["nv"], t["na"]
    cand = candidates(t, nv, na)
    yv, ya = t["y"]["valence"], t["y"]["arousal"]
    z3v, z3a = (0 if abs(yv - nv) < 1 else int(np.sign(yv - nv))), (0 if abs(ya - na) < 1 else int(np.sign(ya - na)))
    aro, face = body_direction(t.get("body"))
    hv, ha, hn = habit(rows, t) if k_all else (0.0, 0.0, 0)
    src = "Other viewers reported" if track == "A" else "A typical viewer would likely feel"
    s1 = (f"{src} valence about {nv:.1f} and arousal about {na:.1f}. Candidate emotions: {', '.join(cand)}.")
    parts = []
    for k, nm in (("hr", "heart rate"), ("eda", "skin conductance")):
        if t.get("body") and k in t["body"]:
            parts.append(f"{nm} is {WORD[three(t['body'][k]['z'], 0.75)]} than usual" if three(t["body"][k]["z"], 0.75) else f"{nm} is about usual")
    if t.get("body") and "eda" in t["body"]:
        parts.append(f"{t['body']['eda']['n_scr']} skin-conductance response(s)")
    s2 = ("; ".join(parts) + ". " if parts else "") + f"Overall, this person's bodily arousal is {WORD[aro]} than their usual level."
    s2 = s2.replace("the same than", "the same as")
    if face is not None:
        s2 += (" The smiling muscle is more active than the frowning muscle." if face > 0 else
               " The frowning muscle is more active than the smiling muscle." if face < 0 else " Neither facial muscle dominates.")
    ev = []
    if k_all and hn:
        ev.append(f"on {hn} other videos this person rated valence {hv:+.1f} and arousal {ha:+.1f} relative to other viewers")
    ev.append(f"today's bodily arousal is {WORD[aro]} than usual".replace("the same than", "the same as"))
    cmp = lambda z, a: f"more {a}" if z > 0 else f"less {a}" if z < 0 else f"about as {a}"
    s3 = ("Evidence: " + "; ".join(ev) + f". So, compared with a typical viewer, this person felt {cmp(z3v, 'pleasant')} "
          f"and {cmp(z3a, 'aroused')}.")
    rep = t["y"]["emotion"] or []
    emo = next((e for e in cand if e in rep), rep[0] if rep else None)
    if t["share"] is not None:
        s3 += f" Most fitting candidate: {emo}."
    ans = {"valence": round(yv, 1), "arousal": round(ya, 1)}
    if t["share"] is not None:
        ans["emotion"] = emo
    text = (f"<situation>{s1}</situation>\n<body>{s2}</body>\n<person>{s3}</person>\n<answer>{json.dumps(ans)}</answer>")
    targets = dict(z1=dict(valence=round(nv, 2), arousal=round(na, 2), candidates=cand), z2=dict(arousal=aro, face=face),
                   z3=dict(valence=z3v, arousal=z3a), y=dict(valence=yv, arousal=ya, emotion=rep or None))
    return text, targets


# ================================================================================================ rule checks
def parse_chain(text):
    """-> dict(z1v, z1a, cand, z2, z3v, z3a, ans) or None (missing / misordered tags)"""
    tags = ["situation", "body", "person", "answer"]
    pos = [text.find(f"<{g}>") for g in tags]
    if min(pos) < 0 or pos != sorted(pos):
        return None
    seg = {g: (re.search(fr"<{g}>(.*?)</{g}>", text, re.S) or [None, ""])[1] for g in tags}
    try:
        nums = [float(x) for x in re.findall(r"(?<![\d.+-])(\d(?:\.\d+)?)(?!\d|\.\d)", seg["situation"])]
        z1v, z1a = nums[0], nums[1]
        ans = json.loads(re.search(r"\{.*\}", seg["answer"], re.S).group(0))
    except Exception:
        return None
    cand = [e for e in EMO + ["amusement", "excitement", "contentment", "relaxation", "boredom"]
            if re.search(fr"\b{e}\b", seg["situation"].lower())]
    m = re.search(r"arousal is (higher|the same|lower)", seg["body"])
    z2 = {"higher": 1, "the same": 0, "lower": -1}[m.group(1)] if m else None
    dirs = re.findall(r"(more|less|about as) (pleasant|aroused)", seg["person"])
    d = {b: {"more": 1, "less": -1, "about as": 0}[a] for a, b in dirs}
    return dict(z1v=z1v, z1a=z1a, cand=cand, z2=z2, z3v=d.get("pleasant"), z3a=d.get("aroused"), ans=ans)


def consistent(p):
    """the consistency rules (also the GRPO consistency reward): step 3 'more' needs y > step-1 value, 'less' y <, 'same'
    |y - step-1 value| < 1; the final emotion must be one of the step-1 candidates"""
    if p is None:
        return False
    for z, v1, k in ((p["z3v"], p["z1v"], "valence"), (p["z3a"], p["z1a"], "arousal")):
        y = p["ans"].get(k)
        if z is None or y is None:
            return False
        if (z > 0 and not y > v1) or (z < 0 and not y < v1) or (z == 0 and not abs(y - v1) < 1):
            return False
    e = p["ans"].get("emotion")
    return e is None or e in p["cand"]


def matches(p, tg, tol=0.051):
    """every parsed intermediate state equals its target (the rule check applied to rewritten chains)"""
    return (p is not None and abs(p["z1v"] - tg["z1"]["valence"]) <= tol + 0.05 and abs(p["z1a"] - tg["z1"]["arousal"]) <= tol + 0.05
            and p["z2"] == tg["z2"]["arousal"] and p["z3v"] == tg["z3"]["valence"] and p["z3a"] == tg["z3"]["arousal"]
            and abs(p["ans"].get("valence", -9) - tg["y"]["valence"]) <= tol and abs(p["ans"].get("arousal", -9) - tg["y"]["arousal"]) <= tol)


# ================================================================================================ build
def save_frames(cfg, t):
    import base64
    if t["img"] is None:
        return []
    d = cfg.work / "cot/frames" / f"{t['ds']}_{t['stim']}"
    d.mkdir(parents=True, exist_ok=True)
    out = []
    for j, b in enumerate(t["img"]):
        f = d / f"f{j}.jpg"
        if not f.exists():
            f.write_bytes(base64.b64decode(b))
        out.append(str(f))
    return out


def build(cfg, fold="all", settings=("A_all", "A_0", "B_all", "B_0"), include_report=False, sets=("film",),
          rewrite=None, n_rewrite=3):
    rows = T2.load(cfg)
    pool = [t for t in rows if t["set"] in sets]
    if fold != "all":
        k = int(fold)
        pool = [t for t in pool if t.get("cell", -1) >= 0 and t["cell"] // 2 != k // 2 and t["cell"] % 2 != k % 2]
    if not include_report:
        pool = [t for t in pool if not t.get("report") and t["set"] != "vr"]
    out, n_bad = [], 0
    for t in pool:
        imgs = save_frames(cfg, t)
        for st in settings:
            track, k_all = st[0], st.endswith("all")
            text, tg = chain(t, rows, track, k_all)
            p = parse_chain(text)
            if not (consistent(p) and matches(p, tg)):
                n_bad += 1                                             # template chain contradicts a rule: skip
                continue
            user = ("<image>" * len(imgs)) + user_prompt(t, track, k_all, len(imgs))
            ex = dict(id=f"{t['i']}|{st}", messages=[dict(role="system", content=SYSTEM), dict(role="user", content=user),
                                                     dict(role="assistant", content=text)],
                      images=imgs, targets=tg, meta=dict(ds=t["ds"], subj=t["subj"], stim=t["stim"], cell=t.get("cell"),
                                                        setting=st, split=t.get("split"), report=bool(t.get("report"))))
            out.append(ex)
            if rewrite is not None:
                for j, txt in enumerate(rewrite(text, n_rewrite)):
                    q = parse_chain(txt)
                    if consistent(q) and matches(q, tg):
                        out.append(dict(ex, id=f"{ex['id']}|rw{j}", messages=ex["messages"][:2] + [dict(role="assistant", content=txt)]))
    name = f"tomcot_{'all' if fold == 'all' else f'train_fold{fold}'}.jsonl"
    path = cfg.work / "cot" / name
    with open(path, "w") as f:
        for ex in out:
            f.write(json.dumps(ex) + "\n")
    print(f"ToM-CoT: {len(out)} examples from {len(pool)} rows x {len(settings)} settings -> {path} "
          f"({n_bad} template chains failed the rule check and were skipped)", flush=True)
    return path


def rewriter(base_url, model, api_key_env=None):
    """paraphrase a template chain (facts, numbers, tags and answer unchanged) through an OpenAI-compatible endpoint"""
    import os
    from openai import OpenAI
    cli = OpenAI(base_url=base_url, api_key=os.environ.get(api_key_env or "", "") or "none", timeout=300)
    instr = ("Rewrite the following reasoning so that it reads like natural, fluent reasoning. Keep the four tags and their "
             "order, keep every number, every direction word (higher / the same / lower; more / less / about as) and the "
             "final JSON exactly as they are; do not add new facts. Output only the rewritten text.\n\n")

    def fn(text, n):
        outs = []
        for j in range(n):
            try:
                r = cli.chat.completions.create(model=model, temperature=0.8, seed=j, max_tokens=800,
                                                messages=[dict(role="user", content=instr + text)],
                                                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
                outs.append(r.choices[0].message.content or "")
            except Exception as e:
                print("rewrite failed:", str(e)[:200])
        return outs
    return fn
