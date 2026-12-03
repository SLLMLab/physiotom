"""Task 3, elicitor attribution (reverse): which of four video excerpts caused THIS person's bodily response?

Item = one person x one crowd-response event. The model sees 16 s of the person's physiology (1-Hz heart rate and
skin-conductance change; AVDOS-VR: heart rate and four facial-EMG sites) and four 16-s excerpts A-D (8 frames each, one
every 2 s, no titles, no audio), then answers
  Q1  which excerpt was the person watching (= which situation elicited the response); gold = the excerpt shown on
      screen when the response was recorded, so no annotation is needed;
  Q2  how this person felt: valence / arousal (1-9; CASE, CEAP-360VR, AVDOS-VR: the person's continuous rating
      averaged over the 16 s; MAHNOB-HCI: the person's report for the film) and, on MAHNOB-HCI, the ONE emotion.
Event-balance contract: every excerpt contains a crowd-response event, at a different position, so video alone and
body alone are at chance; the model has to align WHEN the response occurs with WHEN something happens.
Sets: film (CASE 200, MAHNOB-HCI 200; MAHNOB subject group 0 = 50 development items) and vr (CEAP-360VR 200,
AVDOS-VR 200). Report items = 750.
"""
import base64
import json
import pickle

import numpy as np

HZ, L, K = 4, 16, 4
LET = "ABCD"
EMO = ["happiness", "sadness", "anger", "fear", "disgust", "surprise", "neutral"]
SYS = "You are an expert in human emotion and psychophysiology. Answer only with the requested JSON."
INTRO = ("A person watched film clips alone in a lab while their heart rate and skin conductance were recorded. Below are "
         "16 seconds of THIS person's physiology (time 0-16 s), then four 16-second video excerpts (A-D), each shown as 8 "
         "frames, one every 2 s, in order (no audio). Exactly one excerpt is what the person was watching during these 16 "
         "seconds; its time axis is aligned with the physiology. Bodily responses such as a rise in skin conductance or a "
         "change in heart rate typically follow an arousing moment (sudden event, loud sound, shocking or funny moment) by "
         "about 1-3 seconds.\n\n")
INTRO_VR = {
    "ceap": ("A person watched 360-degree videos in a VR headset while their heart rate and skin conductance were recorded "
             "with a wristband. Below are 16 seconds of THIS person's physiology (time 0-16 s), then four 16-second video "
             "excerpts (A-D), each shown as 8 frames (flattened 360-degree panoramas), one every 2 s, in order (no audio). "
             "Exactly one excerpt is what the person was watching during these 16 seconds; its time axis is aligned with the "
             "physiology. Bodily responses such as a rise in skin conductance or a change in heart rate typically follow an "
             "arousing moment (sudden event, threat, speed, height, shocking or funny moment) by about 1-3 seconds.\n\n"),
    "avdos": ("A person watched short videos in a VR headset while their heart rate and facial muscle activity (sensors in "
              "the headset's face mask) were recorded. Below are 16 seconds of THIS person's physiology (time 0-16 s), then "
              "four 16-second video excerpts (A-D), each shown as 8 frames, one every 2 s, in order (no audio). Exactly one "
              "excerpt is what the person was watching during these 16 seconds; its time axis is aligned with the physiology. "
              "Facial muscle responses such as a smile (zygomaticus, often with orbicularis oculi), a frown (corrugator) or a "
              "brow raise (frontalis) typically follow the eliciting moment (funny, cute, disgusting, sad or surprising "
              "moment) by about 0.5-2 seconds.\n\n")}


# ================================================================================================ physiology text
def film_physio(ds, hr, eda, a):
    """time-stamped 1-Hz HR (bpm) and skin-conductance change from the window start (CASE: device units x 1000)"""
    hr, eda = np.asarray(hr, float)[a:a + L * HZ], np.asarray(eda, float)[a:a + L * HZ]
    unit = "uS" if ds == "mahnob" else "relative units"
    eda = eda - eda[0]
    if ds == "case":
        eda = eda * 1000
    t = np.arange(0, L)
    hr1 = [np.nanmean(hr[i * HZ:(i + 1) * HZ]) for i in t]
    e1 = [np.nanmean(eda[i * HZ:(i + 1) * HZ]) for i in t]
    return ("time (s):              " + " ".join(f"{i:>5d}" for i in t) + "\n"
            "heart rate (bpm):      " + " ".join(f"{v:5.0f}" for v in hr1) + "\n"
            f"skin conductance change ({unit}): " + " ".join(f"{v:+5.2f}" for v in e1) + "\n")


def vr_physio(ds, s, a):
    t = np.arange(L)
    one = lambda x: [float(np.nanmean(np.asarray(x, float)[a + i * HZ:a + (i + 1) * HZ])) for i in t]
    txt = "time (s):              " + " ".join(f"{i:>5d}" for i in t) + "\n"
    txt += "heart rate (bpm):      " + " ".join(f"{v:5.0f}" for v in one(s["hr"])) + "\n"
    if ds == "ceap":
        e = np.asarray(one(s["eda"]))
        txt += "skin conductance change (relative units): " + " ".join(f"{v:+5.2f}" for v in (e - e[0]) * 100) + "\n"
    else:
        for ch, nm in (("zyg", "smile muscle (zygomaticus)"), ("cor", "frown muscle (corrugator)"),
                       ("orb", "eye-squeeze muscle (orbicularis oculi)"), ("fro", "brow-raise muscle (frontalis)")):
            e = np.asarray(one(s[ch]))
            txt += f"{nm} activity change (relative units): " + " ".join(f"{v:+5.1f}" for v in (e - e[0]) * 10) + "\n"
    return txt


def series(cfg):
    """(ds, clip) -> {subject id (str): dict of 4-Hz series from stimulus onset}"""
    S = {}
    if (cfg.series / "case_series.pkl").exists():
        for c in pickle.load(open(cfg.series / "case_series.pkl", "rb")):
            S.setdefault(("case", c["video"]), {})[str(c["subject"])] = dict(hr=c["hr4"], eda=c["eda4"], aro=c["aro4"], val=c["val4"])
    if (cfg.series / "mahnob_series.pkl").exists():
        for r in pickle.load(open(cfg.series / "mahnob_series.pkl", "rb")):
            S.setdefault(("mahnob", r["video"]), {})[str(r["subject"])] = dict(hr=r["hr4"][120:], eda=r["eda4"][120:])
    if (cfg.series / "ceap_series.pkl").exists():
        for r in pickle.load(open(cfg.series / "ceap_series.pkl", "rb")):
            S.setdefault(("ceap", r["video"]), {})[str(r["subject"])] = dict(hr=r["hr4"], eda=r["eda4"], val=r["val4"], aro=r["aro4"])
    if (cfg.series / "avdos_series.pkl").exists():
        for r in pickle.load(open(cfg.series / "avdos_series.pkl", "rb")):
            S.setdefault(("avdos", r["video"]), {})[r["pid"]] = dict(hr=r["hr4"], zyg=r["zyg4"], cor=r["cor4"], orb=r["orb4"],
                                                                      fro=r["fro4"], val=r["val4"], aro=r["aro4"])
    return S


# ================================================================================================ build
def build(cfg, verbose=True):
    """manifests/task3_items.jsonl -> <work>/built/task3.pkl (items with physiology text, gold, labels)"""
    M = [json.loads(l) for l in open(cfg.manifests / "task3_items.jsonl")]
    S = series(cfg)
    t2 = {}
    if (cfg.built / "task2.pkl").exists():
        t2 = {(t["ds"], t["subj"], t["stim"]): t for t in pickle.load(open(cfg.built / "task2.pkl", "rb"))}
    out, skipped = [], []
    for m in M:
        s = S.get((m["ds"], m["clip"]), {}).get(m["subj"])
        if s is None or any((c["ds"], c["clip"]) not in S for c in m["cands"]):
            skipped.append(m["ds"])
            continue
        r = dict(m)
        a = m["a"]
        if m["ds"] in ("case", "mahnob"):
            r["physio"] = film_physio(m["ds"], s["hr"], s["eda"], a)
        else:
            r["physio"] = vr_physio(m["ds"], s, a)
        if m["ds"] == "mahnob":
            t = t2.get(("mahnob", m["subj"], m["clip"]))
            if t is None:
                skipped.append(m["ds"])
                continue
            r.update(val=float(t["y"]["valence"]), aro=float(t["y"]["arousal"]), emo=t["y"]["emotion"])
        else:
            r.update(val=float(s["val"][a:a + L * HZ].mean()), aro=float(s["aro"][a:a + L * HZ].mean()), emo=None)
        out.append(r)
    pickle.dump(out, open(cfg.built / "task3.pkl", "wb"))
    if verbose:
        from collections import Counter
        print("task3 items:", dict(Counter(r["ds"] for r in out)), "| skipped (dataset or frames missing):", dict(Counter(skipped)),
              flush=True)
    return out


def load(cfg):
    return pickle.load(open(cfg.built / "task3.pkl", "rb"))


# ================================================================================================ prompts
def frame_files(cfg, c):
    fs = sorted((cfg.frames / f"{c['ds']}_{c['clip']}").glob("*.jpg"))
    t0 = c["a"] / HZ
    return [fs[min(len(fs) - 1, int(round(t0 + s)))] for s in range(0, L, 2)]


def prompt(cfg, r, vision):
    content = [{"type": "text", "text": INTRO_VR.get(r["ds"], INTRO) + "THIS person's physiology:\n" + r["physio"] + "\n"}]
    for k, c in enumerate(r["cands"]):
        content.append({"type": "text", "text": f"\nExcerpt {LET[k]}:" + ("" if vision else " (frames not available)")})
        if vision:
            for f in frame_files(cfg, c):
                content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(open(f, "rb").read()).decode()}})
    q = ("\n\nQuestion 1: which excerpt (A, B, C or D) was this person watching during these 16 seconds?\nQuestion 2: how "
         "did THIS person feel " + ("during these 16 seconds" if r["ds"] != "mahnob" else "about the film this excerpt is from")
         + ": valence (1 = very unpleasant, 9 = very pleasant) and arousal (1 = calm, 9 = excited)")
    q += (", and the ONE emotion this person reported for that film from: " + ", ".join(EMO) + "." if r["emo"] is not None else ".")
    content.append({"type": "text", "text": q})
    return [{"role": "system", "content": SYS}, {"role": "user", "content": content}]


def schema(r):
    p = {"excerpt": {"type": "string", "enum": list(LET)}, "valence": {"type": "number", "minimum": 1, "maximum": 9},
         "arousal": {"type": "number", "minimum": 1, "maximum": 9}}
    if r["emo"] is not None:
        p["emotion"] = {"type": "string", "enum": EMO}
    return {"type": "object", "properties": p, "required": list(p)}


def jobs(items):
    return [(f"{r['set']}:{r['id']}", r, None) for r in items]


def parse(text, r):
    import re
    if text is None:
        return None
    s = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    try:
        o = json.loads(re.search(r"\{.*\}", s, flags=re.S).group(0))
        if str(o.get("excerpt", "")).strip().upper()[:1] not in LET:
            return None
        out = dict(excerpt=str(o["excerpt"]).strip().upper()[:1], valence=float(o["valence"]), arousal=float(o["arousal"]))
        if r["emo"] is not None:
            out["emotion"] = o.get("emotion") if o.get("emotion") in EMO else None
        return out
    except Exception:
        return None
