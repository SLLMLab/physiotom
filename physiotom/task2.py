"""Task 2, empathic inference (forward): how did THIS person feel about this stimulus?

Unit = clip-level trial (person p, stimulus s). The model judges p's self-reported valence and arousal (1-9) and, for
MAHNOB-HCI / AMIGOS, the one emotion of EMO7 p reported. Inputs:
  context    8 frames sampled evenly from the stimulus (448 x 252, no audio) and/or the documented title
  reading    the Task 1 (1d) reading of the last 30 s of the clip vs. p's usual level
  norm       Track A only: the other viewers' mean report of THIS clip (and their emotion shares)
  memory     k = all only: p's own reports on the other clips of the study next to the other viewers' mean there
Conditions: B_ctx, B_ctx_phys (Track B = new stimulus, k = 0), B_ctx_phys_mem (Track B, k = all), A_ctx_phys
(Track A = known stimulus, k = 0), A_ctx_phys_mem (Track A, k = all).

Self-report contract: every answer is compared only with p's own report. Other viewers' reports appear only as Track A
input and as the diagnostic norm (never as the target). Nothing about p's report of the test clip enters any input.

Sets (manifests/task2_rows.jsonl)
  film  DEAP 1,280 (development / training only), MAHNOB-HCI 527, AMIGOS 629, CASE 240 (test = 1,396). Rows with frames
        (865) are split into the development rows (MAHNOB subject group 0, 136) and the 729 report rows.
  vr    CEAP-360VR 256, AVDOS-VR 1,110 (all report rows; nothing is tuned on them).
cell = subject group (4) x clip half (2) for training without shared people or clips (cell = 2 * group + half).
"""
import base64
import io
import json
import pickle

import numpy as np

from . import task1 as T1

EMO = ["happiness", "sadness", "anger", "fear", "disgust", "surprise", "neutral"]
CONDS = ["B_ctx", "B_ctx_phys", "B_ctx_phys_mem", "A_ctx_phys", "A_ctx_phys_mem"]
SETTINGS = {"B, k=0": ["B_ctx", "B_ctx_phys"], "B, k=all": ["B_ctx_phys_mem"], "A, k=0": ["A_ctx_phys"],
            "A, k=all": ["A_ctx_phys_mem"]}
SYS = ("You are an expert in emotion research. You judge how ONE particular person felt while watching a stimulus. "
       "People differ in how they react to the same stimulus. Answer only with JSON.")
CASE_TITLES = {"amusing-1": "The Hangover (2009)", "amusing-2": "When Harry Met Sally (1989)", "boring-1": "Europe Travel Skills",
               "boring-2": "Matcha: The Way of Tea", "relaxed-1": "Relaxing Music with Beach", "scary-1": "Shutter (2004)",
               "scary-2": "Mama (2008)", "relaxed-2": None}
HRNAME = dict(ceap="Heart rate (from wrist pulse)", avdos="Heart rate (from pulse sensor)")
VR_NAMES = dict(T1.NAMES, emg_orbi="Orbicularis oculi EMG (eye-closing muscle)", emg_fron="Frontalis EMG (brow-raising muscle)")
T1.UNITS.update(emg_orbi="log a.u.", emg_fron="log a.u.")


# ================================================================================================ context
def frames8(d, W=448, H=252):
    """8 frames sampled evenly from the excerpt's 1-fps frames, each resized to W x H, as base64 JPEGs"""
    from PIL import Image
    fs = sorted(d.glob("*.jpg"))
    out = []
    for f in [fs[round(i * (len(fs) - 1) / 7)] for i in range(8)]:
        b = io.BytesIO()
        Image.open(f).convert("RGB").resize((W, H)).save(b, "JPEG", quality=85)
        out.append(base64.b64encode(b.getvalue()).decode())
    return out


def amigos_meta(cfg):
    import pandas as pd
    raw = cfg.raw("amigos")
    x = pd.read_excel(raw / "meta/Video_List.xlsx")
    out = {}
    for _, r in x.iterrows():
        if str(r["Experiment_Type"]).strip() != "Short_Videos":
            continue
        mm, ss = str(r["Video_Duration"]).split(":")[:2]
        out[str(r["VideoID"]).strip()] = (str(r["Source_Movie"]).strip(), int(mm) * 60 + int(ss))
    return out


def context(cfg, ds, stim, am=None):
    """what the model is told about the stimulus (+ 8 frames when the stimulus video is available)"""
    if ds == "deap":
        t = json.load(open(cfg.series / "deap_titles.json"))[stim]
        return dict(what=f'a 1-minute excerpt of the music video "{t[0]}" by {t[1]}', img=None)
    fd = cfg.frames / f"{'mahnob' if ds == 'amigos' else ds}_{stim}"
    have = fd.exists() and any(fd.glob("*.jpg"))
    nf = len(list(fd.glob("*.jpg"))) if have else None
    title = am[stim][0] if ds == "amigos" else CASE_TITLES.get(stim) if ds == "case" else None
    dur = am[stim][1] if ds == "amigos" else nf
    if ds == "case" and stim == "relaxed-2":
        what = "a short relaxation video (nature scenes with calm music; title not documented)"
    else:
        film = (ds == "mahnob" and stim.isdigit()) or ds == "amigos" or stim.startswith(("amusing", "scary"))
        what = f"a {f'{dur}-second ' if dur else ''}{'film ' if film else 'video '}excerpt"
        if title:
            what += f' from "{title}"'
    return dict(what=what, img=frames8(fd) if have else None)


# ================================================================================================ build
def body_summary(F, spread, keys):
    """numbers behind the reading (not shown to the model by the benchmark; used by the CoT builder): per signal the
    level vs. the person's usual level in units of the person's spread, the change over the window, SCR count"""
    out = {}
    for k in keys:
        sp = spread.get(k, np.nan)
        out[k] = dict(z=float(F[k]["delta"] / sp) if sp and np.isfinite(sp) and sp > 0 else 0.0, change=float(F[k]["change"]))
        if k == "eda":
            out[k]["n_scr"] = int(F[k]["n_scr"])
    return out


def _film_rows(cfg, M, B1):
    """rows of DEAP / MAHNOB-HCI / AMIGOS / CASE (manifest order), with labels, norm, memory, reading, context"""
    store, spread = B1["store"], B1["spread"]
    last = {}
    for w in store.values():
        if "edited_from" in w:
            continue
        k = (w["ds"], str(w["subject"]), str(w["stim"]))
        if k not in last or w["start_s"] > last[k]["start_s"]:
            last[k] = w
    lab = {}
    for ds in sorted({m["ds"] for m in M}):
        for t in pickle.load(open(cfg.series / f"trials_{ds}.pkl", "rb")):
            L = dict(t["lab"])
            if not L and t["lab4"]:                                   # CASE: clip rating = mean continuous rating
                L = {k: float(np.nanmean(t["lab4"][k])) for k in ("valence", "arousal") if k in t["lab4"]}
            lab[(ds, str(t["subject"]), str(t["stim"]))] = L
    n = len(M)
    ds_ = np.array([m["ds"] for m in M])
    s_ = np.array([f"{m['ds']}:{m['subj']}" for m in M])
    st_ = np.array([f"{m['ds']}:{m['stim']}" for m in M])
    Y = {d: np.array([lab[(m["ds"], m["subj"], m["stim"])][d] for m in M], float) for d in ("valence", "arousal")}
    norm = {d: np.array([Y[d][(st_ == st_[i]) & (s_ != s_[i])].mean() for i in range(n)]) for d in Y}
    emo, share = [None] * n, [None] * n
    for ds in ("mahnob", "amigos"):
        sel = np.flatnonzero(ds_ == ds)
        if not len(sel):
            continue
        Y7 = np.zeros((len(sel), 7), int)
        for j, i in enumerate(sel):
            L = lab[(ds, M[i]["subj"], M[i]["stim"])]
            for e in ({L["emotion"]} if ds == "mahnob" else set(L["emo_set"])):
                Y7[j, EMO.index(e)] = 1
        for j, i in enumerate(sel):
            m = (st_[sel] == st_[i]) & (s_[sel] != s_[i])
            share[i] = Y7[m].sum(0) / max(Y7[m].sum(), 1)
            emo[i] = [EMO[k] for k in np.flatnonzero(Y7[j])]
    am = amigos_meta(cfg) if "amigos" in ds_ else None
    ctx = {}
    out = []
    for i, m in enumerate(M):
        ds = m["ds"]
        if (ds, m["stim"]) not in ctx:
            ctx[(ds, m["stim"])] = context(cfg, ds, m["stim"], am)
        c = ctx[(ds, m["stim"])]
        w = last.get((ds, m["subj"], m["stim"]))
        rd = (T1.block_reading(w, T1.signals_of(w, "full", {}), True, spread[(ds, w["subject"])]) if w is not None else None)
        body = body_summary(w["facts"], spread[(ds, w["subject"])], T1.signals_of(w, "full", {})) if w is not None else None
        mem = []
        for j in np.flatnonzero((s_ == s_[i]) & (st_ != st_[i])):
            s = (f"other viewers' mean valence {norm['valence'][j]:.1f} / arousal {norm['arousal'][j]:.1f}; this person "
                 f"valence {Y['valence'][j]:.1f} / arousal {Y['arousal'][j]:.1f}")
            if emo[j] is not None:
                s += f"; emotion {'+'.join(emo[j])} (others' most common: {EMO[int(np.argmax(share[j]))]})"
            mem.append(s)
        out.append(dict(m, what=c["what"], img=c["img"], reading=rd, body=body, mem=mem, nv=float(norm["valence"][i]),
                        na=float(norm["arousal"][i]), share=None if share[i] is None else share[i].tolist(),
                        y=dict(valence=float(Y["valence"][i]), arousal=float(Y["arousal"][i]), emotion=emo[i])))
    return out


def _vr_rows(cfg, M):
    """rows of CEAP-360VR / AVDOS-VR (manifest order): readings in physical units, person-median usual level"""
    rows = []
    if (cfg.series / "ceap_series.pkl").exists():
        ttl = json.load(open(cfg.series / "ceap_titles.json"))
        raw = pickle.load(open(cfg.series / "ceap_raw.pkl", "rb"))
        for r in pickle.load(open(cfg.series / "ceap_series.pkl", "rb")):
            rw = raw.get((r["subject"], r["video"]))
            rows.append(dict(ds="ceap", subj=str(r["subject"]), stim=r["video"], sig=rw if rw is not None else dict(hr=r["hr4"]),
                             val=r["val4"], aro=r["aro4"],
                             what=f'a 1-minute 360-degree video, "{ttl[r["video"]]}", in a virtual-reality headset (the images '
                                  f'are unwrapped panoramic frames; the video has no sound)'))
    if (cfg.series / "avdos_series.pkl").exists():
        for r in pickle.load(open(cfg.series / "avdos_series.pkl", "rb")):
            rows.append(dict(ds="avdos", subj=str(r["pid"]), stim=r["video"],
                             sig=dict(hr=r["hr4"], emg_zygo=r["zyg4"], emg_coru=r["cor4"], emg_orbi=r["orb4"], emg_fron=r["fro4"]),
                             val=r["val4"], aro=r["aro4"], what="a 30-second video in a virtual-reality headset"))
    from collections import defaultdict
    for x in rows:
        x["y"] = dict(valence=float(np.nanmean(x["val"])), arousal=float(np.nanmean(x["aro"])), emotion=None)
        x["w"] = dict(ds=x["ds"], subject=x["subj"], sig={k: np.nan_to_num(np.asarray(v, float)[-T1.WIN:]) for k, v in x["sig"].items()})
    acc = defaultdict(lambda: defaultdict(list))
    for x in rows:
        for k, v in x["w"]["sig"].items():
            acc[(x["ds"], x["subj"])][k].append(float(v.mean()))
    for x in rows:
        a = acc[(x["ds"], x["subj"])]
        x["w"]["base"] = {k: float(np.median(v)) for k, v in a.items()}
        x["spread"] = {k: float(np.std(v)) or 1.0 for k, v in a.items()}
        x["w"]["facts"] = T1.facts(x["w"])
    for x in rows:
        same = [y for y in rows if y["ds"] == x["ds"] and y["stim"] == x["stim"] and y["subj"] != x["subj"]]
        x["nv"] = float(np.mean([y["y"]["valence"] for y in same]))
        x["na"] = float(np.mean([y["y"]["arousal"] for y in same]))
    idx = {(x["ds"], x["subj"], x["stim"]): x for x in rows}
    imgs, out = {}, []
    for m in M:
        x = idx.get((m["ds"], m["subj"], m["stim"]))
        if x is None:
            continue
        key = (x["ds"], x["stim"])
        if key not in imgs:
            fd = cfg.frames / f"{x['ds']}_{x['stim']}"
            imgs[key] = frames8(fd) if fd.exists() and any(fd.glob("*.jpg")) else None
        names = dict(VR_NAMES, hr=HRNAME[x["ds"]])
        keys = [k for k in names if k in x["w"]["sig"]]
        rd = T1.block_reading(x["w"], keys, True, x["spread"], names=names)
        mem = [f"other viewers' mean valence {y['nv']:.1f} / arousal {y['na']:.1f}; this person valence {y['y']['valence']:.1f} "
               f"/ arousal {y['y']['arousal']:.1f}"
               for y in rows if y["ds"] == x["ds"] and y["subj"] == x["subj"] and y["stim"] != x["stim"]]
        out.append(dict(m, what=x["what"], img=imgs[key], reading=rd, body=body_summary(x["w"]["facts"], x["spread"], keys), mem=mem,
                        nv=x["nv"], na=x["na"], share=None, y=x["y"]))
    return out


def build(cfg, verbose=True):
    """manifests/task2_rows.jsonl -> <work>/built/task2.pkl (list of rows, manifest order; rows of missing datasets
    are left out)"""
    M = [json.loads(l) for l in open(cfg.manifests / "task2_rows.jsonl")]
    have = {ds for ds in ("deap", "mahnob", "amigos", "case") if (cfg.series / f"trials_{ds}.pkl").exists()}
    film = [m for m in M if m["set"] == "film" and m["ds"] in have]
    B1 = T1.load(cfg)
    rows = _film_rows(cfg, film, B1) + _vr_rows(cfg, [m for m in M if m["set"] == "vr"])
    pickle.dump(rows, open(cfg.built / "task2.pkl", "wb"))
    if verbose:
        from collections import Counter
        print("task2 rows:", dict(Counter(r["ds"] for r in rows)), "| with frames:", sum(r["img"] is not None for r in rows),
              "| missing datasets:", sorted({m["ds"] for m in M} - {r["ds"] for r in rows}), flush=True)
    return rows


def load(cfg):
    return pickle.load(open(cfg.built / "task2.pkl", "rb"))


# ================================================================================================ prompts
def prompt(t, cond, vision):
    img = vision and t["img"] is not None
    s = f"A person watched {t['what']}, alone in a lab."
    if img:
        s += " The 8 images are frames sampled evenly from the excerpt, in order; no audio."
    if cond.startswith("A_"):
        s += f"\n\nOther viewers of this clip reported on average valence {t['nv']:.1f} and arousal {t['na']:.1f} (1-9)."
        if t["share"] is not None:
            s += " Their reported emotions: " + ", ".join(f"{e} {round(100 * p)}%" for e, p in zip(EMO, t["share"]) if p > 0) + "."
    if "phys" in cond:
        s += ("\n\nThis person's physiology during the last 30 s of the clip, relative to this person's usual level:\n"
              + (t["reading"] or "(not available for this trial)"))
    if "mem" in cond:
        s += "\n\nThis person's own reports on the other clips of this study (one line per clip):\n" + "\n".join(f"- {m}" for m in t["mem"])
    s += ("\n\nJudge THIS person's self-reported valence (1 = very unpleasant, 9 = very pleasant) and arousal (1 = calm, "
          "9 = excited) for this clip")
    s += (", and the ONE emotion this person reported from: " + ", ".join(EMO) + "." if t["share"] is not None else ".")
    content = ([{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}} for b in t["img"]] if img else []) \
        + [{"type": "text", "text": s}]
    return [{"role": "system", "content": SYS}, {"role": "user", "content": content}]


def schema(t):
    p = {"valence": {"type": "number", "minimum": 1, "maximum": 9}, "arousal": {"type": "number", "minimum": 1, "maximum": 9}}
    if t["share"] is not None:
        p["emotion"] = {"type": "string", "enum": EMO}
    return {"type": "object", "properties": p, "required": list(p)}


def jobs(rows, conds=None, sets=("film", "vr")):
    return [(f"{t['i']}|{c}", t, c) for c in (conds or CONDS) for t in rows if t["set"] in sets]


def parse(text, t):
    import re
    if text is None:
        return None
    s = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    try:
        o = json.loads(re.search(r"\{.*\}", s, flags=re.S).group(0))
        out = {k: float(o[k]) for k in ("valence", "arousal")}
        if t["share"] is not None:
            if o.get("emotion") not in EMO:
                return None
            out["emotion"] = o["emotion"]
        return out
    except Exception:
        return None
