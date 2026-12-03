"""Task 1, reading the body (no context): 30-s windows of one person's contact physiology.

Levels
  1a  perception: level vs. the person's usual level, trend, events (13 question types); answers from signal processing,
      clear-cut windows only, balanced classes.
  1b  knowledge, text only (Siegel et al. 2018, Table 7: effects whose 95% CI excludes 0; facial EMG and valence).
  1c  inference: which of two windows of the same person (different stimuli) was more aroused / pleasant (pair_aro,
      pair_val; rating gap >= 2 points), which emotion (emo7: MAHNOB single label, AMIGOS any ticked label), POPANE
      film category (cat8, a stimulus label), WESAD condition (cond3). 1d = the 1c items shown as an oracle reading.
  cf  counterfactual edits of one window (hr_up, hr_down, scr_add, scr_remove, zygo_up, coru_up) vs. the original.
  set the emo7 items asked as "list every emotion consistent with the recording".

Windows (30 s at 4 Hz): CASE non-overlapping windows of each video; MAHNOB / AMIGOS / DEAP / POPANE the last 30 s of
the stimulus; WESAD up to 6 windows per condition block. Usual level = the trial's own baseline where the dataset has
one, else the person's median over all their windows (label-free). The windows and items are fixed by
manifests/task1_*.jsonl; the builder recomputes every signal value and answer from the raw data.
"""
import base64
import collections
import io
import json
import pickle

import numpy as np
from scipy.ndimage import uniform_filter1d

HZ = 4
WIN = 30 * HZ
CORE = ["hr", "eda"]
DATASETS = ["case", "mahnob", "amigos", "popane", "deap", "wesad"]
EMO7 = ["happiness", "sadness", "anger", "fear", "disgust", "surprise", "neutral"]
CAT8 = ["amusement", "anger", "disgust", "fear", "sadness", "tenderness", "excitement", "neutral"]
COND3 = ["baseline", "stress", "amusement"]


# ================================================================================================ windows and facts
def fill(x):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if ok.mean() < 0.8:
        return None
    return np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])


def cut_window(t, start_s):
    """the 30-s window of trial t starting at start_s (same signal selection as when the benchmark was built)"""
    sig = {k: fill(v) for k, v in t["sig"].items()}
    sig = {k: v for k, v in sig.items() if v is not None}
    s = int(round(start_s * HZ))
    w = dict(ds=t["ds"], subject=t["subject"], tid=t["tid"], stim=t["stim"], start_s=s / HZ,
             sig={k: v[s:s + WIN] for k, v in sig.items()}, base=dict(t["base"]), lab=dict(t["lab"]))
    for k, v in t["lab4"].items():
        if v is not None and np.isfinite(v[s:s + WIN]).mean() > 0.5:
            w["lab"][k] = float(np.nanmean(v[s:s + WIN]))
    return w


def personal_baselines(W):
    """fill missing baseline values with the person's median over all their windows (label-free)"""
    by = collections.defaultdict(list)
    for w in W:
        by[(w["ds"], w["subject"])].append(w)
    for ws in by.values():
        med = {k: float(np.median([np.mean(w["sig"][k]) for w in ws if k in w["sig"]])) for k in ws[0]["sig"]}
        for w in ws:
            kind = {}
            for k in w["sig"]:
                if k in w["base"] and np.isfinite(w["base"][k]):
                    kind[k] = "trial"
                else:
                    w["base"][k] = med[k]
                    kind[k] = "person_median"
            w["base_kind"] = kind


def scr_onsets(eda, base):
    e = uniform_filter1d(eda, HZ)
    d = np.diff(e, prepend=e[0])
    on, i, n = [], 0, len(e)
    while i < n:
        if d[i] > 0:
            j = i
            while j + 1 < n and d[j + 1] > 0:
                j += 1
            k0 = max(i - 1, 0)
            if e[j] - e[k0] >= 0.015 * abs(base) and (j - k0) <= 5 * HZ:
                on.append(round(k0 / HZ, 1))
            i = j + 1
        else:
            i += 1
    return on


def facts(w):
    """signal-processing facts of a window: mean, usual level, delta, change over the window (linear fit), HR largest
    5-s rise, EDA relative level / change and skin-conductance-response onsets"""
    t = np.arange(WIN) / HZ
    F = {}
    for k, x in w["sig"].items():
        b = w["base"][k]
        f = dict(mean=float(x.mean()), base=float(b), delta=float(x.mean() - b), change=float(np.polyfit(t, x, 1)[0] * 30))
        if k == "hr":
            hs = uniform_filter1d(x, HZ)
            rise = [hs[i + 1:i + 5 * HZ + 1].max() - hs[i] for i in range(WIN - 1)]
            f.update(rise5=float(max(rise)), rise_t=float(np.argmax(rise) / HZ))
        if k == "eda":
            f.update(delta_pct=100 * f["delta"] / abs(b), change_pct=100 * f["change"] / abs(b), scr_t=scr_onsets(x, b))
            f["n_scr"] = len(f["scr_t"])
        F[k] = f
    return F


def edit(w, kind):
    sig = {k: v.copy() for k, v in w["sig"].items()}
    t = np.arange(WIN) / HZ
    if kind == "hr_up":
        sig["hr"] = sig["hr"] + 10
    elif kind == "hr_down":
        sig["hr"] = sig["hr"] - 8
    elif kind == "scr_add":
        s = np.clip((t - 12) / 2, 0, 1) * np.exp(-np.clip(t - 14, 0, None) / 8)
        sig["eda"] = sig["eda"] + 0.04 * abs(w["base"]["eda"]) * s
    elif kind == "scr_remove":
        sig["eda"] = np.full(WIN, np.median(sig["eda"]))
    elif kind in ("zygo_up", "coru_up"):
        k = "emg_zygo" if kind == "zygo_up" else "emg_coru"
        sig[k] = sig[k] + np.log(3) * ((t >= 8) & (t < 24))
    return sig


# expected answer of the edited window (B) being the more aroused / pleasant one; None = no expected direction
CF_ARO = dict(hr_up=1, hr_down=0, scr_add=1, scr_remove=0, zygo_up=None, coru_up=None)
CF_VAL = dict(hr_up=None, hr_down=None, scr_add=None, scr_remove=None, zygo_up=1, coru_up=0)


# ================================================================================================ 1a answers
LEVEL = ["lower than this person's usual level", "about this person's usual level", "higher than this person's usual level"]
TREND = ["falling", "stable", "rising"]


def three_way(v, lo, hi, mid):
    return 0 if v < lo else 2 if v > hi else 1 if abs(v) < mid else None


def perception_rules(W, F):
    """attribute -> fn(facts) -> class or None (not clear-cut). Absolute thresholds for physical units,
    dataset-percentile thresholds (10 / 40 / 60 / 90) for arbitrary units. F: wid -> facts."""
    rules = {}
    absolute = dict(hr=(4, 1.5), rsp_rate=(3, 1.0), sbp=(8, 3), dbp=(6, 2))
    ds = W[0]["ds"]
    eda_lv, eda_tr = (2.5, 2.0) if ds in ("mahnob", "deap", "popane") else (8.0, 4.0)
    rules["eda_level"] = lambda f: three_way(f["eda"]["delta_pct"], -eda_lv, eda_lv, eda_lv / 4)
    rules["eda_trend"] = lambda f: three_way(f["eda"]["change_pct"], -eda_tr, eda_tr, eda_tr / 4)
    rules["scr_count"] = lambda f: 0 if f["eda"]["n_scr"] == 0 else 1 if f["eda"]["n_scr"] <= 2 else 2
    rules["hr_trend"] = lambda f: three_way(f["hr"]["change"], -5, 5, 1.5)
    rules["hr_burst"] = lambda f: 1 if f["hr"]["rise5"] >= 15 else 0 if f["hr"]["rise5"] < 5 else None
    present = set.intersection(*[set(w["sig"]) for w in W])
    for k in present - {"eda"}:
        if k in absolute:
            hi, mid = absolute[k]
            rules[f"{k}_level"] = lambda f, k=k, hi=hi, mid=mid: three_way(f[k]["delta"], -hi, hi, mid)
        elif k in ("emg_zygo", "emg_coru", "emg_trap", "bvp_amp", "skt", "rsp_amp", "co", "tpr"):
            q10, q40, q60, q90 = np.percentile([F[w["wid"]][k]["delta"] for w in W], [10, 40, 60, 90])
            rules[f"{k}_level"] = (lambda f, k=k, a=q10, b=q40, c=q60, e=q90: 0 if f[k]["delta"] < a else 2
                                   if f[k]["delta"] > e else 1 if b <= f[k]["delta"] <= c else None)
    return rules


# ================================================================================================ build
def build(cfg, verbose=True):
    """manifests/task1_windows.jsonl + task1_items.jsonl + <work>/series/trials_*.pkl -> <work>/built/task1.pkl
    {store: wid -> window, items: [item with answer], missing: [datasets not available]}"""
    wins = [json.loads(l) for l in open(cfg.manifests / "task1_windows.jsonl")]
    items = [json.loads(l) for l in open(cfg.manifests / "task1_items.jsonl")]
    store, missing, rules = {}, [], {}
    for ds in DATASETS:
        p = cfg.series / f"trials_{ds}.pkl"
        if not p.exists():
            missing.append(ds)
            continue
        T = {t["tid"]: t for t in pickle.load(open(p, "rb"))}
        base = [m for m in wins if m["ds"] == ds and "edited_from" not in m]
        W = []
        for m in base:
            t = T.get(m["tid"])
            if t is None:
                raise SystemExit(f"task1: trial {ds}/{m['tid']} of window {m['wid']} not found in {p.name}")
            w = cut_window(t, m["start_s"])
            w["wid"] = m["wid"]
            W.append(w)
        personal_baselines(W)
        F = {w["wid"]: facts(w) for w in W}
        byid = {w["wid"]: w for w in W}
        extra = []
        for m in wins:
            if m["ds"] == ds and "edited_from" in m:
                w = byid[m["edited_from"]]
                e = dict(w, sig=edit(w, m["edit"]), wid=m["wid"], edited_from=w["wid"], edit=m["edit"])
                F[e["wid"]] = facts(e)
                extra.append(e)
        for w in W + extra:
            store[w["wid"]] = dict({k: v for k, v in w.items() if k != "sig"},
                                   sig={k: np.round(v, 4).astype(np.float32) for k, v in w["sig"].items()},
                                   facts=F[w["wid"]], signals_full=sorted(w["sig"]), signals_core=CORE)
        rules[ds] = (perception_rules(W, F), F)
        if verbose:
            print(f"task1 {ds}: {len(W)} windows + {len(extra)} edited", flush=True)
    out = []
    for it in items:
        it = dict(it)
        if it["level"] == "1b":
            out.append(it)
            continue
        if it["ds"] in missing:
            continue
        lab = lambda wid: store[wid]["lab"]
        if it["level"] == "1a":
            R, F = rules[it["ds"]]
            it["answer"] = R[it["task"]](F[it["wid"]])
        elif it["level"] == "cf":
            it["answer"] = (CF_ARO if it["dim"] == "arousal" else CF_VAL)[it["edit"]]
        elif it["task"] in ("pair_aro", "pair_val"):
            a, b = it["wids"]
            it["answer"] = int(lab(b)[it["dim"]] > lab(a)[it["dim"]])
        elif it["task"] == "emo7" and it["ds"] == "mahnob":
            it["answer"] = EMO7.index(lab(it["wid"])["emotion"])
        elif it["task"] == "emo7":
            es = lab(it["wid"])["emo_set"]
            it["answer_set"] = [EMO7.index(e) for e in es]
            it["answer"] = EMO7.index(es[0])
        elif it["task"] == "cat8":
            it["answer"] = CAT8.index(lab(it["wid"])["category"])
        elif it["task"] == "cond3":
            it["answer"] = COND3.index(lab(it["wid"])["condition"])
        out.append(it)
    B = dict(store=store, items=out, missing=missing)
    pickle.dump(B, open(cfg.built / "task1.pkl", "wb"))
    return B


def load(cfg):
    B = pickle.load(open(cfg.built / "task1.pkl", "rb"))
    B["spread"] = person_spread(B["store"])
    return B


# ================================================================================================ rendering
UNITS = dict(hr="bpm", eda="uS", bvp_amp="a.u.", rsp_rate="breaths/min", rsp_amp="a.u.", skt="deg C",
             emg_zygo="log a.u.", emg_coru="log a.u.", emg_trap="log a.u.", sbp="mmHg", dbp="mmHg", co="l/min",
             tpr="mmHg*min/l")
NAMES = dict(hr="Heart rate (from ECG)", eda="Skin conductance (EDA)", bvp_amp="Pulse amplitude (BVP)",
             rsp_rate="Breathing rate", rsp_amp="Breathing depth", skt="Skin temperature",
             emg_zygo="Zygomaticus EMG (smiling muscle)", emg_coru="Corrugator EMG (frowning muscle)",
             emg_trap="Trapezius EMG (shoulder muscle)", sbp="Systolic blood pressure", dbp="Diastolic blood pressure",
             co="Cardiac output", tpr="Total peripheral resistance")
DS_UNITS = dict(case=dict(eda="device units", skt="device units"), deap=dict(hr="bpm (from finger pulse)"),
                mahnob=dict(skt="device units"))
DS_DESC = dict(
    case="Recorded in a laboratory while the person watched short videos.",
    mahnob="Recorded in a laboratory while the person watched short film clips.",
    amigos="Recorded in a laboratory while the person watched short film clips.",
    popane="Recorded in a laboratory while the person watched a film clip.",
    deap="Recorded in a laboratory while the person watched one-minute music-video excerpts.",
    wesad="Recorded in a laboratory study (chest sensor; pulse amplitude from a wrist sensor).")
SYSTEM = ("You are an expert in psychophysiology. You will be shown physiological recordings of a person and asked a "
          "multiple-choice question. Base your answer only on the information given. Reply with a JSON object of the "
          'form {"answer": "<letter>"} and nothing else.')
SYSTEM_SET = ("You are an expert in psychophysiology. You will be shown physiological recordings of a person and asked "
              "which options are consistent with them. Base your answer only on the information given. Reply with a "
              'JSON object of the form {"answer": ["<letter>", ...]} and nothing else.')
SYSTEM_TEXT = ("You are an expert in psychophysiology and emotion research. Answer the multiple-choice question. Reply "
               'with a JSON object of the form {"answer": "<letter>"} and nothing else.')


def unit(ds, k):
    return DS_UNITS.get(ds, {}).get(k, UNITS[k])


def signals_of(w, sigset, item):
    keys = w["signals_core"] if sigset == "core" else w["signals_full"]
    if item.get("level") == "1a" and item["signal"] not in keys:
        keys = keys + [item["signal"]]
    return [k for k in NAMES if k in keys and k in w["sig"]]


def fmt_num(x, k):
    return f"{x:.0f}" if k in ("hr", "rsp_rate", "sbp", "dbp") else f"{x:.2f}" if abs(x) >= 1 else f"{x:.3f}"


def per_second(x):
    return np.asarray(x, float).reshape(-1, HZ).mean(1)


def block_text(w, keys, base):
    L = []
    for k in keys:
        line = f"{NAMES[k]} [{unit(w['ds'], k)}], 1 value per second: " + ", ".join(fmt_num(x, k) for x in per_second(w["sig"][k]))
        if base:
            line += f"\n  usual level for this person: {fmt_num(w['base'][k], k)}"
        L.append(line)
    return "\n".join(L)


def block_features(w, keys, base):
    L = []
    for k in keys:
        x = np.asarray(w["sig"][k], float)
        f = w["facts"][k]
        s = (f"{NAMES[k]} [{unit(w['ds'], k)}]: mean {fmt_num(x.mean(), k)}, SD {fmt_num(x.std(), k)}, "
             f"min {fmt_num(x.min(), k)}, max {fmt_num(x.max(), k)}, change over the window {f['change']:+.2f}")
        if k == "hr":
            s += f", largest rise within 5 s {f['rise5']:.1f}"
        if k == "eda":
            s += f", number of skin-conductance responses {f['n_scr']}"
        if base:
            s += f"; usual level for this person {fmt_num(w['base'][k], k)}"
        L.append(s)
    return "\n".join(L)


def rel_word(delta, spread):
    if spread <= 0 or not np.isfinite(spread):
        return "about usual"
    z = delta / spread
    return ("much lower than usual" if z < -2 else "lower than usual" if z < -0.75 else "about usual" if z <= 0.75
            else "higher than usual" if z <= 2 else "much higher than usual")


def block_reading(w, keys, base, spread, names=None):
    """oracle signal-processing reading (level vs. the person's usual level, trend, timestamped events)"""
    names = names or NAMES
    L = []
    for k in keys:
        f = w["facts"][k]
        trend = "rising" if f["change"] > 0.5 * spread.get(k, 1) else "falling" if f["change"] < -0.5 * spread.get(k, 1) else "stable"
        s = f"{names[k]}: "
        if base:
            s += f"{rel_word(f['delta'], spread.get(k, np.nan))} ({fmt_num(f['mean'], k)} vs usual {fmt_num(f['base'], k)} {unit(w['ds'], k)}), "
        else:
            s += f"mean {fmt_num(f['mean'], k)} {unit(w['ds'], k)}, "
        s += f"{trend} over the window ({f['change']:+.2f})"
        if k == "hr" and f["rise5"] >= 10:
            s += f"; abrupt acceleration of {f['rise5']:.0f} bpm starting at {f['rise_t']:.0f} s"
        if k == "eda":
            s += f"; {f['n_scr']} skin-conductance response(s)" + (" at " + ", ".join(f"{t:.0f} s" for t in f["scr_t"]) if f["scr_t"] else "")
        L.append(s)
    return "\n".join(L)


def png(wins, keys, base, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nc = len(wins)
    fig, ax = plt.subplots(len(keys), nc, figsize=(5.5 * nc, 1.6 * len(keys) + 0.4), squeeze=False, dpi=80)
    t = np.arange(len(wins[0]["sig"][keys[0]])) / HZ
    for j, w in enumerate(wins):
        for i, k in enumerate(keys):
            a = ax[i, j]
            a.plot(t, w["sig"][k], lw=1.2)
            if base:
                a.axhline(w["base"][k], ls="--", c="gray", lw=1)
            a.set_ylabel(f"{k}\n[{unit(w['ds'], k)}]", fontsize=8)
            a.tick_params(labelsize=7)
            if i == 0 and labels:
                a.set_title(labels[j], fontsize=10)
        ax[-1, j].set_xlabel("time (s)", fontsize=8)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def question(item):
    t = item["task"]
    if item["level"] == "1a":
        return item["question"]
    if t in ("pair_aro", "pair_val"):
        what = ("felt MORE AROUSED (more activated / excited, less calm)" if item.get("dim", "arousal") == "arousal"
                else "felt MORE PLEASANT (more positive)")
        return (f"Window A and Window B are 30-s recordings of the SAME person while watching two different stimuli. "
                f"In which window did the person report that they {what}?")
    if t == "emo7":
        return "Which emotion did the person most likely report feeling while watching?"
    if t == "cat8":
        return "The film clip was chosen to elicit one emotion. Which emotion was the clip meant to elicit?"
    if t == "cond3":
        return ("The person was in one of three conditions: a resting baseline, a stress task (public speaking and "
                "mental arithmetic in front of an evaluating panel), or watching amusing video clips. Which condition?")
    raise ValueError(t)


def perm_for(k, rot, iid):
    if rot == 0:
        return list(range(k))
    if k == 2:
        return [1, 0]
    return [int(x) for x in np.random.default_rng(1000 * iid + rot).permutation(k)]


def render(item, store, sigset="full", fmt="text", base=True, rot=0, setq=False, spread=None):
    """-> dict(system, content=[{type: text|image}], letters, perm, flip); perm[i] = original option shown at letter i"""
    L = "ABCDEFGHIJ"
    opts = item["options"]
    perm = perm_for(len(opts), rot, item["iid"])
    opt_txt = "\n".join(f"{L[i]}. {opts[j]}" for i, j in enumerate(perm))
    if item["level"] == "1b":
        return dict(system=SYSTEM_TEXT, content=[dict(type="text", text=f"{item['question']}\n\nOptions:\n{opt_txt}")],
                    letters=L[:len(opts)], perm=perm)
    flip = False
    if item["task"] in ("pair_aro", "pair_val"):
        wins = [store[i] for i in item["wids"]]
        if perm == [1, 0]:                          # pairs: the rotation swaps which window is shown as A
            wins, perm, opt_txt, flip = wins[::-1], [0, 1], "A. Window A\nB. Window B", True
    else:
        wins = [store[item["wid"]]]
    w0 = wins[0]
    keys = signals_of(w0, sigset, item)
    head = DS_DESC[w0["ds"]] + " Each window lasts 30 s."
    if base:
        head += (" 'Usual level' is this person's own baseline (resting period or their typical value), so values "
                 "can be compared with it.")
    content = [dict(type="text", text=head)]
    tags = ["Window A", "Window B"] if len(wins) == 2 else [None]
    if fmt == "image":
        content.append(dict(type="image", url=png(wins, keys, base, tags if len(wins) == 2 else None)))
    else:
        for tag, w in zip(tags, wins):
            sp_w = (spread or {}).get((w["ds"], w["subject"]), {})
            body = (block_text(w, keys, base) if fmt == "text" else block_features(w, keys, base) if fmt == "features"
                    else block_reading(w, keys, base, sp_w))
            content.append(dict(type="text", text=(f"--- {tag} ---\n" if tag else "") + body))
    if setq:
        q = "Which of the following emotions are consistent with these recordings? List all that apply."
        content.append(dict(type="text", text=f"{q}\n\nOptions:\n{opt_txt}"))
        return dict(system=SYSTEM_SET, content=content, letters=L[:len(opts)], perm=perm, flip=flip)
    content.append(dict(type="text", text=f"{question(item)}\n\nOptions:\n{opt_txt}"))
    return dict(system=SYSTEM, content=content, letters=L[:len(opts)], perm=perm, flip=flip)


def person_spread(store):
    """per (dataset, person, signal): SD of the person's window means (label-free; used by the reading's wording)"""
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for w in store.values():
        if "edited_from" in w:
            continue
        for k, v in w["sig"].items():
            acc[(w["ds"], w["subject"])][k].append(float(np.mean(v)))
    return {key: {k: float(np.std(v)) or 1.0 for k, v in d.items()} for key, d in acc.items()}


def messages(r):
    content = [dict(type="text", text=c["text"]) if c["type"] == "text" else dict(type="image_url", image_url=dict(url=c["url"]))
               for c in r["content"]]
    return [dict(role="system", content=r["system"]), dict(role="user", content=content)]


# ================================================================================================ protocol
# (level, format, signal set, usual level shown); image conditions only for vision models
GRID = [("1a", "text", "full", True), ("1a", "image", "full", True),
        ("1b", "text", "-", False),
        ("1c", "text", "core", True), ("1c", "text", "full", True), ("1c", "text", "full", False),
        ("1c", "features", "full", True), ("1c", "image", "full", True),
        ("1c", "reading", "core", True), ("1c", "reading", "full", True),
        ("cf", "text", "full", True), ("cf", "reading", "full", True),
        ("set", "text", "core", True), ("set", "reading", "core", True)]


def reduced_iids(cfg):
    P = json.load(open(cfg.manifests / "task1_protocol.json"))
    return {lv: set(v) for lv, v in P["reduced_iids"].items()}


def jobs(B, vision, reduced=None, rots=2, levels=None, reasoning="off"):
    """-> [(key, item, condition)]. reduced = reduced_iids(cfg) for the paper's headline protocol (up to 20 items per
    task x dataset x edit, fixed in manifests/task1_protocol.json); None = every item"""
    sel = reduced
    out = []
    for level, fmt, sigset, base in GRID:
        if (levels and level not in levels) or (fmt == "image" and not vision):
            continue
        lv = "1c" if level == "set" else level
        its = [i for i in B["items"] if i["level"] == lv and (level != "set" or i["task"] == "emo7")]
        if sel is not None:
            its = [i for i in its if i["iid"] in sel[level]]
        for it in its:
            for rot in range(rots):
                key = f"{it['iid']}|{level}|{fmt}|{sigset}|{int(base)}|{rot}|{reasoning}"
                out.append((key, it, dict(level=level, fmt=fmt, sigset=sigset, base=base, rot=rot)))
    return out


def prompt(B, item, c):
    r = render(item, B["store"], sigset=c["sigset"] if c["sigset"] != "-" else "full", fmt=c["fmt"], base=c["base"],
               rot=c["rot"], setq=c["level"] == "set", spread=B["spread"])
    return r


def schema(letters, setq):
    item = {"type": "string", "enum": list(letters)}
    return {"type": "object", "properties": {"answer": {"type": "array", "items": item} if setq else item},
            "required": ["answer"], "additionalProperties": False}


def parse(text, letters, setq):
    import re
    if text is None:
        return None
    t = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    try:
        a = json.loads(re.search(r"\{.*\}", t, flags=re.S).group(0)).get("answer")
        if setq:
            a = [x.strip().upper()[:1] for x in (a if isinstance(a, list) else [a])]
            a = [x for x in a if x in letters]
            return sorted(set(a)) if a else None
        a = str(a).strip().upper()[:1]
        return a if a in letters else None
    except Exception:
        m = [x for x in re.findall(r"\b([A-J])\b", t) if x in letters]
        if setq:
            return sorted(set(m)) or None
        return m[0] if len(m) == 1 else None


def orig_choice(rec):
    """the shown letter -> original option index (pairs shown swapped are mapped back)"""
    L = "ABCDEFGHIJ"
    if rec["pred"] is None:
        return None
    if isinstance(rec["pred"], list):
        return sorted(rec["perm"][L.index(x)] for x in rec["pred"])
    i = rec["perm"][L.index(rec["pred"])]
    return 1 - i if rec.get("flip") else i
