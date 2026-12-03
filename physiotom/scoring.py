"""Scoring of <work>/runs/task{1,2,3}/*.jsonl -> printed tables + <work>/scores/task{n}.csv.

Task 1  accuracy per (level, format), macro-averaged over question types (both option orders averaged per item first),
        95% CI by item bootstrap within each type; counterfactual valence edits: p(edited window chosen as more pleasant)
        (0.5 = unaffected); set answers: coverage and mean set size. Parse failures count as wrong.
Task 2  per setting (Track A / B x k = 0 / all) and row group: accuracy against THIS person's report (valence / arousal
        binary at 5; emotion: MAHNOB exact, AMIGOS any ticked emotion), and the empathic-accuracy diagnostics computed
        against the typical-viewer norm n (the other viewers' mean; evaluation only):
          dis   accuracy on the disagreement subset (person and norm on different sides of 5; the norm scores 0 there)
          md    meaningful disagreement: dis rows where person and norm are both >= 1 point from the midpoint
          FD    false departures: prediction leaves the norm's class and is wrong
          r     individual (distinctive) accuracy corr(prediction - n, report - n)
          bAcc  MAHNOB 7-class balanced accuracy
        A missing prediction counts as ">= 5" (the midpoint), as in the paper.
Task 3  Q1 excerpt accuracy, Q2 valence / arousal (binary at 5) and MAHNOB emotion accuracy on the report items
        (all but the 50 MAHNOB development items); references: LOUD_corr (person's body vs. excerpt loudness, 2-s lag;
        needs `physiotom frames --lowlevel`), CROWD_corr (leave-person-out crowd response: uses other viewers'
        physiology, reference only), majority class for Q2.
Confidence intervals: bootstrap over stimuli (clips), 1,000 resamples.
"""
import collections
import json
import pickle
import warnings

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d

warnings.filterwarnings("ignore", category=RuntimeWarning)          # empty subsets (e.g. no disagreement rows) -> NaN

from . import task1 as T1
from . import task2 as T2
from . import task3 as T3


def read_runs(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        if "error" not in r or r["key"] not in rows:
            rows[r["key"]] = r
    return rows


# ================================================================================================ Task 1
def task1(cfg, tags=None, protocol="reduced", boot=1000):
    B = T1.load(cfg)
    items = {it["iid"]: it for it in B["items"]}
    keys = {k for k, _, _ in T1.jobs(B, True, T1.reduced_iids(cfg) if protocol == "reduced" else None)}
    rng = np.random.default_rng(0)
    out = []
    for p in sorted((cfg.runs / "task1").glob("*.jsonl")):
        if tags and p.stem not in tags:
            continue
        rows = [r for r in read_runs(p).values() if r["key"] in keys and "error" not in r and r["iid"] in items]
        G = collections.defaultdict(list)
        for r in rows:
            it = items[r["iid"]]
            if r["level"] in ("1a", "1c") and r["base"] and r["sigset"] == "full":
                G[(r["level"], r["fmt"])].append(r)
            elif r["level"] == "cf" and it["answer"] is not None:
                G[("cf-arousal", r["fmt"])].append(r)
            elif r["level"] == "1b":
                G[("1b", r["fmt"])].append(r)
        for (lv, fmt), rs in G.items():
            T = collections.defaultdict(lambda: collections.defaultdict(list))
            for r in rs:
                it, c = items[r["iid"]], T1.orig_choice(r)
                T[r["task"]][r["iid"]].append(float(c in it["answer_set"]) if "answer_set" in it else float(c == it["answer"]))
            per = {t: np.array([np.mean(v) for v in d.values()]) for t, d in T.items()}
            acc = np.mean([a.mean() for a in per.values()])
            bs = [np.mean([a[rng.integers(0, len(a), len(a))].mean() for a in per.values()]) for _ in range(boot)]
            ch = np.mean([1 / len(items[next(iter(T[t]))]["options"]) for t in T])
            out.append(dict(model=p.stem, level=lv, fmt=fmt, acc=acc, lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5),
                            chance=ch, n_items=sum(len(a) for a in per.values()), n_calls=len(rs)))
        pe = [T1.orig_choice(r) == 1 for r in rows if r["level"] == "cf" and items[r["iid"]]["answer"] is None]
        if pe:
            out.append(dict(model=p.stem, level="cf-valence p_edit", fmt="all", acc=np.mean(pe), n_calls=len(pe)))
        S = [(T1.orig_choice(r), items[r["iid"]]) for r in rows if r["level"] == "set"]
        if S:
            tr = [set(it.get("answer_set", [it["answer"]])) for _, it in S]
            out.append(dict(model=p.stem, level="set coverage", fmt="all",
                            acc=np.mean([bool(set(c or []) & t) for (c, _), t in zip(S, tr)]),
                            set_size=np.mean([len(c or []) for c, _ in S]), n_calls=len(S)))
    df = pd.DataFrame(out)
    df.to_csv(cfg.work / "scores/task1.csv", index=False)
    if df.empty:
        print("task 1: no runs")
        return df
    cell = lambda r: f"{r.acc:.3f} [{r.lo:.2f},{r.hi:.2f}]" if pd.notna(r.get("lo")) else f"{r.acc:.3f}"
    df["cell"] = df.apply(cell, axis=1)
    for lv in ("1a", "1c", "cf-arousal", "1b"):
        d = df[df.level == lv]
        if len(d):
            print(f"\n== Task 1 level {lv} (chance {d.chance.mean():.3f}; macro accuracy over question types, 95% CI)")
            print(d.pivot(index="model", columns="fmt", values="cell").fillna("-").to_string())
    for lv in ("cf-valence p_edit", "set coverage"):
        d = df[df.level == lv]
        if len(d):
            print(f"\n== Task 1 {lv}")
            print(d[["model", "acc"] + (["set_size"] if "set_size" in d else [])].round(3).to_string(index=False))
    return df


# ================================================================================================ Task 2
def task2(cfg, tags=None, boot=1000):
    rows = T2.load(cfg)
    n = len(rows)
    idx = {t["i"]: k for k, t in enumerate(rows)}
    ds = np.array([t["ds"] for t in rows])
    st = np.array([f"{t['ds']}:{t['stim']}" for t in rows])
    Y = {d: np.array([t["y"][d] for t in rows]) for d in ("valence", "arousal")}
    M = {"valence": np.array([t["nv"] for t in rows]), "arousal": np.array([t["na"] for t in rows])}
    disc = np.array([t["share"] is not None for t in rows])
    Yset = [set(t["y"]["emotion"] or []) for t in rows]
    share = np.array([t["share"] if t["share"] is not None else [np.nan] * 7 for t in rows])
    nclass = np.where(disc, np.nan_to_num(share).argmax(1), -1)
    groups = {
        "film test (1,396)": np.array([t["set"] == "film" and t["split"] == "test" for t in rows]),
        "film report rows (729)": np.array([bool(t.get("report")) and t["set"] == "film" for t in rows]),
        "film development rows (136)": np.array([bool(t.get("dev")) for t in rows]),
        "DEAP (development)": ds == "deap",
        "VR (1,366)": np.array([t["set"] == "vr" for t in rows]),
    }
    for d_ in ("mahnob", "amigos", "case", "ceap", "avdos"):
        groups[d_] = ds == d_
    stims = sorted(set(st))
    sti = np.array([stims.index(s) for s in st])
    rng = np.random.default_rng(0)
    W = [np.bincount(rng.integers(0, len(stims), len(stims)), minlength=len(stims))[sti] for _ in range(boot)]

    preds = {}
    for p in sorted((cfg.runs / "task2").glob("*.jsonl")):
        if tags and p.stem not in tags:
            continue
        R = read_runs(p)
        for c in T2.CONDS:
            P = {r["i"]: r["out"] for r in R.values() if r.get("cond") == c and r.get("out") is not None}
            if not P:
                continue
            V = np.array([P[t["i"]]["valence"] if t["i"] in P else np.nan for t in rows], float)
            A = np.array([P[t["i"]]["arousal"] if t["i"] in P else np.nan for t in rows], float)
            E = np.array([T2.EMO.index(P[t["i"]]["emotion"]) if t["i"] in P and P[t["i"]].get("emotion") in T2.EMO else -1 for t in rows])
            preds[(p.stem, c)] = (V, A, E, np.array([t["i"] in P for t in rows]))
    preds[("typical-viewer norm (reference, Track A input)", "A_ctx_phys")] = (M["valence"], M["arousal"], nclass, np.ones(n, bool))

    def metrics(V, A, E, sel):
        out = {}
        for dim, X in (("valence", V), ("arousal", A)):
            h = ((np.nan_to_num(X, nan=5.0) >= 5) == (Y[dim] >= 5)).astype(float)
            dep = (np.nan_to_num(X, nan=5.0) >= 5) != (M[dim] >= 5)
            dis = sel & ((Y[dim] >= 5) != (M[dim] >= 5))
            md = dis & (np.abs(Y[dim] - 5) >= 1) & (np.abs(M[dim] - 5) >= 1)
            ok = sel & np.isfinite(X)
            r = np.corrcoef((X - M[dim])[ok], (Y[dim] - M[dim])[ok])[0, 1] if ok.sum() > 2 and np.std(X[ok]) > 0 else 0.0
            bs = [np.sum(w[sel] * h[sel]) / w[sel].sum() for w in W] if boot else [np.nan, np.nan]
            out[dim] = dict(acc=h[sel].mean(), lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5), dis=h[dis].mean(),
                            md=h[md].mean(), FD=(dep & (h == 0))[sel].mean(), r=r, n=int(sel.sum()))
        dsel = sel & disc
        if dsel.any() and (E[dsel] >= 0).mean() > 0.9:
            h = np.array([T2.EMO[E[i]] in Yset[i] if E[i] >= 0 else False for i in range(n)], float)
            dis = dsel & np.array([nclass[i] >= 0 and T2.EMO[nclass[i]] not in Yset[i] for i in range(n)])
            ms = sel & (ds == "mahnob")
            bacc = np.mean([h[ms & np.array([T2.EMO[k] in Yset[i] for i in range(n)])].mean() for k in range(7)]) if ms.any() else np.nan
            out["emotion"] = dict(acc=h[dsel].mean(), dis=h[dis].mean(), FD=((E != nclass) & (h == 0))[dsel].mean(), bAcc=bacc,
                                  n=int(dsel.sum()))
        return out

    out = []
    for gname, sel in groups.items():
        if not sel.any():
            continue
        for setting, conds in T2.SETTINGS.items():
            for (tag, c), (V, A, E, have) in preds.items():
                if c not in conds or have[sel].mean() < 0.98:
                    continue
                for dim, s in metrics(V, A, E, sel).items():
                    out.append(dict(group=gname, setting=setting, model=tag, cond=c, target=dim, **s))
    df = pd.DataFrame(out)
    df.to_csv(cfg.work / "scores/task2.csv", index=False)
    if df.empty:
        print("task 2: no runs")
        return df
    pd.set_option("display.width", 250)
    for gname in groups:
        d = df[df.group == gname]
        if d.empty:
            continue
        print(f"\n== Task 2, {gname}")
        for (setting, target), e in d.groupby(["setting", "target"], sort=False):
            cols = ["model", "cond", "n", "acc", "lo", "hi", "dis", "md", "FD", "r"] if target != "emotion" else \
                ["model", "cond", "n", "acc", "dis", "FD", "bAcc"]
            print(f"-- Track {setting}, {target}")
            print(e.sort_values("acc", ascending=False)[[c for c in cols if c in e]].round(3).to_string(index=False))
    return df


# ================================================================================================ Task 3
def _z(x):
    x = np.nan_to_num(np.asarray(x, float))
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def _corr(a, b, bad):
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-9 and b.std() > 1e-9 else bad


def references(cfg, items):
    """individual-only LOUD_corr (needs lowlevel.pkl) and CROWD_corr (other viewers' physiology; reference only)"""
    HZ, L, LAG = T3.HZ, T3.L, 2
    S = T3.series(cfg)
    lowf = cfg.series / "lowlevel.pkl"
    low = pickle.load(open(lowf, "rb")) if lowf.exists() else None
    rate = lambda x: np.diff(uniform_filter1d(np.nan_to_num(np.asarray(x, float)), HZ), prepend=0)

    def film(s):
        e = np.diff(uniform_filter1d(np.asarray(s["eda"], float), HZ), prepend=np.nan)
        h = np.asarray(s["hr"], float)
        h = np.nan_to_num(h, nan=np.nanmean(h))
        return dict(eda=e, hr_d=h - uniform_filter1d(h, 30 * HZ))

    def vr_trace(d, s):
        if d == "ceap":
            h = np.nan_to_num(np.asarray(s["hr"], float), nan=np.nanmean(s["hr"]))
            return _z(rate(s["eda"])) + _z(h - uniform_filter1d(h, 30 * HZ))
        return _z(s["zyg"])

    F = {k: {u: film(v) for u, v in d.items()} for k, d in S.items() if k[0] in ("case", "mahnob")}
    V = {k: {u: vr_trace(k[0], v) for u, v in d.items()} for k, d in S.items() if k[0] in ("ceap", "avdos")}
    ref = {"LOUD_corr": {}, "CROWD_corr (reference)": {}}
    rng = np.random.default_rng(0)
    for r in items:
        a = r["a"]
        if r["set"] == "film":
            s = F[(r["ds"], r["clip"])][r["subj"]]
            tr = _z(_z(s["eda"][a:a + L * HZ]) + _z(s["hr_d"][a:a + L * HZ]))
            lc, cc = [], []
            for c in r["cands"]:
                if low is not None:
                    ld = low[(c["ds"], c["clip"])]["loud"]
                    x = np.r_[np.full(LAG * HZ, ld[0]), ld[:-LAG * HZ]][c["a"]:c["a"] + L * HZ]
                    lc.append(_corr(tr, _z(x), -9.0))
                oth = [np.nan_to_num(v["eda"]) for u, v in F[(c["ds"], c["clip"])].items() if u != r["subj"]]
                m = min(len(o) for o in oth)
                cc.append(_corr(_z(np.nan_to_num(s["eda"][a:a + L * HZ])), np.mean([_z(o[:m]) for o in oth], 0)[c["a"]:c["a"] + L * HZ], -9.0))
        else:
            trace = V[(r["ds"], r["clip"])][r["subj"]]
            tr = _z(trace[a:a + L * HZ])
            lc, cc = [], []
            for c in r["cands"]:
                if low is not None:
                    ld = low[(c["ds"], c["clip"])]["loud"]
                    x = np.r_[np.full(LAG * HZ, ld[0]), ld[:-LAG * HZ]][c["a"]:c["a"] + L * HZ]
                    lc.append(_corr(tr, _z(x), 0.0) + 1e-6 * rng.random())
                oth = [v for u, v in V[(c["ds"], c["clip"])].items() if u != r["subj"]]
                m = min(len(o) for o in oth)
                cc.append(_corr(tr, np.mean([_z(o[:m]) for o in oth], 0)[c["a"]:c["a"] + L * HZ], 0.0))
        if lc:
            ref["LOUD_corr"][r["key"]] = int(np.argmax(lc))
        ref["CROWD_corr (reference)"][r["key"]] = int(np.argmax(cc))
    return {k: v for k, v in ref.items() if v}


def task3(cfg, tags=None, boot=1000):
    items = T3.load(cfg)
    for r in items:
        r["key"] = f"{r['set']}:{r['id']}"
    n = len(items)
    ds = np.array([r["ds"] for r in items])
    clip = np.array([r["ds"] + r["clip"] for r in items])
    rep = np.array([not r.get("dev") for r in items])
    gold = np.array([r["gold"] for r in items])
    y2 = lambda r, d: float(r["val"] if d == "valence" else r["aro"]) >= 5
    res = {}
    for name, ch in references(cfg, items).items():
        res[name] = dict(q1=np.array([float(ch.get(r["key"], -1) == r["gold"]) for r in items]))
    mj = {"q1": np.full(n, np.nan)}
    for d in ("valence", "arousal"):
        yy = np.array([y2(r, d) for r in items])
        mj[d] = np.array([float(yy[i] == (np.mean(yy[(ds == ds[i]) & (np.arange(n) != i)]) >= 0.5)) for i in range(n)])
    cnt = collections.Counter(e for r in items if r["emo"] for e in r["emo"])
    if cnt:
        top = cnt.most_common(1)[0][0]
        mj["emotion"] = np.array([float(top in r["emo"]) if r["emo"] is not None else np.nan for r in items])
    res["majority class (Q2 reference)"] = mj
    for p in sorted((cfg.runs / "task3").glob("*.jsonl")):
        if tags and p.stem not in tags:
            continue
        R = read_runs(p)
        o = [R.get(r["key"], {}).get("out") for r in items]
        h = dict(q1=np.array([float(x is not None and T3.LET.index(x["excerpt"]) == r["gold"]) for x, r in zip(o, items)]))
        for d in ("valence", "arousal"):
            h[d] = np.array([float(x is not None and (x[d] >= 5) == y2(r, d)) for x, r in zip(o, items)])
        h["emotion"] = np.array([(float(x is not None and x.get("emotion") is not None and x["emotion"] in r["emo"]))
                                 if r["emo"] is not None else np.nan for x, r in zip(o, items)])
        h["missing"] = int(sum(x is None for x in o))
        res[p.stem] = h
    groups = {"report (750)": rep, "film report (350)": rep & np.isin(ds, ["case", "mahnob"]),
              "VR (400)": np.isin(ds, ["ceap", "avdos"])}
    for d_ in ("case", "mahnob", "ceap", "avdos"):
        groups[d_] = rep & (ds == d_)
    out = []
    rng = np.random.default_rng(0)
    for g, sel in groups.items():
        if not sel.any():
            continue
        cl = sorted(set(clip[sel]))
        picks = [rng.choice(cl, len(cl)) for _ in range(boot)]
        for name, h in res.items():
            row = dict(group=g, system=name, n=int(sel.sum()), missing=h.get("missing", ""))
            for t in ("q1", "valence", "arousal", "emotion"):
                if t in h and not np.all(np.isnan(h[t][sel])):
                    row[t] = np.nanmean(h[t][sel])
            if "q1" in row and boot:
                v = h["q1"]
                bs = [np.mean(np.concatenate([v[sel & (clip == c)] for c in pk])) for pk in picks]
                row["q1_lo"], row["q1_hi"] = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
            out.append(row)
    df = pd.DataFrame(out)
    df.to_csv(cfg.work / "scores/task3.csv", index=False)
    pd.set_option("display.width", 250)
    for g in groups:
        d = df[df.group == g] if len(df) else df
        if len(d):
            print(f"\n== Task 3, {g} (chance: Q1 0.25, valence / arousal 0.5, emotion 1/7)")
            cols = [c for c in ("system", "n", "q1", "q1_lo", "q1_hi", "valence", "arousal", "emotion", "missing") if c in d]
            print(d.sort_values("q1", ascending=False, na_position="last")[cols].round(3).to_string(index=False))
    return df
