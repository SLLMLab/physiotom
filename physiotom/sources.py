"""Dataset loaders: raw files of each dataset -> stimulus-locked 4-Hz series in ``<work>/series``.

Only contact physiological signals are read. EEG, EOG, eye gaze, head movement, face video and accelerometers are
never loaded, even where a dataset records them.

Outputs (pickles; derived data, do not redistribute)
  trials_{ds}.pkl   case, mahnob, amigos, popane, deap, wesad: list of dict(ds, subject, tid, stim, sig={name: float32
                    @4 Hz}, base={name: float} (the trial's own baseline, if the dataset has one), lab={...},
                    lab4={name: continuous label @4 Hz})
  mahnob_series.pkl, case_series.pkl, case_multi.pkl, amigos_series.pkl   intermediate per-clip series
  ceap_series.pkl, ceap_raw.pkl, ceap_titles.json, avdos_series.pkl        VR datasets (Task 2 / 3 only)

Canonical signal names: hr (bpm), eda (uS; CASE device units), bvp_amp, rsp_rate (breaths/min), rsp_amp, skt (deg C;
CASE / MAHNOB device units), emg_zygo / emg_coru / emg_trap (log EMG envelope), sbp / dbp (mmHg), co (l/min),
tpr (mmHg*min/l).
"""
import glob
import io
import json
import pickle
import xml.etree.ElementTree as ET
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

from .signals import (HZ, best_lead, ecg_hr, emg_env, hr_grid, ppg_hr_amp, resample_t, rsp_rate_amp, to4)

EMO7 = ["happiness", "sadness", "anger", "fear", "disgust", "surprise", "neutral"]
MAHNOB_CODE = {0: "neutral", 1: "anger", 2: "disgust", 3: "fear", 4: "happiness", 5: "sadness", 6: "surprise",
               11: "happiness", 12: "fear"}   # joy + amusement -> happiness, fear + anxiety -> fear
AMIGOS_ORDER = ["neutral", "anger", "disgust", "fear", "happiness", "sadness", "surprise"]   # column order of the ticks
POPANE_FILMS = {"Neutral1": "neutral", "Neutral2": "neutral", "Neutral3": "neutral", "Neutral4": "neutral",
                "Neutral5": "neutral", "Neutral6": "neutral", "Neutral7": "neutral", "Fear1": "fear",
                "Anger1": "anger", "Anger2": "anger", "Anger3": "anger", "Disgust": "disgust", "Sadness1": "sadness",
                "Sadness2": "sadness", "Amusement1": "amusement", "Amusement2": "amusement",
                "Amusement3": "amusement", "Amusement4": "amusement", "Tenderness1": "tenderness",
                "Tenderness2": "tenderness", "Excitement": "excitement"}


def f32(x):
    return np.asarray(x, np.float32)


def pmap(fn, jobs, workers, chunksize=1, fresh=False):
    """map over jobs; fresh=True runs every job in a new worker process (memory of large recordings is returned to the
    system after each job, so a long run never accumulates more than one recording)"""
    if workers <= 1 and not fresh:
        return [fn(j) for j in jobs]
    with Pool(max(1, workers), maxtasksperchild=1 if fresh else None) as pool:
        return pool.map(fn, jobs, chunksize=1 if fresh else chunksize)


def dump(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(obj, open(path, "wb"))


# ================================================================================================ CASE
# Sharma et al. 2019. Raw DAQ text (1000 Hz): t, ecg, bvp, gsr, rsp, skt, emg_zygo, emg_coru, emg_trap; joystick
# annotations; the session is laid out back to back from t = 0 with the documented stimulus durations
# (the authors' f_labelData.m).
CASE_SKIP = ("startVid", "bluVid", "endVid")


def _case_meta(raw):
    dur = {}
    for line in (raw / "metadata/videos_duration.txt").read_text().splitlines()[1:]:
        parts = line.replace('"', "").split()
        if len(parts) >= 2:
            dur[parts[0]] = float(parts[1]) / 1000.0
    rows = [l.replace('"', "").split("\t") for l in (raw / "metadata/seqs_order.txt").read_text().splitlines()]
    header, body = rows[0], rows[1:]
    seqs = {int(h.replace("seq_sub", "")): [r[i].strip() for r in body if len(r) > i and r[i].strip()]
            for i, h in enumerate(header)}
    return dur, seqs


def _case_segments(seq, dur, t_vec):
    segs, last_end = [], 0.0
    for k, name in enumerate(seq):
        end = t_vec[np.argmin(np.abs(t_vec - (last_end + dur[name])))]
        segs.append((k, name, last_end, end))
        last_end = end
    return segs


def _case_hr(ecg_mv, t0, n_grid, fs=1000):
    import neurokit2 as nk
    clean = nk.ecg_clean(ecg_mv, sampling_rate=fs, method="neurokit")
    _, info = nk.ecg_peaks(clean, sampling_rate=fs, method="neurokit", correct_artifacts=True)
    pk_t = t0 + np.asarray(info["ECG_R_Peaks"]) / fs
    rr = np.diff(pk_t)
    hr = 60.0 / rr
    hr_t = pk_t[1:] - rr / 2
    ok = (hr > 35) & (hr < 180)
    med = pd.Series(hr).rolling(11, center=True, min_periods=3).median().to_numpy()
    ok &= np.abs(hr - med) / med < 0.25
    grid = t0 + np.arange(n_grid) / HZ
    hr4 = np.interp(grid, hr_t[ok], hr[ok]) if ok.sum() > 10 else np.full(n_grid, np.nan)
    if ok.sum() > 10:
        idx = np.clip(np.searchsorted(hr_t[ok], grid), 1, ok.sum() - 1)
        gap = np.minimum(np.abs(grid - hr_t[ok][idx - 1]), np.abs(hr_t[ok][idx] - grid))
        hr4[gap > 3] = np.nan
    return grid, hr4


def _case_emg(x, fs=1000):
    from scipy.signal import butter, sosfiltfilt
    y = np.abs(sosfiltfilt(butter(4, [20, 450], "bandpass", fs=fs, output="sos"), x))
    return np.log(sosfiltfilt(butter(2, 2, "lowpass", fs=fs, output="sos"), y).clip(1e-9))


def _case_subject(job):
    import neurokit2 as nk
    raw, s = job
    daq_f, js_f = raw / f"physiological/sub{s}_DAQ.txt", raw / f"annotations/sub{s}_joystick.txt"
    if not (daq_f.exists() and js_f.exists()):
        return [], {}
    dur, seqs = _case_meta(raw)
    cols = ["t", "ecg", "bvp", "gsr", "rsp", "skt", "emg_zygo", "emg_coru", "emg_trap"]
    d = pd.read_csv(daq_f, sep="\t", header=None, names=cols, engine="c")
    t = d["t"].to_numpy()
    segs = _case_segments(seqs[s], dur, t)
    n_grid = int(np.floor((t[-1] - t[0]) * HZ))
    grid, hr4 = _case_hr(((d["ecg"].to_numpy() - 2.8) / 50.0) * 1000.0, t[0], n_grid)
    js = pd.read_csv(js_f, sep="\t", header=None, names=["t", "x", "y"], engine="c")
    val4 = np.interp(grid, js["t"].to_numpy(), 0.5 + 9 * (js["x"].to_numpy() + 26225) / 52450)
    aro4 = np.interp(grid, js["t"].to_numpy(), 0.5 + 9 * (js["y"].to_numpy() + 26225) / 52450)
    g4 = resample_poly(d.gsr.to_numpy(float), 1, 250)                   # 1000 Hz -> 4 Hz (anti-aliased)
    eda4 = np.interp(grid, d.t.iloc[0] + np.arange(len(g4)) / HZ, g4)
    sers = {}
    for m in ("zygo", "coru", "trap"):
        sers[m] = np.interp(grid, t[::250], _case_emg(d[f"emg_{m}"].to_numpy(float))[::250])
    t50 = t[::20]
    try:
        sig, _ = nk.rsp_process(d.rsp.to_numpy(float)[::20], sampling_rate=50)
        sers["rsp_rate"] = np.interp(grid, t50, sig["RSP_Rate"].to_numpy())
        sers["rsp_amp"] = np.interp(grid, t50, sig["RSP_Amplitude"].to_numpy())
    except Exception:
        sers["rsp_rate"] = sers["rsp_amp"] = np.full(len(grid), np.nan)
    sers["skt"] = np.interp(grid, t50, d.skt.to_numpy(float)[::20])
    bv = nk.ppg_clean(d.bvp.to_numpy(float)[::20], sampling_rate=50)
    amp = pd.Series(bv).rolling(75, center=True, min_periods=10).max() - pd.Series(bv).rolling(75, center=True, min_periods=10).min()
    sers["bvp_amp"] = np.interp(grid, t50, amp.bfill().ffill().to_numpy())
    rows, multi = [], {}
    for _, name, a, b in segs:
        if name in CASE_SKIP:
            continue
        i = (grid >= a) & (grid < b)
        rows.append(dict(subject=s, video=name, hr4=hr4[i].astype(np.float32), eda4=eda4[i].astype(np.float32),
                         aro4=aro4[i].astype(np.float32), val4=val4[i].astype(np.float32)))
        multi[(s, name)] = {k: v[i].astype(np.float32) for k, v in sers.items()}
    return rows, multi


def case(cfg):
    res = pmap(_case_subject, [(cfg.raw("case"), s) for s in range(1, 31)], cfg.workers)
    C = [r for rows, _ in res for r in rows]
    X = {k: v for _, m in res for k, v in m.items()}
    dump(C, cfg.series / "case_series.pkl")
    dump(X, cfg.series / "case_multi.pkl")
    out = []
    for c in C:
        m = X.get((c["subject"], c["video"]), {})
        sig = dict(hr=c["hr4"], eda=c["eda4"], bvp_amp=m.get("bvp_amp"), rsp_rate=m.get("rsp_rate"),
                   rsp_amp=m.get("rsp_amp"), skt=m.get("skt"), emg_zygo=m.get("zygo"), emg_coru=m.get("coru"),
                   emg_trap=m.get("trap"))
        out.append(dict(ds="case", subject=int(c["subject"]), tid=f"{c['subject']}_{c['video']}", stim=c["video"],
                        sig={k: f32(v) for k, v in sig.items() if v is not None}, base={},
                        lab={}, lab4=dict(arousal=f32(c["aro4"]), valence=f32(c["val4"]))))
    return out


# ================================================================================================ MAHNOB-HCI
# Soleymani et al. 2012. Emotion-elicitation sessions: BDF at 256 Hz, stimulus between the first and last Status
# trigger; 30 s pre-stimulus baseline.
BASE_S = 30


def _mahnob_one(xml):
    import mne
    import neurokit2 as nk
    root = ET.parse(xml).getroot()
    a = root.attrib
    if a.get("experimentType") != "emotion elicitation" or "feltEmo" not in a or int(a["feltEmo"]) not in MAHNOB_CODE:
        return None
    bdf = glob.glob(str(Path(xml).parent / "*.bdf"))
    if not bdf:
        return None
    raw = mne.io.read_raw_bdf(bdf[0], preload=True, verbose=False)
    ch, X, fs = raw.ch_names, raw.get_data(), raw.info["sfreq"]
    d = np.flatnonzero(np.diff(X[ch.index("Status")]) > 0)
    if len(d) < 2:
        return None
    t0, t1 = (d[0] + 1) / fs, (d[-1] + 1) / fs
    e = {c: X[ch.index(c)] for c in ("EXG1", "EXG2", "EXG3")}
    _, r, q = best_lead([e["EXG3"] - e["EXG1"], e["EXG2"] - e["EXG1"], e["EXG3"] - e["EXG2"]], fs)
    if r is None or q < 0.7:
        return None
    grid = np.arange(t0 - BASE_S, t1, 1 / HZ)
    eda = resample_poly(1e6 / np.clip(X[ch.index("GSR1")], 1e3, None), 1, int(fs) // HZ)
    ei = np.round(grid * HZ).astype(int)
    eda4 = np.where((ei >= 0) & (ei < len(eda)), eda[np.clip(ei, 0, len(eda) - 1)], np.nan)
    extra = {}
    for name, x in (("rsp", X[ch.index("Resp")]), ("temp", X[ch.index("Temp")])):
        x50 = resample_poly(x, 50, int(fs))
        if name == "rsp":
            try:
                sig, _ = nk.rsp_process(x50, sampling_rate=50)
                sers = {"rsp_rate": sig["RSP_Rate"].to_numpy(), "rsp_amp": sig["RSP_Amplitude"].to_numpy()}
            except Exception:
                sers = {"rsp_rate": np.full(len(x50), np.nan), "rsp_amp": np.full(len(x50), np.nan)}
        else:
            sers = {"temp": x50}
        for k, v in sers.items():
            j = np.round(grid * 50).astype(int)
            extra[k + "4"] = np.where((j >= 0) & (j < len(v)), v[np.clip(j, 0, len(v) - 1)], np.nan).astype(np.float32)
    return dict(**extra, session=int(a["sessionId"]), subject=int(root.find("subject").attrib["id"]),
                video=a.get("mediaFile", "").replace(".avi", ""), emotion=EMO7.index(MAHNOB_CODE[int(a["feltEmo"])]),
                arousal=float(a["feltArsl"]), valence=float(a["feltVlnc"]), stim_len=t1 - t0,
                hr4=hr_grid(r / fs, grid).astype(np.float32), eda4=eda4.astype(np.float32))


def mahnob(cfg):
    xs = sorted(glob.glob(str(cfg.raw("mahnob") / "Sessions/*/session.xml")))
    M = [r for r in pmap(_mahnob_one, xs, cfg.workers, 4, fresh=True) if r]
    dump(M, cfg.series / "mahnob_series.pkl")
    out = []
    for m in M:
        full = dict(hr=m["hr4"], eda=m["eda4"], rsp_rate=m["rsp_rate4"], rsp_amp=m["rsp_amp4"], skt=m["temp4"])
        sig = {k: f32(v[120:]) for k, v in full.items()}
        base = {k: float(np.nanmean(v[:120])) for k, v in full.items() if np.isfinite(v[:120]).mean() > 0.5}
        out.append(dict(ds="mahnob", subject=int(m["subject"]), tid=str(m["session"]), stim=m["video"], sig=sig,
                        base=base, lab=dict(emotion=EMO7[m["emotion"]], arousal=float(m["arousal"]),
                                            valence=float(m["valence"])), lab4={}))
    return out


# ================================================================================================ AMIGOS
# Miranda-Correa et al. 2021. Short-video experiment, Data_Original_Pxx.mat: ECG 256 Hz, GSR 128 Hz (skin resistance);
# every video segment starts with a 5-s baseline. The 7 emotion ticks of labels_selfassessment[5:12] are in
# alphabetical order (verified against per-film tick rates and the 4 clips shared with MAHNOB-HCI).
AMIGOS_BASE_S = 5.0


def _amigos_one(job):
    import scipy.io as sio
    raw, p = job
    m = sio.loadmat(raw / f"original/Data_Original_P{p:02d}.mat")
    lab = sio.loadmat(raw / f"preprocessed/Data_Preprocessed_P{p:02d}.mat", variable_names=["labels_selfassessment", "VideoIDs"])
    out = []
    for k, vid in enumerate(m["VideoIDs"].ravel()):
        vid = str(vid.ravel()[0]).strip("'")
        E, G = m["ECG_DATA"].ravel()[k], m["GSR_DATA"].ravel()[k]
        if E.size == 0 or E.shape[0] < 256 * 20:
            continue
        L = lab["labels_selfassessment"].ravel()[k].ravel()
        leads = [E[:, 1] - E[:, 2], E[:, 1].astype(float), E[:, 2].astype(float)]
        leads = [np.nan_to_num(l - np.nanmean(l)) for l in leads]
        _, r, q = best_lead(leads, 256)
        dur = E.shape[0] / 256
        grid = np.arange(AMIGOS_BASE_S, dur, 1 / HZ)
        hr4 = hr_grid(r / 256, grid) if (r is not None and q >= 0.7) else np.full(len(grid), np.nan)
        eda4 = np.full(len(grid), np.nan)
        if G.size:
            g = G[:, 1].astype(float)
            if np.isfinite(g).mean() > 0.9 and np.nanmedian(g) > 0:
                g = pd.Series(g).interpolate(limit_direction="both").to_numpy()
                e = resample_poly(1e6 / np.clip(g, 1e3, None), 1, 32)          # 128 -> 4 Hz, uS
                eda4 = np.interp(grid, np.arange(len(e)) / HZ, e, left=np.nan, right=np.nan)
        out.append(dict(subject=p, video=vid, hr4=hr4.astype(np.float32), eda4=eda4.astype(np.float32),
                        arousal=float(L[0]) if L.size > 1 else np.nan, valence=float(L[1]) if L.size > 1 else np.nan,
                        stim_len=dur - AMIGOS_BASE_S, ecg_q=float(q)))
    return out


def amigos(cfg):
    import scipy.io as sio
    raw = cfg.raw("amigos")
    A = [r for rs in pmap(_amigos_one, [(raw, p) for p in range(1, 41)], cfg.workers) for r in rs]
    dump(A, cfg.series / "amigos_series.pkl")
    ticks = {}
    for p in range(1, 41):
        lab = sio.loadmat(raw / f"preprocessed/Data_Preprocessed_P{p:02d}.mat", variable_names=["labels_selfassessment", "VideoIDs"])
        for k, vid in enumerate(lab["VideoIDs"].ravel()):
            L = lab["labels_selfassessment"].ravel()[k].ravel()
            if L.size >= 12 and np.isfinite(L[5:12]).all():
                ticks[(p, str(vid.ravel()[0]).strip("'"))] = [AMIGOS_ORDER[i] for i in range(7) if L[5 + i] > 0.5]
    out = []
    for r in A:
        if r["video"] in ("N1", "P1", "B1", "U1"):                       # long videos (not used)
            continue
        t = ticks.get((r["subject"], r["video"]), [])
        out.append(dict(ds="amigos", subject=int(r["subject"]), tid=f"{r['subject']}_{r['video']}", stim=r["video"],
                        sig=dict(hr=f32(r["hr4"]), eda=f32(r["eda4"])), base={},
                        lab=dict(arousal=r["arousal"], valence=r["valence"], emo_set=t), lab4={}))
    return out


# ================================================================================================ POPANE
# Behnke et al. 2022. One zip per film (CSV per person at 1000 Hz, '#' metadata header) + Baselines.zip (the last
# 2 min of the resting baseline is the person's baseline). Label = the film's intended category (stimulus label).
def _popane_csv(job):
    zpath, member = job
    with zipfile.ZipFile(zpath) as z:
        txt = z.read(member).decode("utf-8", "ignore")
    meta = dict(l[1:].split(",", 1) for l in txt.splitlines()[:12] if l.startswith("#") and "," in l)
    return meta, pd.read_csv(io.StringIO(txt), comment="#")


def _popane_signals(d):
    t = d.timestamp.to_numpy(float)
    n = int((t[-1] - t[0]) * HZ)
    sig = {}
    if "ECG" in d and d.ECG.notna().mean() > 0.9:
        e = resample_poly(d.ECG.interpolate(limit_direction="both").to_numpy(float), 1, 4)
        sig["hr"] = ecg_hr(e, 250, n)
    for col, name in (("EDA", "eda"), ("SBP", "sbp"), ("DBP", "dbp"), ("CO", "co"), ("TPR", "tpr"), ("temp", "skt")):
        if col in d and d[col].notna().mean() > 0.9:
            sig[name] = to4(d[col].interpolate(limit_direction="both").to_numpy(float), 1000, n)
    if "respiration" in d and d.respiration.notna().mean() > 0.9:
        sig["rsp_rate"], sig["rsp_amp"] = rsp_rate_amp(d.respiration.to_numpy(float), 1000, n)
    aff = to4(d.affect.interpolate(limit_direction="both").to_numpy(float), 1000, n) if "affect" in d else None
    return sig, aff, n


def _popane_subject_id(meta):
    return f"{meta.get('Study_name', '?').replace('Study_', 'S')}_P{meta.get('Subject_ID', '?')}"


def _popane_film(job):
    zpath, stim, member = job
    meta, d = _popane_csv((zpath, member))
    sig, aff, n = _popane_signals(d)
    subj = _popane_subject_id(meta)
    return dict(ds="popane", subject=subj, tid=f"{subj}_{stim}", stim=stim, sig={k: f32(v) for k, v in sig.items()},
                base={}, lab=dict(category=POPANE_FILMS[stim]), lab4=dict(affect=f32(aff)) if aff is not None else {})


def _popane_base(job):
    zpath, member = job
    try:
        meta, d = _popane_csv((zpath, member))
        sig, _, _ = _popane_signals(d.iloc[-120 * 1000:])               # last 2 min of the resting baseline
        return _popane_subject_id(meta), {k: float(np.nanmean(v)) for k, v in sig.items() if np.isfinite(v).mean() > 0.5}
    except Exception:                                                    # a few baseline files are empty / truncated
        return "_".join(Path(member).stem.split("_")[:2]), {}


def popane(cfg):
    raw = cfg.raw("popane")
    jobs = []
    for s in POPANE_FILMS:
        with zipfile.ZipFile(raw / f"{s}.zip") as z:
            jobs += [(raw / f"{s}.zip", s, n) for n in z.namelist() if n.endswith(".csv")]
    with zipfile.ZipFile(raw / "Baselines.zip") as z:
        bjobs = [n for n in z.namelist() if n.endswith(".csv")]
    trials = pmap(_popane_film, jobs, cfg.workers, 4)
    needed = {t["subject"] for t in trials}
    bjobs = [(raw / "Baselines.zip", b) for b in bjobs if "_".join(Path(b).stem.split("_")[:2]) in needed]
    base = dict(pmap(_popane_base, bjobs, cfg.workers, 4))
    for t in trials:
        t["base"] = base.get(t["subject"], {})
    return trials


# ================================================================================================ DEAP
# Koelstra et al. 2012. Original BDF files (512 Hz); video = status code 4 -> 5, fixation baseline = code 3 -> 4.
# GSR: Twente s01-22 in nS (uS = x / 1000), Geneva s23-32 in Ohm (uS = 1e6 / x); HR from the finger plethysmograph.
def _deap_subject(job):
    import mne
    raw_dir, s = job
    print(f"deap s{s:02d}", flush=True)
    # not preloaded: only the 9 channels used are read from disk (no EEG; peak memory ~0.5 GB per subject)
    raw = mne.io.read_raw_bdf(raw_dir / f"s{s:02d}.bdf", preload=False, verbose=False)
    fs = int(raw.info["sfreq"])
    ch = raw.ch_names
    stc = "Status" if "Status" in ch else ch[-1]          # Geneva files: unnamed status channel(s) at the end
    st = raw.get_data(picks=[stc])[0].astype(np.int64) & 0xFF
    X = {c: raw.get_data(picks=[c])[0] for c in ("GSR1", "Resp", "Plet", "Temp", "EXG5", "EXG6", "EXG7", "EXG8")}
    on = np.flatnonzero((st[1:] != st[:-1]) & (st[1:] != 0)) + 1
    ev = [(i, int(st[i])) for i in on]
    starts = [i for i, c in ev if c == 4]
    ends = [i for i, c in ev if c == 5]
    fix = [i for i, c in ev if c == 3]
    g = X["GSR1"]
    eda = g / 1000.0 if s <= 22 else 1e6 / np.clip(g, 1e3, None)
    eda = np.where(eda > 0.05, eda, np.nan)
    rt = pd.read_csv(raw_dir / "participant_ratings.csv") if (raw_dir / "participant_ratings.csv").exists() else \
        pd.read_csv(raw_dir.parent / "deap_meta/participant_ratings.csv")
    rt = rt[rt.Participant_id == s].sort_values("Trial")
    out = []
    for k, a in enumerate(starts[:40]):
        b = next((e for e in ends if e > a), a + 60 * fs)
        f0 = max([f for f in fix if f < a] or [a - 5 * fs])
        seg = slice(f0, b)
        n = int((b - f0) / fs * HZ)
        sig = {"eda": to4(eda[seg], fs, n)}
        sig["hr"], sig["bvp_amp"] = ppg_hr_amp(X["Plet"][seg], fs, n)
        sig["rsp_rate"], sig["rsp_amp"] = rsp_rate_amp(X["Resp"][seg], fs, n)
        sig["skt"] = to4(X["Temp"][seg], fs, n)
        sig["emg_zygo"] = emg_env(X["EXG5"][seg] - X["EXG6"][seg], fs, n)    # zygomaticus major (EXG5-6)
        sig["emg_trap"] = emg_env(X["EXG7"][seg] - X["EXG8"][seg], fs, n)    # trapezius (EXG7-8)
        nb = int((a - f0) / fs * HZ)
        base = {k2: float(np.nanmean(v[:nb])) for k2, v in sig.items() if nb > 4 and np.isfinite(v[:nb]).mean() > .5}
        row = rt.iloc[k] if k < len(rt) else None
        out.append(dict(ds="deap", subject=s, tid=f"{s}_{k + 1}", stim=str(int(row.Experiment_id)) if row is not None else "?",
                        sig={k2: f32(v[nb:]) for k2, v in sig.items()}, base=base,
                        lab=dict(arousal=float(row.Arousal), valence=float(row.Valence)) if row is not None else {},
                        lab4={}))
    return out


def deap(cfg):
    raw = cfg.raw("deap")
    return [t for ts in pmap(_deap_subject, [(raw, s) for s in range(1, 33)], cfg.workers, fresh=True) for t in ts]


def deap_titles(cfg):
    """Experiment_id -> (title, artist) from the dataset's video_list.csv"""
    import csv
    raw = cfg.raw("deap")
    f = raw / "video_list.csv" if (raw / "video_list.csv").exists() else raw.parent / "deap_meta/video_list.csv"
    return {v["Experiment_id"]: (v["Title"], v["Artist"]) for v in csv.DictReader(open(f)) if v["Experiment_id"]}


# ================================================================================================ WESAD
# Schmidt et al. 2018. Chest RespiBAN (700 Hz) + wrist BVP (64 Hz); trials = condition blocks 1 baseline,
# 2 stress (TSST), 3 amusement; the baseline block is the person's baseline.
def _wesad_subject(job):
    import gc
    raw, s = job
    d = pickle.load(open(raw / f"S{s}/S{s}.pkl", "rb"), encoding="latin1")
    c, lab = d["signal"]["chest"], np.asarray(d["label"]).ravel()
    fs = 700
    out, base, blocks = [], {}, []
    for cond in (1, 2, 3):
        idx = np.flatnonzero(lab == cond)
        if len(idx):
            blocks.append((cond, idx[0], idx[-1] + 1))
    bvp = np.asarray(d["signal"]["wrist"]["BVP"]).ravel().copy()
    # keep only the condition blocks of the 5 chest signals used, then free the whole recording (~1 GB pickle)
    seg = {(cond, k): np.asarray(c[k]).ravel()[a:b].copy() for cond, a, b in blocks for k in ("ECG", "EDA", "Temp", "EMG", "Resp")}
    del d, c, lab
    gc.collect()
    for cond, a, b in blocks:
        n = int((b - a) / fs * HZ)
        sig = {"hr": ecg_hr(seg[(cond, "ECG")], fs, n),
               "eda": to4(seg[(cond, "EDA")], fs, n),
               "skt": to4(seg[(cond, "Temp")], fs, n),
               "emg_trap": emg_env(seg[(cond, "EMG")], fs, n)}
        sig["rsp_rate"], sig["rsp_amp"] = rsp_rate_amp(seg[(cond, "Resp")], fs, n)
        _, sig["bvp_amp"] = ppg_hr_amp(bvp[int(a / fs * 64):int(b / fs * 64)], 64, n)
        cname = {1: "baseline", 2: "stress", 3: "amusement"}[cond]
        out.append(dict(ds="wesad", subject=s, tid=f"{s}_{cname}", stim=cname, sig={k: f32(v) for k, v in sig.items()},
                        base={}, lab=dict(condition=cname), lab4={}))
        if cond == 1:
            base = {k: float(np.nanmedian(v)) for k, v in sig.items() if np.isfinite(v).mean() > .5}
    for t in out:
        t["base"] = base
    return out


def wesad(cfg):
    raw = cfg.raw("wesad")
    if (raw / "WESAD").is_dir():
        raw = raw / "WESAD"
    subs = sorted(int(p.name[1:]) for p in raw.iterdir() if p.is_dir() and p.name.startswith("S"))
    return [t for ts in pmap(_wesad_subject, [(raw, s) for s in subs], cfg.workers, fresh=True) for t in ts]


# ================================================================================================ CEAP-360VR
# Xue et al. 2021 (CC BY-NC 4.0). 32 people x 8 one-minute 360-degree videos; Empatica E4 (EDA, HR, skin temperature);
# continuous joystick valence / arousal. Only the physiology and annotation folders are read (no eye / head data).
def _ceap_root(cfg):
    r = cfg.raw("ceap")
    return r / "CEAP-360VR" if (r / "CEAP-360VR").is_dir() else r


def ceap(cfg):
    ce = _ceap_root(cfg)
    out = []
    for f in sorted((ce / "5_PhysioData/Transformed").glob("P*_Physio_TransData.json")):
        p = json.load(open(f))["Physio_TransData"][0]
        pid = p["ParticipantID"]
        an = json.load(open(ce / f"3_AnnotationData/Transformed/{pid}_Annotation_TransData.json"))["ContinuousAnnotation_TransData"][0]
        A = {v["VideoID"]: v["TimeStamp_Valence_Arousal"] for v in an["Video_Annotation_TransData"]}
        for v in p["Video_Physio_TransData"]:
            vid, n = v["VideoID"], 60 * HZ
            e, h, s, a = v["EDA_TransData"], v["HR_TransData"], v["SKT_TransData"], A.get(v["VideoID"])
            if not e or not h or not a:
                continue
            out.append(dict(subject=int(pid[1:]), video=vid,
                            eda4=resample_t([x["TimeStamp"] for x in e], [x["EDA"] for x in e], n),
                            hr4=resample_t([x["TimeStamp"] for x in h], [x["HR"] for x in h], n),
                            skt4=resample_t([x["TimeStamp"] for x in s], [x["SKT"] for x in s], n),
                            val4=resample_t([x["TimeStamp"] for x in a], [x["Valence"] for x in a], n),
                            aro4=resample_t([x["TimeStamp"] for x in a], [x["Arousal"] for x in a], n)))
    dump(out, cfg.series / "ceap_series.pkl")
    # the preprocessed EDA / SKT are normalised (spurious skin-conductance responses): Task 2 readings use the raw
    # per-video E4 data in physical units (EDA uS, SKT deg C)
    raw = {}
    for f in sorted((ce / "5_PhysioData/Raw").glob("P*_Physio_RawData.json")):
        p = json.load(open(f))["Physio_RawData"][0]
        sid = int(p["ParticipantID"][1:])
        for v in p["Video_Physio_RawData"]:
            g = np.arange(60 * HZ) / HZ
            rec = {}
            for k, src, fld in (("hr", "HR_RawData", "HR"), ("eda", "EDA_RawData", "EDA"), ("skt", "SKT_RawData", "SKT")):
                x = v.get(src) or []
                if x:
                    rec[k] = np.interp(g, [y["TimeStamp"] for y in x], [y[fld] for y in x])
            if len(rec) == 3:
                raw[(sid, v["VideoID"])] = rec
    dump(raw, cfg.series / "ceap_raw.pkl")
    f = next(ce.parent.rglob("VideoInfo.json"), None) or next(ce.rglob("VideoInfo.json"))
    titles = {v["VideoID"]: v["VideoFileName"] for v in json.load(open(f))["VideoInfo"]}
    (cfg.series / "ceap_titles.json").write_text(json.dumps(titles))
    return out


# ================================================================================================ AVDOS-VR
# Gnacek et al. 2024 (CC0). 37 people x 3 blocks x 10 thirty-second videos played back to back; emteqPRO face mask:
# facial EMG amplitude, HeartRate/Average; continuous touchpad valence / arousal. Authors' postprocessed 50-Hz table.
def avdos(cfg):
    raw = cfg.raw("avdos")
    f = raw if raw.suffix == ".csv" else raw / "Dataset_AVDOSVR_postprocessed.csv"
    sites = ("LeftZygomaticus", "RightZygomaticus", "CenterCorrugator", "LeftOrbicularis", "RightOrbicularis",
             "LeftFrontalis", "RightFrontalis")
    cols = ["Participant", "Stage", "Time", "OriginalParticipantID", "HeartRate/Average", "VideoId", "Valence", "Arousal",
            "Faceplate/FitState"] + [f"Emg/Amplitude[{s}]" for s in sites]
    d = pd.read_csv(f, usecols=cols)
    d = d[d.VideoId >= 0]
    out = []
    for (pid, stage), g in d.groupby(["OriginalParticipantID", "Stage"], sort=False):
        order = list(dict.fromkeys(g.VideoId.astype(int)))              # play order = order of first appearance
        for k, vid in enumerate(order):
            x = g[g.VideoId == vid]
            t = x.Time.values - x.Time.values[0]
            n = 30 * HZ
            if t[-1] < 25:
                continue
            em = lambda *s: np.log(np.mean([x[f"Emg/Amplitude[{c}]"].values for c in s], 0) + 1e-7)
            val = x.Valence.ffill().bfill().values
            aro = x.Arousal.ffill().bfill().values
            out.append(dict(subject=int(str(pid).split("_")[0]), pid=str(pid), video=str(int(vid)), stage=stage, order=k,
                            hr4=resample_t(t, x["HeartRate/Average"].values, n),
                            zyg4=resample_t(t, em("LeftZygomaticus", "RightZygomaticus"), n),
                            cor4=resample_t(t, em("CenterCorrugator"), n),
                            orb4=resample_t(t, em("LeftOrbicularis", "RightOrbicularis"), n),
                            fro4=resample_t(t, em("LeftFrontalis", "RightFrontalis"), n),
                            val4=resample_t(t, val, n) if np.isfinite(val).all() else np.full(n, np.nan),
                            aro4=resample_t(t, aro, n) if np.isfinite(aro).all() else np.full(n, np.nan),
                            fit=float(x["Faceplate/FitState"].mean())))
    dump(out, cfg.series / "avdos_series.pkl")
    return out


TRIAL_LOADERS = dict(case=case, mahnob=mahnob, amigos=amigos, popane=popane, deap=deap, wesad=wesad)
SERIES_LOADERS = dict(ceap=ceap, avdos=avdos)


def prepare(cfg, which=None):
    """run the loaders of the configured datasets; returns {ds: n_records}"""
    done = {}
    for ds in which or [d for d in list(TRIAL_LOADERS) + list(SERIES_LOADERS) if cfg.has(d)]:
        if ds in TRIAL_LOADERS:
            T = TRIAL_LOADERS[ds](cfg)
            dump(T, cfg.series / f"trials_{ds}.pkl")
        else:
            T = SERIES_LOADERS[ds](cfg)
        if ds == "deap":
            t = deap_titles(cfg)
            (cfg.series / "deap_titles.json").write_text(json.dumps(t))
        done[ds] = len(T)
        print(f"prepared {ds}: {len(T)} recordings", flush=True)
    return done
