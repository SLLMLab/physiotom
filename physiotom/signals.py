"""Signal processing shared by the dataset loaders. All series end on a 4-Hz grid.

Heart rate comes from R peaks (ECG) or pulse peaks (PPG); beats that are implausible (outside 35-180 bpm) or deviate by
more than 25% from an 11-beat running median are dropped, and grid points more than 3 s from an accepted beat are NaN.
"""
import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt

HZ = 4


def hr_grid(rp, grid):
    """R-peak times (s) -> HR (bpm) on ``grid``; NaN more than 3 s away from an accepted beat"""
    rr = np.diff(rp)
    hr, ht = 60 / rr, rp[1:] - rr / 2
    ok = (hr > 35) & (hr < 180)
    med = pd.Series(hr).rolling(11, center=True, min_periods=3).median().to_numpy()
    ok &= np.abs(hr - med) / med < 0.25
    if ok.sum() < 10:
        return np.full(len(grid), np.nan)
    h, t = hr[ok], ht[ok]
    out = np.interp(grid, t, h)
    i = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    out[np.minimum(np.abs(grid - t[i - 1]), np.abs(t[i] - grid)) > 3] = np.nan
    return out


def beats_from(ecg, fs):
    import neurokit2 as nk
    try:
        x = nk.ecg_clean(ecg, sampling_rate=fs)
        _, info = nk.ecg_peaks(x, sampling_rate=fs)
    except Exception:
        return None, None
    return x, np.asarray(info["ECG_R_Peaks"])


def best_lead(leads, fs):
    """pick the lead (or lead difference) whose R-R series is most physiological -> (clean, r_peaks, quality)"""
    best = (None, None, -1)
    for e in leads:
        x, r = beats_from(e, fs)
        if r is None or len(r) < 20:
            continue
        rr = np.diff(r) / fs
        q = np.mean((rr > 0.333) & (rr < 1.7)) - np.mean(np.abs(np.diff(rr)) > 0.3)
        if q > best[2]:
            best = (x, r, q)
    return best


def to4(x, fs, n):
    """block-average to 4 Hz (length n)"""
    x = np.asarray(x, float)
    k = fs / HZ
    idx = (np.arange(len(x)) / k).astype(int)
    s = np.bincount(idx, np.nan_to_num(x), minlength=n)[:n]
    c = np.bincount(idx, np.isfinite(x).astype(float), minlength=n)[:n]
    out = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    if len(out) < n:
        out = np.r_[out, np.full(n - len(out), np.nan)]
    return out


def ecg_hr(ecg, fs, n):
    leads = [np.nan_to_num(ecg - np.nanmean(ecg)), -np.nan_to_num(ecg - np.nanmean(ecg))]
    _, r, q = best_lead(leads, fs)
    if r is None or q < 0.7:
        return np.full(n, np.nan)
    return hr_grid(np.asarray(r / fs, float), np.arange(n) / HZ)


def ppg_hr_amp(ppg, fs, n):
    import neurokit2 as nk
    try:
        cl = nk.ppg_clean(ppg, sampling_rate=fs)
        pk = np.asarray(nk.ppg_findpeaks(cl, sampling_rate=fs)["PPG_Peaks"])
    except Exception:
        return np.full(n, np.nan), np.full(n, np.nan)
    if len(pk) < 10:
        return np.full(n, np.nan), np.full(n, np.nan)
    hr = hr_grid(np.asarray(pk / fs, float), np.arange(n) / HZ)
    w = int(0.75 * fs)
    s = pd.Series(cl)
    amp = (s.rolling(w, center=True, min_periods=2).max() - s.rolling(w, center=True, min_periods=2).min()).bfill().ffill()
    return hr, to4(amp.to_numpy(), fs, n)


def rsp_rate_amp(rsp, fs, n):
    import neurokit2 as nk
    x = resample_poly(np.nan_to_num(rsp), 50, int(fs)) if fs != 50 else np.nan_to_num(rsp)
    try:
        sig, _ = nk.rsp_process(x, sampling_rate=50)
        return to4(sig["RSP_Rate"].to_numpy(), 50, n), to4(sig["RSP_Amplitude"].to_numpy(), 50, n)
    except Exception:
        return np.full(n, np.nan), np.full(n, np.nan)


def emg_env(x, fs, n, lowpass=1):
    """log EMG envelope (20-450 Hz band-pass, rectified, low-pass) block-averaged to 4 Hz"""
    hi = min(450, fs / 2 - 5)
    y = np.abs(sosfiltfilt(butter(4, [20, hi], "bandpass", fs=fs, output="sos"), np.nan_to_num(x)))
    e = np.log(sosfiltfilt(butter(2, lowpass, "lowpass", fs=fs, output="sos"), y).clip(1e-9))
    return to4(e, fs, n)


def resample_t(t, v, n):
    """irregular samples (t in s from 0) -> n samples at 4 Hz, edges held"""
    t = np.asarray(t, float)
    v = np.asarray(v, float)
    g = np.arange(n) / HZ
    return np.interp(g, t, v, left=v[0], right=v[-1])
