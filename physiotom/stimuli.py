"""Stimulus frames: video -> 1 frame per second (height 224) in ``<work>/frames/<ds>_<clip>/0001.jpg ...``.

Which videos are needed
  MAHNOB-HCI  the dataset's MediaFiles/*.avi (20 clips; also used for the 4 AMIGOS clips shared with MAHNOB-HCI)
  CASE        6 of the 8 stimuli can be reconstructed from public uploads (see docs/DATASETS.md); put either the cut
              clips (<videos.case>/clips/<name>.mp4) or the full source uploads (<videos.case>/<name>.mp4, cut here)
  CEAP-360VR  the dataset's 360-degree videos (V1-...mp4 ...); the 1-min excerpts are cut at the documented offsets
  AVDOS-VR    the 30 videos used in VR (<videos.avdos>/01.mp4 ...)
DEAP and AMIGOS-only clips are given by title, POPANE and WESAD have no context in Task 2 / 3.
Optional low-level features (4 Hz: motion, luminance, cuts, audio loudness) feed the Task 3 loudness reference.
"""
import pickle
import shutil
import subprocess

import numpy as np

HZ = 4
CASE_WINDOWS = {"amusing-1": [(8, 185)], "amusing-2": [(0, 172)], "boring-1": [(0, 118)], "boring-2": [(1145, 1305)],
                "relaxed-1": [(0, 145)], "scary-2": [(62, 206)]}          # seconds in the public uploads (videos.xlsx)
CASE_DURATION = {"amusing-1": 185.6, "amusing-2": 172.0, "boring-1": 118.7, "boring-2": 160.1, "relaxed-1": 145.1,
                 "scary-2": 143.75}
CEAP_OFFSET = dict(zip([f"V{i}" for i in range(9)], [7, 0, 10, 65, 3, 0, 0, 127, 41]))
AVDOS_IDS = ["3", "4", "5", "6", "10", "12", "13", "18", "19", "20", "21", "22", "23", "25", "29", "31", "33", "37", "38", "39",
             "41", "42", "46", "48", "49", "51", "55", "56", "57", "58"]


def ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        exe = shutil.which("ffmpeg")
        if exe is None:
            raise SystemExit("ffmpeg not found: install ffmpeg or `pip install imageio-ffmpeg`")
        return exe


def run(args):
    subprocess.run([ffmpeg(), "-loglevel", "error", "-y", *args], check=True)


def clips(cfg):
    """(ds, clip) -> video path, for the stimuli whose videos are configured"""
    out = {}
    if cfg.has("mahnob"):
        for p in sorted((cfg.raw("mahnob") / "MediaFiles").glob("*.avi")):
            out[("mahnob", p.stem)] = p
    if "case" in cfg.videos:
        V = cfg.videos["case"]
        for name in CASE_WINDOWS:
            cut = next((p for p in (V / "clips" / f"{name}.mp4", V / "clips" / f"{name}_approx.mp4") if p.exists()), None)
            src = next(iter(sorted(V.glob(f"{name}.*"))), None)
            if cut is None and src is not None:
                (V / "clips").mkdir(exist_ok=True)
                cut = V / "clips" / f"{name}.mp4"
                run(["-ss", str(CASE_WINDOWS[name][0][0]), "-i", str(src), "-t", f"{CASE_DURATION[name]:.3f}",
                     "-c:v", "libx264", "-c:a", "aac", str(cut)])
            if cut is not None:
                out[("case", name)] = cut
    if "ceap" in cfg.videos:
        V = cfg.videos["ceap"]
        for v in [f"V{i}" for i in range(1, 9)]:
            src = next(iter(sorted(V.glob(f"{v}-*.mp4"))), None)
            if src is None:
                continue
            dst = V / "clips" / f"{v}.mp4"
            if not dst.exists():
                dst.parent.mkdir(exist_ok=True)
                run(["-ss", str(CEAP_OFFSET[v]), "-i", str(src), "-t", "60", "-vf", "scale=1920:-2", "-an", "-c:v", "libx264",
                     "-crf", "23", str(dst)])
            out[("ceap", v)] = dst
    if "avdos" in cfg.videos:
        V = cfg.videos["avdos"]
        for v in AVDOS_IDS:
            p = V / f"{int(v):02d}.mp4"
            if p.exists():
                out[("avdos", v)] = p
    return out


def video_feats(path):
    """4-Hz motion energy, luminance, scene cuts, audio loudness (log RMS; 0 without an audio track)"""
    w, h = 64, 36
    raw = subprocess.run([ffmpeg(), "-loglevel", "error", "-i", str(path), "-vf", f"fps={HZ},scale={w}:{h},format=gray",
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(float)
    d = np.r_[0, np.abs(np.diff(fr, axis=0)).mean((1, 2))]
    cut = (d > np.median(d) + 4 * (np.percentile(d, 75) - np.percentile(d, 25) + 1e-9)).astype(float)
    n = len(fr)
    a = subprocess.run([ffmpeg(), "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"],
                       capture_output=True).stdout
    au = np.frombuffer(a, np.int16).astype(float)
    step = 16000 // HZ
    rms = np.array([np.sqrt(np.mean(au[i * step:(i + 1) * step] ** 2) + 1) for i in range(n)]) if len(au) else np.ones(n)
    loud = np.log(rms) if len(au) else np.zeros(n)
    return dict(motion=d, lum=fr.mean((1, 2)), cut=cut, loud=loud, onset=np.clip(np.r_[0, np.diff(loud)], 0, None),
                noaudio=not len(au))


def extract(cfg, lowlevel=False):
    C = clips(cfg)
    F = {}
    for key, p in C.items():
        fd = cfg.frames / f"{key[0]}_{key[1]}"
        fd.mkdir(parents=True, exist_ok=True)
        if not any(fd.glob("*.jpg")):
            run(["-i", str(p), "-vf", "fps=1,scale=-2:224", str(fd / "%04d.jpg")])
        if lowlevel:
            F[key] = video_feats(p)
        print(f"frames {key[0]}_{key[1]}: {len(list(fd.glob('*.jpg')))}", flush=True)
    if lowlevel:
        pickle.dump(F, open(cfg.series / "lowlevel.pkl", "wb"))
    return C
