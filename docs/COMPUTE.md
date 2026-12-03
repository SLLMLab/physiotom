# Compute and memory

Every step except serving a local model runs on a CPU. The measurements below come from **one CPU core** with a
**2 GB container memory limit**, running the full user path (`prepare` → `build` → `verify`). All 13,608 items of the seven datasets that
were rebuilt are identical to the release: Task 1 8,766, Task 2 4,042, Task 3 800. WESAD's 1,434 Task 1 items could not
be rebuilt on this machine:

| Dataset | `prepare` time | Peak memory per worker | Rebuilt items identical to the release |
|---|---|---|---|
| CEAP-360VR | 8 s | small | yes |
| AVDOS-VR | 14 s | ~1 GB (reads an 810 MB CSV) | yes |
| CASE | 126 s | < 1 GB | yes |
| MAHNOB-HCI | 580 s | < 1 GB | yes |
| AMIGOS | 1,095 s | < 1 GB | yes |
| POPANE | 651 s | < 1 GB | yes |
| DEAP | 309 s | ~0.45 GB (only the 9 channels used are read, one process per subject) | yes |
| WESAD | not run here | **> 1.3 GB**: each subject's `S<N>.pkl` (~1 GB) must be unpickled whole | not verified on this machine |

- `build`, `verify` and `score` take less than a minute each. `frames` extracted 924 AVDOS-VR frames in about 25 minutes on
  a shared core, byte-identical to the frames used for the paper.
- `workers` in the config multiplies the peak memory. With 2-4 GB of RAM, keep `workers: 1`. For WESAD, use a machine
  with at least 3 GB of free RAM.
- Model calls per model: Task 1 12,616 (vision) or 9,896 (text-only); Task 2 20,210; Task 3 800.
