# PhysioToM

**Can multimodal LLMs empathize with *you*?** PhysioToM is a benchmark of physiology-grounded empathic accuracy. A model must
understand one particular person from what that person saw and from their contact physiological signals (heart rate, skin
conductance, respiration, skin temperature, facial EMG, blood pressure). Every answer is scored against **that person's own
report**, never against a crowd label.

> `PhysioToM` is a working name. The paper that describes the benchmark is under review.

| Task | What the model does | Items | Ground truth |
|---|---|---|---|
| 1 Reading the body | Reads 30-s windows of one person's physiology, with no context: perception (1a), knowledge (1b), inference (1c / 1d), counterfactual edits, set answers | 10,200 | Signal processing, meta-analysis, the person's report |
| 2 Empathic inference (forward) | Judges how this person felt about a clip: valence, arousal and emotion. Tracks A (known stimulus) and B (new stimulus), each at k = 0 / all (no history / the person's other reports) | 2,676 film rows (1,396 test, 1,280 DEAP development) + 1,366 VR rows | The person's self-report |
| 3 Elicitor attribution (reverse) | Picks which of 4 video excerpts caused this person's 16-s bodily response (Q1), and says how the person felt (Q2) | 800 (750 report items) | Synchronised recording; the person's ratings |

The items come from eight public datasets: MAHNOB-HCI, CASE, AMIGOS, DEAP, POPANE, WESAD, CEAP-360VR and AVDOS-VR. Only
**contact** physiological signals are used. EEG, eye gaze, head movement, face video and accelerometers are never read.

## What this repository contains, and what it does not

The datasets are licensed for research use and may not be redistributed. This repository therefore ships **no signal,
no label and no video**. It contains:

- `manifests/`: item definitions only. Each item gives a dataset, a subject ID, a stimulus ID, a window start, the answer
  options and design fields. `checksums.json` holds a SHA-256 of every item's prompt and of each dataset's answers, so you can
  confirm your rebuild. A single hash per dataset cannot be turned back into labels.
- `physiotom/`: code that turns **your own licensed copies** of the datasets into the benchmark. The same code queries
  models, scores them and builds the ToM chain-of-thought training data.

Everything the code writes (`work_dir`) is derived from the licensed datasets. Keep it private.

## Hardware: a CPU is enough, except for serving a local model

| Step | Needs | Time on one CPU core (measured) |
|---|---|---|
| `prepare`: raw datasets → 4-Hz signals | CPU; 1 GB RAM per worker (WESAD: 3 GB) | 8 s – 18 min per dataset, see `docs/COMPUTE.md` |
| `frames`: stimulus videos → frames (ffmpeg) | CPU | minutes |
| `build` + `verify`: items, readings, labels, checksum check | CPU | < 1 min |
| `run`: query a model | **GPU only to serve an open model locally** (vLLM, SGLang, ...); an API model or `--model random` needs none | depends on the model |
| `score`: metrics, bootstrap CIs | CPU | < 1 min |
| `cot`: ToM chain-of-thought data | CPU (optional rewriting through any endpoint) | < 1 min |

Calls per model: Task 1 headline protocol 12,616 (vision) / 9,896 (text-only); Task 2 20,210 (5 conditions × 4,042 rows);
Task 3 800.

## Install

```bash
git clone <this repository> physiotom && cd physiotom
python -m venv .venv && . .venv/bin/activate
pip install -e .            # numpy, scipy, pandas, neurokit2, mne, openai, pillow, matplotlib, pyyaml, openpyxl, imageio-ffmpeg
```

## Quick start

1. Obtain the datasets from their owners (see [docs/DATASETS.md](docs/DATASETS.md) for links, the folder layout each
   loader expects, and the stimulus videos).
2. Copy and edit the paths:

   ```bash
   cp configs/paths.example.yaml configs/paths.yaml
   ```

3. Build and verify on a CPU:

   ```bash
   python -m physiotom prepare          # every configured dataset
   python -m physiotom frames           # MAHNOB-HCI, CASE, CEAP-360VR, AVDOS-VR stimulus frames
   python -m physiotom build            # Tasks 1, 2, 3
   python -m physiotom verify           # compare with manifests/checksums.json
   ```

   A missing dataset only removes its items. `verify` reports exactly which items were built.

4. Evaluate a model. Serve an open model with vLLM on a GPU machine:

   ```bash
   vllm serve Qwen/Qwen3-VL-8B-Instruct --port 8000 --max-model-len 32768
   python -m physiotom run --task 1 --model Qwen/Qwen3-VL-8B-Instruct --vision
   python -m physiotom run --task 2 --model Qwen/Qwen3-VL-8B-Instruct --vision
   python -m physiotom run --task 3 --model Qwen/Qwen3-VL-8B-Instruct --vision
   python -m physiotom score --task 2
   ```

   For an API model, use `--base-url https://api.openai.com/v1 --api-key-env OPENAI_API_KEY --no-template-kwargs`.
   OpenRouter and other compatible providers work the same way.

5. Optionally, check the whole pipeline without a GPU or a key:

   ```bash
   python tests/mock_server.py --port 8011 &
   python -m physiotom run --task 2 --model mock --base-url http://127.0.0.1:8011/v1 --limit 50
   python -m physiotom run --task 3 --model random      # chance reference, no server
   ```

## Protocol

- **Decoding.** Greedy (temperature 0), answer only, with thinking disabled (`chat_template_kwargs`; use
  `--thinking on` to study reasoning modes). The answer is a JSON object constrained by a `json_schema` response format
  when the endpoint supports one; otherwise it is parsed from the text. Unparsable answers count as wrong. Runs are
  resumable.
- **Task 1 headline protocol (`--protocol reduced`, the default).** The 14-condition grid (level × format × signal set ×
  usual level shown) is run on up to 20 items per question type × dataset × edit, in both option orders. These are the
  item IDs every model in the paper answered (`manifests/task1_protocol.json`). `--protocol full` runs all 10,200 items.
- **Task 2 conditions.**
  - `B_ctx`: context only.
  - `B_ctx_phys`: context plus the person's physiology reading (Track B, k = 0).
  - `B_ctx_phys_mem`: adds the person's reports on their other clips (Track B, k = all).
  - `A_ctx_phys` and `A_ctx_phys_mem`: Track A, which adds the other viewers' mean report of this clip.
- **Self-report contract.** Other viewers' reports enter only as Track A input and as the diagnostic norm; they are never a
  target.
- **Inputs are individual only.** No other person's physiology enters any input. The crowd-response template of Task 3 is
  reported as a reference that breaks this rule, not as a system.

## Metrics (`python -m physiotom score --task N`)

- **Task 1.** Macro accuracy over question types, with a 95 % item-bootstrap CI. Also reported: counterfactual
  p(edit chosen), and set coverage and set size.
- **Task 2.** Accuracy against the person's report: valence and arousal binary at 5; emotion is an exact match on
  MAHNOB-HCI and any ticked emotion on AMIGOS. Empathic-accuracy diagnostics against the typical-viewer norm n:
  - accuracy on the **disagreement subset**, where person and norm fall on different sides of 5, so the norm scores 0;
  - **meaningful disagreement**: disagreement rows where both person and norm are at least 1 point from the midpoint;
  - **false departures (FD)**: the prediction leaves the norm's class and is wrong;
  - **individual (distinctive) accuracy** r = corr(ŷ − n, y − n);
  - MAHNOB-HCI balanced accuracy.

  Row groups are film test (1,396), report rows (729), development rows (136), DEAP (development) and VR (1,366). CIs come
  from a bootstrap over clips.
- **Task 3.** Q1 accuracy (chance 0.25) and Q2 valence, arousal and emotion accuracy on the 750 report items, by dataset,
  with clip-bootstrap CIs. References: loudness alignment (`physiotom frames --lowlevel`), crowd-response template
  (reference only), and majority class.

Rebuilding the items and re-scoring the paper's own model outputs with this code reproduces the paper's tables exactly
(`docs/REPRODUCTION.md`).

## ToM chain-of-thought data (`python -m physiotom cot`)

Training data for empathic inference with four tagged steps. Each intermediate mental state has a verifiable target, so
no model or human annotation is needed.

| Step | Content | Target |
|---|---|---|
| `<situation>` | How would a typical viewer feel? Valence and arousal plus candidate emotions | The other viewers' mean report |
| `<body>` | Is this person's bodily arousal higher than, the same as, or lower than **their own** usual level? | The signal-processing direction |
| `<person>` | Did this person feel more, equally or less pleasant / aroused than a typical viewer, given their rating habit and today's body? | sign(y − n); "same" when \|y − n\| < 1 |
| `<answer>` | The calibrated JSON answer | The person's report |

Every chain is re-parsed and checked with the same rules a consistency reward would use.

- `--fold k` writes the training file for test cell k: no shared person and no shared clip. Report rows and VR rows are
  never included unless asked.
- `--rewrite-url/--rewrite-model` paraphrase each chain through any OpenAI-compatible endpoint and keep only variants
  whose parsed states still match their targets.
- The output is ms-swift / LLaMA-Factory-style JSONL (`messages`, `images`), plus a `targets` field for process rewards.

## Citation

```bibtex
@article{physiotom2027,
  title  = {Can Multimodal LLMs Empathize with You? A Self-Report-Anchored Benchmark of Physiology-Grounded Empathic Accuracy},
  author = {Anonymous},
  year   = {2027},
  note   = {under review}
}
```

Please also cite the eight source datasets (see `docs/DATASETS.md`).

## License

The code is released under the MIT License (`LICENSE`). The manifests are released under CC BY 4.0. The source datasets
keep their own licenses and terms, and you must accept them before you build the benchmark.
