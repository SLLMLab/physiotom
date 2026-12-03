"""physiotom command line.

  python -m physiotom prepare [--datasets ...]      raw datasets -> 4-Hz series            (CPU)
  python -m physiotom frames [--lowlevel]           stimulus videos -> 1-fps frames        (CPU, ffmpeg)
  python -m physiotom build [--tasks 1 2 3]         manifests + series -> built items      (CPU)
  python -m physiotom verify                        compare the build with the released checksums
  python -m physiotom run --task N --model M ...    query a model (OpenAI-compatible endpoint; GPU only to serve a
                                                    local model)
  python -m physiotom score --task N                metrics and tables                     (CPU)
  python -m physiotom cot [--fold k]                ToM chain-of-thought training data      (CPU; optional rewriting
                                                    through an endpoint)
  python -m physiotom show --task N [--n 1]         print example prompts (text part)
Global option: --config configs/paths.yaml
"""
import argparse
import sys

from .config import Config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="physiotom", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--datasets", nargs="*")
    p = sub.add_parser("frames")
    p.add_argument("--lowlevel", action="store_true", help="also 4-Hz loudness / motion (Task 3 loudness reference)")
    p = sub.add_parser("build")
    p.add_argument("--tasks", nargs="*", type=int, default=[1, 2, 3])
    sub.add_parser("verify")
    p = sub.add_parser("run")
    p.add_argument("--task", type=int, required=True, choices=[1, 2, 3])
    p.add_argument("--model", required=True, help="model name at the endpoint, or 'random'")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--api-key-env", default=None, help="name of the environment variable holding the API key")
    p.add_argument("--tag", default=None, help="output name (default: the model name)")
    p.add_argument("--vision", action="store_true", help="send images (frames; Task 1 plots)")
    p.add_argument("--thinking", default="off", choices=["off", "on"])
    p.add_argument("--no-template-kwargs", action="store_true", help="do not send chat_template_kwargs (e.g. Mistral, APIs)")
    p.add_argument("--no-schema", action="store_true", help="do not request json_schema structured output")
    p.add_argument("--extra-body", default="{}", help="JSON merged into the request body")
    p.add_argument("--protocol", default="reduced", choices=["reduced", "full"], help="Task 1 item set")
    p.add_argument("--levels", nargs="*", help="Task 1 levels (1a 1b 1c cf set)")
    p.add_argument("--conds", nargs="*", help="Task 2 conditions")
    p.add_argument("--sets", nargs="*", help="Task 2 / 3 sets (film vr)")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=0)
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--limit", type=int, default=0, help="only the first N calls (testing)")
    p.add_argument("--dry", action="store_true", help="count calls only")
    p = sub.add_parser("score")
    p.add_argument("--task", type=int, required=True, choices=[1, 2, 3])
    p.add_argument("--tags", nargs="*")
    p.add_argument("--protocol", default="reduced", choices=["reduced", "full"])
    p.add_argument("--boot", type=int, default=1000)
    p = sub.add_parser("cot")
    p.add_argument("--fold", default="all", help="test cell 0-7 (training rows share no person and no clip with it) or 'all'")
    p.add_argument("--settings", nargs="*", default=["A_all", "A_0", "B_all", "B_0"])
    p.add_argument("--include-report", action="store_true")
    p.add_argument("--rewrite-url", default=None)
    p.add_argument("--rewrite-model", default=None)
    p.add_argument("--rewrite-key-env", default=None)
    p.add_argument("--n-rewrite", type=int, default=3)
    p = sub.add_parser("show")
    p.add_argument("--task", type=int, required=True, choices=[1, 2, 3])
    p.add_argument("--n", type=int, default=1)
    a = ap.parse_args(argv)
    cfg = Config(a.config)

    if a.cmd == "prepare":
        from . import sources
        sources.prepare(cfg, a.datasets or None)
    elif a.cmd == "frames":
        from . import stimuli
        stimuli.extract(cfg, a.lowlevel)
    elif a.cmd == "build":
        from . import task1, task2, task3
        for t in a.tasks:
            {1: task1.build, 2: task2.build, 3: task3.build}[t](cfg)
    elif a.cmd == "verify":
        from . import manifest
        sys.exit(0 if manifest.verify(cfg) else 1)
    elif a.cmd == "run":
        from . import runner
        runner.main(cfg, a)
    elif a.cmd == "score":
        from . import scoring
        if a.task == 1:
            scoring.task1(cfg, a.tags, a.protocol, a.boot)
        else:
            {2: scoring.task2, 3: scoring.task3}[a.task](cfg, a.tags, boot=a.boot)
    elif a.cmd == "cot":
        from . import cot
        rw = cot.rewriter(a.rewrite_url, a.rewrite_model, a.rewrite_key_env) if a.rewrite_url else None
        cot.build(cfg, a.fold, tuple(a.settings), a.include_report, rewrite=rw, n_rewrite=a.n_rewrite)
    elif a.cmd == "show":
        show(cfg, a.task, a.n)


def show(cfg, task, n):
    from . import task1, task2, task3
    if task == 1:
        B = task1.load(cfg)
        for key, it, c in task1.jobs(B, False, task1.reduced_iids(cfg))[:: max(1, 3000 // n)][:n]:
            r = task1.prompt(B, it, c)
            print(f"===== {key}\n[system] {r['system']}\n" + "\n".join(x.get("text", "<image>") for x in r["content"]))
    elif task == 2:
        rows = task2.load(cfg)
        for t in rows[:: max(1, len(rows) // n)][:n]:
            m = task2.prompt(t, "A_ctx_phys_mem", False)
            print(f"===== row {t['i']} ({t['ds']})\n[system] {m[0]['content']}\n{m[1]['content'][-1]['text']}")
    else:
        items = task3.load(cfg)
        for r in items[:: max(1, len(items) // n)][:n]:
            m = task3.prompt(cfg, r, False)
            print(f"===== item {r['set']}:{r['id']} ({r['ds']})\n" + "".join(c["text"] for c in m[1]["content"]))


if __name__ == "__main__":
    main()
