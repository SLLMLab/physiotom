"""Run a model on a task through any OpenAI-compatible chat-completions endpoint.

Local open models: serve them with vLLM (or SGLang, LM Studio, Ollama, ...) and point --base-url at the server. This is
the only step of the benchmark that needs a GPU. API models: --base-url https://api.openai.com/v1 (or OpenRouter, ...)
with the key in an environment variable (--api-key-env). ``--model random`` answers uniformly at random without any
server (a chance reference and a smoke test).

Protocol (paper): greedy (temperature 0), answer only (thinking disabled through chat_template_kwargs where the server
supports it), JSON constrained with a json_schema response_format when the endpoint supports it (else parsed from the
text). Unparsable answers are kept and scored as wrong, never dropped silently.
Output: <work>/runs/task{1,2,3}/<tag>.jsonl, one line per call; resumable (keys already answered are skipped).
"""
import asyncio
import json
import os
import random
import time

from . import task1 as T1
from . import task2 as T2
from . import task3 as T3


class Endpoint:
    def __init__(self, a):
        from openai import AsyncOpenAI
        key = os.environ.get(a.api_key_env, "") if a.api_key_env else ""
        self.c = AsyncOpenAI(base_url=a.base_url, api_key=key or "none", timeout=a.timeout, max_retries=3)
        self.a = a
        self.use_schema = not a.no_schema

    async def ask(self, messages, schema, max_tokens):
        a = self.a
        kw = dict(model=a.model, messages=messages, max_tokens=max_tokens, temperature=0)
        if self.use_schema:
            kw["response_format"] = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}
        extra = dict(a.extra_body)
        if a.thinking == "off" and not a.no_template_kwargs:
            extra["chat_template_kwargs"] = {"enable_thinking": False}
        t0 = time.time()
        try:
            r = await self.c.chat.completions.create(**kw, extra_body=extra or None)
        except Exception as e:
            msg = str(e)
            if self.use_schema and any(s in msg.lower() for s in ("response_format", "json_schema", "structured")):
                self.use_schema = False                         # endpoint without structured outputs: parse the text
                return await self.ask(messages, schema, max_tokens)
            return dict(error=msg[:500], latency=time.time() - t0)
        ch = r.choices[0]
        out = dict(text=ch.message.content, finish=ch.finish_reason, latency=round(time.time() - t0, 3), schema=self.use_schema)
        u = getattr(r, "usage", None)
        if u:
            out["usage"] = dict(prompt=u.prompt_tokens, completion=u.completion_tokens)
        return out


class RandomModel:
    """uniform random answers (no server); seeded per call key"""
    async def ask_random(self, key, task, item, cond):
        rnd = random.Random(key)
        if task == 1:
            letters = "ABCDEFGHIJ"[:len(item["options"])]
            if cond["level"] == "set":
                return dict(text=json.dumps({"answer": sorted(rnd.sample(letters, rnd.randint(1, len(letters))))}))
            return dict(text=json.dumps({"answer": rnd.choice(letters)}))
        o = {"valence": rnd.uniform(1, 9), "arousal": rnd.uniform(1, 9)}
        if task == 3:
            o["excerpt"] = rnd.choice("ABCD")
        if (task == 2 and item["share"] is not None) or (task == 3 and item["emo"] is not None):
            o["emotion"] = rnd.choice(T2.EMO)
        return dict(text=json.dumps(o))


def build_jobs(cfg, a):
    """-> list of (key, item, cond, messages_fn, schema, max_tokens, record_extra_fn, parse_fn)"""
    if a.task == 1:
        B = T1.load(cfg)
        red = T1.reduced_iids(cfg) if a.protocol == "reduced" else None
        J = T1.jobs(B, a.vision, red, levels=a.levels, reasoning=a.thinking)
        out = []
        for key, it, c in J:
            def mk(it=it, c=c):
                r = T1.prompt(B, it, c)
                return T1.messages(r), r
            setq = c["level"] == "set"
            out.append((key, it, c, mk, None, a.max_tokens or (1024 if a.thinking == "off" else 8192), setq))
        return out
    if a.task == 2:
        rows = T2.load(cfg)
        sets = a.sets or ("film", "vr")
        return [(key, t, c, (lambda t=t, c=c: (T2.prompt(t, c, a.vision), None)), T2.schema(t),
                 a.max_tokens or (80 if a.thinking == "off" else 8192), None) for key, t, c in T2.jobs(rows, a.conds, sets)]
    items = T3.load(cfg)
    if a.sets:
        items = [r for r in items if r["set"] in a.sets]
    return [(key, r, None, (lambda r=r: (T3.prompt(cfg, r, a.vision), None)), T3.schema(r),
             a.max_tokens or (80 if a.thinking == "off" else 8192), None) for key, r, _ in T3.jobs(items)]


async def run(cfg, a):
    out_dir = cfg.runs / f"task{a.task}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = a.tag or a.model.replace("/", "__")
    path = out_dir / f"{tag}.jsonl"
    done = set()
    if path.exists():
        for line in open(path):
            r = json.loads(line)
            if "error" not in r:
                done.add(r["key"])
    jobs = [j for j in build_jobs(cfg, a) if j[0] not in done]
    if a.limit:
        jobs = jobs[:a.limit]
    print(f"task {a.task}: {len(jobs)} calls to make ({len(done)} already done) -> {path}", flush=True)
    if a.dry:
        return path
    ep = RandomModel() if a.model == "random" else Endpoint(a)
    sem = asyncio.Semaphore(a.concurrency)
    f = open(path, "a")
    n = [0]

    async def one(key, item, cond, mk, schema, max_tokens, setq):
        async with sem:
            msgs, r1 = mk()
            if a.task == 1:
                schema = T1.schema(r1["letters"], setq)
            if a.model == "random":
                res = await ep.ask_random(key, a.task, item, cond)
            else:
                res = await ep.ask(msgs, schema, max_tokens)
            rec = dict(key=key, model=a.model, **res)
            if a.task == 1:
                rec.update(iid=item["iid"], ds=item.get("ds"), task=item["task"], **cond, perm=r1["perm"],
                           flip=r1.get("flip", False), pred=T1.parse(res.get("text"), r1["letters"], setq))
            elif a.task == 2:
                rec.update(i=item["i"], cond=cond, out=T2.parse(res.get("text"), item))
            else:
                rec.update(id=item["id"], set=item["set"], out=T3.parse(res.get("text"), item))
            f.write(json.dumps(rec) + "\n")
            n[0] += 1
            if n[0] % 200 == 0:
                f.flush()
                print(f"  {n[0]}/{len(jobs)}", flush=True)

    await asyncio.gather(*[one(*j) for j in jobs])
    f.close()
    return path


def main(cfg, a):
    a.extra_body = json.loads(a.extra_body) if isinstance(a.extra_body, str) else (a.extra_body or {})
    return asyncio.run(run(cfg, a))
