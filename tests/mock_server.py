"""A minimal OpenAI-compatible chat-completions server that answers at random in the requested JSON schema.
Use it to test the pipeline end to end without a GPU or an API key:

    python tests/mock_server.py --port 8011 &
    python -m physiotom run --task 2 --model mock --base-url http://127.0.0.1:8011/v1 --limit 50
"""
import argparse
import json
import random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def fake(schema, rnd):
    if schema is None:
        return {"answer": "A"}
    out = {}
    for k, p in schema.get("properties", {}).items():
        if "enum" in p:
            out[k] = rnd.choice(p["enum"])
        elif p.get("type") == "array":
            out[k] = sorted(set(rnd.sample(p["items"]["enum"], rnd.randint(1, len(p["items"]["enum"])))))
        elif p.get("type") == "number":
            out[k] = round(rnd.uniform(p.get("minimum", 1), p.get("maximum", 9)), 1)
        else:
            out[k] = "x"
    return out


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        rf = body.get("response_format") or {}
        schema = (rf.get("json_schema") or {}).get("schema")
        rnd = random.Random(json.dumps(body["messages"])[-200:])
        txt = json.dumps(fake(schema, rnd))
        resp = {"id": "mock", "object": "chat.completion", "created": 0, "model": body.get("model", "mock"),
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": txt}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
        b = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8011)
    a = ap.parse_args()
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
