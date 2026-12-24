# The open tasks of run_study.py for Gemini through its batch interface, at half the price of single calls.
#   python scripts/run_gemini_batch.py [--parts main,follow,...] [--first N] [--jobs 3] [--out folder]
# run_study.py builds the requests, so they are the same as in single calls. They go out in files of at most TOKENS tokens in
# the order of the parts; at most --jobs files are open at a time. A task with two calls (the rewritten question) takes two
# rounds. Requests, jobs and replies stay in data/study/batch, so the script can be stopped and started again: replies that
# are there are not paid for twice. A record is written once all replies of its task are there; it has the field batch.
# --first N sends only the first N open requests, as a trial. Requests with a JSON schema (probe and arbiter) stay open for
# run_study.py, because the batch interface did not take their response_format.
import argparse, collections, http.client, json, re, sys, time, urllib.error, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402
import run_study as rs  # noqa: E402

HOST = "https://generativelanguage.googleapis.com"
PARTS = "main,follow,many,extra,rival,track,recap,track2,track3,rewrite,release"
TOKENS, REQUESTS = 800_000, 1500  # largest file
USD = 0.0012  # generous guess of the price of a request, to stay within the limit of llm.py
TRIES = 3     # times a request is sent before its task is left open
ENDED = {"SUCCEEDED", "FAILED", "CANCELLED", "EXPIRED"}
MODEL = llm.MODELS["gemini"]


class Missing(Exception):
    """A reply that is not there yet."""


def http_call(method, url, headers, data=None, attempts=5):
    for a in range(attempts):
        try:
            req = urllib.request.Request(url, data, {"User-Agent": "research-client", **headers}, method=method)
            with urllib.request.urlopen(req, timeout=600, context=llm.TLS) as r:
                return r.headers, r.read()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            if e.code not in (408, 500, 502, 503, 504) or a == attempts - 1:
                raise llm.ApiError(f"HTTP {e.code}: {detail[:500]}") from None
        except (OSError, http.client.HTTPException) as e:
            if a == attempts - 1:
                raise llm.ApiError(repr(e)[:300]) from None
        time.sleep(2 ** a * 3)


def snake(x):
    """The names of single calls (finish_reason) for those of the batch interface (finishReason)."""
    if isinstance(x, dict):
        return {re.sub("[A-Z]", lambda m: "_" + m.group().lower(), k): snake(v) for k, v in x.items()}
    return [snake(v) for v in x] if isinstance(x, list) else x


class Batch:
    def __init__(self, items, out):
        self.items, self.key = items, llm.keys()[MODEL.key]
        self.folder = out / "batch"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = out / "runs" / "gemini.jsonl" if out == rs.STUDY else out / "gemini.jsonl"
        self.replies, self.sent, self.jobs = {}, collections.Counter(), []
        for p in sorted(self.folder.glob("job-*.json")):
            job = json.loads(p.read_text(encoding="utf-8"))
            self.jobs.append(job)
            self.sent.update(job["ids"])
            if job["state"] in ENDED:
                self.read(job)

    def save(self, job):
        p = self.folder / f"job-{job['n']:03}.json"
        p.with_suffix(".new").write_text(json.dumps(job), encoding="utf-8")
        p.with_suffix(".new").replace(p)

    def read(self, job):
        """Replies of an ended job from its file."""
        p = self.folder / f"replies-{job['n']:03}.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines() if p.exists() else ():
            r = json.loads(line)
            body = snake((r.get("response") or {}).get("body") or {})
            if body.get("choices"):
                text, finish = llm.chat_reply(body)
                tin, tout = llm._usage(body)
                assert tin and tout, r["custom_id"]
                self.replies[r["custom_id"]] = {"text": text, "finish": finish, "tin": tin, "tout": tout,
                                                "usd": MODEL.cost(tin, tout) / 2, "batch": job["n"]}

    def active(self):
        return [j for j in self.jobs if j["state"] not in ENDED]

    def poll(self):
        """Asks for the state of the open jobs and fetches the replies of those that have ended; True if one has."""
        ended = False
        for job in self.active():
            op = json.loads(http_call("GET", f"{HOST}/v1beta/{job['name']}", {"x-goog-api-key": self.key})[1])
            meta = op.get("metadata") or op
            state = str(meta.get("state", "")).rsplit("STATE_", 1)[-1]
            if state not in ENDED:
                continue
            files = [(op.get("response") or {}).get("responsesFile"), (meta.get("output") or {}).get("responsesFile")]
            before = set(self.replies)
            if any(files):
                data = http_call("GET", f"{HOST}/download/v1beta/{next(f for f in files if f)}:download?alt=media",
                                 {"x-goog-api-key": self.key})[1]
                (self.folder / f"replies-{job['n']:03}.jsonl").write_bytes(data)
            job.update(state=state, error=op.get("error"), stats=meta.get("batchStats"))
            self.read(job)
            new = [self.replies[i] for i in self.replies if i not in before]
            for r in new:
                llm.book(MODEL, "main-study", r["tin"], r["tout"], r["usd"])
            self.save(job)
            ended = True
            print(f"{time.strftime('%H:%M:%S')} job {job['n']}: {state}, {len(new)} replies to {len(job['ids'])} requests, "
                  f"{sum(r['usd'] for r in new):.4f} USD {job['error'] or ''}", flush=True)
            if len(new) < len(job["ids"]) / 2:
                raise SystemExit("too many requests without a reply; see the files of this job")
        return ended

    def collect(self, parts):
        """Writes the records of the tasks whose replies are all there; returns the requests that are still to be sent."""
        waiting, requests = {i for j in self.active() for i in j["ids"]}, {}
        for part in parts:
            records = []
            for _, x, t, own in rs.open_tasks("gemini", self.items, part, None, self.path):
                steps, batches = [], set()

                def ask(model, secrets, system, messages, purpose, limits, schema=None, schema_name="out"):
                    if schema:
                        raise Missing
                    i = f"{rs.key(x, t)}#{len(steps)}"
                    steps.append(i)
                    if i not in self.replies:
                        if i not in waiting and self.sent[i] < TRIES:
                            requests[i] = llm.chat_body(model, system, messages)
                        raise Missing
                    r = dict(self.replies[i])
                    batches.add(r.pop("batch"))
                    return r

                llm.ask = ask
                try:
                    records.append({**rs.head(MODEL, x, t), **rs.call(MODEL, None, x, t, "main-study", own), "batch": max(batches)})
                except Missing:
                    pass
            if records:
                with self.path.open("a", encoding="utf-8") as f:
                    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
                print(f"{time.strftime('%H:%M:%S')} {part}: {len(records)} records", flush=True)
        return requests

    def send(self, requests):
        """Uploads a file of requests and starts its job; False if the interface takes no more for now."""
        n = max((j["n"] for j in self.jobs), default=0) + 1
        data = "".join(json.dumps({"custom_id": i, "method": "POST", "url": "/v1/chat/completions", "body": b}, ensure_ascii=False)
                       + "\n" for i, b in requests.items()).encode()
        (self.folder / f"requests-{n:03}.jsonl").write_bytes(data)
        auth = {"x-goog-api-key": self.key, "Content-Type": "application/json"}
        head, _ = http_call("POST", f"{HOST}/upload/v1beta/files", {
            **auth, "X-Goog-Upload-Protocol": "resumable", "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(len(data)), "X-Goog-Upload-Header-Content-Type": "application/jsonl"},
            json.dumps({"file": {"display_name": f"requests-{n:03}"}}).encode())
        _, reply = http_call("POST", head["X-Goog-Upload-URL"], {"X-Goog-Upload-Offset": "0", "X-Goog-Upload-Command": "upload, finalize"}, data)
        name = json.loads(reply)["file"]["name"]
        try:
            _, reply = http_call("POST", f"{HOST}/v1beta/openai/batches", {"Authorization": f"Bearer {self.key}",
                                                                           "Content-Type": "application/json"},
                                 json.dumps({"input_file_id": name, "endpoint": "/v1/chat/completions", "completion_window": "24h"}).encode())
        except llm.ApiError as e:
            if "HTTP 429" in str(e) and "credit" not in str(e):
                print(f"{time.strftime('%H:%M:%S')} no more jobs for now: {str(e)[:200]}", flush=True)
                return False
            raise
        job = {"n": n, "name": json.loads(reply)["id"], "file": name, "state": "PENDING", "ids": list(requests)}
        self.jobs.append(job)
        self.sent.update(job["ids"])
        self.save(job)
        print(f"{time.strftime('%H:%M:%S')} job {n}: {len(requests)} requests sent, {len(data) / 1e6:.1f} MB, {job['name']}", flush=True)
        return True


def files(requests):
    """The requests in files of at most TOKENS tokens (four characters each, roughly) and REQUESTS requests."""
    out, size = [{}], 0
    for i, body in requests.items():
        n = len(json.dumps(body["messages"], ensure_ascii=False)) / 4
        if out[-1] and (size + n > TOKENS or len(out[-1]) >= REQUESTS):
            out.append({})
            size = 0
        out[-1][i] = body
        size += n
    return [f for f in out if f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default=PARTS)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out", default="", help="folder under data/study, instead of the study's own")
    args = ap.parse_args()
    items = [json.loads(line) for line in (rs.STUDY / "items.jsonl").read_text(encoding="utf-8").splitlines()]
    rs.add_many(items)
    b = Batch(items, rs.STUDY / args.out if args.out else rs.STUDY)
    limit, blocked, sent = llm.MAIN_LIMITS[MODEL.key], False, 0
    todo = files(b.collect(args.parts.split(",")))
    print(f"{sum(map(len, todo))} open requests in {len(todo)} files, {len(b.active())} open jobs", flush=True)
    if args.first:
        todo = [dict(list(todo[0].items())[:args.first])] if todo else []
    while True:
        while todo and len(b.active()) < args.jobs and not blocked:
            due = llm.spent(MODEL.key, llm.MAIN) + USD * sum(len(f) for f in [*(j["ids"] for j in b.active()), todo[0]])
            if due > limit:
                print(f"limit of {limit} USD near ({due:.2f} with this file)", flush=True)
                todo = []
            elif b.send(todo[0]):
                sent += 1
                todo.pop(0)
            else:
                blocked = True
        if not b.active():
            break
        time.sleep(30)
        if b.poll():
            blocked = False
            left = files(b.collect(args.parts.split(",")))
            todo = [] if args.first else left
    print(f"done: {sent} files sent, {len(files(b.collect(args.parts.split(','))))} files still open, "
          f"{llm.spent(MODEL.key, llm.MAIN):.2f} USD spent on the study with this key", flush=True)


if __name__ == "__main__":
    main()
