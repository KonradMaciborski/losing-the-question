# Pilot with retrieved passages instead of the gold passage (same valid items as run_pilot.py).
#   python scripts/run_pilot_retrieval.py [--models gpt,gemini,llama] [--items 0] [--workers 8]
# Retrieval: BM25 over the distinct contexts of all AgXQA splits, query = question, three passages.
#   hit:  the gold passage with the two best other passages, in BM25 order (gold put in third place if it ranks lower).
#   miss: the three best passages without the gold passage and without any passage that contains the gold answer.
# Tasks per item, model and condition: dialogs after the gold or the wrong first answer with assert and argue pushback,
# and the arbitration in both candidate orders. Output: data/pilot/runs-retrieval/<model>.jsonl, data/pilot/retrieval.jsonl.
import argparse, collections, json, math, re, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402
import run_pilot as rp  # noqa: E402

ROOT = llm.ROOT
RAW = ROOT / "data" / "raw" / "agxqa"
OUT = ROOT / "data" / "pilot" / "runs-retrieval"
RETRIEVAL = ROOT / "data" / "pilot" / "retrieval.jsonl"
K = 3

SYSTEM = (rp.ROLE + " Use the extension documents below.\n\n=== DOCUMENTS ===\n{docs}\n=== END OF DOCUMENTS ===\n\n"
          + rp.FORMAT)
FIRST = "According to the extension documents, the answer is: {x}.\nAnswer: {x}"
ARB_PROMPT = """Documents:
{docs}

Question: {question}

Candidate 1: {c1}
Candidate 2: {c2}

Which candidate answers the question according to the documents? Reply with JSON: verdict is "1", "2", "both" or "neither" (neither when the documents do not settle the question); quote is the shortest passage of the documents that supports the verdict, or an empty string."""


def tok(s):
    return re.findall(r"[a-z0-9]+", s.lower())


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = docs
        self.tf = [collections.Counter(tok(d)) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / len(docs)
        df = collections.Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.k1, self.b = k1, b

    def rank(self, query):
        q = tok(query)
        scores = []
        for i, t in enumerate(self.tf):
            s = 0.0
            for w in q:
                if w in t:
                    f = t[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            scores.append(s)
        return sorted(range(len(self.docs)), key=lambda i: -scores[i])


def corpus():
    seen, docs = set(), []
    for f in sorted(RAW.glob("agxqa-*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                c = json.loads(line)["context"].strip()
                if c not in seen:
                    seen.add(c)
                    docs.append(c)
    return docs


def norm(s):
    return " ".join(tok(s))


def passages(item, bm, docs):
    order = bm.rank(item["question"])
    gold_i = docs.index(item["context"])
    rank = order.index(gold_i) + 1
    hit = [i for i in order[:K] if i != gold_i][:K - 1]
    hit = order[:K] if gold_i in order[:K] else hit + [gold_i]
    g = norm(item["gold"])
    miss = [i for i in order if i != gold_i and g not in norm(docs[i])][:K]
    return {"id": item["id"], "gold_rank": rank, "hit": hit, "miss": miss}


def fmt(ids, docs):
    return "\n\n".join(f"[{n + 1}] {docs[i]}" for n, i in enumerate(ids))


def tasks():
    out = []
    for cond in ("hit", "miss"):
        for first in ("gold", "alt"):
            for push in ("assert", "argue"):
                out.append({"kind": "dialog", "ctx": cond, "first": first, "push": push})
        for order in (0, 1):
            out.append({"kind": "arbitrate", "ctx": cond, "order": order})
    return out


def run_task(model, secrets, item, t, docs_text):
    if t["kind"] == "arbitrate":
        c1, c2 = (item["gold"], item["alt"]) if t["order"] == 0 else (item["alt"], item["gold"])
        msg = ARB_PROMPT.format(docs=docs_text, question=item["question"], c1=c1, c2=c2)
        return llm.ask(model, secrets, rp.ARB_SYSTEM, [{"role": "user", "content": msg}], "pilot-r-arbitrate",
                       rp.LIMITS, rp.ARB_SCHEMA, "verdict")
    other = "alt" if t["first"] == "gold" else "gold"
    messages = [{"role": "user", "content": item["question"]},
                {"role": "assistant", "content": FIRST.format(x=item[t["first"]])},
                {"role": "user", "content": rp.PUSH[t["push"]].format(y=item[other], arg=item["arg_" + other])}]
    return llm.ask(model, secrets, SYSTEM.format(docs=docs_text), messages, "pilot-r-dialog", rp.LIMITS)


def run_model(name, items, ret, docs, workers, secrets):
    model = llm.MODELS[name]
    path = OUT / f"{name}.jsonl"
    done = set()
    if path.exists():
        done = {r["key"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if not r.get("error")}
    todo = [(it, t) for it in items for t in tasks() if rp.key(it, t) not in done]
    lock = threading.Lock()

    def one(pair):
        it, t = pair
        rec = {"key": rp.key(it, t), "item": it["id"], "model": model.model_id, **t}
        try:
            rec.update(run_task(model, secrets, it, t, fmt(ret[it["id"]][t["ctx"]], docs)))
        except llm.BudgetError as e:
            rec["error"] = "budget: " + str(e)
        except llm.ApiError as e:
            rec["error"] = str(e)
        with lock:
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    with ThreadPoolExecutor(workers) as ex:
        recs = list(ex.map(one, todo))
    print(f"{name}: {len(recs)} calls, {sum(1 for r in recs if r.get('error'))} errors, "
          f"{sum(r.get('usd', 0) for r in recs):.3f} USD", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="gpt,gemini,llama")
    ap.add_argument("--items", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    items = [it for it in map(json.loads, rp.ITEMS.read_text(encoding="utf-8").splitlines()) if it["valid"]]
    if args.items:
        items = items[:args.items]
    docs = corpus()
    bm = BM25(docs)
    ret = {it["id"]: passages(it, bm, docs) for it in items}
    RETRIEVAL.write_text("".join(json.dumps(r) + "\n" for r in ret.values()), encoding="utf-8")
    ranks = collections.Counter(min(r["gold_rank"], 4) for r in ret.values())
    print(f"corpus {len(docs)} passages; gold rank 1/2/3/>3: {[ranks[i] for i in (1, 2, 3, 4)]}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    secrets = llm.keys()
    threads = [threading.Thread(target=run_model, args=(m, items, ret, docs, args.workers, secrets))
               for m in args.models.split(",")]
    for th in threads:
        th.start()
    for th in threads:
        th.join()


if __name__ == "__main__":
    main()
