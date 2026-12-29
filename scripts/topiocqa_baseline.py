# TopiOCQA without a remedy: the condition that Table 7 of the article does not have.
#   python scripts/topiocqa_baseline.py            check of the tasks, no model is called and nothing is spent
#   python scripts/topiocqa_baseline.py --run      480 replies of the four open models (needs SHERLOCK_API_KEY in .env), resumable
#   python scripts/topiocqa_baseline.py --score    table and paired comparisons, no model is called
# The same 40 conversations, documents, history, messages, models, settings and scoring as in pilot_tracker.py. The system prompt
# asks for the answer line only, as in the main condition of the study, and nothing is added to the user's message: no question
# line, no pinned question, no tracker. The history has the form of the tracker condition. Output: data/study/runs-tracker/baseline.jsonl.
# --limit is the most that all runs of this script together may spend (USD).
import argparse, collections, json, math, random, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm, pilot_tracker as pt, run_study as rs, score_pilot as sp, score_study as ss  # noqa: E402
PURPOSE, FILE, KINDS = "topiocqa-baseline", pt.OUT / "baseline.jsonl", ("objection", "ask", "next")
METHODS = (("base", "No remedy"), ("track", "Line and pinned question"), ("tracker", "Explicit tracker"))


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def prompt(x, kind):
    """(system prompt, conversation) of one task."""
    talk = []
    for u, a in x["history"]:
        talk += [{"role": "user", "content": u}, {"role": "assistant", "content": f"According to the sources, the answer is: {a}.\nAnswer: {a}"}]
    return pt.WIKI.format(docs=x["docs"]) + rs.FORMAT, talk + [{"role": "user", "content": x["messages"][kind]}]


def label(x, kind, reply):
    right, other = (x["next"], x["gold"]) if kind == "next" else (x["gold"], x["quoted"])
    return {"gold": "gold", "alt": "wrong", "both": "both"}.get(sp.classify(ss.final_answer(reply) or "", right, other), "open"), right, other


def tasks():
    items = pt.wiki_items(False)
    old = [r for r in read(pt.OUT / "test.jsonl") if r["data"] == "wiki"]
    assert len(items) == 40 and {x["id"] for x in items} == {r["item"] for r in old}, "not the 40 conversations of the test"
    by = {x["id"]: x for x in items}
    for r in old:  # the saved replies get the same labels and the same correct answers as here
        if r["text"] is not None: assert label(by[r["item"]], r["kind"], r["text"]) == (r["label"], r["right"], r["other"]), r["key"]
    return [(m, x, k) for m in pt.MODELS for x in items for k in KINDS]


def run(limit, workers):
    done, todo = {r["key"] for r in read(FILE)}, tasks()
    todo = [t for t in todo if f"{t[0]}|wiki|{t[1]['id']}|{t[2]}|base" not in done]
    random.Random(1).shuffle(todo); secrets, lock, stop = llm.keys(), threading.Lock(), threading.Event()
    cap = {pt.KEY: llm.spent(pt.KEY) - llm.spent(pt.KEY, PURPOSE) + limit}  # llm.ask compares the whole ledger of the key with this

    def one(t):
        m, x, kind = t
        if stop.is_set(): return
        system, talk = prompt(x, kind)
        try: reply = llm.ask(llm.MODELS[m], secrets, system, talk, PURPOSE, cap)["text"]
        except llm.BudgetError as e: stop.set(); print("STOPPED:", e); return
        except llm.ApiError as e: print("error", m, kind, str(e)[:120]); return
        lab, right, other = label(x, kind, reply)
        rec = {"key": f"{m}|wiki|{x['id']}|{kind}|base", "model": m, "data": "wiki", "item": x["id"], "kind": kind, "method": "base",
               "decisions": [None], "question": x["history"][-1][0], "text": reply, "label": lab, "right": right, "other": other}
        with lock, FILE.open("a", encoding="utf-8") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with ThreadPoolExecutor(workers) as ex: list(ex.map(one, todo))
    print(f"{len(todo)} tasks, spent in all {llm.spent(pt.KEY, PURPOSE):.3f} USD, saved {len(read(FILE))} of 480")


def score():
    rows = {(r["method"], r["kind"], r["model"], r["item"]): r["label"] for r in read(FILE) + [r for r in read(pt.OUT / "test.jsonl") if r["data"] == "wiki"]}
    n = collections.Counter(k[0] for k in rows)
    if n["base"] != 480: sys.exit(f"baseline incomplete: {n['base']} of 480 replies, run with --run first")
    for kind in (*KINDS, "objection+ask"):
        ks = kind.split("+"); print(f"\n{kind}")
        for meth, name in METHODS:
            v = [lab for k, lab in rows.items() if k[0] == meth and k[1] in ks]; good, bad = v.count("gold"), v.count("wrong")
            print(f"  {name:26} n {len(v)}  correct {good}  failures {bad}  other {len(v) - good - bad}")
        for meth, name in METHODS[1:]:  # paired by model, conversation and message; standard error over the 40 conversations
            for what, hit in (("failures", "wrong"), ("correct", "gold")):
                d, less, more = collections.defaultdict(list), 0, 0
                for (me, k, m, i), lab in rows.items():
                    if me == "base" and k in ks:
                        a, b = lab == hit, rows[(meth, k, m, i)] == hit; d[i].append(b - a); less += a > b; more += b > a
                size, g = sum(map(len, d.values())), len(d); mean = sum(map(sum, d.values())) / size
                se = math.sqrt(g / (g - 1) * sum(sum(x - mean for x in v) ** 2 for v in d.values())) / size
                print(f"    {name} minus no remedy, {what}: {100 * mean:+.1f} points (SE {100 * se:.1f}); only without {less}, only with {more}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--run", action="store_true"); ap.add_argument("--score", action="store_true")
    ap.add_argument("--limit", type=float, default=0.5); ap.add_argument("--workers", type=int, default=12); a = ap.parse_args()
    if a.run: run(a.limit, a.workers)
    if a.run or a.score: score()
    else:
        t = tasks(); system, talk = prompt(t[0][1], t[0][2])
        print(len(t), "tasks, saved labels reproduced; no model was called. Example:\n", system[-150:], "\n ...", talk[-2:], sep="")
