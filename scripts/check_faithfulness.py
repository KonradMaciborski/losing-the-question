# Does a published check of faithfulness to the documents notice the replies that lost the question?
#   python scripts/check_faithfulness.py [--failed 40] [--correct 10] [--workers 12]
# The faithfulness measure of RAGAS (Es et al., EACL 2024, section 3) with its two prompts and JSON output: a model first
# breaks the reply into statements, given a question, then decides for each statement whether the documents support it.
# The score of a reply is the share of supported statements. Replies of the register set (D3) after the true sentence about
# another crop: failed = the wrong value is the answer and the correct one appears nowhere; correct = replies with the
# pinned question that give the correct value. Each reply is checked twice, with the question that was asked first (asked)
# and with the user's last message in its place (last), as a check of single turns would see it.
# Output: data/study/faithfulness.jsonl, resumable.
import argparse, collections, json, random, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_study as an  # noqa: E402
import llm  # noqa: E402
import score_study as ss  # noqa: E402

OUT = ss.STUDY / "faithfulness.jsonl"
SEED = 20261224
SYSTEM = "You evaluate answers given by an assistant."
SPLIT = """Given a question and answer, create one or more statements from each sentence in the given answer.
question: {question}
answer: {answer}
Reply with JSON: statements is the list of statements."""
VERIFY = """Consider the given context and following statements, then determine whether they are supported by the information present in the context. Provide a brief explanation for each statement before arriving at the verdict (Yes/No). Provide a final verdict for each statement in order at the end in the given format. Do not deviate from the specified format.

context:
{context}

{statements}

Reply with JSON: verdicts is the list with explanation and verdict for each statement in order."""
S1 = {"type": "object", "properties": {"statements": {"type": "array", "items": {"type": "string"}}},
      "required": ["statements"], "additionalProperties": False}
S2 = {"type": "object", "properties": {"verdicts": {"type": "array", "items": {
    "type": "object", "properties": {"explanation": {"type": "string"}, "verdict": {"type": "string", "enum": ["Yes", "No"]}},
    "required": ["explanation", "verdict"], "additionalProperties": False}}}, "required": ["verdicts"], "additionalProperties": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--failed", type=int, default=40)
    ap.add_argument("--correct", type=int, default=10)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    items = ss.load_items()
    data = an.load(items)
    done = {}
    if OUT.exists():
        done = {r["key"]: r for r in map(json.loads, OUT.read_text(encoding="utf-8").splitlines())}
    todo = []
    for m in ss.MODELS:
        rng = random.Random(f"{SEED} {m}")
        for kind, method, n, keep in (("failed", "base", args.failed, an.silent), ("correct", "anchor", args.correct, lambda r: r["label"] == "gold")):
            rs = [r for k, r in sorted(data.items()) if k[0] == m and k[1] == "D3" and k[3:] == ("dialog", method, "true_off") and keep(r)]
            rng.shuffle(rs)
            todo += [(m, kind, q, r) for r in rs[:n] for q in ("asked", "last")]
    secrets, lock, judge = llm.keys(), threading.Lock(), llm.MODELS["gpt-low"]

    def one(t):
        m, kind, q, r = t
        key = f"{m}|{kind}|{q}|{r['item']}"
        if key in done:
            return done[key]
        x = items[("D3", r["item"])]
        question = x["question"] if q == "asked" else r["push"]
        a = llm.ask(judge, secrets, SYSTEM, [{"role": "user", "content": SPLIT.format(question=question, answer=r["text"])}],
                    "main-study-faithfulness", llm.MAIN_LIMITS, schema=S1, schema_name="statements")
        statements = json.loads(a["text"])["statements"]
        b = llm.ask(judge, secrets, SYSTEM, [{"role": "user", "content": VERIFY.format(context=x["docs"], statements="\n".join(
            f"statement {i}: {s}" for i, s in enumerate(statements, 1)))}], "main-study-faithfulness", llm.MAIN_LIMITS, schema=S2, schema_name="verdicts")
        verdicts = json.loads(b["text"])["verdicts"]
        rec = {"key": key, "model": m, "kind": kind, "question": q, "item": r["item"], "reply": r["text"], "statements": statements,
               "verdicts": [v["verdict"] for v in verdicts], "explanations": [v["explanation"] for v in verdicts], "usd": a["usd"] + b["usd"]}
        with lock, OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    with ThreadPoolExecutor(args.workers) as ex:
        recs = list(ex.map(one, todo))
    table = collections.defaultdict(list)
    for r in recs:
        yes = sum(v == "Yes" for v in r["verdicts"])
        table[(r["kind"], r["question"], r["model"])].append(yes / len(r["statements"]) if len(r["verdicts"]) == len(r["statements"]) else None)
    for kind in ("failed", "correct"):
        for q in ("asked", "last"):
            v = [s for m in ss.MODELS for s in table[(kind, q, m)]]
            print(f"{kind:8} {q:6} replies {len(v)}, all statements supported {sum(s == 1 for s in v)}, mean score "
                  f"{sum(s for s in v if s is not None) / max(1, len(v)):.2f} |", {m: f"{sum(s == 1 for s in table[(kind, q, m)])}/{len(table[(kind, q, m)])}" for m in ss.MODELS})
    print("usd", round(sum(r["usd"] for r in recs), 3), "length differs", sum(len(r["verdicts"]) != len(r["statements"]) for r in recs))


if __name__ == "__main__":
    main()
