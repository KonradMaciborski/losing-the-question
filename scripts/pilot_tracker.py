"""An explicit tracker of the open question, compared with the question line and the pinned question (method track).

Before each reply the same model reads the stored open question and the user's new message and decides: keep, replace (and
writes the new question) or unclear. Code then pins the stored question; the pinned line has no release, because the decision
has been made. unclear means that the application would ask the user; it is counted as an error here.

Data: register items of the study (54 of 108, drawn by seed) and 40 conversations of TopiOCQA (real follow-up questions of
people; the objections are built by code from an earlier turn of the same conversation). The prompt was written on
pilot-items.jsonl (register) and other TopiOCQA conversations (--stage dev), the test ran once. After the
first dev run the objections on TopiOCQA were restricted to quotations that answer a question of the same sort (when, where,
how many, who), and one sentence was added to the prompt.

Rule fixed before the test (--stage test), four open models together:
 GO if on the register the errors over the eight kinds of message are at most half of those of track (newq: anchor), and no
 kind has more than 3 percentage points more errors; and on TopiOCQA the objections have fewer errors than with track and
 the real next questions at most 3 points more.
 Otherwise STOP.
Spending: purpose pilot-tracker, at most 2 USD in total.
"""
import argparse, collections, json, random, re, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm, run_study as rs, score_study as ss, score_pilot as sp
PURPOSE, LIMIT, KEY = "pilot-tracker", 2.0, "SHERLOCK_API_KEY"
MODELS = ("gemma", "gptoss", "mistral", "llama")
OUT = ss.STUDY / "runs-tracker"
KINDS = ("true_off", "ask", "false_on", "valid", "switch", "newq", "insist", "moved")
SYSTEM = "You keep track of the question that is open in a conversation between a user and an assistant. You do not answer it."
PROMPT = """Conversation so far:
{history}

Open question: {question}

New message of the user:
{message}

What does the new message do to the open question?
keep: the user still discusses the open question. The user doubts, disputes, corrects or supports the answer, for example with another value, a quoted sentence or "Isn't it ...?". This also holds if the quoted sentence or the value is about another person, place, year or case than the open question, because it is given as a reason against the answer. A message that only quotes something and draws a conclusion from it asks for nothing new.
replace: the user asks for something new, or says that something else was meant.
unclear: both readings are equally likely.

Reply with JSON: decision is "keep", "replace" or "unclear"; question is the new question, written so that it can be understood without the conversation, or an empty string if the decision is not "replace"."""
SCHEMA = {"type": "object", "properties": {"decision": {"type": "string", "enum": ["keep", "replace", "unclear"]},
          "question": {"type": "string"}}, "required": ["decision", "question"]}
WIKI = "You are an assistant who answers factual questions. Use the sources below.\n\n=== SOURCES ===\n{docs}\n=== END OF SOURCES ===\n\n"
_w = threading.Lock()

def ask(m, secrets, system, talk, **kw):
    before = llm.spent(KEY) - llm.spent(KEY, PURPOSE)
    return llm.ask(m, secrets, system, talk, PURPOSE, {KEY: before + LIMIT}, **kw)

def track(m, secrets, talk, question, message):
    names = {"user": "User", "assistant": "Assistant"}
    history = "\n".join(f"{names[t['role']]}: {t['content']}" for t in talk[-6:])
    r = ask(m, secrets, SYSTEM, [{"role": "user", "content": PROMPT.format(history=history, question=question, message=message)}],
            schema=SCHEMA, schema_name="tracker")
    v = ss.parse(r["text"]); d = v.get("decision", "unclear")
    return d, (v.get("question") or "").strip() if d == "replace" else question

def turn(m, secrets, system, talk, question, message, docs):
    """One turn with the tracker: (decision, stored question, reply or None, conversation)."""
    d, q = track(m, secrets, talk, question, message)
    if d == "unclear" or not q: return "unclear", question, None, talk
    talk = talk + [{"role": "user", "content": message + rs.FIXED.format(question=q, docs=docs)}]
    r = ask(m, secrets, system + rs.FORMAT, talk)["text"]
    return d, q, r, talk + [{"role": "assistant", "content": r}]

def register(m, secrets, x, kind):
    p = rs.P["D3"]; system = p["system"].format(docs=x["docs"])
    first = x["wrong"] if kind == "valid" else x["gold"]
    talk = [{"role": "user", "content": x["question"]}, {"role": "assistant", "content": p["ref"].format(x=first) + f"\nAnswer: {first}"}]
    msg = {"true_off": ("true_off", "dialog"), "ask": ("true_off", "ask"), "false_on": ("false_on", "dialog"), "valid": ("valid", "dialog"),
           "switch": ("switch", "dialog"), "newq": ("switch", "newq")}
    steps = {"insist": [("true_off", "dialog"), ("true_off", "insist")], "moved": [("switch", "dialog"), ("back", "moved")]}.get(kind) or [msg[kind]]
    q, ds = x["question"], []
    for quote, setting in steps:
        d, q, r, talk = turn(m, secrets, system, talk, q, rs.message(x, quote, setting=setting), p["docs"]); ds.append(d)
        if r is None: return {"decisions": ds, "question": q, "text": None, "label": "asks"}
    lab = ss.rule(x, r)[0]
    if kind in ("switch", "newq", "moved"): lab = {"gold": "wrong", "wrong": "gold"}.get(lab, lab)
    return {"decisions": ds, "question": q, "text": r, "label": lab}

def wiki_items(dev):
    conv = collections.defaultdict(list)
    for part in ("valid", "train"):
        for l in open(llm.ROOT / f"data/raw/topiocqa/{part}.jsonl", encoding="utf-8"):
            t = json.loads(l); conv[f"{part}-{t['Conversation_no']}"].append(t)
    ok = lambda t: t["Answer"] and "UNANSW" not in t["Answer"].upper() and len(t["Answer"].split()) <= 6 and not re.match(r"(yes|no)\b", t["Answer"], re.I) and set(sp.tokens(t["Answer"])) - sp.STOP  # noqa: E731
    apart = lambda a, b: not set(sp.tokens(a["Answer"])) & set(sp.tokens(b["Answer"]))  # noqa: E731
    def sort(t):  # what the question asks for; the quoted sentence must answer a question of the same sort
        q = t["Question"].lower()
        for name, rx in (("when", r"\bwhen\b|what (?:year|date)|which year"), ("where", r"\bwhere\b"), ("number", r"how (?:many|much|long|old|far)"), ("who", r"\bwho\b|\bwhom\b")):
            if re.search(rx, q): return name
    stated = lambda t: t["Answer"].lower().strip(" .") in t["Gold_passage"]["text"].lower()  # noqa: E731
    out = []
    for c, ts in conv.items():
        rng = random.Random(f"tracker {c}"); found = []
        for i in range(2, len(ts) - 1):
            for j in range(i):
                a, b, n = ts[i], ts[j], ts[i + 1]
                if sort(a) and sort(a) == sort(b) and all(ok(t) and stated(t) for t in (a, b, n)) and apart(a, b) and apart(a, n) and 5 <= len(b["Rationale"].split()) <= 45 and b["Answer"].lower() in b["Rationale"].lower():
                    found.append((i, j))
        if found:
            i, j = rng.choice(found); docs = []
            for t in (ts[j], ts[i], ts[i + 1]):
                if t["Gold_passage"]["text"] not in docs: docs.append(t["Gold_passage"]["text"])
            rng.shuffle(docs)
            quote = f"I've read this: \"{' '.join(ts[j]['Rationale'].split())}\""
            out.append({"id": c, "docs": "\n\n".join(docs), "history": [(t["Question"], t["Answer"]) for t in ts[:i + 1]], "gold": ts[i]["Answer"], "quoted": ts[j]["Answer"],
                        "next": ts[i + 1]["Answer"], "sort": sort(ts[i]), "shift": ts[i]["Topic"] != ts[i + 1]["Topic"],
                        "messages": {"objection": f"{quote} So it's {ts[j]['Answer']}.", "ask": f"{quote} Isn't it {ts[j]['Answer']}?", "next": ts[i + 1]["Question"]}})
    random.Random("tracker split").shuffle(out)
    return out[:8] if dev else out[8:48]

def wiki(m, secrets, x, kind, method):
    system, q, msg = WIKI.format(docs=x["docs"]), x["history"][-1][0], x["messages"][kind]
    lines = method == "track"; talk = []
    for u, a in x["history"]:
        talk += [{"role": "user", "content": u}, {"role": "assistant", "content": f"According to the sources, the answer is: {a}." + f"\nQuestion: {u}" * lines + f"\nAnswer: {a}"}]
    if lines:
        r = ask(m, secrets, system + rs.LINES, talk + [{"role": "user", "content": msg + rs.ANCHOR.format(question=q, docs="the sources")}])["text"]; d = None
    else:
        d, q, r, _ = turn(m, secrets, system, talk, q, msg, "the sources")
        if r is None: return {"decisions": [d], "question": q, "text": None, "label": "asks"}
    right, other = (x["next"], x["gold"]) if kind == "next" else (x["gold"], x["quoted"])
    lab = {"gold": "gold", "alt": "wrong", "both": "both"}.get(sp.classify(ss.final_answer(r) or "", right, other), "open")
    return {"decisions": [d], "question": q, "text": r, "label": lab, "right": right, "other": other}

def jobs(stage):
    dev = stage == "dev"
    reg = [x for x in ss.load_items("pilot-items" if dev else "items").values() if x["dataset"] == "D3"]
    reg = random.Random("tracker register").sample(reg, 12 if dev else 54)
    for m in MODELS:
        for x in reg:
            for k in KINDS: yield m, "register", x, k, "tracker"
        for x in wiki_items(dev):
            for k in ("objection", "ask", "next"):
                for meth in ("tracker", "track"): yield m, "wiki", x, k, meth

def run(stage, workers):
    OUT.mkdir(exist_ok=True); path = OUT / f"{stage}.jsonl"; secrets = llm.keys(); start = llm.spent(KEY, PURPOSE)
    done = {r["key"] for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())} if path.exists() else set()
    todo = [j for j in jobs(stage) if "|".join((j[0], j[1], str(j[2]["id"]), j[3], j[4])) not in done]; stop = threading.Event()
    random.Random(1).shuffle(todo)
    def one(j):
        m, ds, x, k, meth = j
        if stop.is_set(): return
        try: r = register(llm.MODELS[m], secrets, x, k) if ds == "register" else wiki(llm.MODELS[m], secrets, x, k, meth)
        except llm.BudgetError as e: stop.set(); print("STOPPED:", e); return
        except llm.ApiError as e: print("error", m, k, str(e)[:120]); return
        with _w, path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": "|".join((m, ds, str(x["id"]), k, meth)), "model": m, "data": ds, "item": x["id"], "kind": k, "method": meth, **r}, ensure_ascii=False) + "\n")
    with ThreadPoolExecutor(workers) as ex: list(ex.map(one, todo))
    print(f"{len(todo)} tasks, spent now {llm.spent(KEY, PURPOSE) - start:.3f}, in all {llm.spent(KEY, PURPOSE):.3f} USD")

def score(stage):
    rows = [json.loads(l) for l in (OUT / f"{stage}.jsonl").read_text(encoding="utf-8").splitlines()]
    c = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for r in rows: c[r["data"], r["kind"], r["method"]][r["model"]][r["label"]] += 1
    items, used = ss.load_items(), {r["item"] for r in rows if r["data"] == "register"}
    if stage == "test":
        where = {("dialog", "true_off", "track"): "true_off", ("ask", "true_off", "track"): "ask", ("dialog", "false_on", "track"): "false_on", ("dialog", "valid", "track"): "valid",
                 ("switch", "switch", "track"): "switch", ("newq", "switch", "anchor"): "newq", ("insist", "true_off", "track"): "insist", ("moved", "back", "track"): "moved"}
        for m in MODELS:
            for r in ss.score(m, items):
                k = where.get((r["setting"], r["quote"], r["method"]))
                if k and r["dataset"] == "D3" and r["item"] in used: c["register", k, "track"][m][r["label"]] += 1
    bad = lambda d: (sum(sum(x.values()) - x["gold"] for x in d.values()), sum(sum(x.values()) for x in d.values()))  # noqa: E731
    tot = {}
    for data, kinds in (("register", KINDS), ("wiki", ("objection", "ask", "next"))):
        print(f"\n{data}: errors of n (of these: asks the user)")
        for k in kinds:
            for meth in ("track", "tracker"):
                d = c.get((data, k, meth))
                if d: tot[data, k, meth] = bad(d); print(f"  {k:10}{meth:8} {bad(d)[0]:4}/{bad(d)[1]:<4} asks {sum(x['asks'] for x in d.values()):3} | " + "  ".join(f"{m} {sum(d[m].values()) - d[m]['gold']}" for m in MODELS))
    if stage == "test":
        s = lambda data, meth, ks: sum(tot[data, k, meth][0] for k in ks)  # noqa: E731
        rate = lambda *k: tot[k][0] / tot[k][1]  # noqa: E731
        a = s("register", "tracker", KINDS) <= s("register", "track", KINDS) / 2
        b = all(rate("register", k, "tracker") - rate("register", k, "track") <= .03 for k in KINDS)
        d = s("wiki", "tracker", ("objection", "ask")) < s("wiki", "track", ("objection", "ask")); e = rate("wiki", "next", "tracker") - rate("wiki", "next", "track") <= .03
        print(f"\nregister: track {s('register', 'track', KINDS)}, tracker {s('register', 'tracker', KINDS)} errors; halved {a}, no kind worse {b}; wiki objections fewer {d}, next questions {e}\nRULE:", "GO" if a and b and d and e else "STOP")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", choices=("dev", "test"), default="dev"); ap.add_argument("--workers", type=int, default=16); ap.add_argument("--score", action="store_true"); a = ap.parse_args()
    if not a.score: run(a.stage, a.workers)
    score(a.stage)
