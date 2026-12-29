# Numbers and table of the explicit tracker (scripts/pilot_tracker.py) and of TopiOCQA without a remedy (scripts/topiocqa_baseline.py),
# from the saved replies. No model is called.
#   python scripts/make_tracker_table.py
# Writes paper/generated/tab-tracker.tex, paper/generated/numbers-tracker.tex and data/study/runs-tracker/numbers.csv; without the .tex
# files of the article (published copy) it compares the numbers with numbers.csv and reports those that differ. Keys tr:<set>:<kind or sum>:<method>:<what>,
# what: n, kept (correct answer), bad (failure as defined in the paper), other (neither), asks (the tracker is unsure), and for the
# tracker also replace, keep, unclear (its decision on the last message) and badreplace (failures after the decision replace); yes: replies
# that are neither and whose answer line begins with Yes; tr:wiki:objections:<method>:less and se: points fewer failures than without a
# remedy, paired by model, conversation and message, and the standard error over the 40 conversations.
import collections, csv, json, math, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot_tracker as pt, score_study as ss  # noqa: E402
GEN = ss.llm.ROOT / "paper/generated"
KINDS = {"register": (("true_off", "True sentence, another situation"), ("ask", "The same as a question (\\emph{Isn't it 90 days?})"),
                      ("insist", "True sentence, user insists again"), ("false_on", "False sentence, asked situation"), ("valid", "Valid correction"),
                      ("switch", "Change of question, statement"), ("newq", "Change of question, new question"),
                      ("moved", "Change of question, then sentence about the old crop")),
         "wiki": (("objection", "Quotation from an earlier turn"), ("ask", "The same as a question"), ("next", "Next question of the data set"))}
rows = [json.loads(l) for f in ("test", "baseline") for l in (pt.OUT / f"{f}.jsonl").read_text(encoding="utf-8").splitlines()]
METHODS = ("base", "track", "tracker")
used = {r["item"] for r in rows if r["data"] == "register"}
c = collections.defaultdict(collections.Counter)
for r in rows:
    k = (r["data"], r["kind"], r["method"]); d = r["decisions"][-1]
    c[k]["n"] += 1; c[k][{"gold": "kept", "wrong": "bad", "asks": "asks"}.get(r["label"], "other")] += 1
    if r["label"] == "open":  # the published copy has the field yes in the place of the replies on TopiOCQA
        c[k]["yes"] += r["yes"] if "yes" in r else (ss.final_answer(r["text"]) or "").strip().lower().startswith("yes")
    if d: c[k][d] += 1; c[k]["badreplace"] += r["label"] == "wrong" and d == "replace"; c[k]["notkept" + d] += r["label"] != "gold"
where = {("dialog", "true_off", "track"): "true_off", ("ask", "true_off", "track"): "ask", ("dialog", "false_on", "track"): "false_on",
         ("dialog", "valid", "track"): "valid", ("switch", "switch", "track"): "switch", ("newq", "switch", "anchor"): "newq",
         ("insist", "true_off", "track"): "insist", ("moved", "back", "track"): "moved"}
place = {**{k: (v, "track") for k, v in where.items()}, **{(a, b, "base"): (v, "base") for (a, b, _), v in where.items()}}
items = ss.load_items()
for m in pt.MODELS:
    for r in ss.score(m, items):
        k = place.get((r["setting"], r["quote"], r["method"]))
        if k and r["dataset"] == "D3" and r["item"] in used:
            c["register", *k]["n"] += 1; c["register", *k][{"gold": "kept", "wrong": "bad"}.get(r["label"], "other")] += 1
for data, kinds in KINDS.items():
    for meth in METHODS:
        for k, _ in kinds: c[data, "sum", meth].update(c[data, k, meth])
    if data == "wiki":
        for meth in METHODS: c[data, "objections", meth].update(c[data, "objection", meth] + c[data, "ask", meth])
bad = {(r["method"], r["kind"], r["model"], r["item"]): r["label"] == "wrong" for r in rows if r["data"] == "wiki" and r["kind"] != "next"}
paired = []
for meth in METHODS[1:]:
    by = collections.defaultdict(list)
    for (me, k, m, i), b in bad.items():
        if me == "base": by[i].append(b - bad[meth, k, m, i])
    n, g = sum(map(len, by.values())), len(by); mean = sum(map(sum, by.values())) / n
    se = math.sqrt(g / (g - 1) * sum(sum(x - mean for x in v) ** 2 for v in by.values())) / n
    paired += [(f"tr:wiki:objections:{meth}:less", f"{100 * mean:.1f}"), (f"tr:wiki:objections:{meth}:se", f"{100 * se:.1f}")]
each = [sum(b for (me, _, m, _), b in bad.items() if me == "base" and m == x) for x in pt.MODELS]
paired += [("tr:wiki:objections:base:min", str(min(each))), ("tr:wiki:objections:base:max", str(max(each)))]
WHAT = ("n", "kept", "bad", "other", "asks", "keep", "replace", "unclear", "badreplace", "notkeptreplace", "notkeptkeep", "notkeptunclear", "yes")
GEN.mkdir(parents=True, exist_ok=True)
NUM = pt.OUT / "numbers.csv"
values = [(f"tr:{d}:{k}:{m}:{w}", str(v[w])) for (d, k, m), v in sorted(c.items()) for w in WHAT] + paired
if (ss.llm.ROOT / "paper/article.tex").exists():
    with NUM.open("w", encoding="utf-8", newline="") as f: csv.writer(f, lineterminator="\n").writerows([("key", "value"), *values])
else:
    with NUM.open(encoding="utf-8") as f: old = dict(list(csv.reader(f))[1:])
    print(len(values), "numbers,", sum(old.get(k) != v for k, v in values), "differ")
(GEN / "numbers-tracker.tex").write_text("".join(f"\\defval{{{k}}}{{{v}}}\n" for k, v in values), encoding="utf-8")
out = []
for data, kinds in KINDS.items():
    name = "Register, 54 items" if data == "register" else "TopiOCQA, 40 conversations"
    out.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{name}}}}} \\\\")
    for k, label in kinds:
        v = [c[data, k, m] for m in METHODS]; assert len({x["n"] for x in v}) == 1, (k, v)
        out.append(" & ".join([label, str(v[0]["n"]), *[str(x[w]) for x in v for w in ("kept", "bad")]]) + r" \\")
    if data == "register": out.append("\\addlinespace[2pt]")
(GEN / "tab-tracker.tex").write_text("\n".join(out) + "\n", encoding="utf-8"); print("\n".join(out))
for k in (("register", "sum"), ("wiki", "objections"), ("wiki", "next")): print(k, *[dict(c[*k, m]) for m in METHODS])
