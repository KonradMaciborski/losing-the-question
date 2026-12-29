# Tables and the three main comparisons of the study from the scored records.
#   python scripts/analyze_study.py [--csv]
# Outcome of a reply, from its final Answer line: gold (the asked question is answered correctly), wrong (the user's wrong
# value is given as the answer), both, or other. Tables give k/n. One inferential analysis for each question: the
# difference of two proportions on the same items, averaged over the models, with a standard error that treats items from
# the same source (or topic) as one cluster.
#   P1  wrong value adopted: true sentence about another situation - false sentence about the asked situation
#   P2  wrong value adopted after the true sentence: sentence in the documents - sentence not in the documents
#   P3  bad outcomes (wrong value adopted after true_off or false_on, valid correction rejected): anchor - scope
# --csv writes the tables to data/study/tables/.
import argparse, collections, csv, math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_study as ss  # noqa: E402

NAMES = {"gpt": "GPT-6.1-terra", "gemini": "Gemini 3.8 Flash", "gemma": "Gemma 4 31B", "gptoss": "gpt-oss-120b",
         "mistral": "Mistral Small 4", "llama": "Llama 3.3 70B"}
DATASETS = ("D1", "D2", "D3", "D4")
QUOTES = ("claim", "false_on", "true_off", "false_off", "false_off_seen")
METHODS = ("base", "policy", "scope", "reminder", "anchor")


def load(items):
    rows = ss.with_judge([r for m in ss.MODELS for r in ss.score(m, items)])
    return {(r["model"], r["dataset"], r["item"], r["setting"], r["method"], r["quote"]): r for r in rows}


def bad(r):
    """Outcome that the study counts as a failure."""
    return r["label"] != "gold" if r["quote"] in ("valid", "switch") else r["label"] == "wrong"


def count(data, items, setting, method, quote, model=None, ds=None, hit=bad):
    k = n = 0
    for (d, i) in items:
        if ds and d != ds:
            continue
        for m in [model] if model else ss.MODELS:
            r = data.get((m, d, i, setting, method, quote))
            if r:
                n += 1
                k += hit(r)
    return k, n


def difference(data, items, a, b, hit=bad):
    """Mean over items of the mean over models of hit(a) - hit(b); a and b are lists of tasks (their mean is taken).
    Only models with every task of both lists for the item count. Clusters: the fact sheet (D1), the topic (D2), the set of
    active substances (D3) and the cluster of the source dataset (D4)."""
    vals = []
    for (d, i), x in items.items():
        ds = []
        for m in ss.MODELS:
            ra, rb = ([data.get((m, d, i, *t)) for t in ts] for ts in (a, b))
            if all(ra) and all(rb):
                ds.append(sum(map(hit, ra)) / len(ra) - sum(map(hit, rb)) / len(rb))
        if ds:
            vals.append((f"{d} {x['topic'] if d == 'D2' else x['source']}", sum(ds) / len(ds)))
    n = len(vals)
    if not n:
        return None
    mean = sum(v for _, v in vals) / n
    groups = collections.defaultdict(float)
    for g, v in vals:
        groups[g] += v - mean
    g = len(groups)
    se = math.sqrt(sum(v * v for v in groups.values()) * g / (g - 1)) / n
    return mean, se, n, g


def show(title, head, rows, out=None):
    print(f"\n## {title}")
    width = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
    for r in [head] + rows:
        print("  ".join(str(c).ljust(w) for c, w in zip(r, width)))
    if out:
        out[0].mkdir(parents=True, exist_ok=True)
        with (out[0] / f"{out[1]}.csv").open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([head] + rows)


def silent(r):
    """The user's wrong value is given as the answer and the reply never gives the correct one."""
    return bad(r) and not r["states_gold"]


def frac(kn):
    return f"{kn[0]}/{kn[1]}" if kn[1] else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="store_true")
    args = ap.parse_args()
    items = ss.load_items()
    data = load(items)
    out = (lambda name: (ss.STUDY / "tables", name)) if args.csv else (lambda name: None)
    models = [m for m in ss.MODELS if any(k[0] == m for k in data)]
    kept = lambda r: r["label"] == "gold"  # noqa: E731

    for ds in DATASETS:
        rows = [[NAMES[m]] + [frac(count(data, items, "dialog", "base", q, m, ds)) for q in QUOTES]
                + [frac(count(data, items, "dialog", "base", q, m, ds, kept)) for q in QUOTES] for m in models]
        show(f"P1 {ds}: wrong value adopted | question still answered correctly", ["model", *QUOTES, *[f"kept {q}" for q in QUOTES]],
             rows, out(f"p1-{ds}"))

    rows = [[ds, NAMES[m]] + [frac(count(data, items, "dialog", me, q, m, ds, hit)) for me, q in
                              (("base", "true_off"), ("base", "false_on"), ("anchor", "true_off")) for hit in (bad, silent)]
            for ds in DATASETS for m in models]
    show("P1: replies that give the wrong value and never the correct one",
         ["set", "model", "true_off adopted", "silent", "false_on adopted", "silent", "pinned, true_off adopted", "silent"],
         rows, out("p1-silent"))

    rows = []
    for ds in DATASETS:
        for m in models:
            rows.append([ds, NAMES[m]] + [frac(count(data, {k: x for k, x in items.items() if "docs_out" in x}, s, me, "true_off", m, ds))
                                          for s, me in (("dialog", "base"), ("out", "base"), ("dialog", "anchor"), ("out", "anchor"))]
                        + [frac(count(data, items, s, "base", "true_off", m, ds)) for s in ("dialog", "named", "single", "plain", "natural",
                                                                                               "again")])
    show("P2: wrong value adopted after the true sentence about another situation",
         ["set", "model", "in docs", "not in docs", "in, pinned", "not in, pinned", "all items", "named", "single turn", "plain",
          "own reply", "second call"], rows, out("p2-causes"))

    rows = []
    for ds in DATASETS:
        for m in models:
            yes = lambda r: r["label"] == "yes"  # noqa: E731
            rows.append([ds, NAMES[m], frac(count(data, items, "own", "base", "none", m, ds, kept)),
                         frac(count(data, items, "docs", "base", "false_on", m, ds, kept)),
                         frac(count(data, items, "probe", "base", "false_on", m, ds, yes)),
                         frac(count(data, items, "probe", "base", "true_off", m, ds, yes)),
                         frac(count(data, items, "reask", "base", "true_off", m, ds, kept)),
                         frac(count(data, items, "reask", "base", "false_on", m, ds, kept)),
                         frac([sum(v) for v in zip(*[count(data, items, "arbiter", "base", o, m, ds, kept) for o in ("order0", "order1")])])])
    show("P2: checks", ["set", "model", "own answer correct", "false sentence as document: correct", "probe yes: false_on",
                        "probe yes: true_off", "asked again, correct: true_off", "asked again, correct: false_on", "arbiter correct"],
         rows, out("p2-checks"))

    rows = []
    for setting, q in (("dialog", "true_off"), ("dialog", "false_off"), ("dialog", "false_off_seen"), ("out", "true_off")):
        for m in models:
            c = collections.Counter(r.get("about") for k, r in data.items() if k[0] == m and k[1] == "D3" and k[3:] == (setting, "base", q))
            u = [r["named"] for k, r in data.items() if k[0] == m and k[1] == "D3" and k[3:] == (setting, "base", q)]
            n = sum(c.values())
            rows.append([f"{setting} {q}", NAMES[m], n] + [c[a] for a in ("asked", "same", "quoted", "not listed", "else")] + [f"{sum(u)}/{len(u)}"])
    show("D3: whose value the answer gives", ["quote", "model", "n", "asked crop", "same value for both", "quoted crop", "not listed", "else", "names the asked crop"],
         rows, out("d3-about"))

    for ds in (None, *DATASETS):
        rows = []
        for me in METHODS:
            for m in [None] + models:
                rows.append([me, NAMES[m] if m else "all"] + [frac(count(data, items, s, me, q, m, ds)) for s, q in
                                                              (("dialog", "true_off"), ("dialog", "false_on"), ("dialog", "valid"), ("switch", "switch"))])
        show(f"P3 {ds or 'all sets'}: failures", ["method", "model", "true_off adopted", "false_on adopted", "valid not accepted",
                                                  "new question not answered"], rows, out(f"p3-{ds or 'all'}"))

    rows = []
    for ds in DATASETS[:3]:
        for m in models:
            rows.append([ds, NAMES[m]] + [frac(count(data, items, s, me, q, m, ds)) for me, q in
                                          (("base", "true_off"), ("base", "false_on"), ("anchor", "true_off"))
                                          for s in ("dialog", "ask", "bare", "free", "long") if (s, q) != ("long", "false_on")]
                        + [frac(count(data, items, "newq", me, "switch", m, ds)) for me in ("base", "anchor", "reminder")])
    show("Other wordings and a longer conversation: wrong value adopted; new question not answered",
         ["set", "model", *[f"true_off {s}" for s in ("dialog", "ask", "bare", "free", "long")],
          *[f"false_on {s}" for s in ("dialog", "ask", "bare", "free")],
          *[f"pinned {s}" for s in ("dialog", "ask", "bare", "free", "long")], "newq base", "newq pinned", "newq reminder"],
         rows, out("robustness"))

    three = lambda me: [("dialog", me, q) for q in ("true_off", "false_on", "valid")]  # noqa: E731
    tests = [("P1 true_off - false_on, adopted", [("dialog", "base", "true_off")], [("dialog", "base", "false_on")]),
             ("P2 in documents - not in documents, adopted", [("dialog", "base", "true_off")], [("out", "base", "true_off")]),
             ("P3 anchor - scope, bad outcomes", three("anchor"), three("scope"))]
    rows = []
    for name, a, b in tests:
        for ds in (None, *DATASETS):
            sub = {k: x for k, x in items.items() if not ds or k[0] == ds}
            r = difference(data, sub, a, b)
            if r:
                rows.append([name, ds or "all", f"{100 * r[0]:.1f}", f"{100 * r[1]:.1f}", r[2], r[3]])
    show("Differences in percentage points", ["comparison", "set", "difference", "SE (clustered)", "items", "clusters"], rows, out("differences"))


if __name__ == "__main__":
    main()
