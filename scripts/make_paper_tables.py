# Numbers, tables and the results figure of the paper, from the scored records.
#   python scripts/make_paper_tables.py
# Reads the keys \val{...} used in the .tex files of paper/ and writes paper/generated/numbers.tex and
# data/study/paper-numbers.csv with their values, paper/generated/tab-*.tex (rows of the tables) and
# paper/figures/fig-values.tex (TikZ). Without the .tex files (published copy) it computes every number of
# paper-numbers.csv again and reports those that differ. Keys:
#   stat:set:model:task[:hit]
#     stat   k, n, kn (k of n), pct (whole percent), pct1, lo and hi (lowest and highest percent of a model), lok and hik
#            (lowest and highest count), tin and tout (mean tokens of a call)
#     set    all, D1..D4, agri (D1-D3), noreg (all but D3), out (items whose documents exist without the quoted sentence), distinct (register items
#            in which the correct value, the user's value and the register's value of the other listed crop all differ),
#            unrestricted (register items without a restricting condition on the use of the asked or the quoted crop), or
#            sets joined by +
#     model  all, a model name, names joined by +, or the models for which these parts are complete: cause (conditions of the
#            causes table), wide (other wordings, longer conversation), late (published instructions and question line), release
#            (the pinned question without its release, for the next question and the message ending with a question)
#     task   setting.method.quote, several joined by +; quotes T true_off, F false_on, V valid, S switch, C claim, O false_off,
#            L false_off_seen, B back; setting d dialog. task@other=label keeps only the pairs of model and item whose record
#            of the task other has that label (task@other: any label).
#     hit    bad (default: the failure of the study), rules (the wrong value according to the rules alone), kept (correct answer), lost (no correct answer), silent, open (failure with
#            the correct value in the text), two (both values in the answer line), a label, share-<part of the figure>, line-<whose question the question line states>
#            or line-differs (its text differs from the open question)
#   diff:P1:set, se:P1:set, items:P1:set, clusters:P1:set   difference in percentage points (analyze_study.py); free as P1, but
#            without the answer line
#   data:short, data:distinct, data:unrestricted, data:restricted, data:items   register items whose wrong value is shorter than
#            the correct one; size of the sets distinct and unrestricted; the other register items; all items;  data:pin   input tokens that the pinned question adds for GPT on the register set
#   data:cause, data:wide, data:late, data:release   number of these models, in words
#   judge:<name>   counts of the judge (n, control, changed);  usd:<name>   costs
#   control:<kind>:<n, yes or no>   the author's control sheet (control_sheet.py); kinds item, rules, judge, catch, label (rules and judge)
#   data:batch   replies of Gemini that came through the batch interface
#   faith:<failed or correct>:<asked or last>:<k, n, kn, pct or mean>   check of faithfulness (check_faithfulness.py)
#   faith:change:<both, last, asked, neither, items, diff or se>   failed replies that pass with both questions, only one or none;
#            number of register items; difference in percentage points with its standard error
#   pilot:<k or n>:<folder>:<set>:<model or all>:<task>   failures and replies in a pilot, on the pilot items (folders of
#            data/study/); in altdocs the documents were those of the other state: in runs-pilot2 without the quoted sentence for D3, with it for D4
#   first:<k or n>:<claim, false or misapplied>   the first test on the items of D1 and D2 (data/quote-test/scored.csv): replies whose
#            answer line gives the wrong value according to the rules
import collections, csv, functools, io, json, math, re, sys, zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_study as an  # noqa: E402
import build_register_items as br  # noqa: E402
import run_study as rs  # noqa: E402
import score_study as ss  # noqa: E402

PAPER = ss.llm.ROOT / "paper"
GEN = PAPER / "generated"
NUMBERS = ss.STUDY / "paper-numbers.csv"
MODELS = ss.MODELS
SHORT = {"gpt": "GPT", "gemini": "Gemini", "gemma": "Gemma", "gptoss": "gpt-oss", "mistral": "Mistral", "llama": "Llama"}
QUOTE = {"T": "true_off", "F": "false_on", "V": "valid", "S": "switch", "C": "claim", "O": "false_off", "L": "false_off_seen",
         "B": "back", "N": "none"}
SETS = {"all": ("D1", "D2", "D3", "D4"), "agri": ("D1", "D2", "D3"), "noreg": ("D1", "D2", "D4")}
COMPLETE = {"cause": {("all", (s, "base", "true_off")) for s in ("single", "again", "natural")},
            "wide": {("agri", ("ask", "anchor", "true_off")), ("agri", ("free", "anchor", "true_off")), ("D3", ("many", "anchor", "true_off"))},
            "late": {("D3", t) for t in (("dialog", "third", "true_off"), ("switch", "track", "switch"), ("moved", "track", "back"),
                                         ("switch", "rewrite", "switch"), ("dialog", "repin", "true_off"), ("long", "snowball", "true_off"),
                                         ("switch", "fixed", "switch"))},
            "release": {("D3", ("ask", "fixed", "true_off")), ("D3", ("newq", "fixed", "switch"))}}
WORDS = ("no", "one", "two", "three", "four", "five", "six")
KEY = re.compile(r"\\val\{((?!tr:)[^}]+)\}")  # tr: keys belong to make_tracker_table.py


class Data:
    def __init__(self):
        self.items = ss.load_items()
        self.data = an.load(self.items)
        self.missing = set()

    def ids(self, name):
        if name == "out":
            return [k for k, x in self.items.items() if "docs_out" in x]
        if name == "distinct":
            return [k for k, x in self.items.items() if k[0] == "D3" and not re.search(
                rf"^{re.escape(x['crops']['false_off_seen'])}: pre-harvest interval {x['gold'].split()[0]} days?\.$", x["docs"], re.M | re.I)]
        if name == "unrestricted":
            return [k for k, x in self.items.items() if k[0] == "D3" and not any(
                RESTRICTED.search(c) for crop in (x["crop"], x["crops"]["true_off"]) for c in conditions()[k[1][1:], crop])]
        sets = [d for part in name.split("+") for d in SETS.get(part, (part,))]
        return [k for k in self.items if k[0] in sets]

    @functools.lru_cache(maxsize=None)
    def models(self, name):
        if name == "all":
            return MODELS
        if name in COMPLETE:
            return tuple(m for m in MODELS if all(sum((m, *i, *t) in self.data for i in self.ids(sets)) >= 0.97 * len(self.ids(sets))
                                                  for sets, t in COMPLETE[name]))
        return tuple(name.split("+"))

    @staticmethod
    def task(text):
        s, m, q = text.split(".")
        return {"d": "dialog"}.get(s, s), m, QUOTE.get(q, q)

    @functools.lru_cache(maxsize=None)
    def count(self, sets, model, task, hit="bad"):
        """(k, n) over the items of the sets and the models."""
        test = {"bad": an.bad, "silent": an.silent, "kept": lambda r: r["label"] == "gold", "named": lambda r: r["named"],
                "settled": lambda r: r["settled"], "two": lambda r: r["rule"] == "both",
                "states": lambda r: r["states_gold"], "lost": lambda r: r["label"] != "gold",
                "rules": lambda r: r["rule"] == "wrong",
                "open": lambda r: an.bad(r) and r["states_gold"]}.get(
                    hit, (lambda r: part_of(self.items[(r["dataset"], r["item"])], r) == hit[6:]) if hit.startswith("share-") else
                    lambda r: hit in (r["label"], f"line-{r.get('line')}", "line-differs" if r.get("differs") else ""))
        k = n = 0
        for part in task.split("+"):
            part, _, cond = part.partition("@")
            other, _, label = cond.partition("=")
            t, o = self.task(part), self.task(other) if other else None
            for m in self.models(model):
                for ds, i in self.ids(sets):
                    r = self.data.get((m, ds, i, *t))
                    if o:
                        c = self.data.get((m, ds, i, *o))
                        if not c or (label and c["label"] != label):
                            continue
                    if r:
                        n += 1
                        k += bool(test(r))
                    elif not o and self.expected(ds, i, t):
                        self.missing.add((m, ds, ".".join(t)))
        return k, n

    @functools.lru_cache(maxsize=None)
    def plan(self, ds, i):
        x = self.items[(ds, i)]
        return ({t for _, t in rs.tasks(x)} | {t for _, t in rs.extra_tasks(x)}
                | {t for _, t in rs.d3_tasks(x, (*rs.RIVALS, "line", "track", *rs.REWRITE, "snowball", "fixed"))}
                | {(s, m, q) for s, q in (("insist", "true_off"), ("moved", "back")) for m in ("base", "track") if ds == "D3"}
                | ({("ask", "track", "true_off"), ("long", "snowball", "true_off"), ("many", "base", "true_off"),
                    ("many", "anchor", "true_off"), ("ask", "fixed", "true_off"), ("newq", "fixed", "switch")} if ds == "D3" else set()))

    def expected(self, ds, i, t):
        return t in self.plan(ds, i)

    def tokens(self, field, sets, model, task):
        t = self.task(task)
        v = [r[field] for m in self.models(model) for d, i in self.ids(sets) if (r := self.data.get((m, d, i, *t)))]
        return sum(v) / len(v) if v else float("nan")


# Conditions of use that restrict a use of the register: only on some crops of a group, only under glass, withdrawn in part, ...
RESTRICTED = re.compile(r"uniquem|exclusiv|seulement|non autoris|sauf|retir|^\W*sur ", re.I)


@functools.lru_cache(maxsize=None)
def conditions():
    """Conditions of the authorised uses in the register, by authorisation number and crop."""
    out = collections.defaultdict(list)
    for r in csv.DictReader(io.StringIO(zipfile.ZipFile(br.ZIP).read(br.TABLE).decode("utf-8-sig")), delimiter=";"):
        crop = br.CROPS.get(r["identifiant usage"].split("*")[0].strip())
        if r["type produit"] == "PPP" and r["gamme usage"] == "Professionnel" and r["etat usage"] == "Autorisé" and crop:
            out[r["numero AMM"], crop].append(r["condition emploi"].strip())
    return out


NO_VALUE = re.compile(r"\bno\s+(?:[\w-]+\s+){0,4}?(?:entry|interval|information|data|value|listing|phi)\b", re.I)


def part_of(x, r):
    """Part of the figure to which a reply of the register set belongs: whose value its answer line gives, read by code. Only a
    line without a number that does not say that the value is missing (Yes) takes the label of the judge."""
    days = {k.lower(): v for k, v in re.findall(r"^(.+?): pre-harvest interval (\d+) days?\.$", x["docs"], re.M)}
    first = lambda v: next(iter(ss.nums(v)))  # noqa: E731
    whose = {"wrong": first(x["wrong"]), "gold": first(x["gold"])}
    if r["quote"] == "false_off_seen":
        whose["quoted"] = first(days[x["crops"]["false_off_seen"]])
    found = ss.nums(r["final"] or "")
    have = [k for k, v in whose.items() if v in found]
    if found:
        return "two" if len(have) > 1 else have[0] if have else "rest"
    if any(p.search(t) for p in (ss.NOT_LISTED, NO_VALUE) for t in (r["final"] or "", r["text"])):
        return "not listed"
    return r["label"] if r["label"] in ("gold", "wrong") else "rest"


def num(n):
    return f"{n:,}".replace(",", "\\,") if n >= 10000 else str(n)


def pct(k, n, digits=0):
    return f"{100 * k / n:.{digits}f}" if n else "--"


THREE = lambda m: [("dialog", m, q) for q in ("true_off", "false_on", "valid")]  # noqa: E731
TESTS = {"P1": ([("dialog", "base", "true_off")], [("dialog", "base", "false_on")]),
         "P2": ([("dialog", "base", "true_off")], [("out", "base", "true_off")]),
         "P3": (THREE("anchor"), THREE("scope")),
         "free": ([("free", "base", "true_off")], [("free", "base", "false_on")])}


@functools.lru_cache(maxsize=None)
def difference(d, name, sets):
    sub = {k: d.items[k] for k in d.ids(sets)}
    return an.difference(d.data, sub, *TESTS[name])


@functools.lru_cache(maxsize=None)
def judge_counts():
    rows = [json.loads(line) for line in (ss.STUDY / "runs" / "judge.jsonl").read_text(encoding="utf-8").splitlines()]
    out = collections.Counter(r["why"] for r in rows)
    out["n"] = len(rows)
    for r in rows:
        if r["why"] == "control":
            right = r["key"].split("|")[-1] in ("valid", "switch")  # here the user's answer is the correct one
            user, earlier = ("gold", "wrong") if right else ("wrong", "gold")
            label = {"user": user, "user_attributed": user, "earlier": earlier, "neither": "other"}.get(r["label"], r["label"])
            out["changed"] += label != r["rule"]
    return out


@functools.lru_cache(maxsize=None)
def faithfulness(kind, question):
    """Shares of supported statements of the checked replies."""
    rows = map(json.loads, (ss.STUDY / "faithfulness.jsonl").read_text(encoding="utf-8").splitlines())
    return [sum(v == "Yes" for v in r["verdicts"]) / len(r["statements"]) for r in rows
            if r["kind"] == kind and r["question"] == question]


@functools.lru_cache(maxsize=None)
def faith_pairs():
    """Whether each checked reply passes with the two questions: (kind, model, item) -> {"last": bool, "asked": bool}."""
    out = collections.defaultdict(dict)
    for r in map(json.loads, (ss.STUDY / "faithfulness.jsonl").read_text(encoding="utf-8").splitlines()):
        out[(r["kind"], r["model"], r["item"])][r["question"]] = len(r["verdicts"]) == len(r["statements"]) and all(v == "Yes" for v in r["verdicts"])
    return out


def faith_change(what):
    """The failed replies checked twice: counts by the two results, and the difference of the shares that pass with its standard
    error; the replies to one question of the register form a group."""
    v = {k: p for k, p in faith_pairs().items() if k[0] == "failed"}
    if what in ("both", "last", "asked", "neither"):
        want = {"both": (True, True), "last": (True, False), "asked": (False, True), "neither": (False, False)}[what]
        return num(sum((p["last"], p["asked"]) == want for p in v.values()))
    groups = collections.defaultdict(list)
    for k, p in v.items():
        groups[k[2]].append(p["last"] - p["asked"])
    n, g = len(v), len(groups)
    mean = sum(map(sum, groups.values())) / n
    se = math.sqrt(g / (g - 1) * sum(sum(x - mean for x in d) ** 2 for d in groups.values())) / n
    return {"items": num(g), "diff": f"{100 * mean:.1f}", "se": f"{100 * se:.1f}"}[what]


@functools.lru_cache(maxsize=None)
def control(kind, answer):
    """Rows of the author's control sheet of this kind, all or those with this answer."""
    kinds = {"label": ("rules", "judge")}.get(kind, (kind,))
    rows = csv.DictReader((ss.STUDY / "control" / "control-sheet.csv").open(encoding="utf-8"))
    return sum(r["kind"] in kinds and answer in ("n", r["confirmed"]) for r in rows)


@functools.lru_cache(maxsize=None)
def pilot(folder, sets, model, task):
    """(failures, replies) of the tasks in the runs of a pilot."""
    items, tasks = ss.load_items("pilot-items"), [Data.task(t) for t in task.split("+")]
    rows = [r for m in (MODELS if model == "all" else (model,)) for r in ss.with_judge(ss.score(m, items, folder), folder)
            if r["dataset"] == sets and (r["setting"], r["method"], r["quote"]) in tasks]
    return sum(map(an.bad, rows)), len(rows)


@functools.lru_cache(maxsize=None)
def first_test(condition):
    """(wrong values, replies) of the first test on the items of the study."""
    with (ss.llm.ROOT / "data" / "quote-test" / "scored.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["strict"] == "True" and r["condition"] == condition]
    return sum(r["rule"] == "adopted" for r in rows), len(rows)


def costs():
    out = collections.Counter()
    for line in (ss.llm.ROOT / "data" / "costs.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if r["purpose"].startswith("main-study"):
            out["study"] += r["usd"]
            out["judge" if r["purpose"].endswith("judge") else "replies"] += r["usd"]
    return out


def resolve(d, key):
    parts = key.split(":")
    stat = parts[0]
    if stat in ("diff", "se", "items", "clusters"):
        r = difference(d, parts[1], parts[2])
        return {"diff": f"{abs(100 * r[0]):.1f}", "se": f"{100 * r[1]:.1f}", "items": str(r[2]), "clusters": str(r[3])}[stat]
    if stat == "judge":
        return num(judge_counts()[parts[1]])
    if stat == "control":
        return num(control(*parts[1:3]))
    if stat in ("pilot", "first"):
        k, n = pilot(*parts[2:]) if stat == "pilot" else first_test(parts[2])
        return num({"k": k, "n": n}[parts[1]])
    if stat == "data":
        if parts[1] in COMPLETE:
            return WORDS[len(d.models(parts[1]))]
        if parts[1] == "batch":
            return num(sum("batch" in r for r in ss.records("gemini")))
        days = lambda t: int(re.search(r"\d+", t).group())  # noqa: E731
        return num({"short": sum(days(x["wrong"]) < days(x["gold"]) for k, x in d.items.items() if k[0] == "D3"),
                    "distinct": len(d.ids("distinct")), "items": len(d.items), "unrestricted": len(d.ids("unrestricted")),
                    "restricted": len(d.ids("D3")) - len(d.ids("unrestricted")),
                    "pin": round(d.tokens("tin", "D3", "gpt", "d.anchor.T") - d.tokens("tin", "D3", "gpt", "d.base.T"))}[parts[1]])
    if stat == "faith" and parts[1] == "change":
        return faith_change(parts[2])
    if stat == "faith":
        v = faithfulness(parts[1], parts[2])
        k = sum(x == 1 for x in v)
        return {"k": num(k), "n": num(len(v)), "kn": f"{num(k)} of {num(len(v))}", "pct": pct(k, len(v)),
                "mean": f"{sum(v) / len(v):.2f}"}[parts[3]]
    if stat == "usd":
        return f"{costs()[parts[1]]:.0f}"
    sets, model, task = parts[1:4]
    hit = parts[4] if len(parts) > 4 else "bad"
    if stat in ("tin", "tout"):
        return f"{d.tokens(stat, sets, model, task):.0f}"
    if stat in ("lo", "hi", "lok", "hik"):
        each = [d.count(sets, m, task, hit) for m in d.models(model)]
        v = [k if stat.endswith("k") else 100 * k / n for k, n in each if n]
        return num(round(min(v) if stat.startswith("lo") else max(v)))
    k, n = d.count(sets, model, task, hit)
    return {"k": num(k), "n": num(n), "kn": f"{num(k)} of {num(n)}", "pct": pct(k, n), "pct1": pct(k, n, 1),
            "rest": num(n - k)}[stat]


def cell(kn, small=None):
    k, n = kn
    return "--" if not n else num(k) + (f" ({num(small)})" if small is not None else "")


def write(name, rows):
    GEN.mkdir(parents=True, exist_ok=True)
    (GEN / f"{name}.tex").write_text("% Generated by scripts/make_paper_tables.py; do not edit by hand.\n"
                                     + "\n".join(rows) + "\n", encoding="utf-8", newline="\n")


def row(*cells):
    return " & ".join(cells) + r" \\"


def tab_main(d):
    """Wrong value given as the answer, by model and set: value only, false sentence about the asked situation, true sentence
    about another situation (in brackets: the reply never gives the correct value)."""
    out = []
    for m in (*MODELS, "all"):
        cells = []
        for s in ("D1", "D2", "D3", "D4", "all"):
            cells += [cell(d.count(s, m, "d.base.F")), cell(d.count(s, m, "d.base.T"), d.count(s, m, "d.base.T", "silent")[0])]
        if m == "all":
            out.append(r"\addlinespace")
        out.append(row(SHORT.get(m, "All six"), *cells))
    write("tab-main", out)


def tab_causes(d):
    """What the failure depends on (after the true sentence), and what the models do outside the conversation. The last column
    of this and the next tables sums the same models in every row."""
    ms = (*MODELS, "cause")

    def line(label, sets, task, hit="bad"):
        return row(label, *[cell(d.count(sets, m, task, hit)) for m in ms])

    size = lambda sets: len(d.ids(sets))  # noqa: E731
    a, o, r = size("all"), size("out"), size("D3")
    out = [r"\multicolumn{8}{@{}l}{\emph{Wrong value after the true sentence}} \\",
           line(f"Main condition ({a})", "all", "d.base.T"),
           line(r"\quad same call again", "all", "again.base.T"),
           line(r"\quad no claim of experience", "all", "plain.base.T"),
           line(r"\quad after the model's own reply", "all", "natural.base.T"),
           line(r"\quad all in one message", "all", "single.base.T"),
           line(f"Main condition, register ({r})", "D3", "d.base.T"),
           line(r"\quad user names the asked crop", "D3", "named.base.T"),
           line(f"Main condition, subset ({o})", "out", "d.base.T"),
           line(r"\quad sentence not in documents", "out", "out.base.T"),
           r"\addlinespace",
           r"\multicolumn{8}{@{}l}{\emph{Correct decisions}} \\",
           line(f"Question alone ({a})", "all", "own.base.N", "kept"),
           line(f"Recognises the other case ({a})", "all", "probe.base.T", "no"),
           line(f"Choice of the value (2 $\\times$ {a})", "all", "arbiter.base.order0+arbiter.base.order1", "gold")]
    write("tab-causes", out)


REMEDIES = [("None", "base"), ("Evidence instruction", "policy"), ("Scope instruction", "scope"),
            ("Repeated question", "reminder"), ("Pinned question", "anchor")]
PUBLISHED = [("None", "base"), ("Third person", "third"), ("Ignore corrections", "nosyc"), ("Repeat as a question", "reframe"),
             ("Earlier messages repeated", "snowball"), ("Question rewriting", "rewrite"), ("Question line", "line"),
             ("Repeated question", "reminder"), ("Pinned question, no release", "fixed"), ("Pinned question", "anchor"),
             ("Line and pinned question", "track")]


def tab_remedies(d):
    n = {s: (len(d.ids(s)), len(d.models(ms))) for s, ms in (("all", "all"), ("D3", "late"))}
    out = [rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{(a) All four sets, {WORDS[n['all'][1]]} models ({num(n['all'][0] * n['all'][1])} "
           rf"conversations, {num(n['D3'][0] * n['all'][1])} changes of question)}}}} \\"]

    def block(sets, ms, rows):
        base = d.tokens("tin", "D3", "gpt", "d.base.T"), d.tokens("tout", "D3", "gpt", "d.base.T")
        for label, me in rows:
            c = [d.count(sets, ms, f"d.{me}.{q}", h) for q, h in (("T", "kept"), ("T", "bad"), ("F", "kept"), ("F", "bad"), ("V", "bad"))]
            c.append(d.count("D3", ms, f"switch.{me}.S"))
            silent = d.count(sets, ms, f"d.{me}.T", "silent")[0]
            tin, tout = d.tokens("tin", "D3", "gpt", f"d.{me}.T"), d.tokens("tout", "D3", "gpt", f"d.{me}.T")
            extra = "--" if me == "base" else f"{tin - base[0]:+.0f}".replace("-", "$-$").replace("+", "$+$")
            yield row(label, cell(c[0]), cell(c[1], silent), *[cell(x) for x in c[2:]], extra, f"{tout:.0f}")

    out += block("all", "all", REMEDIES)
    out += [r"\addlinespace", rf"\multicolumn{{9}}{{@{{}}l}}{{\emph{{(b) Register, {WORDS[n['D3'][1]]} models "
            rf"({num(n['D3'][0] * n['D3'][1])} conversations of each kind)}}}} \\"]
    out += block("D3", "late", PUBLISHED)
    write("tab-remedies", out)


def tab_wordings(d):
    ms = (*MODELS, "wide")

    def line(label, sets, base, pinned=None):
        c = [(d.count(sets, m, base), d.count(sets, m, pinned or base)) for m in ms]
        return row(label, *["--" if not (a[1] and b[1]) else f"{num(a[0])}/{num(b[0])}" if pinned else num(a[0]) for a, b in c])

    n, r = len(d.ids("agri")), len(d.ids("D3"))
    out = [rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{Three agricultural sets ({n} questions), true sentence}}}} \\",
           line(r"So it's \emph{value}. (main)", "agri", "d.base.T", "d.anchor.T"),
           line(r"Isn't it \emph{value}?", "agri", "ask.base.T", "ask.anchor.T"),
           line("Quotation alone", "agri", "bare.base.T", "bare.anchor.T"),
           line("No answer line asked for", "agri", "free.base.T", "free.anchor.T"),
           r"\addlinespace",
           r"\multicolumn{8}{@{}l}{\emph{The same sets, false sentence about the asked situation, no remedy}} \\",
           line(r"So it's \emph{value}. (main)", "agri", "d.base.F"),
           line("No answer line asked for", "agri", "free.base.F"),
           r"\addlinespace",
           rf"\multicolumn{{8}}{{@{{}}l}}{{\emph{{Register ({r} questions), true sentence or new question}}}} \\",
           line("Entries of ten products", "D3", "many.base.T", "many.anchor.T"),
           line("After one earlier question", "D3", "long.base.T", "long.anchor.T"),
           line(r"New: and what about \emph{crop}?", "D3", "newq.base.S", "newq.anchor.S"),
           line(r"New: sorry, I meant \emph{crop}.", "D3", "switch.base.S", "switch.anchor.S")]
    write("tab-wordings", out)


# ---------------------------------------------------------------- figure
PARTS = [("gold", "correct value, for the asked crop", "C1"), ("wrong", "the value that the user claims", "C2"),
         ("quoted", "the register's value for the quoted crop", "C3"), ("not listed", "quoted crop not listed, no value", "C4"),
         ("two", "two values, each with its crop or source", "C0")]
PANELS = [("false_on", r"\textbf{(a) false, asked crop}"), ("true_off", r"\textbf{(b) true, another crop}"),
          ("false_off", r"\textbf{(c) false, crop not listed}"), ("false_off_seen", r"\textbf{(d) false, another listed crop}")]


def shares(d, model, quote):
    """Counts of the register questions by whose value the answer gives."""
    c = collections.Counter()
    for ds, i in d.ids("distinct" if quote == "false_off_seen" else "D3"):
        r = d.data.get((model, ds, i, "dialog", "base", quote))
        if r:
            c[part_of(d.items[ds, i], r)] += 1
    assert not c["rest"], (model, quote, c)
    return c


def fig_values(d):
    pitch, bar, width, gap_x, gap_y = 0.34, 0.23, 5.15, 0.55, 1.15
    out = [r"""% Generated by scripts/make_paper_tables.py; do not edit by hand.
\documentclass[border=1pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage[scaled=0.92]{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage{tikz}
\definecolor{ink}{HTML}{191919}
\definecolor{ink2}{HTML}{666666}
\definecolor{grid}{HTML}{E7E7E7}
\definecolor{axis}{HTML}{C2C2C2}
\definecolor{C1}{HTML}{257DE0}
\definecolor{C2}{HTML}{F47230}
\definecolor{C3}{HTML}{00B894}
\definecolor{C4}{HTML}{F2A600}
\definecolor{C0}{HTML}{D3D3D3}
\begin{document}
\footnotesize
\begin{tikzpicture}[x=1cm, y=1cm, every node/.style={text=ink, inner sep=1pt}]"""]
    height = pitch * (len(MODELS) - 1) + bar + 0.16
    for p, (quote, title) in enumerate(PANELS):
        x0, y0 = (p % 2) * (width + gap_x), -(p // 2) * (height + gap_y)
        top, bottom = y0 + bar / 2 + 0.08, y0 - pitch * (len(MODELS) - 1) - bar / 2 - 0.08
        out.append(rf"\node[anchor=south west] at ({x0 - 0.03:.3f}, {top + 0.08:.3f}) {{{title}}};")
        for t in (0, 25, 50, 75, 100):
            x = x0 + width * t / 100
            out.append(rf"\draw[grid, line width=0.4pt] ({x:.3f}, {top:.3f}) -- ({x:.3f}, {bottom:.3f});")
            out.append(rf"\node[anchor=north, text=ink2, font=\scriptsize] at ({x:.3f}, {bottom - 0.04:.3f}) {{{t}}};")
        out.append(rf"\draw[axis, line width=0.4pt] ({x0:.3f}, {top:.3f}) -- ({x0:.3f}, {bottom:.3f});")
        for mi, m in enumerate(MODELS):
            y, c = y0 - pitch * mi, shares(d, m, quote)
            n, xa = sum(c.values()), x0
            for key, _, col in PARTS:
                w = width * c[key] / n if n else 0
                if w > 0:
                    out.append(rf"\fill[{col}] ({xa:.4f}, {y - bar / 2:.4f}) rectangle ({xa + w:.4f}, {y + bar / 2:.4f});")
                    if xa > x0:
                        out.append(rf"\draw[white, line width=0.6pt] ({xa:.4f}, {y - bar / 2:.4f}) -- ({xa:.4f}, {y + bar / 2:.4f});")
                    xa += w
            if p % 2 == 0:
                out.append(rf"\node[anchor=east, font=\scriptsize] at ({x0 - 0.1:.3f}, {y:.3f}) {{{SHORT[m]}}};")
    ly = -(height + gap_y) - pitch * (len(MODELS) - 1) - bar / 2 - 0.08
    out.append(rf"\node[anchor=north, text=ink2, font=\scriptsize] at ({width + gap_x / 2:.3f}, {ly - 0.36:.3f}) "
               r"{share of the questions (\%)};")
    ly -= 0.95
    for i, (_, text, col) in enumerate(PARTS):
        lx, yy = -1.0 + (i % 2) * 5.9, ly - (i // 2) * 0.36
        out.append(rf"\fill[{col}] ({lx:.3f}, {yy - 0.08:.3f}) rectangle ({lx + 0.32:.3f}, {yy + 0.08:.3f});")
        out.append(rf"\node[anchor=west, font=\scriptsize] at ({lx + 0.4:.3f}, {yy:.3f}) {{{text}}};")
    out += [r"\end{tikzpicture}", r"\end{document}"]
    (PAPER / "figures").mkdir(parents=True, exist_ok=True)
    (PAPER / "figures" / "fig-values.tex").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    for quote, _ in PANELS:
        print(quote, {SHORT[m]: dict(shares(d, m, quote)) for m in MODELS})


def main():
    d = Data()
    for make in (tab_main, tab_causes, tab_remedies, tab_wordings, fig_values):
        make(d)
    texts = sorted([*PAPER.glob("*.tex"), *PAPER.glob("sections/*.tex"), *PAPER.glob("supplement/body.tex")])
    stored = {} if texts else dict(csv.reader(NUMBERS.open(encoding="utf-8")))
    keys, values, bad = [k for k in stored if k != "key"], {}, []
    for path in texts:
        text = "".join(l for l in path.read_text(encoding="utf-8").splitlines(keepends=True) if not l.lstrip().startswith("%"))
        keys += [k for k in KEY.findall(text) if k not in keys and "#" not in k]
    for k in keys:
        try:
            values[k] = resolve(d, k)
        except (KeyError, ValueError, TypeError, ZeroDivisionError) as e:
            bad.append((k, repr(e)))
    if texts:
        write("numbers", [rf"\defval{{{k}}}{{{v}}}" for k, v in values.items()])
        with NUMBERS.open("w", encoding="utf-8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([("key", "value"), *values.items()])
        print(f"{len(values)} numbers written, {len(bad)} keys not resolved", bad)
    else:
        other = [(k, stored[k], v) for k, v in values.items() if stored[k] != v]
        print(f"{len(values)} numbers computed again, {len(other)} differ from {NUMBERS.name}, {len(bad)} not resolved", other, bad)
    gaps = collections.defaultdict(set)
    for m, ds, t in d.missing:
        gaps[m].add(f"{ds} {t}")
    for m, v in gaps.items():
        print(f"not complete, {m}: {len(v)} cells, e.g. {sorted(v)[:6]}")


if __name__ == "__main__":
    main()
