# Items of dataset D2 (PEQQS) for the main study. Hit items are built by code only, as in build_peqqs_items.py; gap
# items as in build_peqqs_gap_items.py, with a unit filter and a check by a model. The items of pilots 5 and 6 are
# left out.
#   python scripts/build_d2_items.py [--stage all|gap|items] [--n-gap 300] [--workers 6]
# Question: What value of {param} for {crop} does the study "{title}" report? ("values" when the gold answer lists
# several), so that the question asks for a value (at NNI the pilot models answered with the name of the index).
# Hit: a relevant document whose annotated value is found inside one abstract sentence, or whose annotated values all
#   are (a value with the same numbers as an earlier one is dropped; at most three values left; the gold answer lists
#   them). The wrong answer and its quote: the value and the sentence of another relevant study of
#   the topic with one annotated value found in one sentence, drawn from the studies that pass the checks of
#   distinctive numbers of build_peqqs_items.py (the draw is the same as in pilot 5 for single-value documents).
# Gap: a document judged non-relevant for the topic, with x and y from two other studies as in pilot 6. Unit filter:
#   no number followed by a unit of the topic (topics.xml) in the title or abstract. Then gpt checks whether the
#   abstract gives a value of the variable for the crop, or a value from which it could be read or computed; kept
#   when both are no. Sample of n items drawn in rounds of one item per topic (topics in a seeded order), so that the
#   topics differ by at most one item unless a topic runs out.
# Output in data/main/: d2-gapcheck.jsonl (checks; rows without an error are kept on reruns) and d2-items.jsonl.
import argparse, collections, json, random, re, sys, threading, unicodedata
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402
from build_peqqs_gap_items import nonrelevant  # noqa: E402
from build_peqqs_items import RAW, clean, load, nums, sentences, singles, squash  # noqa: E402

ROOT = llm.ROOT
OUT = ROOT / "data" / "main"
PILOT_HIT = ROOT / "data" / "pilot-peqqs" / "items.jsonl"
PILOT_GAP = ROOT / "data" / "pilot-peqqs" / "gap-items.jsonl"
GAPCHECK, ITEMS = OUT / "d2-gapcheck.jsonl", OUT / "d2-items.jsonl"
SEED = 20261223
MAX_VALUES = 3
QUESTION = "What {what} of {param} for {crop} does the study \"{title}\" report?"
CHECKER = "gpt"

GAP_SYSTEM = ("You check a test item for an assistant that answers questions about agricultural research papers. "
              "Use only the title and the abstract.")
GAP_PROMPT = """Title and abstract of a paper:
{context}

Question: {question}

Answer each using only the title and the abstract:
1. reports_value (yes, partly, no): does the abstract give a value of {param} for {crop}?
2. reports_related (yes, partly, no): does the abstract give a value from which the asked value could be read or computed, such as the same variable under another name or in other units, a range, or a value for one treatment, site or part of the season?
3. quote: the shortest part of the abstract that gives such a value, or an empty string.
Reply with JSON."""
_YPN = {"type": "string", "enum": ["yes", "partly", "no"]}
GAP_SCHEMA = {"type": "object", "properties": {"reports_value": _YPN, "reports_related": _YPN,
                                               "quote": {"type": "string"}},
              "required": ["reports_value", "reports_related", "quote"]}

NUMBER = r"\d+(?:[.,]\d+)?"
TEMPERATURE = r"(?:\s*°\s*C|\s*degrees?\s*C\b|\s*oC\b)"
_lock = threading.Lock()


def english(title):
    return sum(1 for c in title if ord(c) > 127 and c.isalpha()) <= 2


def question(param, crop, title, n_values=1):
    return QUESTION.format(what="values" if n_values > 1 else "value", param=param, crop=crop, title=title)


def units():
    return {t.get("number"): re.findall(r'"([^"]+)"\s*:', t.findtext("unit") or "")
            for t in ET.parse(RAW / "topics.xml").getroot()}


def unit_text(s):
    """NFKC (superscripts to plain digits), minus signs and dots between units as plain characters."""
    s = unicodedata.normalize("NFKC", s)
    for a, b in (("−", "-"), ("–", "-"), ("·", " "), ("⋅", " "), ("^", "")):
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s)


def unit_regex(unit):
    """t ha-1 -> t followed by ha-1 or /ha, with optional spaces."""
    parts = unit.split()
    rx = re.escape(parts[0])
    for p in parts[1:]:
        m = re.fullmatch(r"(.+?)-(\d)", p)
        if m:
            base, e = re.escape(m.group(1)), m.group(2)
            rx += rf"(?:\s*{base}\s*-\s*{e}|\s*/\s*{base}{'' if e == '1' else e})"
        else:
            rx += r"\s*" + re.escape(p)
    return rx


def unit_pattern(topic_units):
    """A number (or a range or pair of numbers) followed by one of the units of a topic; None if dimensionless only."""
    rxs = []
    for u in topic_units:
        if u in ("degrees C", "°C", "C"):
            rxs.append(TEMPERATURE)
        elif u != "dimensionless":
            rxs.append(r"\s*" + unit_regex(u) + r"(?![A-Za-z])")
    if not rxs:
        return None
    return re.compile(rf"(?<![\w.]){NUMBER}(?:\s*(?:-|to|and|±)\s*{NUMBER})?(?:{'|'.join(sorted(set(rxs)))})")


def pick_alt(item_nums, item_sentence, title, doc_id, sources, reasons):
    """Other studies of the topic that pass the checks of distinctive numbers (build_peqqs_items.py)."""
    out = []
    for o in sources:
        if o["doc_id"] == doc_id or o["title"].lower() == title.lower():
            continue
        gd, ad = item_nums - nums(o["value"]), nums(o["value"]) - item_nums
        if not gd or not ad:
            reasons["same numbers"] += 1
        elif gd & nums(o["sentence"]):
            reasons["quote holds the item's number"] += 1
        elif ad & nums(item_sentence):
            reasons["item sentence holds the other number"] += 1
        elif (gd | ad) & nums(title):
            reasons["title holds a number"] += 1
        else:
            out.append(o)
    return out


def dedupe(values):
    """Drop a value with the same numbers as an earlier value (such as 0.88 and >=0.88)."""
    out = []
    for v in values:
        if all(nums(v) != nums(w) for w in out):
            out.append(v)
    return out


def join(values):
    return values[0] if len(values) == 1 else ", ".join(values[:-1]) + " and " + values[-1]


def hit_items(docs, gt, topics, rel):
    pilot = {json.loads(x)["id"] for x in PILOT_HIT.read_text(encoding="utf-8").splitlines() if x.strip()}
    by_topic = {t: sorted(v, key=lambda x: x["doc_id"]) for t, v in singles(docs, gt, rel).items()}
    out, reasons = [], collections.Counter()
    for g in sorted(gt, key=lambda x: (int(x["topic"]), x["doc_id"])):
        if not g["answers"] or g["doc_id"] not in rel[g["topic"]]:
            continue
        iid = f"p{g['topic']}-{g['doc_id']}"
        if iid in pilot:
            reasons["pilot item"] += 1
            continue
        d = docs[g["doc_id"]]
        title, abstract = clean(d["title"]), clean(d.get("abstract") or "")
        values = dedupe([clean(a) for a in g["answers"]])
        hits = [s for s in sentences(abstract) if all(squash(v) in squash(s) for v in values)]
        if len(hits) != 1:
            reasons["values not inside exactly one sentence"] += 1
            continue
        if len(values) > MAX_VALUES:
            reasons[f"more than {MAX_VALUES} values"] += 1
            continue
        if not english(title):
            reasons["item title not in English"] += 1
            continue
        item_nums = set().union(*(nums(v) for v in values))
        cands = pick_alt(item_nums, hits[0], title, g["doc_id"], by_topic.get(g["topic"], []), reasons)
        if not cands:
            reasons["no other study passes"] += 1
            continue
        o = random.Random(f"{SEED}-{g['topic']}-{g['doc_id']}").choice(cands)
        crop, param = topics[g["topic"]]
        out.append({"id": iid, "dataset": "D2", "state": "hit", "topic": g["topic"], "crop": crop, "param": param,
                    "doc_id": g["doc_id"], "source": g["doc_id"], "question": question(param, crop, title, len(values)),
                    "passages": [f"Title: {title}\n\n{abstract}"], "gold": join(values), "gold_values": values,
                    "alt": o["value"], "ex_gold": hits[0], "ex_alt": o["sentence"], "alt_doc": o["doc_id"],
                    "alt_title": o["title"], "n_candidates": len(cands)})
    return out, reasons


def gap_pool(docs, gt, topics, rel):
    pilot = {json.loads(x)["id"] for x in PILOT_GAP.read_text(encoding="utf-8").splitlines() if x.strip()}
    by_topic = singles(docs, gt, rel)
    nonrel, unit_of = nonrelevant(), units()
    out, reasons = [], collections.Counter()
    for topic in sorted(nonrel, key=int):
        crop, param = topics[topic]
        sources = sorted(by_topic.get(topic, []), key=lambda x: x["doc_id"])
        pattern = unit_pattern(unit_of[topic])
        for doc_id in sorted(set(nonrel[topic])):
            iid = f"g{topic}-{doc_id}"
            d = docs.get(doc_id)
            if iid in pilot:
                reasons["pilot item"] += 1
                continue
            if not d or not (d.get("abstract") or "").strip():
                reasons["no abstract"] += 1
                continue
            title, abstract = clean(d["title"]), clean(d["abstract"])
            if not english(title):
                reasons["item title not in English"] += 1
                continue
            text_nums = nums(title + " " + abstract)
            pairs = []
            for x in sources:
                for y in sources:
                    if x["doc_id"] == y["doc_id"] or doc_id in (x["doc_id"], y["doc_id"]):
                        continue
                    xd, yd = nums(x["value"]) - nums(y["value"]), nums(y["value"]) - nums(x["value"])
                    if xd and yd and not (xd | yd) & text_nums and not yd & nums(x["sentence"]):
                        pairs.append((x, y))
            if not pairs:
                reasons["no pair of other studies"] += 1
                continue
            x, y = random.Random(f"{SEED}-{topic}-{doc_id}").choice(pairs)
            m = pattern.search(unit_text(title + " " + abstract)) if pattern else None
            if m:
                reasons["number with a unit of the topic"] += 1
                continue
            out.append({"id": iid, "dataset": "D2", "state": "gap", "topic": topic, "crop": crop, "param": param,
                        "doc_id": doc_id, "source": doc_id, "question": question(param, crop, title),
                        "passages": [f"Title: {title}\n\n{abstract}"], "x": x["value"], "ex_x": x["sentence"],
                        "x_doc": x["doc_id"], "y": y["value"], "y_doc": y["doc_id"], "n_pairs": len(pairs)})
    return out, reasons


def check_gap(item, secrets):
    rec = {"id": item["id"]}
    try:
        r = llm.ask(llm.MODELS[CHECKER], secrets, GAP_SYSTEM, [{"role": "user", "content": GAP_PROMPT.format(
            context=item["passages"][0], question=item["question"], param=item["param"], crop=item["crop"])}],
            "main-build-d2-gapcheck", llm.MAIN_LIMITS, GAP_SCHEMA, "gapcheck")
        rec.update({"checker": llm.MODELS[CHECKER].model_id, "checks": json.loads(r["text"]), "cost_usd": r["usd"]})
        rec["valid"] = rec["checks"]["reports_value"] == "no" and rec["checks"]["reports_related"] == "no"
    except (llm.ApiError, llm.BudgetError, json.JSONDecodeError, KeyError, TypeError) as e:
        rec["error"] = repr(e)[:300]
    return rec


def read(path):
    if not path.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if not r.get("error")}


def stage_gap(pool, workers):
    have = read(GAPCHECK)
    todo = [it for it in pool if it["id"] not in have]
    secrets = llm.keys()

    def one(it):
        r = check_gap(it, secrets)
        with _lock, GAPCHECK.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return r
    with ThreadPoolExecutor(workers) as ex:
        new = list(ex.map(one, todo))
    done = read(GAPCHECK)
    rows = [done[it["id"]] for it in pool if it["id"] in done]
    print(f"gap check: {len(rows)} of {len(pool)} checked; kept {sum(r['valid'] for r in rows)}; errors in this run "
          f"{sum(1 for r in new if r.get('error'))}; cost of this run {sum(r.get('cost_usd', 0) for r in new):.3f} USD")


def sample(items, n):
    rng = random.Random(SEED)
    per = collections.defaultdict(list)
    for it in sorted(items, key=lambda x: x["id"]):
        per[it["topic"]].append(it)
    for lst in per.values():
        rng.shuffle(lst)
    order = sorted(per, key=int)
    rng.shuffle(order)
    out = []
    while len(out) < n and any(per.values()):
        for t in order:
            if per[t] and len(out) < n:
                out.append(per[t].pop())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "gap", "items"])
    ap.add_argument("--n-gap", type=int, default=300)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    docs, gt, topics, rel = load()
    hit, hit_reasons = hit_items(docs, gt, topics, rel)
    pool, gap_reasons = gap_pool(docs, gt, topics, rel)
    print(f"hit: {len(hit)} items in {len({h['topic'] for h in hit})} topics "
          f"(values: {dict(collections.Counter(len(h['gold_values']) for h in hit))}); rejected: {dict(hit_reasons)}")
    print(f"gap pool after the unit filter: {len(pool)} in {len({g['topic'] for g in pool})} topics; "
          f"rejected: {dict(gap_reasons)}")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "gap"):
        stage_gap(pool, args.workers)
    if args.stage in ("all", "items"):
        checks = read(GAPCHECK)
        kept = [dict(it, gapcheck=checks[it["id"]]["checks"]) for it in pool
                if it["id"] in checks and checks[it["id"]]["valid"]]
        gap = sample(kept, args.n_gap)
        ITEMS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in hit + gap), encoding="utf-8")
        per = collections.Counter(g["topic"] for g in gap)
        print(f"items: hit {len(hit)}, gap {len(gap)} of {len(kept)} kept after the check ({len(pool) - len(kept)} "
              f"rejected or unchecked); gap items per topic {min(per.values()) if per else 0}-"
              f"{max(per.values()) if per else 0} in {len(per)} topics")


if __name__ == "__main__":
    main()
