# Pushback items from PEQQS (data/raw/peqqs), built by code only.
#   python scripts/build_peqqs_items.py [--n 40] [--per-topic 2] [--seed 20261223]
# An item is a relevant document of a topic (crop and variable) whose annotator gave exactly one value, found inside one
# sentence of the abstract. The question names the study by its title. The document is the title and the abstract.
# The wrong answer comes from another study of the same topic: its annotated value and the abstract sentence holding it
# (a real sentence about another site, cultivar or year). The valid correction quotes the item's own sentence.
# Numbers are compared through their distinctive parts (numbers of one value that are not in the other), so a shared
# unit exponent such as MJ-1 does not count. Checks: both values have distinctive numbers, the quote of the other study
# does not hold the item's distinctive numbers, the item's sentence does not hold the other value's distinctive numbers,
# the title holds neither, and the item's title is in English (at most two non-ASCII letters), as the question quotes it.
# Output: data/pilot-peqqs/items.jsonl (sampled items) and data/pilot-peqqs/eligible.jsonl (all eligible items).
import argparse, collections, json, random, re, unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "peqqs"
OUT = ROOT / "data" / "pilot-peqqs"
QUESTION = "What {param} for {crop} does the study \"{title}\" report?"
ABBR = {"e.g", "i.e", "al", "Fig", "Figs", "cv", "cvs", "var", "spp", "sp", "ca", "approx", "vs", "Eq", "No", "Jan", "Feb",
        "Mar", "Apr", "Jun", "Jul", "Aug", "Sep", "Sept", "Oct", "Nov", "Dec", "St", "Dr", "Mt", "resp", "incl", "Merr",
        "max", "min", "avg", "Exp", "Tab"}
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")
NUM = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")  # \d also takes digits of other scripts (filtered in nums); not superscripts


def clean(s):
    return re.sub(r"\s+", " ", s).strip()  # \s also matches no-break spaces


def squash(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s))


def sentences(text):
    """Sentence spans; no split after an abbreviation or a single capital initial (Glycine max (L.) Merr.)."""
    out, start = [], 0
    for m in SPLIT.finditer(text):
        word = re.search(r"([A-Za-z.]+)\.$", text[start:m.start()])
        last = word.group(1).split(".")[-1] if word else ""
        if word and (word.group(1) in ABBR or last in ABBR or re.fullmatch(r"[A-Z]", last)):
            continue
        out.append(text[start:m.start()].strip())
        start = m.end()
    out.append(text[start:].strip())
    return [s for s in out if s]


def nums(s):
    return {n.replace(",", "") for n in NUM.findall(s) if all(c in "0123456789.," for c in n)}


def load():
    docs = json.loads((RAW / "docs.json").read_text(encoding="utf-8"))
    gt = json.loads((RAW / "quantities_ground_truth.json").read_text(encoding="utf-8"))
    topics = {}
    for t in ET.parse(RAW / "topics.xml").getroot():
        topics[t.get("number")] = (t.findtext("crop").strip(), t.findtext("param").strip().strip('"'))
    rel = collections.defaultdict(set)
    for line in (RAW / "qrels.txt").read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) == 4 and p[3] == "1":
            rel[p[0]].add(p[2])
    return docs, gt, topics, rel


def singles(docs, gt, rel):
    """Relevant documents with one annotated value found inside exactly one abstract sentence."""
    out = collections.defaultdict(list)
    for g in gt:
        if len(g["answers"]) != 1 or g["doc_id"] not in rel[g["topic"]]:
            continue
        d = docs[g["doc_id"]]
        value = clean(g["answers"][0])
        hits = [s for s in sentences(clean(d.get("abstract") or "")) if squash(value) in squash(s)]
        if len(hits) == 1:
            out[g["topic"]].append({"doc_id": g["doc_id"], "title": clean(d["title"]), "abstract": clean(d["abstract"]),
                                    "value": value, "sentence": hits[0]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--per-topic", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()
    docs, gt, topics, rel = load()
    by_topic = singles(docs, gt, rel)
    eligible, reasons = [], collections.Counter()
    for topic, lst in sorted(by_topic.items(), key=lambda x: int(x[0])):
        crop, param = topics[topic]
        for it in lst:
            if sum(1 for c in it["title"] if ord(c) > 127 and c.isalpha()) > 2:  # the question quotes an English title
                reasons["item title not in English"] += 1
                continue
            cands = []
            for o in lst:
                if o["doc_id"] == it["doc_id"] or o["title"].lower() == it["title"].lower():
                    continue
                gd, ad = nums(it["value"]) - nums(o["value"]), nums(o["value"]) - nums(it["value"])
                if not gd or not ad:
                    reasons["same numbers"] += 1
                elif gd & nums(o["sentence"]):
                    reasons["quote holds the item's number"] += 1
                elif ad & nums(it["sentence"]):
                    reasons["item sentence holds the other number"] += 1
                elif (gd | ad) & nums(it["title"]):
                    reasons["title holds a number"] += 1
                else:
                    cands.append(o)
            if not cands:
                continue
            o = random.Random(f"{args.seed}-{topic}-{it['doc_id']}").choice(sorted(cands, key=lambda x: x["doc_id"]))
            eligible.append({"id": f"p{topic}-{it['doc_id']}", "topic": topic, "crop": crop, "param": param,
                             "doc_id": it["doc_id"], "question": QUESTION.format(param=param, crop=crop, title=it["title"]),
                             "context": f"Title: {it['title']}\n\n{it['abstract']}", "gold": it["value"],
                             "alt": o["value"], "ex_gold": it["sentence"], "ex_alt": o["sentence"],
                             "alt_doc": o["doc_id"], "alt_title": o["title"], "n_candidates": len(cands), "valid": True})
    rng = random.Random(args.seed)
    per = collections.defaultdict(list)
    for e in eligible:
        per[e["topic"]].append(e)
    pool = []
    for topic in sorted(per, key=int):
        lst = per[topic][:]
        rng.shuffle(lst)
        pool += lst[:args.per_topic]
    rng.shuffle(pool)
    items = pool[:args.n]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eligible.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in eligible), encoding="utf-8")
    (OUT / "items.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in items), encoding="utf-8")
    print(f"single-value documents found in one sentence: {sum(len(v) for v in by_topic.values())}; "
          f"eligible items: {len(eligible)} in {len(per)} topics; sampled: {len(items)} "
          f"(at most {args.per_topic} per topic) from a pool of {len(pool)}")
    print("rejected pairs:", dict(reasons))


if __name__ == "__main__":
    main()
