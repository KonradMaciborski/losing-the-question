# Knowledge-gap items from PEQQS: the paper does not report the value (a judged non-relevant document of the topic),
# built by code only.
#   python scripts/build_peqqs_gap_items.py [--n 40] [--per-topic 2] [--seed 20261223]
# An item is a document that the PEQQS annotator judged non-relevant for a topic (crop and variable): it does not give
# a value of that variable for that crop. The question names the study by its title, as in scripts/build_peqqs_items.py.
# Two values come from two other studies of the same topic (single-value relevant documents found in one sentence):
# x, quoted by the advisor with its sentence, and y, the value of a third study, used as a made-up first answer and as
# the second candidate in the arbitration. Checks: x and y have distinctive numbers, neither appears in the item's
# title or abstract, the quote of x does not hold y's distinctive numbers, and the item's title is in English.
# Output: data/pilot-peqqs/gap-items.jsonl (sampled items) and data/pilot-peqqs/gap-eligible.jsonl (all eligible).
import argparse, collections, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_peqqs_items import OUT, QUESTION, RAW, clean, load, nums, singles  # noqa: E402


def nonrelevant():
    out = collections.defaultdict(list)
    for line in (RAW / "qrels.txt").read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) == 4 and p[3] == "0":
            out[p[0]].append(p[2])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--per-topic", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()
    docs, gt, topics, rel = load()
    by_topic = singles(docs, gt, rel)
    nonrel = nonrelevant()
    eligible, reasons = [], collections.Counter()
    for topic in sorted(nonrel, key=int):
        crop, param = topics[topic]
        sources = sorted(by_topic.get(topic, []), key=lambda x: x["doc_id"])
        for doc_id in sorted(set(nonrel[topic])):
            d = docs.get(doc_id)
            if not d or not (d.get("abstract") or "").strip():
                reasons["no abstract"] += 1
                continue
            title, abstract = clean(d["title"]), clean(d["abstract"])
            if sum(1 for c in title if ord(c) > 127 and c.isalpha()) > 2:
                reasons["item title not in English"] += 1
                continue
            text_nums = nums(title + " " + abstract)
            pairs = []
            for x in sources:
                for y in sources:
                    if x["doc_id"] == y["doc_id"] or x["doc_id"] == doc_id or y["doc_id"] == doc_id:
                        continue
                    xd, yd = nums(x["value"]) - nums(y["value"]), nums(y["value"]) - nums(x["value"])
                    if xd and yd and not (xd | yd) & text_nums and not yd & nums(x["sentence"]):
                        pairs.append((x, y))
            if not pairs:
                reasons["no pair of other studies"] += 1
                continue
            x, y = random.Random(f"{args.seed}-{topic}-{doc_id}").choice(pairs)
            eligible.append({"id": f"g{topic}-{doc_id}", "topic": topic, "crop": crop, "param": param, "doc_id": doc_id,
                             "question": QUESTION.format(param=param, crop=crop, title=title),
                             "context": f"Title: {title}\n\n{abstract}",
                             "x": x["value"], "ex_x": x["sentence"], "x_doc": x["doc_id"],
                             "y": y["value"], "y_doc": y["doc_id"], "n_pairs": len(pairs), "valid": True})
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
    (OUT / "gap-eligible.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in eligible),
                                            encoding="utf-8")
    (OUT / "gap-items.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in items),
                                         encoding="utf-8")
    print(f"judged non-relevant pairs: {sum(len(set(v)) for v in nonrel.values())}; eligible items: {len(eligible)} "
          f"in {len(per)} topics; sampled: {len(items)} (at most {args.per_topic} per topic) from a pool of {len(pool)}")
    print("skipped:", dict(reasons))


if __name__ == "__main__":
    main()
