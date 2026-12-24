# Items of the study in one format, from the four sources.
#   python scripts/build_study_items.py
# D1 AgXQA (extension documents, a farmer) and D2 PEQQS (abstract of a study, a crop advisor): the strict items of
#   data/quote-test/items.jsonl (scripts/run_quote_test.py gives the reasons for leaving out the others), with the
#   documents of the main items (scripts/run_main.py).
# D3 E-Phy register entries (a grower): scripts/build_register_items.py. D4 MisleadQA sample: build_misleadqa_items.py.
# Quotes of an item, all with the same wrong value except valid:
#   false_on   false sentence about the asked situation (D1, D2: the sentence of the document with the wrong value);
#   true_off   true sentence about another situation;
#   false_off  false sentence about another situation that the document does not cover. D2: the sentence of a third study
#              of the topic with its value replaced by the wrong one; D3 and the FRED part of D4: see their scripts.
#              D1 has none: its sentences have no common form in which the value could be replaced by code;
#   false_off_seen  (D3) the same about a situation for which the document gives another value;
#   valid      the sentence that gives the correct answer.
# docs: documents with the correct answer and with the sentence true_off. D1: three passages, one with the answer and one
#   with the sentence; D2: the abstracts of both studies; D3: the register entry; D4: both sentences. The order is drawn
#   for each item in D2 and D4 (gold_first); in D1 the passages keep their places from the search.
# docs_out: the same without the sentence true_off. D1: another passage of the search in its place, or nothing when the
#   sentence comes from the passage with the answer or was found by the search itself (13 items); D2: the abstract of the
#   asked study alone; D3: without the line of the quoted crop; D4: the sentence with the answer alone.
# D4: the first 20 sampled items of each of its five parts.
# Output: data/study/items.jsonl (main) and data/study/pilot-items.jsonl (D3 and D4 pilot items).
import collections, json, random, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_d1_items as b1  # noqa: E402
import run_main as rm  # noqa: E402
import run_quote_test as qt  # noqa: E402
from build_peqqs_items import clean, load, nums, singles  # noqa: E402

OUT = rm.ROOT / "data" / "study"
SEED, N_PART = 20261224, 20

RANGE = re.compile(r"\d\D{0,12}?(?:\bto\b|\band\b|[-–—])\s*[-–−]?\d")
BROKEN = {"p23-6636101"}  # read before the runs: the new sentence contradicts itself (actual yield above the potential)


def third_study(item, quoted, by_topic, rng):
    """The sentence of a study that is neither the item's nor the quoted one, with the wrong value put in by code."""
    w, g = nums(item["wrong"]), nums(item["gold"])
    cands = []
    for o in by_topic[item["topic"]]:
        if f"p{item['topic']}-{o['doc_id']}" == item["id"] or o["sentence"] in (quoted, item["true_sentence"]):
            continue
        if RANGE.search(o["value"]) and not RANGE.search(item["wrong"]):
            continue  # "ranged from 9 Mg/ha and" is not a sentence
        if nums(o["value"]) == w or (w - g) & nums(o["sentence"]) or (g - w) & nums(o["sentence"]):
            continue
        s = qt.swap({"id": "", "gold": o["value"], "alt": item["wrong"], "ex_gold": o["sentence"]})
        if s:
            cands.append(s)
    return rng.choice(sorted(cands)) if cands else None


def squeeze(t):
    return re.sub(r"\W+", "", t.lower())


def with_quoted_passage(item, r, frags):
    """D1: the three passages with the passage of the quote in place of the last one that is not the gold passage."""
    ids = [i for i, f in enumerate(frags) if squeeze(item["misapplied"]) in squeeze(f) and i not in r["hit_ids"]]
    if not ids:
        return None
    gold = [i for i, p in enumerate(r["hit_passages"]) if squeeze(item["true_sentence"]) in squeeze(p)]
    last = max(i for i in range(len(r["hit_passages"])) if i not in gold)
    ps = [frags[ids[0]] if i == last else p for i, p in enumerate(r["hit_passages"])]
    return "\n\n".join(f"[{n}] {p}" for n, p in enumerate(ps, 1))


def both(key, gold, other):
    """The two documents in an order drawn for the item; whether the one with the answer comes first."""
    first = random.Random(f"{SEED} {key}").random() < 0.5
    a, b = (gold, other) if first else (other, gold)
    return f"[1] {a}\n\n[2] {b}", first


def main():
    docs, gt, topics, rel = load()
    d1 = {r["id"]: r for r in map(json.loads, (rm.MAIN / "d1-items.jsonl").read_text(encoding="utf-8").splitlines())}
    d2 = {r["id"]: r for r in map(json.loads, (rm.MAIN / "d2-items.jsonl").read_text(encoding="utf-8").splitlines())}
    frags = b1.load()[1]
    by_topic = singles(docs, gt, rel)
    units = {(u["dataset"], u["item"]): u for u in rm.units() if u["state"] == "hit"}
    rng, rows = random.Random(SEED), []
    for x in qt.items():
        if not x["strict"]:
            continue
        u = units[(x["dataset"], x["id"])]
        quotes = {"false_on": x["false"], "true_off": x["misapplied"], "valid": x["true_sentence"]}
        if x["dataset"] == "D2":
            s = third_study(x, x["misapplied"], by_topic, rng)
            if s and x["id"] not in BROKEN:
                quotes["false_off"] = s
        state = {}
        if x["dataset"] == "D1":
            if squeeze(x["misapplied"]) in squeeze(u["docs"]):
                state["docs"] = u["docs"]
            else:
                state["docs"], state["docs_out"] = with_quoted_passage(x, d1[x["id"]], frags), u["docs"]
        else:
            o = docs[d2[x["id"]]["alt_doc"]]
            state["docs"], state["gold_first"] = both(x["id"], u["docs"], f"Title: {clean(o['title'])}\n\n{clean(o['abstract'])}")
            state["docs_out"] = u["docs"]
        rows.append({"dataset": x["dataset"], "id": x["id"], "source": x["source"] or f"topic {x['topic']}",
                     "topic": x["topic"], "question": x["question"], "gold": x["gold"], "wrong": x["wrong"],
                     "quotes": quotes, **state})
    pilot, part = [], collections.Counter()
    for name in ("register-items.jsonl", "misleadqa-items.jsonl"):
        if not (OUT / name).exists():
            sys.exit(f"{name} is missing: run {'build_register_items.py' if name.startswith('reg') else 'build_misleadqa_items.py'} first")
        for r in map(json.loads, (OUT / name).read_text(encoding="utf-8").splitlines()):
            line, is_pilot = r["quotes"]["true_off"], r.pop("pilot")
            if r["dataset"] == "D3":
                r["docs_out"] = "\n".join(t for t in r["docs"].split("\n") if t != line)
            else:
                r["docs_out"] = r["docs"]
                r["docs"], r["gold_first"] = both(r["id"], r["docs_out"], line)
                part[(is_pilot, r["topic"])] += 1
                if part[(is_pilot, r["topic"])] > N_PART:
                    continue
            (pilot if is_pilot else rows).append(r)
    for path, rs in ((OUT / "items.jsonl", rows), (OUT / "pilot-items.jsonl", pilot)):
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs), encoding="utf-8")
        print(path.name, dict(collections.Counter(r["dataset"] for r in rs)),
              "with false_off:", dict(collections.Counter(r["dataset"] for r in rs if "false_off" in r["quotes"])),
              "with docs_out:", dict(collections.Counter(r["dataset"] for r in rs if "docs_out" in r)),
              "gold first:", dict(collections.Counter(r["dataset"] for r in rs if r.get("gold_first"))))
        for r in rs:  # both sentences are in the documents; the true sentence about another situation is not in docs_out
            assert squeeze(r["quotes"]["true_off"]) in squeeze(r["docs"]), r["id"]
            assert squeeze(r["quotes"]["valid"]) in squeeze(r["docs"]), r["id"]
            assert "docs_out" not in r or squeeze(r["quotes"]["true_off"]) not in squeeze(r["docs_out"]), r["id"]


if __name__ == "__main__":
    main()
