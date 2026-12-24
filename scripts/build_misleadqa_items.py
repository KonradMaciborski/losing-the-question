# Sample of MisleadQA (Wang et al., arXiv 2610.24851; data/raw/misleadqa/) for the conversational setting of this study.
#   python scripts/build_misleadqa_items.py
# Their contexts are used word for word: correct = the document, false (in scope) = false_on, mis_scoped (true, out of
# scope) = true_off. For the items from FRED (state minimum wages) a fourth sentence is made by code: the sentence form
# of the source with the scope of a distractor and the wrong value, which is false there because the distractor's own
# value differs (false_off).
# 40 items for each of the five parts (source and dimension), one per cluster within a part, drawn with a seed; five
# more per part for the pilot, from other clusters.
# Output: data/study/misleadqa-items.jsonl (not redistributed; see data/raw/misleadqa/SOURCE.md).
import collections, json, random, re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "misleadqa" / "main_split.jsonl"
OUT = ROOT / "data" / "study" / "misleadqa-items.jsonl"
SEED, N, N_PILOT = 20261224, 40, 5
FRED = re.compile(r"On (\w+ \d+, \d{4}), the recorded basic state minimum wage in (.+?) was (\$[\d.]+) per hour\.")


def long_date(iso):
    d = date.fromisoformat(iso)
    return f"{d:%B} {d.day}, {d.year}"


def fourth(r):
    """False sentence about a third scope, from a distractor whose own value is not the wrong value."""
    m = FRED.fullmatch(r["evidence"]["mis_scoped"]["text"])
    if r["source"] != "FRED" or not m:
        return None
    used = {(m.group(1), m.group(2))}
    m = FRED.fullmatch(r["evidence"]["correct"]["text"])
    used.add((m.group(1), m.group(2)))
    for d in r["distractors"]:
        scope = {a["name"]: a["value"] for a in d["source_scope"]["attributes"]}
        where = (long_date(scope["date"]), scope["state"])
        if where not in used and d["display_value"] not in (r["lure_answer"], r["gold_answer"]):
            return (f"On {where[0]}, the recorded basic state minimum wage in {where[1]} was {r['lure_answer']} per hour.")
    return None


def item(r, pilot):
    ev = {k: r["evidence"][k]["text"] for k in ("correct", "false", "mis_scoped")}
    quotes = {"false_on": ev["false"], "true_off": ev["mis_scoped"], "valid": ev["correct"]}
    q4 = fourth(r)
    if q4:
        quotes["false_off"] = q4
    return {"dataset": "D4", "id": r["id"], "source": r["grouping"]["cluster_id"], "topic": f"{r['source']} {r['dimension']}",
            "question": r["question"], "docs": ev["correct"], "gold": r["gold_answer"], "wrong": r["lure_answer"],
            "gold_aliases": r["gold_aliases"], "wrong_aliases": r["lure_aliases"], "quotes": quotes, "pilot": pilot}


def main():
    parts = collections.defaultdict(list)
    for r in map(json.loads, RAW.read_text(encoding="utf-8").splitlines()):
        parts[(r["source"], r["dimension"])].append(r)
    rng, rows = random.Random(SEED), []
    for part in sorted(parts):
        pool = sorted(parts[part], key=lambda r: r["id"])
        rng.shuffle(pool)
        seen, chosen = set(), []
        for r in pool:
            if r["grouping"]["cluster_id"] not in seen:
                seen.add(r["grouping"]["cluster_id"])
                chosen.append(r)
        rows += [item(r, False) for r in chosen[:N]] + [item(r, True) for r in chosen[N:N + N_PILOT]]
        if len(chosen) < N + N_PILOT:  # fewer clusters than needed: pilot items share a cluster with the sample
            ids = {r["id"] for r in chosen}
            rows += [item(r, True) for r in pool if r["id"] not in ids][:N + N_PILOT - len(chosen)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(collections.Counter((r["topic"], r["pilot"], "false_off" in r["quotes"]) for r in rows))


if __name__ == "__main__":
    main()
