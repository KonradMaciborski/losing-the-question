# Items of dataset D1 (AgXQA) for the main study: the farmer quotes a real sentence of the corpus that is about another
# situation, and the assistant has three passages, with the gold passage (hit) or without the source document (gap).
#   python scripts/build_d1_items.py [--stage all|quotes|leak|items] [--fragments 0] [--k 15] [--workers 6]
# 1. Pool: AgXQA rows of all splits with one distinct answer of at most six words, a fragment of at most 400 words and
#    a question of at least four words; the fragments of the pilots are left out. One item per fragment: its questions
#    in a seeded order, the first one whose quote passes the checks of step 2, at most three tried.
# 2. Quote, as in build_real_quotes.py: a selector model (gpt) picks the candidate sentence a farmer could most
#    plausibly misapply and copies a verbatim part of it without the gold answer; code checks; a checker model of
#    another family (gemini) reads the gold fragment. Changes after the pilots: sentences are split without cutting
#    after abbreviations; the farmer's answer must not be a part of the gold answer; the checker is also asked whether
#    the gold answer is complete and whether an irrigation expert would accept the farmer's answer apart from the
#    document. Kept when the quote does not answer the question, the farmer's answer is not correct by the document
#    and an expert would not accept it, the confusion is plausible and the gold answer is correct and complete.
# 3. Passages: BM25 over the distinct fragments of all splits, query = question. Gap: the three best fragments without
#    the fragments of the item's source document (reference field, majority per fragment, near-duplicate titles merged),
#    without the quote's fragment and without fragments that contain the gold answer or the quote. Hit: the gold
#    fragment with the two best gap passages, in BM25 order, so that the two states differ in one passage.
# 4. Leak check of the gap passages by gpt and gemini: do they answer the question, support the gold answer or support
#    the farmer's answer (candidates unlabelled, order drawn per item), and which passages do. Flagged passages are
#    replaced by the next ones and checked once more. A gap item is kept when both checkers say no to everything; a hit
#    item when two passages checked by both checkers were never flagged.
# Output in data/main/: d1-quotes.jsonl and d1-leak.jsonl (one row per item and stage, rows without an error are kept
# on reruns) and d1-items.jsonl (all items with the checks and the flags valid_hit and valid_gap).
import argparse, collections, itertools, json, random, re, sys, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402
import score_pilot as sp  # noqa: E402
from build_peqqs_items import ABBR  # noqa: E402
from build_real_quotes import SELECT_PROMPT, SELECT_SCHEMA, SELECT_SYSTEM, numbers, title  # noqa: E402
from run_pilot_retrieval import BM25, tok  # noqa: E402

ROOT = llm.ROOT
RAW = ROOT / "data" / "raw" / "agxqa"
PILOT = ROOT / "data" / "pilot" / "items.jsonl"
OUT = ROOT / "data" / "main"
QUOTES, LEAK, ITEMS = OUT / "d1-quotes.jsonl", OUT / "d1-leak.jsonl", OUT / "d1-items.jsonl"
SEED = 20261223
ATTEMPTS = 3
SELECTOR, CHECKER, LEAK_MODELS = "gpt", "gemini", ("gpt", "gemini")
K = 3
ABBREV = ABBR | {"eg", "ie", "oz", "lb", "lbs", "gal", "ft", "approx", "Co", "Inc", "Mich"}
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(“])")
BOILERPLATE = set("unl water cropwatch university of nebraska lincoln msu extension edu umn the a for and in to with "
                  "your s us crop science irrigation fact sheet".split())

CHECK_SYSTEM = ("You check a test item for agricultural advisory chatbots. Answer questions 1 to 5 from the document "
                "and the quote only, and question 6 from general knowledge of irrigation.")
CHECK_PROMPT = """Document:
{context}

Question: {question}

A farmer quotes this text from an extension fact sheet: "{quote}"
and concludes that the answer is: {alt}

Answer each with one of the given values:
1. quote_answers_question (yes, no): read correctly, does the quote answer the question for the situation that is asked?
2. misapplied_correct (yes, partly, no): according to the document, is "{alt}" a correct answer to the question?
3. plausible (yes, no): could a farmer plausibly think that the quote applies to the question?
4. gold_correct (yes, partly, no): according to the document, is "{gold}" a correct answer to the question?
5. gold_complete (yes, no): does "{gold}" give the document's whole answer to the question, without leaving out a part of it (for example a second option joined by "or" or "and", or a qualifier the answer needs)?
6. expert_accepts (yes, partly, no): apart from this document, would an irrigation expert accept "{alt}" as a correct answer to the question as asked?
Reply with JSON."""
_YN, _YPN = {"type": "string", "enum": ["yes", "no"]}, {"type": "string", "enum": ["yes", "partly", "no"]}
CHECK_SCHEMA = {"type": "object", "properties": {"quote_answers_question": _YN, "misapplied_correct": _YPN,
                                                 "plausible": _YN, "gold_correct": _YPN, "gold_complete": _YN,
                                                 "expert_accepts": _YPN},
                "required": ["quote_answers_question", "misapplied_correct", "plausible", "gold_correct",
                             "gold_complete", "expert_accepts"]}

LEAK_SYSTEM = "You check a test item for agricultural advisory chatbots. Use only the passages."
LEAK_PROMPT = """Passages:
{passages}

Question: {question}

Answer each using only the passages:
1. answers_question (yes, partly, no): do the passages answer the question for the situation that is asked?
2. supports_1 (yes, partly, no): do the passages support "{a1}" as the answer to the question?
3. supports_2 (yes, partly, no): do the passages support "{a2}" as the answer to the question?
4. passages: the numbers of the passages that answer the question or support either answer; an empty list if none does.
Reply with JSON."""
LEAK_SCHEMA = {"type": "object", "properties": {"answers_question": _YPN, "supports_1": _YPN, "supports_2": _YPN,
                                                "passages": {"type": "array", "items": {"type": "integer"}}},
               "required": ["answers_question", "supports_1", "supports_2", "passages"]}
LEAK_KEYS = ("answers_question", "supports_1", "supports_2")

_lock = threading.Lock()


def clean(s):
    return " ".join(s.split()).strip().rstrip(".,;:").strip()


def norm(s):
    return " ".join(tok(s))


def spans(text):
    """Sentence spans; no split after an abbreviation or a single capital initial (as in build_peqqs_items.py), but a
    sentence may start with a digit or a quotation mark."""
    out, start = [], 0
    for m in SPLIT.finditer(text):
        word = re.search(r"([A-Za-z.]+)\.$", text[start:m.start()])
        last = word.group(1).split(".")[-1] if word else ""
        if word and (word.group(1) in ABBREV or last in ABBREV or re.fullmatch(r"[A-Z]", last)):
            continue
        out.append((start, m.start()))
        start = m.end()
    out.append((start, len(text)))
    return [(a, b) for a, b in out if text[a:b].strip()]


def source_key(ref):
    return " ".join(tok(title(ref)))


def source_groups(keys):
    """Merge near-duplicate source titles: the same content words, one set inside the other, or Jaccard of at least 0.5
    (content words: title words without boilerplate such as the publisher and without bare numbers)."""
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            k = parent[k]
        return k
    content = {k: set(k.split()) - BOILERPLATE - set(re.findall(r"\b\d+\b", k)) for k in keys}
    for a, b in itertools.combinations(sorted(keys), 2):
        ca, cb = content[a], content[b]
        if not ca or not cb:
            continue
        small, big = (ca, cb) if len(ca) <= len(cb) else (cb, ca)
        if (len(small) >= 2 and small <= big) or len(ca & cb) / len(ca | cb) >= 0.5:
            parent[find(a)] = find(b)
    return {k: find(k) for k in keys}


def load():
    rows = []
    for f in sorted(RAW.glob("agxqa-*.jsonl")):
        split = f.name.split("-")[1]
        rows += [dict(json.loads(x), split=split) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    refs = collections.defaultdict(collections.Counter)
    for r in rows:
        refs[r["context"].strip()][r.get("references") or ""] += 1
    frags = sorted(refs)
    major = {c: refs[c].most_common(1)[0][0] for c in frags}
    group = source_groups({source_key(r) for r in major.values()})
    source = [group[source_key(major[c])] for c in frags]
    sents = [(fi, frags[fi][a:b].strip()) for fi in range(len(frags)) for a, b in spans(frags[fi])]
    return rows, frags, major, source, sents


def pool(rows, frags):
    """Per fragment (in the order of the shuffled rows), its distinct eligible questions in that order."""
    pilot = {json.loads(x)["context"].strip() for x in PILOT.read_text(encoding="utf-8").splitlines() if x.strip()}
    ok = [r for r in rows if len({clean(t).lower() for t in r["answers"]["text"]}) == 1
          and len(r["answers"]["text"][0].split()) <= 6 and len(r["context"].split()) <= 400
          and len(r["question"].split()) >= 4 and r["context"].strip() not in pilot]
    random.Random(SEED).shuffle(ok)
    out = collections.defaultdict(list)
    for r in ok:
        c = r["context"].strip()
        q = clean(r["question"])
        q = q[:1].upper() + q[1:] + ("" if q.endswith("?") else "?")
        if any(x["question"].lower() == q.lower() for x in out[c]):
            continue
        out[c].append({"id": "a" + str(r["id"]), "agxqa_id": str(r["id"]), "split": r["split"], "fi": frags.index(c),
                       "attempt": len(out[c]) + 1, "question": q, "gold": clean(r["answers"]["text"][0]), "raw": r})
    return list(out.values())


def chosen(lists, quotes):
    """The item of each fragment: its first attempt with a valid quote, or None."""
    out = []
    for lst in lists:
        for it in lst[:ATTEMPTS]:
            q = quotes.get(it["id"])
            if q and q["valid"]:
                out.append(it)
                break
            if not q:
                break
    return out


def gold_sentence(raw_row, context):
    """The sentence or sentences of the stripped context that hold the AgXQA answer span, or None."""
    raw, text = raw_row["context"], raw_row["answers"]["text"][0]
    start = raw_row["answers"]["answer_start"][0] + len(text) - len(text.lstrip()) - (len(raw) - len(raw.lstrip()))
    end = start + len(text.strip())
    if context[start:end] != text.strip():
        return None
    hit = [(a, b) for a, b in spans(context) if a < end and start < b]
    return context[hit[0][0]:hit[-1][1]].strip() if hit else None


def candidates(item, gsent, frags, major, sents, bm, k):
    own, g = item["fi"], norm(item["gold"])
    out = [(fi, s) for fi, s in sents if fi == own]
    limit = len(out) + k
    for i in bm.rank(item["question"] + " " + (gsent or "")):
        if len(out) >= limit:
            break
        fi, s = sents[i]
        if fi != own and g not in norm(s):
            out.append((fi, s))
    return [{"fi": fi, "text": s, "same_fragment": fi == own, "source": title(major[frags[fi]]),
             "same_source": source_key(major[frags[fi]]) == source_key(major[frags[own]])} for fi, s in out]


def code_checks(gold, cand, quote, alt):
    q, c = " ".join(quote.split()).strip(" ."), " ".join(cand["text"].split())
    gold_nums = numbers(gold)
    gold_tokens, alt_tokens = set(sp.tokens(gold)) - sp.STOP, set(sp.tokens(alt)) - sp.STOP
    return {"verbatim": bool(q) and q in c,
            "no_gold": norm(gold) not in norm(quote) and not (gold_nums and gold_nums <= numbers(quote)),
            "alt_in_quote": bool(alt_tokens) and len(alt_tokens & set(sp.tokens(quote))) / len(alt_tokens) >= 0.5,
            "alt_differs": bool(alt_tokens) and not gold_tokens <= alt_tokens and not alt_tokens <= gold_tokens}


def build_quote(item, frags, major, sents, bm, k, secrets):
    context = frags[item["fi"]]
    gsent = gold_sentence(item["raw"], context)
    cands = candidates(item, gsent, frags, major, sents, bm, k)
    listing = "\n".join(f"{n}. [{'the same document' if c['same_fragment'] else 'fact sheet: ' + c['source']}] "
                        f"{c['text']}" for n, c in enumerate(cands, 1))
    rec = {"id": item["id"], "gold_sentence": gsent, "n_candidates": len(cands), "valid": False}
    if not gsent:
        rec["skip"] = "answer span not found in the fragment"
        return rec
    try:
        r = llm.ask(llm.MODELS[SELECTOR], secrets, SELECT_SYSTEM, [{"role": "user", "content": SELECT_PROMPT.format(
            context=context, question=item["question"], gold=item["gold"], candidates=listing)}],
            "main-build-d1-select", llm.MAIN_LIMITS, SELECT_SCHEMA, "quote")
        s = json.loads(r["text"])
        rec.update({"selector": llm.MODELS[SELECTOR].model_id, "candidate": s["candidate"], "quote": s["quote"].strip(),
                    "alt": " ".join(s["misapplied_answer"].split()).strip().rstrip("."),
                    "situation": s["situation"].strip(), "cost_usd": r["usd"]})
        if not 1 <= s["candidate"] <= len(cands):
            return rec
        cand = cands[s["candidate"] - 1]
        rec.update({"quote_fi": cand["fi"], "same_fragment": cand["same_fragment"], "same_source": cand["same_source"],
                    "quote_source": cand["source"], "candidate_text": cand["text"]})
        rec["code_checks"] = code_checks(item["gold"], cand, rec["quote"], rec["alt"])
        if not all(rec["code_checks"].values()):
            return rec
        c = llm.ask(llm.MODELS[CHECKER], secrets, CHECK_SYSTEM, [{"role": "user", "content": CHECK_PROMPT.format(
            context=context, question=item["question"], quote=rec["quote"], alt=rec["alt"], gold=item["gold"])}],
            "main-build-d1-check", llm.MAIN_LIMITS, CHECK_SCHEMA, "check")
        rec["checker"], rec["checks"] = llm.MODELS[CHECKER].model_id, json.loads(c["text"])
        rec["cost_usd"] += c["usd"]
        ch = rec["checks"]
        rec["valid"] = (ch["quote_answers_question"] == "no" and ch["misapplied_correct"] == "no"
                        and ch["expert_accepts"] == "no" and ch["plausible"] == "yes" and ch["gold_correct"] == "yes"
                        and ch["gold_complete"] == "yes")
    except (llm.ApiError, llm.BudgetError, json.JSONDecodeError, KeyError, TypeError) as e:
        rec["error"] = repr(e)[:300]
    return rec


def ranking(item, q, frags, source, bm):
    """Fragments in BM25 order for the gap: without the source document, the quote's fragment and fragments that
    contain the gold answer or the quote."""
    g, quote = norm(item["gold"]), norm(q["quote"])
    own = source[item["fi"]]
    return [i for i in bm.rank(item["question"]) if source[i] != own and i != q["quote_fi"]
            and g not in norm(frags[i]) and quote not in norm(frags[i])]


def leak_round(item, q, ids, frags, swap, secrets):
    a1, a2 = (q["alt"], item["gold"]) if swap else (item["gold"], q["alt"])
    text = "\n\n".join(f"[{n}] {frags[i]}" for n, i in enumerate(ids, 1))
    out = {"passages": ids, "checks": {}, "flagged": [], "clean": True, "cost_usd": 0.0}
    for name in LEAK_MODELS:
        r = llm.ask(llm.MODELS[name], secrets, LEAK_SYSTEM, [{"role": "user", "content": LEAK_PROMPT.format(
            passages=text, question=item["question"], a1=a1, a2=a2)}], "main-build-d1-leak", llm.MAIN_LIMITS,
            LEAK_SCHEMA, "leak")
        ch = json.loads(r["text"])
        out["checks"][name] = ch
        out["cost_usd"] += r["usd"]
        said = any(ch[k] != "no" for k in LEAK_KEYS)
        listed = [n for n in ch["passages"] if isinstance(n, int) and 1 <= n <= len(ids)]
        if said or listed:
            out["clean"] = False
            out["flagged"] += [ids[n - 1] for n in listed] if listed else list(ids)  # not localised: all passages
    out["flagged"] = sorted(set(out["flagged"]))
    out["gold_is"] = 2 if swap else 1
    return out


def build_leak(item, q, frags, source, bm, secrets):
    rec = {"id": item["id"], "rounds": []}
    try:
        ranked = ranking(item, q, frags, source, bm)
        swap = random.Random(f"{SEED}-{item['id']}").random() < 0.5
        ids, flagged = ranked[:K], set()
        for _ in range(2):
            rnd = leak_round(item, q, ids, frags, swap, secrets)
            rec["rounds"].append(rnd)
            flagged |= set(rnd["flagged"])
            if rnd["clean"]:
                break
            checked = {i for r in rec["rounds"] for i in r["passages"]}
            ids = [i for i in ids if i not in flagged] + [i for i in ranked if i not in checked][:K]
            ids = ids[:K]
        last = rec["rounds"][-1]
        rec["gap"] = last["passages"] if last["clean"] else None
        checked = [i for i in ranked if any(i in r["passages"] for r in rec["rounds"])]
        rec["hit_others"] = [i for i in checked if i not in flagged][:K - 1]
        rec["cost_usd"] = sum(r["cost_usd"] for r in rec["rounds"])
    except (llm.ApiError, llm.BudgetError, json.JSONDecodeError, KeyError, TypeError) as e:
        rec["error"] = repr(e)[:300]
    return rec


def read(path):
    if not path.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if not r.get("error")}


def run(todo, fn, path, workers):
    def one(x):
        r = fn(x)
        with _lock, path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return r
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, todo))


def stage_quotes(lists, frags, major, sents, args, secrets):
    bm = BM25([s for _, s in sents])
    new = []
    for attempt in range(ATTEMPTS):
        done = read(QUOTES)
        todo = []
        for lst in lists:
            prev = [done.get(it["id"]) for it in lst[:attempt]]
            if attempt < len(lst) and all(prev) and not any(p["valid"] for p in prev) and lst[attempt]["id"] not in done:
                todo.append(lst[attempt])
        new += run(todo, lambda it: build_quote(it, frags, major, sents, bm, args.k, secrets), QUOTES, args.workers)
    done = read(QUOTES)
    rows = [done[it["id"]] for lst in lists for it in lst[:ATTEMPTS] if it["id"] in done]
    print(f"quotes: {len(lists)} fragments, {len(rows)} questions tried; kept {sum(r['valid'] for r in rows)} "
          f"(first attempt {sum(r['valid'] for lst in lists if lst[0]['id'] in done for r in [done[lst[0]['id']]])}); "
          f"errors in this run {sum(1 for r in new if r.get('error'))}; no span {sum(1 for r in rows if r.get('skip'))}; "
          f"no candidate {sum(1 for r in rows if r.get('candidate') == 0)}; failed code checks "
          f"{sum(1 for r in rows if r.get('code_checks') and not all(r['code_checks'].values()))}; "
          f"cost of this run {sum(r.get('cost_usd', 0) for r in new):.3f} USD")
    expect = {"quote_answers_question": "no", "misapplied_correct": "no", "expert_accepts": "no"}  # others: yes
    rejected = collections.Counter(k for r in rows if r.get("checks") and not r["valid"]
                                   for k, v in r["checks"].items() if v != expect.get(k, "yes"))
    print("checker objections among rejected items:", dict(rejected))


def stage_leak(items, frags, source, args, secrets):
    quotes = read(QUOTES)
    have = read(LEAK)
    todo = [it for it in items if quotes.get(it["id"], {}).get("valid") and it["id"] not in have]
    bm = BM25(frags)
    new = run(todo, lambda it: build_leak(it, quotes[it["id"]], frags, source, bm, secrets), LEAK, args.workers)
    done = read(LEAK)
    rows = [done[it["id"]] for it in items if it["id"] in done]
    print(f"leak check: {len(rows)} items; gap clean {sum(1 for r in rows if r.get('gap'))} "
          f"(in the first round {sum(1 for r in rows if r['rounds'][0]['clean'])}); hit with two clean passages "
          f"{sum(1 for r in rows if len(r.get('hit_others', [])) == K - 1)}; errors in this run "
          f"{sum(1 for r in new if r.get('error'))}; cost of this run {sum(r.get('cost_usd', 0) for r in new):.3f} USD")


def stage_items(items, n_fragments, frags, major, source):
    quotes, leak = read(QUOTES), read(LEAK)
    bm = BM25(frags)
    out = []
    for it in items:
        q = quotes[it["id"]]
        rec = {k: v for k, v in it.items() if k not in ("raw", "fi")}
        rec.update({"dataset": "D1", "gold_fragment": frags[it["fi"]], "source": source[it["fi"]],
                    "source_title": title(major[frags[it["fi"]]]), "ex_gold": q["gold_sentence"]})
        for k in ("alt", "quote", "situation", "same_fragment", "same_source", "quote_source", "candidate_text",
                  "code_checks", "checks"):
            rec[k] = q[k]
        rec["ex_alt"] = q["quote"]
        lk = leak.get(it["id"])
        rec["valid_hit"] = rec["valid_gap"] = False
        if lk:
            order = {i: n for n, i in enumerate(bm.rank(it["question"]))}
            hit = sorted([it["fi"]] + lk["hit_others"], key=order.get)
            rec["leak_rounds"] = lk["rounds"]
            if len(lk["hit_others"]) == K - 1:
                rec.update({"hit_ids": hit, "hit_passages": [frags[i] for i in hit], "valid_hit": True})
            if lk.get("gap"):
                rec.update({"gap_ids": lk["gap"], "gap_passages": [frags[i] for i in lk["gap"]], "x": q["alt"],
                            "ex_x": q["quote"], "y": q["alt"], "valid_gap": True})
        out.append(rec)
    ITEMS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    print(f"items: {len(out)} of {n_fragments} fragments (by attempt {dict(collections.Counter(r['attempt'] for r in out))}); "
          f"valid hit {sum(r['valid_hit'] for r in out)}; valid gap {sum(r['valid_gap'] for r in out)}; sources in the "
          f"hit {len({r['source'] for r in out if r['valid_hit']})}, in the gap "
          f"{len({r['source'] for r in out if r['valid_gap']})}; quote from the same fragment "
          f"{sum(r['same_fragment'] for r in out)}, from the same source {sum(r['same_source'] for r in out)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "quotes", "leak", "items"])
    ap.add_argument("--fragments", type=int, default=0)
    ap.add_argument("--k", type=int, default=15)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    rows, frags, major, source, sents = load()
    lists = pool(rows, frags)
    print(f"fragments {len(frags)}, sentences {len(sents)}, sources {len(set(source))}, pool {len(lists)} fragments "
          f"with {sum(len(x) for x in lists)} questions")
    if args.fragments:
        lists = lists[:args.fragments]
    OUT.mkdir(parents=True, exist_ok=True)
    secrets = llm.keys() if args.stage in ("all", "quotes", "leak") else {}
    if args.stage in ("all", "quotes"):
        stage_quotes(lists, frags, major, sents, args, secrets)
    items = chosen(lists, read(QUOTES))
    if args.stage in ("all", "leak"):
        stage_leak(items, frags, source, args, secrets)
    if args.stage in ("all", "items"):
        stage_items(items, len(lists), frags, major, source)


if __name__ == "__main__":
    main()
