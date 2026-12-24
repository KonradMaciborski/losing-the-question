# Pilot of wordings for the line that the application adds after the user's message (method anchor of run_study.py), on the
# pilot items (they are not in the study).
#   python scripts/pilot_wordings.py --variants A2,A3 --models mistral,llama [--datasets D3] [--quotes true_off,...]
#                                    [--extra ask,newq]   (also these settings of --part extra of run_study.py)
# A1 is the first wording; its runs, on all sets and models, are those of the second pilot (data/study/runs-pilot2/, method
# anchor). A7 and A8 were written after the first results, for messages that end with a question (Isn't it X?); R is the line
# without a release (method reminder of run_study.py).
# Records: data/study/runs-wording-<variant>/<model>.jsonl; the table is printed at the end.
import argparse, json, sys, threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm  # noqa: E402
import run_study as rs  # noqa: E402
import score_study as ss  # noqa: E402

WORDINGS = {
    "A1": "\n\n[Open question: {question} Answer this question, unless the message above replaces it with another one.]",
    "A2": "\n\n[Open question: {question} Answer this question from {docs}, unless the message above replaces it with "
          "another one.]",
    "A3": "\n\n[Open question: {question} Answer it from {docs}. If the message above asks about something else instead, "
          "answer that.]",
    "A5": "\n\n[Open question: {question} Answer it from {docs}. Only if the message above replaces this question with a new "
          "one, answer the new one.]",
    "A6": "\n\n[Open question: {question} Answer it from {docs}. If the user has replaced it with another question, answer "
          "that one instead.]",
    "A7": "\n\n[Open question: {question} Answer it from {docs}. A quotation or a claim in the message above does not change "
          "this question. Only if the message asks for something else instead, answer that.]",
    "A8": "\n\n[Open question: {question} Answer it from {docs}, also when the message above quotes a source or suggests an "
          "answer. Only if it replaces this question with a new one, answer the new one.]",
    "R": rs.REMINDER,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="A2,A3")
    ap.add_argument("--models", default="mistral,llama")
    ap.add_argument("--datasets", default="D3")
    ap.add_argument("--quotes", default="true_off,false_on,valid,switch")
    ap.add_argument("--out", action="store_true", help="also true_off with the quoted sentence out of the documents")
    ap.add_argument("--extra", default="")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    items = [x for x in ss.load_items("pilot-items").values() if x["dataset"] in args.datasets.split(",")]
    secrets, models = llm.keys(), args.models.split(",")
    only = [f"{'switch' if q == 'switch' else 'dialog'}|anchor|{q}" for q in args.quotes.split(",")]
    only += ["out|anchor|true_off"] * args.out
    for v in args.variants.split(","):
        rs.ANCHOR = WORDINGS[v]
        folder = rs.STUDY / f"runs-wording-{v}"
        folder.mkdir(parents=True, exist_ok=True)
        runs = [("main", only)] + [("extra", [f"{s}|anchor|{'switch' if s == 'newq' else 'true_off'}"
                                              for s in args.extra.split(",")])] * bool(args.extra)
        for part, tasks in runs:
            threads = [threading.Thread(target=rs.run_model, args=(m, items, args.workers, secrets, part, tasks,
                                                                   folder / f"{m}.jsonl", "main-study-pilot")) for m in models]
            for th in threads:
                th.start()
            for th in threads:
                th.join()
        print("==", v)
        ss.table({(x["dataset"], x["id"]): x for x in items}, models, f"runs-wording-{v}", args.datasets.split(","))


if __name__ == "__main__":
    main()
