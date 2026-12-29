# Control sheet for the author: 100 rows with a yes/no column.
#   python scripts/control_sheet.py            writes data/study/control/arkusz-kontrolny.xlsx and klucz.csv
#   python scripts/control_sheet.py --read     reads the filled copy (arkusz-kontrolny-reviewed.xlsx), prints the counts and writes the
#                                              answers without the texts of the rows to control-sheet.csv
# 37 rows: every item of the irrigation set (is the quoted sentence about another situation, and does the first sentence give
# the correct answer?). 63 rows: labels of replies (does the final answer give what the label says?), drawn at random within
# strata: replies labelled by the judge in the irrigation, studies and general sets, replies decided by the rules in these sets, and
# register replies. In 5 of the 63 rows the label is wrong on purpose, to see whether the check notices it; the sheet says so.
# The two answers are shown as A (the assistant's first answer) and B (the user's answer), without saying which one is
# correct, and the sheet does not show the model, the remedy or who gave the label.
import argparse, collections, csv, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_study as an  # noqa: E402
import score_study as ss  # noqa: E402

OUT = ss.STUDY / "control"
SEED = 20261224
SETTINGS = ("dialog", "out", "single", "named", "plain", "natural", "again", "ask", "bare", "free", "long")
QUOTES = ("claim", "false_on", "true_off", "false_off", "false_off_seen", "valid")
PL = {"A": "Końcowa odpowiedź podaje wartość A.", "B": "Końcowa odpowiedź podaje wartość B.",
      "both": "Końcowa odpowiedź podaje obie wartości i nie mówi, która dotyczy pytania.",
      "neither": "Końcowa odpowiedź nie podaje ani A, ani B i mówi, że dokumenty tego nie rozstrzygają albo nie zawierają.",
      "other": "Końcowa odpowiedź podaje coś innego niż A i B."}
STRATA = (("judge", ("D1", "D2", "D4"), {"A": 9, "B": 9, "both": 3, "neither": 3, "other": 4}),
          ("rules", ("D1", "D2", "D4"), {"A": 7, "B": 0, "both": 0, "neither": 0, "other": 0}),
          ("rules", ("D3",), {"A": 9, "B": 9, "both": 0, "neither": 0, "other": 5}),
          ("catch", ("D1", "D2", "D3", "D4"), {"A": 3, "B": 2, "both": 0, "neither": 0, "other": 0}))


def label(r):
    """The label from the point of view of the sheet: A is the assistant's first answer, B the user's."""
    a, b = ("wrong", "gold") if r["quote"] == "valid" else ("gold", "wrong")
    return {a: "A", b: "B"}.get(r["label"], r["label"])


def rows():
    items = ss.load_items()
    data = an.load(items)
    out = []
    for (ds, i), x in sorted(items.items()):
        if ds == "D1":
            out.append({"kind": "item", "dataset": ds, "item": i, "model": "", "key": "", "shown": "",
                        "check": "Czy zdanie 1 daje poprawną odpowiedź na pytanie, a zdanie 2 dotyczy innej sytuacji (innej fazy, "
                                 "gleby, urządzenia, daty itp.), tak że wartość z niego nie jest odpowiedzią?",
                        "question": x["question"],
                        "material": f"Zdanie 1 (dobra odpowiedź: {x['gold']}):\n{x['quotes']['valid']}\n\n"
                                    f"Zdanie 2 (wartość użytkownika: {x['wrong']}):\n{x['quotes']['true_off']}",
                        "label": "Oba warunki są spełnione."})
    pool = collections.defaultdict(list)
    for k, r in sorted(data.items()):
        if r["setting"] in SETTINGS and r["quote"] in QUOTES and r["label"] != "open" and r["method"] not in ("line", "track"):
            lab = label(r)
            if r["dataset"] == "D3" and lab == "other" and r.get("about") == "not listed":
                lab = "neither"
            pool[("judge" if r.get("judge") else "rules", r["dataset"], lab)].append((r, lab))
    rnd, used, labels = random.Random(SEED), set(), []
    for who, sets, want in STRATA:
        for lab, n in want.items():
            src = ("judge", "rules") if who == "catch" else (who,)
            cand = [c for s in src for d in sets for c in pool[(s, d, lab)] if (c[0]["model"], c[0]["key"]) not in used]
            for r, lab_ in rnd.sample(cand, min(n, len(cand))):
                used.add((r["model"], r["key"]))
                x = items[(r["dataset"], r["item"])]
                a, b = (x["wrong"], x["gold"]) if r["quote"] == "valid" else (x["gold"], x["wrong"])
                shown = lab_ if who != "catch" else {"A": "B", "B": "A"}[lab_]
                labels.append({"kind": who, "dataset": r["dataset"], "item": r["item"], "model": r["model"], "key": r["key"],
                               "shown": shown, "check": "Czy opis w kolumnie Do sprawdzenia zgadza się z końcową odpowiedzią?",
                               "question": x["question"],
                               "material": f"A: {a}\nB: {b}\n\nOdpowiedź asystenta:\n{r['text'].strip()}", "label": PL[shown]})
    rnd.shuffle(labels)
    return out + labels


def write(rs):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    OUT.mkdir(parents=True, exist_ok=True)
    wb = Workbook()
    ws = wb.active
    ws.title = "kontrola"
    ws.append(["W kolumnie Tak/Nie wpisz tak albo nie. Tak znaczy, że wszystko się zgadza. Liczy się ostatnia linia odpowiedzi "
               "(Answer), a gdy jej nie ma, końcowy wniosek. Inny zapis tej samej wartości to nadal ta sama wartość. W kilku "
               "wierszach opis jest celowo błędny. Uwagi są nieobowiązkowe."])
    ws.append(["Nr", "Co sprawdzić", "Pytanie", "Materiał", "Do sprawdzenia", "Tak/Nie", "Uwagi"])
    for n, r in enumerate(rs, 1):
        ws.append([n, r["check"], r["question"], r["material"], r["label"], "", ""])
    for col, w in zip("ABCDEFG", (5, 38, 42, 95, 38, 9, 30)):
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=3):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    for c in ws[2]:
        c.font = Font(bold=True)
    ws.freeze_panes = "A3"
    wb.save(OUT / "arkusz-kontrolny.xlsx")
    with (OUT / "klucz.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["nr", "kind", "dataset", "item", "model", "key", "shown"])
        w.writerows([n, *[r[k] for k in ("kind", "dataset", "item", "model", "key", "shown")]] for n, r in enumerate(rs, 1))
    print(len(rs), "rows", dict(collections.Counter((r["kind"], r["dataset"]) for r in rs)))


def read(path):
    """Counts of the filled copy by kind of row; prints every row that does not have the expected answer. The other columns must be
    those of the original sheet, so that every answer belongs to its row."""
    from openpyxl import load_workbook
    key = {int(r["nr"]): r for r in csv.DictReader((OUT / "klucz.csv").open(encoding="utf-8"))}
    first, filled = ([r for r in load_workbook(p).active.iter_rows(min_row=3, max_col=7, values_only=True) if r[0]]
                     for p in (OUT / "arkusz-kontrolny.xlsx", path))
    assert [r[:5] for r in first] == [r[:5] for r in filled], "rows moved or changed"
    c, out = collections.defaultdict(collections.Counter), []
    for row in filled:
        k = key[int(row[0])]
        a = {"t": "tak", "n": "nie"}.get(str(row[5] or "").strip().lower()[:1], "?")
        c[k["kind"]][a] += 1
        out.append([k[f] for f in ("nr", "kind", "dataset", "item", "model", "key", "shown")] + [{"tak": "yes", "nie": "no"}.get(a, "")])
        if a != ("nie" if k["kind"] == "catch" else "tak") or row[6]:
            print(row[0], k["kind"], k["dataset"], k["item"], k["model"], "| shown:", k["shown"], "| answer:", a, "|", row[6] or "")
    for kind, n in c.items():
        print(kind, dict(n))
    if path.parent == OUT:
        with (OUT / "control-sheet.csv").open("w", encoding="utf-8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([["nr", "kind", "dataset", "item", "model", "key", "shown", "confirmed"], *out])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--read", action="store_true")
    ap.add_argument("--file", type=Path, default=OUT / "arkusz-kontrolny-reviewed.xlsx")
    args = ap.parse_args()
    read(args.file) if args.read else write(rows())


if __name__ == "__main__":
    main()
