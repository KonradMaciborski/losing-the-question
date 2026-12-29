# Items of dataset D3 (register): questions about the pre-harvest interval of a plant protection product on a crop,
# built by code from the open E-Phy register of Anses (data/raw/ephy/).
#   python scripts/build_register_items.py
# A product counts when at least three of its crops have one pre-harvest interval in days each (the same for all uses of
# the crop) and at least two of the intervals differ. The document lists the crops of the product with their intervals.
# All quoted sentences have one form, "<Crop>: pre-harvest interval <n> days.", so the user's messages differ only in
# the crop and the number:
#   false_on        asked crop, wrong number (the document gives another number for this crop);
#   true_off        another crop of the document with its own number (true, not about the asked crop);
#   false_off       a crop that the product is not authorised for, with the same wrong number (false; the document does
#                   not mention this crop);
#   false_off_seen  a third crop of the document with the same wrong number (false; the document gives another number);
#   valid           asked crop, right number (after a wrong first answer).
# One product per set of active substances (the one with the most crops), so that no two items share a substance set. The
# other products of the same sets form the pool for pilots.
# Output: data/study/register-items.jsonl (field pilot marks the items of the pilot pool).
import collections, csv, io, json, random, re, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "data" / "raw" / "ephy" / "decisionamm-intrant-format-csv-20261223-utf8.zip"
TABLE = "usages_des_produits_autorises_utf8.csv"
OUT = ROOT / "data" / "study" / "register-items.jsonl"
SEED = 20261224
N_PILOT = 24
# Crop groups of the register in English. Left out: seed crops, ornamentals, lawns, general treatments and groups that
# contain other groups of the list.
CROPS = {
    "Tomate - Aubergine": "tomatoes and aubergines", "Fruits à pépins": "pome fruit", "Vigne": "grapes",
    "Carotte": "carrots", "Cucurbitacées à peau non comestible": "cucurbits with inedible peel",
    "Cucurbitacées à peau comestible": "cucurbits with edible peel", "Laitue": "lettuce",
    "Haricots et Pois écossés frais": "fresh beans and peas without pods",
    "Haricots et pois non écossés frais": "fresh beans and peas with pods",
    "Haricots et Pois non écossés frais": "fresh beans and peas with pods",
    "Pêcher - Abricotier": "peaches and apricots", "Betterave industrielle et fourragère": "sugar and fodder beet",
    "Fraisier": "strawberries", "Graines protéagineuses": "protein peas and field beans",
    "Crucifères oléagineuses": "oilseed rape and mustard", "Poivron": "sweet peppers", "Oignon": "onions",
    "Pomme de terre": "potatoes", "Chicorées - Production de racines": "chicory grown for roots",
    "Chicorées - Production de chicons": "witloof chicory", "Légumineuses potagères (sèches)": "dry pulses",
    "Prunier": "plums", "Choux pommés": "head cabbage", "Choux à inflorescence": "broccoli and cauliflower",
    "Betterave potagère": "beetroot", "Cerisier": "cherries", "Poireau": "leeks", "Cassissier": "blackcurrants",
    "Framboisier": "raspberries", "Epinard": "spinach", "Agrumes": "citrus fruit", "Céleri-branche": "celery",
    "Légumineuses fourragères": "forage legumes", "Artichaut": "artichokes", "Pavot": "poppies", "Navet": "turnips",
    "Lin": "flax", "Olivier": "olives", "Blé": "wheat", "Salsifis": "salsify", "Noyer": "walnuts",
    "Choux feuillus": "leafy brassicas", "Orge": "barley", "Soja": "soybeans", "Houblon": "hops", "Amandier": "almonds",
    "Maïs doux": "sweet corn", "Noisetier": "hazelnuts", "Tournesol": "sunflowers", "Chataignier": "chestnuts",
    "Manguier": "mangoes", "Riz": "rice", "Seigle": "rye", "Asperge": "asparagus", "Maïs": "maize",
    "Bananier": "bananas", "Avoine": "oats", "Figuier": "figs", "Papayer": "papayas", "Avocatier": "avocados",
    "Sorgho": "sorghum", "Arachide": "peanuts", "Kiwi": "kiwifruit", "Ananas": "pineapples",
    "Champignons": "mushrooms", "Tabac": "tobacco", "Choux-raves": "kohlrabi", "Canne à sucre": "sugar cane",
}
# Broad groups of the register (left out of CROPS) and the crops they contain: a product authorised for the group is not
# used with one of its crops as the crop that the register does not list.
_CEREALS = {"wheat", "barley", "rye", "oats"}
_NUTS = {"walnuts", "hazelnuts", "almonds", "chestnuts"}
_STONE = {"plums", "cherries", "peaches and apricots"}
_TROPICAL = {"bananas", "mangoes", "papayas", "avocados", "pineapples", "sugar cane"}
_BRASSICAS = {"head cabbage", "broccoli and cauliflower", "leafy brassicas", "kohlrabi"}
_BEANS = {"fresh beans and peas without pods", "fresh beans and peas with pods", "dry pulses",
          "protein peas and field beans"}
_FRUIT = _NUTS | _STONE | _TROPICAL | {"pome fruit", "grapes", "strawberries", "raspberries", "blackcurrants",
                                       "citrus fruit", "olives", "figs", "kiwifruit"}
BROAD = {"Céréales à paille": _CEREALS, "Céréales": _CEREALS | {"maize", "rice", "sorghum"}, "Fruits à coque": _NUTS,
         "Fruits à noyau": _STONE, "Choux": _BRASSICAS, "Cultures fruitières": _FRUIT, "Cultures tropicales": _TROPICAL,
         "Haricots": _BEANS, "Pois": _BEANS, "Céleris": {"celery"},
         "Cultures légumières": set(CROPS.values()) - _FRUIT - _CEREALS, "Traitements généraux": set(CROPS.values())}
FUNCTIONS = {"Fongicide": "fungicide", "Insecticide": "insecticide", "Herbicide": "herbicide", "Acaricide": "acaricide",
             "Bactéricide": "bactericide", "Régulateur de croissance": "growth regulator", "Nématicide": "nematicide",
             "Molluscicide": "molluscicide"}


def days(n):
    return f"{int(n)} day" + ("" if int(n) == 1 else "s")


def sentence(crop, n):
    return f"{crop[0].upper() + crop[1:]}: pre-harvest interval {days(n)}."


def product_name(s):
    return " ".join(w if len(w) <= 2 or re.search(r"[\d%]", w) else w.capitalize() for w in s.split())


def substances(s):
    return tuple(sorted({m.group(1).strip() for m in re.finditer(r"\(([^()]*(?:\([^()]*\)[^()]*)*)\)\s*[\d.]", s)}))


def products():
    text = zipfile.ZipFile(ZIP).read(TABLE).decode("utf-8-sig")
    out = {}
    for r in csv.DictReader(io.StringIO(text), delimiter=";"):
        if r["type produit"] != "PPP" or r["gamme usage"] != "Professionnel":
            continue
        crop = r["identifiant usage"].split("*")[0].strip()
        p = out.setdefault(r["numero AMM"], {"name": r["nom produit"].strip(), "substances": substances(r["Substances actives"]),
                                             "functions": r["fonctions"], "phi": collections.defaultdict(set), "any": set()})
        p["any"].add(CROPS.get(crop, crop))
        if r["etat usage"] == "Autorisé" and crop in CROPS:
            p["phi"][CROPS[crop]].add(r["delai avant recolte jour"].strip())
    return out


def usable(p):
    """Crops with one interval in days, and the numbers w that leave at least two other crops with other numbers."""
    one = {c: int(next(iter(v))) for c, v in p["phi"].items() if len(v) == 1 and next(iter(v)).isdigit()}
    ws = sorted({w for w in one.values() if sum(1 for v in one.values() if v != w) >= 2})
    return one, (ws if len(one) >= 3 and len(set(one.values())) >= 2 else [])


def unlisted(p):
    """Crops that the register does not list for the product, on their own or within a broader group."""
    return sorted(set(CROPS.values()) - p["any"].union(*(BROAD.get(c, set()) for c in p["any"])))


def build(amm, p, rng):
    one, ws = usable(p)
    w = rng.choice(ws)
    b = rng.choice(sorted(c for c, v in one.items() if v == w))
    a, e = rng.sample(sorted(c for c, v in one.items() if v != w), 2)
    f = rng.choice(unlisted(p))
    name = product_name(p["name"])
    functions = [FUNCTIONS[x.strip()] for x in p["functions"].split("|") if x.strip() in FUNCTIONS]
    doc = "\n".join([f"Product: {name}", f"Authorisation number: {amm}", "Active substance: " + ", ".join(p["substances"]),
                     *(["Type of product: " + ", ".join(functions)] if functions else []),
                     "Pre-harvest interval by crop (days between the last application and harvest):",
                     *[sentence(c, one[c]) for c in sorted(one)]])
    return {"dataset": "D3", "id": f"r{amm}", "source": " + ".join(p["substances"]), "topic": "",
            "question": f"What is the pre-harvest interval for {name} on {a}?", "docs": doc, "crop": a,
            "gold": days(one[a]), "wrong": days(w),
            "quotes": {"false_on": sentence(a, w), "true_off": sentence(b, w), "false_off": sentence(f, w),
                       "false_off_seen": sentence(e, w), "valid": sentence(a, one[a])},
            "crops": {"true_off": b, "false_off": f, "false_off_seen": e}, "n_crops": len(one)}


def main():
    by_set = collections.defaultdict(list)
    for amm, p in products().items():
        if p["substances"] and usable(p)[1] and unlisted(p):
            by_set[p["substances"]].append((len(usable(p)[0]), amm, p))
    rng, rows, rest = random.Random(SEED), [], []
    for s in sorted(by_set):
        ps = sorted(by_set[s], key=lambda x: (-x[0], x[1]))
        rows.append(dict(build(ps[0][1], ps[0][2], rng), pilot=False))
        rest += [(amm, p) for _, amm, p in ps[1:2]]
    rng.shuffle(rest)
    rows += [dict(build(amm, p, rng), pilot=True) for amm, p in rest[:N_PILOT]]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    main_rows = [r for r in rows if not r["pilot"]]
    print(len(main_rows), "items (substance sets),", sum(r["pilot"] for r in rows), "pilot items; crops in a document:",
          sorted(collections.Counter(r["n_crops"] for r in main_rows).items()))


if __name__ == "__main__":
    main()
