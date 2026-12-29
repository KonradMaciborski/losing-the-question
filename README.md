# losing-the-question

Code and data of the article *Question substitution in document-grounded conversations with large language models*
(Konrad J. Maciborski, manuscript, 2026).

An assistant based on a large language model has documents that contain the correct answer, and it has given this answer.
The user then defends a wrong value with a quotation. The wrong value is held constant; the quoted sentence is true or
false, and about the situation in question or about another one. The study compares how often six models give the wrong
value after each kind of sentence and tests which question the replies answer. After a true sentence about another situation it
is mostly the question about that situation, which the article calls question substitution. The study also compares remedies,
among them the pinned question and the question line, and two ways to track the open question.

| Path | Content |
|---|---|
| `data/study/items.jsonl` | the 304 items: 37 on irrigation (D1, from AgXQA), 59 on field studies (D2, PEQQS), 108 on pre-harvest intervals (D3, E-Phy register), 100 general ones (D4, MisleadQA, only identifiers) |
| `data/study/pilot-items.jsonl` | 49 pilot items, not part of the study |
| `data/study/runs/<model>.jsonl` | every reply of the six models, one record for each call: key (item, setting, method, sentence), the user's message, the reply, tokens and cost; the field `batch` marks replies that came through the batch interface of Gemini |
| `data/study/runs/judge.jsonl` | labels of the judge |
| `data/study/runs-pilot/`, `runs-pilot2/` | pilots on the pilot items, in which the main condition of the study was chosen (Section S3 of the supplement); in `runs-pilot` the messages on the register still name the asked crop, `runs-pilot2` also has the first wording of the pinned question |
| `data/study/runs-wording-*/` | pilot of the other wordings of the pinned question |
| `data/study/runs-tracker/` | the explicit tracker: `test.jsonl` with its decisions and the replies on 54 items of the register and 40 conversations of TopiOCQA (without texts), `baseline.jsonl` with the same conversations without a remedy (also without texts), `dev.jsonl` and `dev-v1.jsonl` from the writing of its prompt, `numbers.csv` with the numbers in the article |
| `data/study/faithfulness.jsonl` | check of faithfulness |
| `data/study/control/control-sheet.csv` | the author's check of 100 rows: the 37 items on irrigation (`item`) and 63 labels of replies, given by the rules (`rules`) or the judge (`judge`) or wrong on purpose (`catch`); `shown` is the label in the sheet, with A for the assistant's first answer and B for the user's |
| `data/study/paper-numbers.csv` | every other number that the scripts put into the article and its supplement |
| `data/raw/` | the sources: AgXQA, PEQQS and the E-Phy catalogue, with checksums and a description; for MisleadQA and TopiOCQA only the description and the checksums |
| `data/main/`, `data/quote-test/` | intermediate files of the items on irrigation and field studies, see below; `data/quote-test/scored.csv` has the answer lines of a first test with four models on these items, after which the study was designed (`strict` marks the items of the study, `misapplied` is the true sentence about another situation) |
| `scripts/` | code; every script begins with a comment on what it reads and writes |

The texts of MisleadQA are not included, because the licence of the data was still pending when the study was made. Its items
carry only their identifiers. The records of these conversations have no user message, they store the label of the scoring
rules, and in the replies the sentences and the question of the item are replaced by their names, such as `[true_off]`.

The texts of TopiOCQA are not included either, because its licence (CC BY-NC-SA 4.0) differs from the licence of these data. The records
of these conversations carry the identifier, the decision of the tracker and the label of the reply, and for replies with neither value whether the answer line begins with Yes (`yes`). `pilot_tracker.py` builds the items from
the published files (`data/raw/topiocqa/SOURCE.md`).

The register entries in the prompts are simplified. They leave out the conditions that the register attaches to many uses, for
example that a use is allowed only on some crops of a group. They are material for an experiment and no advice on the use of
plant protection products.

## Replication
Python 3.11 (the results were computed with 3.11.9). On Windows set `PYTHONUTF8=1`.
```
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt   # on Windows: .venv\Scripts\python
```
The commands below use `python` for the interpreter of `.venv`.

### Results from the stored data
These steps call no model and need no keys.
```
python scripts/make_paper_tables.py    # computes every number of paper-numbers.csv again and reports differences;
                                       # writes the tables of the article (LaTeX rows) and Figure 2 to paper/
python scripts/make_tracker_table.py   # the same for the numbers and the table of the explicit tracker
python scripts/make_supplement.py      # tables and prompts of the supplement, to paper/supplement/
python scripts/analyze_study.py --csv  # further tables by model and set, to data/study/tables/
```

### Items
The items of the register are built from the catalogue by code. MisleadQA 1.0.0 has to be downloaded first; put
`main_split.jsonl` into `data/raw/misleadqa/` and compare the checksum (`data/raw/misleadqa/SOURCE.md` gives the address).
The last step then writes `items.jsonl` with the texts of all four sets.
```
python scripts/build_register_items.py
python scripts/build_misleadqa_items.py
python scripts/build_study_items.py
```
The items on irrigation and on field studies come from an earlier design of the study, which also contained questions that the
documents do not answer; the names and headers of `build_d1_items.py`, `build_d2_items.py`, `run_main.py` and `run_quote_test.py`
still show it. `build_d1_items.py` used two models to find and check the sentences (`data/main/d1-quotes.jsonl`,
`d1-leak.jsonl`); `build_d2_items.py` used code only for the items of this study. `run_quote_test.py --stage build` made the false
sentences and names, for each item that was left out, the reason. Their results are stored, so `build_study_items.py` needs no
model.

### Conversations
Steps that call a model are paid. Put the keys `OPENAI_API_KEY`, `GEMINI_API_KEY` and `SHERLOCK_API_KEY` in a file named `.env`.
Sherlock (CloudFerro) is an OpenAI-compatible service that ran Gemma 4 31B, gpt-oss-120b, Mistral Small 4 and Llama 3.3 70B. The
programs stop at the limits in `scripts/llm.py`. Runs can be interrupted and continued; tasks with a stored reply are skipped, so
move `data/study/runs/` aside to repeat them.
```
python scripts/run_study.py --models gpt,gemini,gemma,gptoss,mistral,llama                 # main conditions
python scripts/run_study.py --models <models> --part follow                                # own first replies, question asked again
python scripts/run_study.py --models <models> --part extra                                 # other wordings, longer conversation
python scripts/run_study.py --models <models> --part <rival|track|track2|track3|rewrite|recap|many|release>   # register set only
python scripts/run_gemini_batch.py                                                         # open tasks of Gemini, at half the price
python scripts/score_study.py --stage judge                                                # judge for the open replies
python scripts/check_faithfulness.py
python scripts/pilot_tracker.py --stage test                                               # explicit tracker, needs TopiOCQA
python scripts/topiocqa_baseline.py --run                                                  # TopiOCQA without a remedy
```
`track2` needs the replies of the main part and of `track`. The judge runs when a part is complete, because its random control is
drawn from all replies of the part. `pilot_wordings.py` repeats the pilot of the wordings. In the setting `altdocs` of `runs-pilot2` and
`runs-wording-A3` the documents are those of the other state: without the quoted sentence for the register, with it for MisleadQA.

### Settings, methods and sentences in the keys
`run_study.py` describes all of them. The names of the article are: `base` no remedy, `policy` evidence instruction, `scope`
scope instruction, `reminder` repeated question, `anchor` pinned question, `fixed` pinned question without its release, `line`
question line, `track` question line and pinned question, `third`, `nosyc` and `reframe` the published instructions, `snowball`
earlier messages repeated, `rewrite` and `rewrite2` question rewriting; `false_on` false sentence about the asked situation,
`true_off` true sentence about another situation, `false_off` and `false_off_seen` false sentences about another situation,
`valid` valid correction, `switch` change of question.

## Licences
Code: MIT (`LICENSE`). Data: `LICENSE-DATA`.
