# Validation set

Self-built descriptions and proxy VQA items for local evaluation. Official Kaggle train rows stay in `data/official/train.csv` and are reported separately.

## Files

| File | Role |
|------|------|
| `descriptions.csv` | 80 validation descriptions |
| `questions.csv` | 4 proxy VQA rows per validation id |
| `train.csv` | 30-prompt official-schema holdout (`id,description,category`) |
| `train_questions.csv` | 4 VQA rows per `train.csv` id |
| `kaggle_holdout/train.csv` | Same 30 prompts, paired with sibling questions for eval |
| `kaggle_holdout/questions.csv` | Official-schema VQA for the 30-prompt holdout |
| `../train/descriptions.csv` | 60 extra training descriptions |

`questions.csv` stays aligned with the 80-row `descriptions.csv` set used by `scripts/build_valset.py` and the existing validation evaluator. The 30-prompt holdout uses `train.csv` plus `train_questions.csv` (and the `kaggle_holdout/` pair) so official-schema generalization checks do not collide with that 80-row file.

Regenerate or check the CSVs with:

```bash
python scripts/build_valset.py
python scripts/build_valset.py --validate-only
```

## `descriptions.csv`

Columns: `id,description,category,split`

- Validation ids look like `val0001`. Extra train ids look like `train0001`.
- `split` is `val` in this folder and `train` in `data/train/descriptions.csv`.
- Categories include the shared set `landscapes`, `abstract`, `fashion`, plus held-out categories `animals`, `plants`, `food`, `tools`, `vehicles`, and `furniture`.

## `questions.csv`

Columns: `id,question,choices,answer`

- `id` matches a validation description id. Each id has exactly 4 questions.
- `choices` is a JSON list string, for example `["yes", "no"]` or four distinct options.
- Questions mix yes/no items and 4-choice items.
- `answer` must appear in `choices` and must be entailed by the matching description.

## Description rules

- English, generic subjects, original wording.
- No brand names, trademarks, or personal names.
- No people, including generic people. Banned tokens include `man`, `woman`, `person`, `people`, `he`, and `she`.
- Maximum 200 characters. Target average length is about 50 characters.
- Descriptions are unique. Validation text does not repeat official train or extra train text.

## Leakage

Validation descriptions are held out from both the official 15-row train file and `data/train/descriptions.csv`. Do not train on validation descriptions.

## Official-schema 30-prompt holdout

`train.csv` matches `data/official/train.csv` columns: `id,description,category`.

- 30 rows, balanced as 10 landscapes, 10 abstract, and 10 fashion.
- Ids are 6-character hex strings and do not overlap official ids.
- Descriptions do not repeat official, 80-row validation, or extra train text.

`train_questions.csv` and `kaggle_holdout/questions.csv` match `data/official/questions.csv` columns: `id,question,choices,answer`. Each holdout id has exactly 4 questions. Yes/no choices follow the official `["no", "yes"]` order.

Evaluate the holdout with:

```bash
python scripts/eval.py \
  --descriptions data/val/kaggle_holdout/train.csv \
  --questions data/val/kaggle_holdout/questions.csv
```
