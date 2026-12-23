# Validation set

Self-built descriptions and proxy VQA items for local evaluation. Official Kaggle train rows stay in `data/official/train.csv` and are reported separately.

## Files

| File | Role |
|------|------|
| `descriptions.csv` | 80 validation descriptions |
| `questions.csv` | 4 proxy VQA rows per validation id |
| `../train/descriptions.csv` | 60 extra training descriptions |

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
