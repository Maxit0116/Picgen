# Official sample data

`train.csv` contains the 15 public training descriptions from the Kaggle Drawing with LLMs competition.

All 15 rows use the official Kaggle hex IDs. The last two samples previously used local placeholders `local13` and `local14`; those IDs have been replaced with the official IDs `b679e3` and `f16e62`.

`train.csv` retains Picgen's `category` column (`landscapes`, `fashion`, `abstract`) so evaluation can still report per-category scores. The official Kaggle `train.csv` does not include this column.

`questions.csv` contains all 60 VQA questions (4 per sample). Every row matches the official Kaggle `drawing-with-llms` `questions.parquet`, including the two updated questions for `ad4c5c` and the eight questions for `b679e3` and `f16e62`.

Files in this directory:

- `train.csv`
- `questions.csv` (converted from official `questions.parquet`)
- `test.csv` (local mock test set)
