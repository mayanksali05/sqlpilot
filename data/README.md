# Data

Download BIRD Mini-Dev (links in https://github.com/bird-bench/mini_dev) and unpack it here.
The runner needs two paths:

- `--data`    the SQLite question file, e.g. `data/minidev/MINIDEV/mini_dev_sqlite.json`
- `--db-root` the folder holding `<db_id>/<db_id>.sqlite`, e.g. `data/minidev/MINIDEV/dev_databases`

Folder names can differ between releases; check what you unpacked and pass the real paths.
Each question needs these fields: `question_id`, `db_id`, `question`, `evidence`, `SQL`, `difficulty`.

The released `mini_dev_sqlite.json` has 500 rows but only 498 unique questions: ids 137 and 138
appear twice, word for word. `load_items` drops the exact copies, so the split is 100 dev / 398 test.
