# Chapter material (chapter mode)

Put chapter files here (PDF, images, `.md` or `.txt`). They are read once into chunks (cached by file hash
under `cache/chapters/`) and searched with in-memory BM25; there is no database.

- `synthetic_science.md` - demo chapter (photosynthesis, Newton's laws) for `data/samples/`.
- `synthetic_data_science.md` - placeholder notes for the 15 short-answer questions of the dataset (Q21-35),
  used until real course notes are added.

Only `README.md` and `synthetic_*` files are committed. Textbook pages and real notes stay local (copyright).

    python -m src.context --key data/answer_key.json --chapter data/chapter/synthetic_data_science.md --no-key
