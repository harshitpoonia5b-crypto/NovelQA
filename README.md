# NovelQA

Compare a Korean or Chinese web novel with its English translation and glossary. NovelQA produces an HTML report you can filter by chapter, check, and severity. It flags candidates for missing content, inconsistent names and terms, leftover romanizations and source text, and duplicate or damaged passages. Review findings in context before applying fixes.

The built-in checks run locally without an API key. Optional AI features are separate; if enabled, they may send selected text to the configured provider. Check mode does not rewrite the input files.

## Try the invented sample

From this directory, with Python 3.10 or later:

```sh
python tests/make_sample.py sample
python -m novelqa sample/chapter0001.xhtml.sdlxliff -g sample/glossary.txt -o sample-report
```

Open `sample-report/report.html`. The sample deliberately includes errors and requires no paid AI call.

## Check your own files

```sh
python -m novelqa --source raw.epub --target translated.epub -g glossary.csv -o reports/book
```

EPUB, TXT, and chapter-folder inputs are supported. For SDLXLIFF, pass the file or ZIP as a positional input. The desktop entry point is `python novelqa_app.py` on systems with Tkinter. Optional extras: `wordfreq` for English word frequencies, `pypinyin` for Chinese term checks, and `tiktoken` for token estimates.

## Status

NovelQA is an experimental snapshot of a shelved project. It is not actively maintained, and the Windows build has not been verified for this snapshot. See [ROADMAP.md](ROADMAP.md) for suggested first issues.

NovelQA's source is available under the [MIT License](LICENSE). The bundled Lexend fonts are separately licensed under the [SIL Open Font License 1.1](novelqa/assets/fonts/OFL.txt).
