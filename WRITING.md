# Writing in this book

Open this folder in any editor, change a chapter, and save. The page at http://127.0.0.1:8790 rebuilds and refreshes by itself.

| File | Page |
|---|---|
| `index.md` | Introduction, the small chip |
| `chip.md` | Part 1 |
| `model.md` | Part 2 |
| `system.md` | Part 3 |
| `vlsr.md` | Walkthrough |

The text is Markdown. Leave the block between the two `---` lines at the top alone, except for `title`, `description` and `toc`. A new `##` heading needs a line in `toc` with exactly the same words.

| To write | Type |
|---|---|
| Inline math | `$I = F/V$` |
| Math on its own line | `$$ I = \frac{F}{V} $$` with an empty line before and after |
| A side note | `<d-footnote>Text.</d-footnote>` |
| A citation | `<d-cite key="ramulator2"></d-cite>`, with the entry in `assets/bibliography/main.bib` |
| A box that opens | `{% details Going deeper: the question %}` then the text, then `{% enddetails %}`, each on its own line |
| A figure | `{% include viz/toy.html %}` |

Figures are drawn in `assets/js/viz.js`, one function each. Their "What this shows" and "Try it" text is in `_includes/viz/`.

To mark something for later, write `<!-- TODO: ... -->`. It does not appear on the page.

If a page stops updating, the last edit has a mistake in it. The usual cause is a `{% details %}` without its `{% enddetails %}`.
