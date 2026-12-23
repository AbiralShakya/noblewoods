# Authoring Notes for Very Large Scale Rooflines

This site keeps the five-part *How to Scale Your Model* Distill template (`_layouts/distill.liquid`, sticky `<d-contents>`, `<d-footnote>` with Tufte sidenotes, `<d-cite>`, and light/dark themes) while adhering to a plain, first-principles prose style modeled on `hrithik.me/writings/quantum-algorithms/`.

## Structure

- `index.md` — Part 0 (`Very Large Scale Rooflines`, permalink `/`)
- `chip.md` — Part 1 (`The Chip`, permalink `/chip/`)
- `model.md` — Part 2 (`The Model`, permalink `/model/`)
- `system.md` — Part 3 (`The System`, permalink `/system/`)
- `vlsr.md` — Part 4 (`Using VLSR`, permalink `/vlsr/`)
- `assets/js/figures.js` and `assets/css/figures.css` — 21 interactive SVG and chart figures rendered inside `<figure class="fig" data-fig="...">`
- `_plugins/exercise.rb` — `{% exercise %}` / `{% solution %}` / `{% endexercise %}` inline problem blocks
- `assets/bibliography/main.bib` — 16 BibTeX entries referenced via `<d-cite>`

## Writing conventions

1. **Plain titles and headings.** Name the topic directly with no colons, subtitles-as-punchlines, or dramatic phrasing.
2. **Calm prose without AI tics.** Avoid rhetorical colons, em-dash interruptions, bold takeaway sentences, and throat-clearing phrases. Use short, direct paragraphs that state a physical setup, show the algebra, and plug in verified numbers.
3. **Inline exercises at key steps.** Place `{% exercise %}` blocks immediately before non-obvious generalizations.
4. **Honest provenance.** Distinguish modeled numbers (`nw45_vlsr_realistic`, `nw45_vlsr2`) from silicon measurements (A100, B300, MLPerf), and keep every number aligned with `vlsr roofline` and `vlsr compare` on `nw_wt_main`.

## Local preview

```bash
bundle exec jekyll serve --livereload --port 8790
```

Restart the server whenever `_plugins/exercise.rb` or `_config.yml` changes.
