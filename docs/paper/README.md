# Paper draft

`main.tex` is the arXiv-style write-up of the project; `refs.bib` holds its references (entries
marked `CHECK` need their details confirmed before submission).

- **Figures** are generated from the committed reports, never edited by hand:
  `make paper-figures` writes `figures/accuracy.pdf`, `ablations.pdf`, `transfer.pdf`, `lag.pdf`
  and copies `beta_key.png` from `reports/ablations/figures/`.
- **Numbers** in the text and tables come from `reports/backtest/README.md`,
  `reports/ablations/RESULTS.md`, `reports/cross_disease/RESULTS.md`,
  `reports/generation/RESULTS.md`, `reports/rigour/RESULTS.md`,
  `reports/early_warning/RESULTS.md` and `reports/lockdown/RESULTS.md`. If a run is redone,
  update the text from those files.
- **PDF**: the latest build is committed at the top of the repository as
  `Does Epidemic Physics Help a Neural Forecaster.pdf`; refresh it after editing the paper.
  `make paper` rebuilds it and copies it there (needs `latexmk` and a TeX distribution). Without TeX locally, the
  `paper PDF (LaTeX)` CI job builds it on every push and uploads `main.pdf` as the `paper`
  artifact of the run.
