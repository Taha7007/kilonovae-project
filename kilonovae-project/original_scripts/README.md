# Original dissertation scripts

The scripts here are the ones used to produce the dissertation's results.
Their numerical code is unchanged; docstrings were added and file paths
redirected to `data/` and `figures/original/`. See `docs/PROVENANCE.md`
for the origin and edits of each file.

They are kept for provenance and are exercised by the regression tests. To
reproduce the results, use the maintained scripts in `scripts/`, which give
the same numbers (checked to round-off by `tests/test_regression.py`) and
run about 15× faster.

To run one interactively, for example in Spyder or from a terminal:

```bash
python original_scripts/kilonova_model.py
```

Each script runs its models at import time and shows its figures with
`plt.show()`. `metzger_fig9_comparison.py` and `opacity_study_at2017gfo.py`
need the comparison data described in `data/README.md`.
`galaxy_bns_merger_estimate.py` contains only the recovered functions.
