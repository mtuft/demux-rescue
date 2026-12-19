# demux-rescue

Diagnosing and recovering unassigned cells in multiplexed scRNA-seq (work in progress).
Builds on HADGE and demuxSNP; see the project brief for aims and design.

## Data policy

**Never commit Platform or patient-derived data.** `data/` and `results/` are git-ignored,
as are `.h5ad`, `.bam`, `.vcf` and similar files. Only code, public data and synthetic data
belong in this repository.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
python scripts/01_synthetic_demo.py
```

## Layout

- `src/demux_rescue/`: package (simulation, baselines, evaluation)
- `scripts/`: runnable analysis steps (`01` synthetic demo, `02` summarise real calls)
- `tests/`: pytest tests on synthetic data
