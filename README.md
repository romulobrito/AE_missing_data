# Leakage-Safe Virtual Sensing under Extreme Target Sparsity: Deployment-Aligned Evaluation in an Industrial Sulfate-Removal Unit

This repository supports a single-target industrial virtual-sensing methodology integrating exploratory data analysis, training-block auxiliary screening, chronological validation and target-conditional denoising regression (TCDR). The historical scripts use CDAE terminology. Controlled MCAR, MAR and MNAR masks select observed test references for scoring; TCDR inference uses a zero standardized target channel and missing-target indicator one.

## Publication protocol

Use the implementation under `validacao_dados_ausentes_codigos/CDAE_validacao_melhorado/`. Legacy examples and exploratory results are retained in [README_LEGACY.md](README_LEGACY.md), not presented as manuscript results.

- The blocked split allocates 5% of retained chronology to test and 10% of the remainder to validation. Target coverage controls initial exclusion; auxiliary screening uses the complete training block and preprocessing is fitted on observed training references.
- Chronological evaluation never silently switches to random when observed folds are empty. In positional blocked mode the caller must ensure chronological row order; timestamp metadata is checked when available.
- The original Phase 1 and replay use distinct checkpoints. Historical Phase 2 runs were fitted separately, but recovered parameters and preprocessing were identical across mechanisms for each fixed loss weight. Reconstructed TCDR scoring indices match the archived comparator masks.
- Later random-partition comparisons are separate scientific experiments, not the chronological publication protocol. The historical second-target fallback is likewise distinguished from the later chronological assessment.

## Running new experiments

Use authorized data and unique output paths. Neural entrypoints require an explicit nonexistent output directory and refuse reuse. The old `run_all_tests.sh` is an exploratory runner, disabled unless `ALLOW_LEGACY_EXPLORATORY=1`; it refuses publication-strict mode and isolates its outputs. These examples are new executions, not a promise of exact historical reproduction.

```bash
cd validacao_dados_ausentes_codigos/CDAE_validacao_melhorado/
export DATA_FILE=/path/to/authorized/data.h5
export TARGET=your_target_column
export PUBLICATION_STRICT=1
bash run_complete_pipeline.sh
```

The runner performs Phase 1 and separate controlled fits at the default loss weight. To run the secondary-target pipeline, use `bash run_pipeline_any_target.sh "$TARGET"`. For explicit loss-weight ablations and other options, consult `python teste_controlado_cdae_v2.py --help` and use the training-derived feature configuration, matching chronology, and separate new output directories. The baseline runner requires an explicit output path for new runs; use `python run_baselines.py all --help`. Strict cache reuse checks input hashes, settings and realized folds. Do not reuse a legacy cache lacking a publication manifest; choose a new directory.

## Artifacts and computational provenance

Confidential data and fitted historical neural checkpoints are not distributed here. Historical serialized scikit-learn artifacts record version 1.6.1; NumPy paths are consistent with 1.x. Phase 1 device records indicate CUDA, and Phase 2 CPU, with seed 42. Exact historical Python, PyTorch, hardware and thread settings are unavailable. The later chronological second-target and split-comparison runs recorded Python 3.10.12, PyTorch 2.6.0+cu124, NumPy 1.26.4, pandas 2.3.3 and scikit-learn 1.6.1 (CPU execution). Later replay verification used a distinct documented CPU environment. These are not interchangeable historical locks. The existing requirements file records dependency lower bounds, not a pinned environment.

See [original protocol audit](validacao_dados_ausentes_codigos/CDAE_validacao_melhorado/PROTOCOL_PUBLICATION_AUDIT.md) and [final review](validacao_dados_ausentes_codigos/CDAE_validacao_melhorado/PROTOCOL_FINAL_REVIEW_20261207.md). Aggregate results remain unchanged. Historical exact retraining is not certified.

## Synthetic checks

From the publication implementation directory, with dependencies available:

```bash
python -m unittest discover -s tests -p 'test_publication*.py'
```

No industrial data or neural training is required for these checks. The final review must verify execution before merge.
