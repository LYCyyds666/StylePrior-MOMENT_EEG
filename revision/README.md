# Three-seed EEG revision

This directory supersedes the single-seed tables for the controlled MOMENT comparisons, not the archived external baselines. The source model does not consistently beat a conventional matched adapter. Its three-seed balanced accuracy is 64.09% on APAVA, 52.79% on short-excerpt SleepEDF, and 50.35% on binary REFED. Do not interpret the latter as useful valence prediction or the expert assignments as physiological specialization.

## Start here: verify the published evidence without a GPU

From the repository root:

```bash
python -B revision/verify.py
python -B tests/test_style_alignment.py
```

The first command uses only the Python standard library. It checks code fingerprints, the full dataset/method/seed/fold grid, routing coverage and recomputes all main-table means and seed SDs from the public per-seed table. The second uses PyTorch on CPU to exercise batch/channel alignment, gradients, batch permutation and configuration forwarding. Neither command reruns a patient prediction or validates a restricted file that is not present.

| Question | Public evidence |
|---|---|
| Which fits underlie the results? | [Experiment ledger](experiments.tsv): 855 main fits, 240 component fits, 60 two-channel fits. One row per actual selected fit; hashes identify the predictions and selected checkpoint. Wall time is per fit where recorded, not total GPU billing. |
| How does the method compare with matched capacity? | [Main table](tables/T1_same_backbone.tsv), [seed means](tables/seed_means.tsv), [between-fold variation](tables/between_fold_variation.tsv), [paired contrasts](tables/T4_paired_contrasts.tsv). `adapter_engine.py` verifies the eight insertion sites and trainable-count tolerance of 1%. |
| Which components or subjects benefit? | [Ablations and two-channel inputs](tables/T2_sleep_ablation_inputs.tsv), [subject-level change counts](tables/T5_subject_changes.tsv). Subject identifiers and individual scores are not included in this release. |
| What happens under adaptation? | [STSA scores](tables/T3_STSA.tsv), [pseudo-label and update diagnostics](tables/T6_STSA_reliability.tsv), [efficiency](tables/T7_efficiency.tsv). Timings are device-resident batch-32 FP32 measurements with TF32 off; STSA includes the update and second forward. Not an energy benchmark. |
| What do the mechanism checks show? | [Style](tables/T8_style.tsv), [expert masking](tables/T9_experts.tsv), [cross-seed routing](tables/T10_routing.tsv): 171 diagnostic fits and 114 pairings with the 2025 reference. Expert permutations are fitted on source-training samples only. |

## Re-run a selected fit with authorized inputs

Use Linux, one CUDA GPU and LF source checkouts. The recorded calibration used Python 3.12.3, PyTorch 2.8.0+cu128, NumPy 2.3.2, scikit-learn 1.8.0 and Transformers 5.3.0. SciPy is used for statistical analysis. Do not substitute the original README's NumPy pin for the recorded revision environment. The revision uses the root preprocessing and model implementations plus the explicit single-fold wrapper below, not the historical multi-GPU launch scripts.

1. Obtain the datasets lawfully from their providers and follow the dataset/preprocessing section in the [repository README](../README.md). Match the relative paths and SHA-256 values in [processed inputs](processed_inputs.json). Never download or load an untrusted pickle. Split definitions, counts and core code fingerprints are in [the fold manifest](engine/manifest.json).
2. Obtain `AutonLab/MOMENT-1-small` from its provider. Verify [the recorded config and pretrained weight hashes](pretrained_inputs.json); a mutable model name alone does not pin the content. The `-hf` mirror is optional; the primary directory is required.
3. Build the single-fold zipapp from the published, readable sources. The historical loader locates its resources in a **.zip** file; do not rename it to .pyz. Choose a new output directory for every invocation.

```bash
python -m zipapp revision/engine -o /tmp/styleprior-revision.zip
python -B /tmp/styleprior-revision.zip --help
# Only with authorized data and weights present; this example starts one real fit.
CUDA_VISIBLE_DEVICES=0 python -B /tmp/styleprior-revision.zip --dataset APAVA --mode source --seed 2025 --fold 0 --out runs/apava-source-2025-f0
# Study the resulting checkpoint and its stored predictions; does not retrain the source.
CUDA_VISIBLE_DEVICES=0 python -B /tmp/styleprior-revision.zip --dataset APAVA --mode source --seed 2025 --fold 0 --study-source runs/apava-source-2025-f0 --out runs/apava-study-2025-f0
```

These commands create private artifacts, including selected weights and per-sample probabilities; do not publish the run directories. The shared loader fixes split seed 2025, with training seeds 2025/2026/2027. Fold indices start at zero: APAVA 5 subject-disjoint folds, SleepEDF 20 and REFED 32 leave-one-subject-out folds. SleepEDF uses a central one-second excerpt. Two-channel experiments verify the original replication mapping. Source training disables STSA; in the separate streaming evaluation each target subject starts a fresh adapter and optimizer.

## Interpretation and access limits

Scores and paired differences are fractions, not percentages. Means give equal weight to folds within a seed, then equal weight to seeds. Subject-wise APAVA accuracy is true-class recall; its five-fold comparisons are descriptive. For the LOSO datasets, paired effects average the three seed differences within a held-out subject before a conditional percentile bootstrap (10,000 resamples, RNG 202512). Folds share training subjects. A blank CI is not a zero-width interval. In the style table a blank between-subject distance is undefined in a single-subject target fold.

The seven historical probability exceptions are **not** silently converted to passes: [replay summary](replay_summary.json). For seed 2025 fold 0, APAVA/SleepEDF/REFED had 1/3/3 rows outside the original tolerance (atol 1e-5, rtol 1e-4); no predicted classes changed. Independent current-device source inference agreed exactly. Canonical training scores use historical predictions; the three supplementary diagnostic folds use separate same-device evidence. Do not globally loosen the replay gate in `evaluate.py`.

No public deposit of individual recordings, trial predictions, subject features or trained checkpoints is asserted. The ledger identifies the retained private artifacts by content; eligible researchers should contact the authors about access, subject to applicable dataset terms. Exact participant-level recomputation requires those artifacts. The public verifier checks the aggregate release, not an independent retraining. GitHub is not a DOI archive.

**Source migration.** [Snapshot fingerprints](snapshot_sources.json) identify original member or archive bytes, not regenerated files. The public single-fold entry point replaces rental scheduling; it does not change the experimental grid. The model factory retains only the required definitions of the original preflight helper. The two historical eligibility lists for SleepEDF variants are combined into one three-seed selector. Scientific engine sources omit trailing blank lines. Archived receipt hashes identify the original bytes, not this repackaging. Historical results stay in their original commits; they are not silently overwritten.
