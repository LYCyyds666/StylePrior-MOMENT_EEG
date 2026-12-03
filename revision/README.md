# Three-seed EEG revision

This directory supersedes the single-seed tables for the controlled MOMENT comparisons, not the archived external baselines. The source model does not consistently beat a conventional matched adapter. Its three-seed balanced accuracy is 64.09% on APAVA, 52.79% on short-excerpt SleepEDF, and 50.35% on binary REFED. Do not interpret the latter as useful valence prediction or the expert assignments as physiological specialization.

## Start here: verify the published evidence without a GPU

From the repository root:

```bash
python -B revision/verify.py
python -B tests/test_style_alignment.py
python -B tests/test_revision_replay.py
```

The first command uses only the Python standard library. It checks the [release file hashes](aggregate_checksums.json), core code fingerprints and all 1,155 dataset/method/seed/fold keys. It recomputes T1–T3, the contrast means and seed SDs in T4, and both T10 routing metrics from public summaries. The second uses PyTorch on CPU to exercise batch/channel alignment, gradients, batch permutation and configuration forwarding. The third checks the replay and timing-panel rejection rules on synthetic inputs. None reruns a trial prediction or validates a restricted file that is not present.

| Question | Public evidence |
|---|---|
| Which fits underlie the results? | [Experiment ledger](experiments.tsv): 855 main fits, 240 component fits, 60 two-channel fits. One row per actual selected fit; hashes identify the predictions and selected checkpoint. Wall time is per fit where recorded, not total GPU billing. |
| How does the method compare with matched capacity? | [Actual trainable parameter counts and widths](tables/adapter_capacity.tsv), [main table](tables/T1_same_backbone.tsv), [seed means](tables/seed_means.tsv), [between-fold variation](tables/between_fold_variation.tsv) and [paired contrasts](tables/T4_paired_contrasts.tsv). The adapter audit checks eight insertion sites and a trainable-count tolerance of 1%; the observed differences were below 0.03% in all three datasets. |
| Which components or subjects benefit? | [Ablations and two-channel inputs](tables/T2_sleep_ablation_inputs.tsv), [subject-level change counts](tables/T5_subject_changes.tsv). T5 reports counts and extrema, not individual scores or identifiers. The fold manifest uses pseudonymous subject indices to describe splits. |
| What happens under adaptation? | [STSA scores](tables/T3_STSA.tsv), [pseudo-label and update diagnostics](tables/T6_STSA_reliability.tsv), [efficiency](tables/T7_efficiency.tsv). Timings are device-resident batch-32 FP32 measurements with TF32 off; STSA includes the update and second forward. Not an energy benchmark. |
| What do the mechanism checks show? | [Style](tables/T8_style.tsv), [style distances within each true class](tables/style_by_class.tsv), [expert masking](tables/T9_experts.tsv), [cross-seed routing](tables/T10_routing.tsv) and [routing by seed](tables/routing_by_seed.tsv): 171 diagnostic fits and 114 pairings with the 2025 reference. Class-specific means use only estimable distances; the fit and distinct-fold counts are shown separately. Expert permutations are fitted on source-training samples only. |

### Rebuild the paper tables on CPU

With NumPy, pandas and SciPy installed, run `python -B revision/analysis/rebuild.py` to recompute all 18 rows of **T7** from the [timing and memory measurements](analysis/efficiency.json). Each row uses 20 timed batches on one NVIDIA RTX PRO 6000 Blackwell Server Edition. Latency is the median batch time; throughput uses the mean time. No input recordings, weights or GPU are needed for this check.

An authorized holder of the five final CPU intermediates in [the input fingerprints](analysis/private_inputs.json) can run:

```bash
python -B revision/analysis/rebuild.py --private-tables /path/to/authorized/cpu-intermediates
```

This compares every T1–T10 row, including the effects, bootstrap intervals, Holm corrections and subject change counts, with the published tables. It is read-only unless `--out NEW_DIRECTORY` is supplied. New outputs contain only aggregates. Do not upload the private inputs: the fold and subject tables are not anonymized by removing names. This is a check of the archived analysis, not a fresh model run.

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

### Replay the historical supplement and measure efficiency

For the three **archived** source fits at seed 2025, fold 0, use the original fit directory from the [ledger](experiments.tsv) with its checkpoint, report and predictions. A fresh training run is not a substitute for that directory. Example for APAVA, from the repository root (Bash): run the three commands as separate processes on the **same** otherwise idle GPU. Use new output directories. Repeat with the corresponding dataset/fit for SleepEDF or REFED.

```bash
export CUDA_VISIBLE_DEVICES=0
pkg=/tmp/styleprior-revision.zip
fit=/path/to/authorized/APAVA-source-2025-fold0
args=(--dataset APAVA --mode source --seed 2025 --fold 0)
python -B "$pkg" "${args[@]}" --make-reference "$fit" --out runs/apava-reference
python -B "$pkg" "${args[@]}" --study-source "$fit" --current-device-reference runs/apava-reference --out runs/apava-study
python -B "$pkg" "${args[@]}" --profile-fit "$fit" --current-device-reference runs/apava-reference --out runs/apava-profile-source
```

For each of the four controls, run a separate process using `--profile-fit` with its own completed fit and mode (`linear`, `lora`, `full`, or `adapter`), without `--current-device-reference`. For example:

```bash
python -B "$pkg" --dataset APAVA --mode linear --seed 2025 --fold 0 --profile-fit /path/to/authorized/APAVA-linear-2025-fold0 --out runs/apava-profile-linear
python -B revision/engine/combine_profiles.py --help
```

The source profile measures both source-only and STSA. The [combiner](engine/combine_profiles.py) checks that all five method reports used the same panel before combining. Its output and the per-fold replay files remain private; only the selected timing measurements above are public. A new discrepancy is not a pass: preserve the diagnostic and investigate it rather than increasing the tolerance.

## Interpretation and access limits

Scores and paired differences are fractions, not percentages. Means give equal weight to folds within a seed, then equal weight to seeds. Subject-wise APAVA accuracy is true-class recall; its five-fold comparisons are descriptive. For the LOSO datasets, paired effects average the three seed differences within a held-out subject before a conditional percentile bootstrap (10,000 resamples, RNG 202512). Folds share training subjects. A blank CI is not a zero-width interval. In the style table a blank between-subject distance is undefined in a single-subject target fold.

The seven historical probability exceptions are **not** silently converted to passes: [replay summary](replay_summary.json). For seed 2025 fold 0, APAVA/SleepEDF/REFED had 1/3/3 rows outside the original tolerance (atol 1e-5, rtol 1e-4); no predicted classes changed. Independent current-device source inference agreed exactly. Canonical training scores use historical predictions; the three supplementary diagnostic folds use separate same-device evidence. Do not globally loosen the replay gate in `evaluate.py`.

This `revision/` directory does not distribute recordings, trial predictions, subject feature arrays or trained checkpoints. The current repository tree also omits seven older pickles with trial-level outputs and three historical routing CSVs indexed by subject. Their removal does not affect T1–T10; the separate [class- and layer-level routing tables](../routing_analysis/) remain public. The ledger identifies the revision's retained private artifacts by content; eligible researchers should contact the authors about access, subject to applicable dataset terms. Exact participant-level recomputation requires authorized inputs. The public verifier checks the aggregate release, not an independent retraining. GitHub is not a DOI archive.

**Source migration.** [Snapshot fingerprints](snapshot_sources.json) identify original member or archive bytes, not regenerated files. The public single-fold entry point replaces rental scheduling; it does not change the experimental grid. The model factory retains only the required definitions of the original preflight helper. The two historical eligibility lists for SleepEDF variants are combined into one three-seed selector. Scientific engine sources omit trailing blank lines. Archived receipt hashes identify the original bytes, not this repackaging. Historical results stay in their original commits; they are not silently overwritten.
