# StylePrior-MOMENT

Code and experiment records for **StylePrior-MOMENT: Style-Aware Adaptation of Time-Series Foundation Models for Cross-Subject EEG Classification**.

StylePrior-MOMENT studies how a general time-series foundation model can be adapted to EEG recorded from unseen subjects. The source-stage method freezes MOMENT-1-small and trains a Style-Adaptive Mixture-of-Experts (SA-MoE) module together with the classifier. The repository also includes Spatio-Temporal Style Adaptation (STSA), an optional batch-wise test-time procedure that updates a small target style adapter on an unlabeled subject stream.

**Current evidence:** see the [three-seed revision and verification instructions](revision/README.md). The matched adapter comparison does not show a consistent source-model advantage across datasets. STSA is optional, with mixed effects. The single-seed results and commands below are retained as historical context; use the revision entry point for the revised protocol.

The current checkout omits seven historical seed-2025 pickle files because they contain trial-level labels and predictions. The [historical paper tables](paper_tables/) and [corrected single-seed statistics](results_corrected/styleprior_corrected_statistics.csv) remain available. Rebuilding those historical analyses requires authorized local copies of the corresponding inputs; the three-seed revision tables do not depend on the seven files. This change applies to the current tree, not to earlier commits.

## Method overview

The framework has two stages:

1. **Source-stage adaptation.** MOMENT-1-small remains frozen. SA-MoE learns subject-conditioned feature-statistic alignment, sparse top-2 routing over five experts, and a hybrid-shared expert (HSE).
2. **Optional streaming adaptation.** For each unseen subject, STSA initializes a new `StyleAdaptor` and Adam optimizer, processes target batches in order, and updates only 16,384 style parameters using discrepancy-weighted pseudo-label loss.

The source model and the STSA extension are reported separately throughout the experiments.

## Repository layout

The main files are organized as follows:

```text
.
├── MoE_moment/
│   └── momentfm/models/
│       ├── SS_MOMENT.py
│       └── layers/
│           ├── SA_MoE.py
│           └── SA_MoE_components.py
├── two_stage_training_multidataset.py
├── experiment_protocol.py
├── routing_analysis.py
├── export_routing_analysis.py
├── launch_revised_experiments_10gpu.sh
├── merge_styleprior_shards.py
├── merge_ablation_sleepedf_shards.py
├── moment_internal_baselines_multidataset.py
├── ablation_sleepedf.py
├── count_trainable_params.py
├── eegnet_baseline.py
├── graphsleepnet_baseline.py
├── salientsleepnet_baseline.py
├── mmcnn_baseline.py
├── bimtta_baseline.py
├── cbramod_baseline_multidataset.py
├── preprocessing.py
├── preprocessing_sleepedf.py
├── preprocessing_refed.py
├── download.py
├── collect_metrics_table.py
├── aggregate_pkl_results.py
├── audit_paper_consistency.py
├── run_sleepedf_baseline_shard.py
├── merge_sleepedf_baseline_shards.py
├── regenerate_main_paper_tables.py
├── inject_styleprior_metrics.py
├── merge_bimtta_results.py
├── merge_moment_internal_parallel.py
├── merge_cbramod_parallel.py
├── utils.py
├── requirements.txt
├── datasets/
├── results/
├── results_corrected/
├── routing_analysis/
└── MOMENT-1-small/
```

For the three-seed revision, start with the [single-fold runner and evidence index](revision/README.md). The original entry point, `two_stage_training_multidataset.py`, trains the source model and can evaluate STSA on the same subject-disjoint splits.

## Environment

The archived environment uses PyTorch 2.8.0 with CUDA 12.8. Create an isolated environment and install the pinned dependencies from the repository root:

```bash
conda create -n styleprior-moment python=3.10 -y
conda activate styleprior-moment
pip install -r requirements.txt
```

The pinned packages are:

```text
huggingface_hub==1.7.2
numpy==2.4.3
scikit_learn==1.8.0
torch==2.8.0+cu128
torcheeg==1.1.3
transformers==5.3.0
```

If `torch==2.8.0+cu128` is unavailable from the default package index, install the matching CUDA 12.8 wheel from the official PyTorch index before installing the remaining requirements.

## MOMENT checkpoint

Download the official `AutonLab/MOMENT-1-small` checkpoint with the included helper:

```bash
python download.py
```

The training scripts expect the downloaded checkpoint at:

```text
./MOMENT-1-small/
```

The tracked `MOMENT-1-small/config.json` records the model configuration. The downloaded weight files are not expected to be committed to Git. Change `model_path` in the training scripts if the checkpoint is stored elsewhere.

## Datasets

The experiments use three datasets:

| Dataset | Task | Subjects | Evaluation |
|---|---|---:|---|
| APAVA | Alzheimer's disease vs. healthy control | 23 | 5-fold cross-subject |
| Sleep-EDF | Wake/N1/N2/N3/REM classification from the central one second of each scored 30-second epoch | 20 | 20-fold LOSO |
| REFED | EEG-only binary valence classification | 32 | 32-fold LOSO |

Preprocess Sleep-EDF from the original PSG EDF files:

```bash
python preprocessing_sleepedf.py \
  --data_dir ./raw_sleepedf \
  --output_dir ./datasets/sleepedf
```

This creates `datasets/sleepedf/sleepedf_all.pkl`, which is the path expected by the training scripts.

For REFED, retain the provider's `data/` and `annotations/` directories and run:

```bash
python preprocessing_refed.py \
  --data_dir ./datasets/REFED \
  --output_dir ./datasets/refed
```

This creates `datasets/refed/refed_all.pkl`. The resulting processed-data layout is:

```text
datasets/
├── sleepedf/
└── refed/
```

APAVA loading and five-fold subject splits are implemented in `preprocessing.py`. Processed APAVA folds are cached under `./cache` by default.

The raw datasets are not redistributed in this repository. Obtain them from their original providers and follow their access and usage conditions. The default model inputs have 16 channels, 256 Hz, and 256 samples per example. In Sleep-EDF, the two recorded EEG derivations are repeated to form those 16 inputs; repetition adds no spatial information. The [revised input comparison](revision/tables/T2_sleep_ablation_inputs.tsv) includes the original two-channel representation. The archived GraphSleepNet, SalientSleepNet, and MMCNN configurations likewise use 256-sample Sleep-EDF excerpts, not reconstructed 1024-sample epochs.

## Running StylePrior-MOMENT

The commands below describe the historical workflow and may overwrite local single-seed result files. Use a disposable copy if you need to run them. For new revision fits, use the [non-overwriting single-fold CLI](revision/README.md) instead.

```bash
python two_stage_training_multidataset.py --dataset APAVA
python two_stage_training_multidataset.py --dataset SleepEDF
python two_stage_training_multidataset.py --dataset REFED
```

To select a GPU for a single process:

```bash
CUDA_VISIBLE_DEVICES=0 python two_stage_training_multidataset.py --dataset SleepEDF
```

The corrected implementation writes aggregated files to:

```text
results_corrected/ss_moment_APAVA_seed2025.pkl
results_corrected/ss_moment_SleepEDF_seed2025.pkl
results_corrected/ss_moment_REFED_seed2025.pkl
```

Each file contains the source-model metrics, STSA metrics, and fold-level records:

```python
{
    "dataset": ...,
    "seed": 2025,
    "k_folds": ...,
    "completed_folds": ...,
    "baseline_metrics": ...,
    "tta_metrics": ...,
    "fold_results": ...,
}
```

Here, `baseline_metrics` refers to source-trained StylePrior-MOMENT without target updates. `tta_metrics` refers to the optional STSA evaluation.

The corrected protocol initializes each unseen validation or test subject
embedding from the current mean of the source-training subject embeddings.
Initialization is repeated immediately before each validation pass and before
test evaluation. The ten-GPU launch, merge, validation, and routing-export
commands are documented in `REVISED_EXPERIMENTS_GUIDE.md`.

## Test-time adaptation protocol

The reported STSA results follow a subject-wise streaming protocol:

- target batches use `shuffle=False` and remain in their original within-subject order;
- a new `StyleAdaptor` is initialized with `gamma = 1` and `beta = 0` for every held-out subject;
- Adam state is also reinitialized at the beginning of every subject;
- adapter state is retained only within the current subject and is never transferred across subjects or folds;
- the backbone, router, expert pool, HSE, and classifier remain frozen;
- only the 16,384 `StyleAdaptor` parameters receive gradients;
- one update is performed per target batch, followed by a second forward pass for the reported prediction;
- test labels are used only after prediction to calculate metrics.

For APAVA, a fold can contain more than one test subject. Each subject is adapted independently, after which their predictions are concatenated to calculate the fold-level metrics.

## Baselines

The repository contains the following comparison implementations:

- `moment_internal_baselines_multidataset.py`: MOMENT linear probing, LoRA, and full fine-tuning;
- `eegnet_baseline.py`;
- `graphsleepnet_baseline.py`;
- `salientsleepnet_baseline.py`;
- `mmcnn_baseline.py`;
- `bimtta_baseline.py`;
- `cbramod_baseline_multidataset.py`.

Several baseline scripts expose fold-range and GPU arguments for parallel execution. Run the corresponding help command before launching a large job:

```bash
python moment_internal_baselines_multidataset.py --help
python bimtta_baseline.py --help
python cbramod_baseline_multidataset.py --help
```

The same-backbone MOMENT baselines use `linear`, `lora`, or `full` mode. For example:

```bash
python moment_internal_baselines_multidataset.py \
  --dataset SleepEDF \
  --mode lora \
  --model_path ./MOMENT-1-small \
  --gpu_id 0 \
  --start_fold 0 \
  --end_fold 20 \
  --output_dir ./results_moment_internal
```

For CBraMod, place the external implementation under `./CBraMod` and provide its pretrained checkpoint when it is not stored at the default location:

```bash
python cbramod_baseline_multidataset.py \
  --dataset APAVA \
  --mode full \
  --cbramod_root ./CBraMod \
  --checkpoint ./CBraMod/pretrained_weights/pretrained_weights.pth \
  --gpu_id 0
```

BiM-TTA fold shards can be merged after parallel evaluation:

```bash
python merge_bimtta_results.py --dataset REFED --seed 2025
```

All reported comparisons use the same subject partitions. For Sleep-EDF, the corrected GraphSleepNet, SalientSleepNet, and MMCNN configurations use the same 256-sample cached excerpts as the other evaluated methods. Architecture-specific processing remains inside each model.


### Corrected Sleep-EDF baseline runs

The earlier 1024-sample configuration was inconsistent with the cached 256-sample Sleep-EDF inputs. MMCNN and GraphSleepNet were rerun over all 20 LOSO folds after setting `seq_len=256`. SalientSleepNet did not require a numerical rerun because its `seq_len` field is not used in the forward computation, but its configuration was also corrected to 256.

| Method | Accuracy | Balanced Accuracy | Macro-F1 |
|---|---:|---:|---:|
| GraphSleepNet | 72.27 ± 8.27 | 55.97 ± 5.40 | 47.92 ± 5.67 |
| MMCNN | 78.29 ± 6.93 | 63.76 ± 5.79 | 55.28 ± 5.48 |

The historical merge writes `results/graphsleepnet_SleepEDF_seed2025.pkl` and `results/mmcnn_SleepEDF_seed2025.pkl` locally; neither file is distributed in the current checkout.

Example shard and merge commands:

    CUDA_VISIBLE_DEVICES=0 python run_sleepedf_baseline_shard.py \
      --model mmcnn --start_fold 0 --end_fold 4

    python merge_sleepedf_baseline_shards.py \
      --input_dir ./results_parallel_seq256 \
      --result_dir ./results
## Historical single-seed ablation

The single-seed ablation used all 20 Sleep-EDF folds and separated source-stage components from STSA. Its source-only comparison included:

- complete SA-MoE;
- source model without Subject-Conditioned Style Normalization (SCSN);
- source model without HSE.

STSA must remain disabled for all three source-only rows. The complete source model with STSA is reported as a separate deployment comparison. This distinction is important: an ablation that removes SCSN or HSE while leaving STSA active does not isolate the source-stage contribution.

The table below comes from the archived seed-2025 outputs formerly distributed in `results_corrected/`. For the revised three-seed component and input comparisons, use [the ablation table](revision/tables/T2_sleep_ablation_inputs.tsv).

| Sleep-EDF variant | Accuracy | Balanced Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Source w/o SCSN | 82.70 ± 7.29 | 57.04 ± 4.96 | 54.40 ± 5.92 |
| Source w/o HSE | 83.41 ± 6.11 | 56.16 ± 3.47 | 53.58 ± 4.86 |
| Complete source model | 83.70 ± 5.74 | 56.94 ± 3.93 | 54.31 ± 5.12 |
| Complete source model + STSA | 82.99 ± 4.29 | 50.23 ± 5.92 | 49.80 ± 4.82 |

Neither source-component difference remains significant after Holm correction (all adjusted p ≥ 0.2174). The fold-wise evidence therefore does not establish a statistically separable contribution for SCSN or HSE alone.

## Historical single-seed results (not the revision tables)

Values below are mean ± standard deviation over subject-disjoint folds.

| Dataset | Method | Accuracy | Balanced Accuracy | Macro-F1 |
|---|---|---:|---:|---:|
| APAVA | MOMENT-Linear | 57.96 ± 20.48 | 65.72 ± 14.64 | 47.94 ± 17.05 |
| APAVA | MOMENT-LoRA | 58.31 ± 18.82 | 65.51 ± 15.66 | 48.85 ± 14.33 |
| APAVA | MOMENT-Full | 55.14 ± 16.82 | 60.38 ± 14.31 | 46.80 ± 15.64 |
| APAVA | StylePrior-MOMENT (source) | 66.35 ± 19.08 | 71.52 ± 17.41 | 56.50 ± 16.14 |
| APAVA | StylePrior-MOMENT + STSA | 67.61 ± 16.89 | 71.10 ± 15.88 | 59.67 ± 16.86 |
| Sleep-EDF | MOMENT-Linear | 78.47 ± 7.53 | 48.19 ± 2.99 | 44.21 ± 4.92 |
| Sleep-EDF | MOMENT-LoRA | 81.31 ± 6.91 | 54.06 ± 4.52 | 50.41 ± 5.63 |
| Sleep-EDF | MOMENT-Full | 82.30 ± 7.60 | 54.26 ± 4.17 | 51.90 ± 5.49 |
| Sleep-EDF | StylePrior-MOMENT (source) | 83.70 ± 5.74 | 56.94 ± 3.93 | 54.31 ± 5.12 |
| Sleep-EDF | StylePrior-MOMENT + STSA | 82.99 ± 4.29 | 50.23 ± 5.92 | 49.80 ± 4.82 |
| REFED | MOMENT-Linear | 75.99 ± 5.61 | 50.03 ± 0.18 | 43.21 ± 1.95 |
| REFED | MOMENT-LoRA | 75.57 ± 5.68 | 50.00 ± 0.37 | 43.76 ± 1.91 |
| REFED | MOMENT-Full | 74.49 ± 5.85 | 49.99 ± 0.63 | 44.79 ± 2.62 |
| REFED | StylePrior-MOMENT (source) | 71.48 ± 6.19 | 50.62 ± 1.26 | 48.43 ± 2.56 |
| REFED | StylePrior-MOMENT + STSA | 68.58 ± 5.83 | 50.69 ± 1.68 | 49.60 ± 2.35 |

In the archived seed-2025 comparison, the source model had higher mean balanced accuracy and macro-F1 than linear probing, LoRA and full fine-tuning on each dataset. That comparison did not include a parameter-matched adapter; the [three-seed comparison](revision/tables/T1_same_backbone.tsv) does, and shows no consistent source-model advantage over it. Results for external architectures are context, not a controlled ranking.

Two-sided paired Wilcoxon signed-rank tests with Holm correction are reported for Sleep-EDF and REFED. APAVA is kept descriptive because it has only five fold-level observations. Neither the source-only SCSN nor HSE comparison on Sleep-EDF is significant after correction.

## Routing analysis

Source-model test evaluation records per-layer router probabilities, top-1 and
top-k expert utilization, raw and normalized routing entropy, and
subject/class expert counts. For APAVA, SleepEDF and REFED, the [public routing exports](routing_analysis/)
retain the three class-level tables and the three layer-level tables. The three
historical heatmap tables indexed by individual subject are kept offline, not in
the current checkout. The [three-seed routing comparison](revision/tables/T10_routing.tsv)
uses separate cross-seed summaries; none of the revision tables (T1–T10) requires those three CSVs.

With authorized historical inputs, regenerate the CSVs and optional plots locally:

```bash
for dataset in APAVA SleepEDF REFED; do
  python export_routing_analysis.py \
    --dataset "$dataset" \
    --results_dir results_corrected \
    --output_dir routing_analysis \
    --plot
done
```

## Parameter accounting

| Dataset | Total parameters | Source-trainable parameters | Trainable ratio | STSA-updated parameters |
|---|---:|---:|---:|---:|
| APAVA | 46,067,655 | 10,730,247 | 23.292% | 16,384 |
| Sleep-EDF | 46,090,698 | 10,753,290 | 23.331% | 16,384 |
| REFED | 46,072,263 | 10,734,855 | 23.300% | 16,384 |

SA-MoE updates approximately 69.6% fewer source-training parameters than full MOMENT fine-tuning. It is not the smallest stored model and updates more parameters than LoRA. The term *parameter-efficient* therefore refers to the reduction relative to full MOMENT fine-tuning and to the restricted 16,384-parameter test-time update, not to minimum storage, runtime, or memory use.

Regenerate the parameter table with:

```bash
python count_trainable_params.py \
  --all_datasets \
  --model_path ./MOMENT-1-small \
  --out ./paper_tables/param_efficiency.csv
```

To regenerate the historical single-seed tables (not the revision tables):

    python regenerate_main_paper_tables.py
To inspect a directory of serialized experiment outputs without rerunning training:

```bash
python aggregate_pkl_results.py \
  --glob './results_corrected/**/*.pkl' \
  --out results_summary.csv
```

## Historical single-seed settings

The archived single-seed runs used:

| Setting | Value |
|---|---:|
| Random seed | 2025 |
| Source batch size | 32 |
| Maximum epochs | 30 |
| Optimizer | AdamW |
| Source learning rate | 5e-5 |
| Weight decay | 1e-5 |
| Early-stopping patience | 5 |
| LR scheduler | ReduceLROnPlateau |
| Scheduler factor / patience | 0.5 / 3 |
| Validation criterion | Balanced accuracy |
| Number of experts / top-k | 5 / 2 |
| Subject / expert embedding dimension | 64 / 32 |
| Auxiliary routing-loss weight | 0.001 |
| STSA optimizer | Adam |
| STSA learning rate | 5e-4 |
| STSA batch size | 64 |
| STSA steps per batch | 1 |

In the historical results above, standard deviations measure variation across held-out folds at one training seed. The [revision](revision/README.md) keeps the splits fixed and reports both [variation across training seeds](revision/tables/seed_means.tsv) and [variation across folds](revision/tables/between_fold_variation.tsv).

## Known limitations

- The revised controlled comparison uses three training seeds on fixed subject splits; these are not independent replications on new cohorts.
- The [efficiency measurements](revision/tables/T7_efficiency.tsv) report latency, throughput and peak memory at batch size 32 on one hardware configuration. They do not measure energy use or end-to-end clinical deployment.
- The source-only component ablation is limited to Sleep-EDF.
- STSA is sensitive to the target stream and should not be assumed to improve every dataset.

## Citation

This repository accompanies the manuscript named above; it does not give a final publication citation.

## Contact

Yicong Lei
Data Science and Technology Program, School of Science and School of Engineering
The Hong Kong University of Science and Technology
Email: `yleiaq@connect.ust.hk`
