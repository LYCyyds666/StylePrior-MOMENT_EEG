"""Rebuild the aggregate revision tables on CPU; never export subject or sample rows."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
REV = HERE.parent
COUNTS = {"APAVA": 5, "SleepEDF": 20, "REFED": 32}
MAIN = ["source", "adapter", "linear", "lora", "full"]
ABL = ["no_affine", "no_hse", "no_affine_hse", "dense_no_hse", "source_2ch"]
ADAPT = ["original", "gate", "uniform", "normalize", "detach"]
KEYS = {
    "T1_same_backbone": ["dataset", "method"], "T2_sleep_ablation_inputs": ["dataset", "method"],
    "T3_STSA": ["dataset", "method"], "T4_paired_contrasts": ["dataset", "contrast", "metric"],
    "T5_subject_changes": ["dataset", "other", "metric"], "T6_STSA_reliability": ["dataset", "method"],
    "T7_efficiency": ["dataset", "method"], "T8_style": ["dataset", "split", "features"],
    "T9_experts": ["dataset"], "T10_routing": ["dataset"],
    "style_by_class": ["dataset", "split", "features", "class_stratum"],
}


def efficiency():
    source = json.loads((HERE / "efficiency.json").read_text())["measurements"]
    rows = []
    for ds, panel in source.items():
        base = statistics.median(panel["source"]["wall_seconds"])
        for method, cell in panel.items():
            times = cell["wall_seconds"]
            if len(times) != 20 or min(times) <= 0:
                raise ValueError("Invalid timed panel")
            median = statistics.median(times)
            rows.append(dict(dataset=ds, method=method, batch=cell["batch"], median_ms=1000*median,
                             samples_per_s=cell["batch"]/statistics.mean(times),
                             peak_MiB=cell["peak_allocated_bytes"]/2**20,
                             increment_MiB=cell["peak_increment_over_warm_bytes"]/2**20,
                             checkpoint_MiB=cell["checkpoint_bytes"]/2**20, parameters=cell["parameters"],
                             online_parameters=cell["online_trainable_parameters"], vs_source_latency=median/base))
    return pd.DataFrame(rows)


def paired_record(values, ds):
    rec = se.paired(values, infer=ds != "APAVA")
    del rec["differences"]
    if "ci95_conditional" in rec:
        rec["lo95"], rec["hi95"] = rec.pop("ci95_conditional")
    return rec


def private_tables(folder):
    def load(name):
        path = folder / (name + ".tsv")
        tag = json.loads((HERE / "private_inputs.json").read_text())[path.name]
        if hashlib.sha256(path.read_bytes()).hexdigest() != tag:
            raise ValueError("Not the archived CPU input: " + path.name)
        return pd.read_csv(path, sep="\t", float_precision="round_trip")

    folds, subjects = load("fold_scores"), load("subject_scores")
    means = folds.groupby(["dataset", "method", "seed"])[["ba", "f1", "acc"]].mean()
    scores = means.groupby(level=[0, 1]).agg(["mean", "std"])
    scores.columns = ["_".join(c) for c in scores]
    scores = scores.reset_index()
    tables = {"T1_same_backbone": scores[scores.method.isin(MAIN)],
              "T2_sleep_ablation_inputs": scores[(scores.dataset == "SleepEDF") & scores.method.isin(ABL+["source"])],
              "T3_STSA": scores[scores.method.isin(ADAPT+["source"])]}
    individuals = subjects.groupby(["dataset", "method", "subject"])[["acc", "ba", "f1"]].mean()
    effects, people = [], []
    for ds, count in COUNTS.items():
        # Average the three paired differences within each held-out fold, not 3*n independent observations.
        comparisons = [(m, {"source": 1, m: -1}) for m in MAIN[1:] + (ABL if ds == "SleepEDF" else [])]
        components = list(ABL[:4])
        if ds == "SleepEDF":
            for left, right in [("no_hse", "dense_no_hse"), ("no_affine", "no_affine_hse"), ("no_hse", "no_affine_hse")]:
                label = left + "_minus_" + right
                comparisons.append((label, {left: 1, right: -1}))
                components.append(label)
            components.append("affine_by_hse_interaction")
            comparisons.append((components[-1], {"source": 1, "no_affine": -1, "no_hse": -1, "no_affine_hse": 1}))
        comparisons += [(m+"_minus_source", {m: 1, "source": -1}) for m in ADAPT]
        alternatives = [m+"_minus_original_STSA" for m in ADAPT[1:]]
        comparisons += [(label, {m: 1, "original": -1}) for label, m in zip(alternatives, ADAPT[1:])]
        for metric in ("ba", "f1"):
            wide = folds[folds.dataset == ds].pivot(index="seed", columns=["method", "fold"], values=metric)
            by_name = {}
            for label, weights in comparisons:
                diffs = sum(w*wide[m].to_numpy() for m, w in weights.items())
                if diffs.shape != (3, count) or not np.isfinite(diffs).all():
                    raise ValueError("Incomplete seed/fold pairs")
                seed_delta = sum(w*means.loc[(ds, m), metric] for m, w in weights.items())
                rec = dict(dataset=ds, contrast=label, formula=" ".join(f"{w:+d}*{m}" for m,w in weights.items()),
                           metric=metric, seed_sd=seed_delta.std(), **paired_record(diffs.mean(0), ds))
                effects.append(rec)
                by_name[label] = rec
            if ds != "APAVA":
                families = {"holm_legacy": ["linear", "lora", "full"], "holm_4_controls": MAIN[1:],
                            "holm_4_STSA": alternatives}
                if ds == "SleepEDF":
                    families["holm_components"] = components
                for column, names in families.items():
                    se.holm([by_name[n] for n in names], column)
        for other in MAIN[1:] + ADAPT:
            for metric in (["acc"] if ds == "APAVA" else ["ba", "f1"]):
                src = individuals.loc[(ds, "source"), metric]
                comp = individuals.loc[(ds, other), metric]
                delta = comp-src if other in ADAPT else src-comp
                people.append(dict(dataset=ds, other=other, metric=metric, best_source=src.max(), worst_source=src.min(),
                                   direction="other - source" if other in ADAPT else "source - other",
                                   **paired_record(delta, ds)))
    tables.update(T4_paired_contrasts=pd.DataFrame(effects), T5_subject_changes=pd.DataFrame(people))
    rel = load("STSA_reliability_folds")
    # These two columns were recorded and reduced as float32 in the archived computation.
    rel[["weight_correct", "weight_wrong"]] = rel[["weight_correct", "weight_wrong"]].astype("float32")
    tables["T6_STSA_reliability"] = rel.groupby(["dataset", "method"]).mean(numeric_only=True).drop(columns=["seed", "fold"]).reset_index()
    style = load("style_class_conditioned")
    tables["T8_style"] = style[style.class_stratum == "all"].groupby(["dataset", "split", "features"])[["within_msd", "between_msd"]].mean().reset_index()
    strata = []
    for identity, group in style[style.class_stratum != "all"].groupby(KEYS["style_by_class"]):
        row = dict(zip(KEYS["style_by_class"], identity))
        row["class_stratum"] = int(row["class_stratum"])
        for which in ("within", "between"):
            metric = which + "_msd"
            valid = group.dropna(subset=[metric])
            row.update({metric: valid[metric].mean(), "n_"+which+"_fits": len(valid),
                        "n_"+which+"_folds": valid.fold.nunique()})
        strata.append(row)
    tables["style_by_class"] = pd.DataFrame(strata)
    enc = folds.pivot(index=["dataset", "seed", "fold"], columns="method", values="ba")
    masked = enc[list(se.MASKS)].rsub(enc.source, axis=0).abs()
    mask_effects = pd.DataFrame({"mean_abs_ba": masked.mean(axis=1), "max_abs_ba": masked.max(axis=1)})
    tables["T9_experts"] = mask_effects.groupby(level="dataset").mean().reset_index()
    routing = load("routing_stability")
    tables["T10_routing"] = routing.groupby("dataset").agg(n_available=("seed", "size"), dominant_agreement=("dominant_agreement", "mean"),
                                                            routing_MAE=("target_mean_abs_diff", "mean")).reset_index()
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-tables", type=Path, help="Authorized final CPU intermediate directory (never uploaded); otherwise only T7 is rebuilt")
    parser.add_argument("--out", type=Path, help="Optional NEW output directory; default is read-only comparison")
    args = parser.parse_args()
    global np, pd, se
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(REV / "engine"))
    import summary_eval as se
    tables = {"T7_efficiency": efficiency()}
    if args.private_tables:
        tables.update(private_tables(args.private_tables))
    for name, actual in sorted(tables.items()):
        expected = pd.read_csv(REV / "tables" / (name+".tsv"), sep="\t", float_precision="round_trip")
        keys = KEYS[name]
        if set(expected) != set(actual) or actual.duplicated(keys).any() or expected.duplicated(keys).any():
            raise ValueError("Schema or duplicate key error: " + name)
        a = actual.set_index(keys).sort_index()
        b = expected.set_index(keys).sort_index()
        pd.testing.assert_index_equal(a.index, b.index)
        for col in b.columns:
            if pd.api.types.is_numeric_dtype(b[col]):
                # Original T6 weights are serialized float32 summaries; only that rounding gets extra tolerance.
                low_precision = name == "T6_STSA_reliability" and col in ("weight_correct", "weight_wrong")
                np.testing.assert_allclose(a[col], b[col], rtol=1e-7 if low_precision else 1e-12, atol=1e-14, equal_nan=True, err_msg=name+"/"+col)
            else:
                pd.testing.assert_series_equal(a[col], b[col], check_dtype=False)
        tables[name] = actual[expected.columns]
        print("MATCH", name, len(actual))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, df in tables.items():
            df.to_csv(args.out/(name+".tsv"), index=False, sep="\t")


if __name__ == "__main__":
    main()
