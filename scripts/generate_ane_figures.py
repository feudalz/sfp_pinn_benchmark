from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from nuclear_sfp_nn.ane_benchmark import TARGET_COLUMNS


MODEL_LABELS = {
    "engineering_power_law": "Engineering power law",
    "polynomial_regression": "Polynomial regression",
    "random_forest": "Random forest",
    "mlp_ensemble": "MLP ensemble",
    "physics_feature_mlp": "Physics-feature MLP",
    "pinn_mlp": "PINN MLP",
    "decay_residual_hybrid": "Residual hybrid",
    "pinn_decay_residual_hybrid": "PINN residual hybrid",
}
TARGET_LABELS = {
    "decay_heat_kw": "Decay heat",
    "equilibrium_temp_c": "Equilibrium temp.",
    "temp_6h_c": "Temperature at 6 h",
    "temp_24h_c": "Temperature at 24 h",
    "peak_temp_48h_c": "Peak temp. through 48 h",
}
COLORS = ["#3B6FB6", "#E07A1F", "#3A8D6D", "#C84A4A", "#5D9CA4", "#7A66A8", "#D486A5", "#817567"]


def _save(figure, output_dir: Path, number: int) -> Path:
    path = output_dir / f"figure {number}.png"
    figure.savefig(path, dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def external_figures(output_dir: Path, source_dir: Path) -> None:
    for source_name, output_name in (
        ("elter_2020_figure1.png", "figure 1.png"),
        ("cuomo_2022_figure2.png", "figure 2.png"),
    ):
        source = source_dir / source_name
        if source.exists():
            shutil.copy2(source, output_dir / output_name)


def architecture_figure(output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(13.8, 6.4))
    ax.set_xlim(0, 13.8)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    edge = "#263746"
    arrow = "#425563"
    accent = "#E7EEF3"

    def box(x, y, width, height, text, fill="#FFFFFF", fontsize=9.4, weight="normal", linewidth=1.15):
        ax.add_patch(Rectangle((x, y), width, height, facecolor=fill, edgecolor=edge, linewidth=linewidth))
        ax.text(
            x + width / 2,
            y + height / 2,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            weight=weight,
            linespacing=1.12,
        )

    def connect(start, end, *, dashed=False, curve=0.0):
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=12,
                color=arrow,
                linewidth=1.15,
                linestyle="--" if dashed else "-",
                connectionstyle=f"arc3,rad={curve}",
            )
        )

    ax.text(0.55, 5.92, "Prediction path", fontsize=10.5, weight="bold", color=edge)
    box(0.55, 4.55, 2.15, 0.92, "Fuel-cohort histories\nPool inventory and\ncooling conditions", fontsize=9.0)
    box(3.15, 4.55, 2.25, 0.92, "Standardization and\nphysics-derived variables")
    box(5.90, 4.55, 1.72, 0.92, "Multilayer\nperceptron", fill=accent, weight="bold")
    box(8.12, 4.38, 3.35, 1.26, "Joint model outputs\nDecay heat and equilibrium, 6 h,\n24 h, and peak 48 h temperatures")
    connect((2.70, 5.01), (3.15, 5.01))
    connect((5.40, 5.01), (5.90, 5.01))
    connect((7.62, 5.01), (8.12, 5.01))

    ax.text(0.55, 3.72, "Terms used to train the PINN", fontsize=10.5, weight="bold", color=edge)
    box(0.55, 2.78, 2.35, 0.60, "Supervised target error", fontsize=9.1)
    box(0.55, 1.98, 2.35, 0.60, "Pool heat-balance residual", fontsize=9.1)
    box(0.55, 1.18, 2.35, 0.60, "Transient-direction penalty", fontsize=9.1)
    box(0.55, 0.38, 2.35, 0.60, "Decay-heat monotonicity", fontsize=9.1)

    loss_center = (4.25, 1.88)
    ax.add_patch(Circle(loss_center, 0.50, facecolor=accent, edgecolor=edge, linewidth=1.2))
    ax.text(*loss_center, "weighted\nloss", ha="center", va="center", fontsize=9.2, weight="bold", linespacing=1.05)
    for y in (3.08, 2.28, 1.48, 0.68):
        connect((2.90, y), (3.78, 1.88), curve=0.0)
    connect((3.15, 4.55), (2.90, 3.08), curve=0.10)
    connect((4.25, 2.38), (6.68, 4.55), dashed=True, curve=-0.16)
    ax.text(4.86, 3.13, "back-propagation", fontsize=8.2, color=arrow, rotation=34)

    ax.plot([5.25, 5.25], [0.32, 3.65], color="#AAB3BA", linewidth=0.8)
    ax.text(7.72, 3.72, "Residual-hybrid extension", fontsize=10.5, weight="bold", color=edge)
    box(
        6.00,
        1.20,
        3.12,
        1.72,
        "Residual model\n\nPhysics-derived variables\nEngineering decay-heat estimate\nNeural decay-heat prediction\n\nCalibrated on a disjoint subset",
        fill="#F5F3EE",
        fontsize=8.9,
    )
    ax.add_patch(Circle((10.08, 2.06), 0.27, facecolor="#FFFFFF", edgecolor=edge, linewidth=1.15))
    ax.text(10.08, 2.06, "+", ha="center", va="center", fontsize=13, color=edge)
    box(10.72, 1.59, 2.45, 0.94, "Corrected decay heat\n" r"$\hat{Q}_{\mathrm{PINN}} + \Delta Q$", fontsize=9.4)
    connect((9.12, 2.06), (9.81, 2.06))
    connect((10.35, 2.06), (10.72, 2.06))
    connect((9.85, 4.38), (10.08, 2.33), curve=0.0)

    _save(fig, output_dir, 3)


def clab_reference_figure(tables: Path, output_dir: Path) -> None:
    frame = pd.read_csv(tables / "serpent_reference_clab_predictions.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)
    for ax, column, title in [
        (axes[0], "serpent_interpolated_w", "Direct Serpent interpolation"),
        (axes[1], "published_corrected_w", "Solans et al. 27.1 W correction"),
    ]:
        for geometry, marker, color in [("17x17", "o", "#356BA4"), ("15x15", "s", "#C64B45")]:
            subset = frame[frame["geometry"] == geometry]
            ax.scatter(subset["measured_decay_heat_w"], subset[column], label=geometry, marker=marker, color=color, s=42, alpha=0.85)
        limits = [frame["measured_decay_heat_w"].min() * 0.90, frame["measured_decay_heat_w"].max() * 1.08]
        ax.plot(limits, limits, color="#222222", linewidth=1.1, linestyle="--")
        ax.set(xlim=limits, ylim=limits, title=title, xlabel="Measured decay heat (W)", ylabel="Predicted decay heat (W)")
        ax.grid(alpha=0.18)
    axes[1].legend(frameon=False)
    fig.suptitle("Serpent-informed decay heat compared with CLAB calorimetry", fontsize=13, weight="bold")
    _save(fig, output_dir, 4)


def validation_ranking_figure(tables: Path, output_dir: Path) -> None:
    frame = pd.read_csv(tables / "validation_model_selection.csv").sort_values("mean")
    fig, ax = plt.subplots(figsize=(9.5, 5.3))
    positions = np.arange(frame.shape[0])
    colors = [COLORS[list(MODEL_LABELS).index(name)] for name in frame["model"]]
    ax.barh(positions, frame["mean"], xerr=frame["std"].fillna(0), color=colors, alpha=0.92, capsize=3)
    ax.set_yticks(positions, [MODEL_LABELS[name] for name in frame["model"]])
    ax.invert_yaxis()
    ax.set_xlabel("Validation selection score (lower is better)")
    ax.set_title("Model ranking determined exclusively from validation data", weight="bold")
    ax.grid(axis="x", alpha=0.18)
    ax.set_xlim(0, frame["mean"].max() * 1.12)
    for y, value in zip(positions, frame["mean"]):
        ax.text(value + frame["mean"].max() * 0.025, y, f"{value:.3f}", va="center", fontsize=9)
    fig.tight_layout()
    _save(fig, output_dir, 5)


def _text_color(cmap, normalized: float) -> str:
    r, g, b, _ = cmap(float(np.clip(normalized, 0, 1)))
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if luminance < 0.48 else "black"


def test_heatmap_figure(tables: Path, output_dir: Path) -> None:
    frame = pd.read_csv(tables / "aggregate_metrics.csv")
    models = list(MODEL_LABELS)
    cmap = plt.get_cmap("cividis")
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.7), constrained_layout=True)
    for ax, split, title in [(axes[0], "iid_test", "Untouched IID test"), (axes[1], "domain_test", "Untouched domain-shift test")]:
        subset = frame[frame["split"] == split]
        matrix = subset.pivot(index="model", columns="target", values="nrmse_mean").reindex(index=models, columns=TARGET_COLUMNS)
        values = matrix.to_numpy(float)
        scaled = np.empty_like(values)
        for column in range(values.shape[1]):
            lo, hi = np.nanmin(values[:, column]), np.nanmax(values[:, column])
            scaled[:, column] = (values[:, column] - lo) / (hi - lo) if hi > lo else 0.0
        ax.imshow(scaled, aspect="auto", cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks(range(len(TARGET_COLUMNS)), [TARGET_LABELS[target] for target in TARGET_COLUMNS], rotation=28, ha="right")
        ax.set_yticks(range(len(models)), [MODEL_LABELS[name] for name in models])
        ax.set_title(title, weight="bold", pad=12)
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                ax.text(column, row, f"{values[row, column]:.2f}", ha="center", va="center", fontsize=9, color=_text_color(cmap, scaled[row, column]), weight="semibold")
    fig.suptitle("Target-level normalized RMSE (color scaled separately within each target)", fontsize=13, weight="bold")
    _save(fig, output_dir, 6)


def external_model_figure(tables: Path, output_dir: Path) -> None:
    models = pd.read_csv(tables / "all_seed_clab_model_metrics.csv")
    models = models[models["split"] == "clab_17x17"].groupby("model")["mape_pct"].agg(["mean", "std"])
    refs = pd.read_csv(tables / "serpent_reference_clab_metrics.csv")
    refs = refs[refs["subset"] == "clab_17x17"].set_index("method")
    labels = [MODEL_LABELS[name] for name in MODEL_LABELS] + ["Direct Serpent interpolation", "Solans et al. 27.1 W correction"]
    means = [float(models.loc[name, "mean"]) for name in MODEL_LABELS] + [float(refs.loc["serpent_interpolation", "mape_pct"]), float(refs.loc["solans_27.1_w_correction", "mape_pct"])]
    errors = [float(models.loc[name, "std"]) for name in MODEL_LABELS] + [0.0, 0.0]
    colors = COLORS + ["#2B2B2B", "#FFFFFF"]
    edges = ["none"] * len(MODEL_LABELS) + ["none", "#2B2B2B"]
    fig, ax = plt.subplots(figsize=(10.5, 6.4))
    y = np.arange(len(labels))
    for idx, (value, error, color, edge) in enumerate(zip(means, errors, colors, edges)):
        ax.barh(idx, value, xerr=error, color=color, edgecolor=edge, linewidth=1.4, capsize=3)
        label_x = (value + error) * 1.08 if error else value * 1.08
        ax.text(label_x, idx, f"{value:.2f}%", va="center", fontsize=9)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(1.2, 260)
    ax.set_xlabel("MAPE on 16 measured 17x17 CLAB assemblies (log scale)")
    ax.set_title("External decay-heat comparison: trained surrogates and reference interpolation", weight="bold")
    ax.grid(axis="x", alpha=0.18, which="both")
    fig.tight_layout()
    _save(fig, output_dir, 7)


def combined_domain_tail_figure(output_dir: Path, artifacts: Path, primary: str, seeds: list[int]) -> None:
    rows = []
    predictions = []
    for seed in seeds:
        frame = pd.read_csv(artifacts / f"seed_{seed}" / "predictions" / f"{primary}_domain_test.csv")
        predictions.append((seed, frame))
        for group, subset in frame.groupby("domain_shift_group"):
            q_error = np.abs(subset["predicted_decay_heat_kw"] - subset["decay_heat_kw"])
            t_error = np.abs(subset["predicted_peak_temp_48h_c"] - subset["peak_temp_48h_c"])
            rows.append({"seed": seed, "group": group, "decay_mape": float(np.mean(q_error / subset["decay_heat_kw"]) * 100), "peak_mae": float(t_error.mean())})
    summary = pd.DataFrame(rows).groupby("group").agg(["mean", "std"])
    groups = list(summary.index)
    labels = [group.replace("_", " ").title() for group in groups]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0), constrained_layout=True)
    axes[0, 0].bar(range(len(groups)), summary[("decay_mape", "mean")], yerr=summary[("decay_mape", "std")], color="#3B6FB6", capsize=3)
    axes[0, 1].bar(range(len(groups)), summary[("peak_mae", "mean")], yerr=summary[("peak_mae", "std")], color="#C84A4A", capsize=3)
    for ax, ylabel in [(axes[0, 0], "Decay-heat MAPE (%)"), (axes[0, 1], "Peak-temperature MAE (°C)")]:
        ax.set_xticks(range(len(groups)), labels, rotation=24, ha="right")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.18)
    for seed, frame in predictions:
        for ax, target in [(axes[1, 0], "decay_heat_kw"), (axes[1, 1], "peak_temp_48h_c")]:
            error = np.sort(np.abs(frame[f"predicted_{target}"] - frame[target]))
            probability = np.arange(1, error.size + 1) / error.size
            ax.plot(error, probability, alpha=0.72, linewidth=1.3, label=f"Seed {seed}")
    axes[1, 0].set_xlabel("Absolute decay-heat error (kW)")
    axes[1, 1].set_xlabel("Absolute peak-temperature error (°C)")
    for ax in axes[1]:
        ax.set_ylabel("Empirical cumulative probability")
        ax.grid(alpha=0.18)
    axes[1, 1].legend(frameon=False, fontsize=8, ncol=1, loc="lower right")
    fig.suptitle("PINN MLP performance across physical domain shifts and error tails", fontsize=13, weight="bold")
    _save(fig, output_dir, 8)


def cost_error_figure(tables: Path, output_dir: Path) -> None:
    costs = pd.read_csv(tables / "all_seed_computational_cost.csv").groupby("model").agg(microseconds=("microseconds_per_case", "mean"))
    metrics = pd.read_csv(tables / "all_seed_metrics.csv")
    score = metrics[metrics["split"] == "domain_test"].groupby("model")["nrmse"].mean()
    frame = costs.join(score.rename("mean_nrmse")).dropna()
    offsets = {
        "engineering_power_law": (8, 8), "polynomial_regression": (8, -14), "random_forest": (-108, 8),
        "mlp_ensemble": (8, 8), "physics_feature_mlp": (-105, 10), "pinn_mlp": (-10, 12),
        "decay_residual_hybrid": (8, 9), "pinn_decay_residual_hybrid": (8, -17),
    }
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    for color, (name, row) in zip(COLORS, frame.iterrows()):
        ax.scatter(row["microseconds"], row["mean_nrmse"], color=color, s=78, edgecolor="white", linewidth=0.7, zorder=3)
        ax.annotate(MODEL_LABELS[name], (row["microseconds"], row["mean_nrmse"]), xytext=offsets[name], textcoords="offset points", fontsize=9)
    ax.set_xscale("log")
    ax.set_xlim(frame["microseconds"].min() * 0.55, frame["microseconds"].max() * 1.8)
    ax.set_ylim(frame["mean_nrmse"].min() * 0.76, frame["mean_nrmse"].max() * 1.10)
    ax.set_xlabel("Mean inference time (µs per case, log scale)")
    ax.set_ylabel("Mean domain-shift normalized RMSE")
    ax.set_title("Accuracy and inference-cost tradeoff", weight="bold")
    ax.grid(alpha=0.18)
    fig.tight_layout()
    _save(fig, output_dir, 9)


def sensitivity_figure(tables: Path, output_dir: Path) -> None:
    frame = pd.read_csv(tables / "sensitivity_analysis.csv")
    baseline = frame[np.isclose(frame["level_multiplier"], 1.0)].set_index("factor")
    low = frame[frame["level_multiplier"] < 1.0].set_index("factor")
    high = frame[frame["level_multiplier"] > 1.0].set_index("factor")
    factors = list(baseline.index)
    positions = np.arange(len(factors))
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 6.0), constrained_layout=True)
    for ax, target, label in [
        (axes[0], "peak_temp_48h_c", "Change in peak 48 h temperature (°C)"),
        (axes[1], "equilibrium_temp_c", "Change in equilibrium temperature (°C)"),
    ]:
        low_change = low.loc[factors, target] - baseline.loc[factors, target]
        high_change = high.loc[factors, target] - baseline.loc[factors, target]
        ax.barh(positions - 0.19, low_change, height=0.36, color="#3B6FB6", label="Lower level")
        ax.barh(positions + 0.19, high_change, height=0.36, color="#D65A4A", label="Higher level")
        ax.axvline(0.0, color="#222222", linewidth=0.9)
        ax.set_yticks(positions, [factor.replace("_", " ").title() for factor in factors], fontsize=10)
        ax.invert_yaxis()
        ax.set_xlabel(label, fontsize=11)
        ax.grid(axis="x", alpha=0.18)
    axes[1].legend(frameon=False, loc="lower right", fontsize=10)
    fig.suptitle("One-at-a-time sensitivity of the reduced-order thermal model", fontsize=13, weight="bold")
    _save(fig, output_dir, 10)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the ANE main-manuscript figure set.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/ane_v2"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/ane_v2/figures"))
    parser.add_argument("--source-dir", type=Path, default=Path("figure_sources"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for old in args.output_dir.glob("figure *.*"):
        old.unlink()
    tables = args.artifacts_dir / "tables"
    summary = json.loads((args.artifacts_dir / "summary.json").read_text(encoding="utf-8"))
    primary = summary["primary_model_selected_on_validation_only"]
    seeds = [int(seed) for seed in summary["seeds"]]

    external_figures(args.output_dir, args.source_dir)
    architecture_figure(args.output_dir)
    clab_reference_figure(tables, args.output_dir)
    validation_ranking_figure(tables, args.output_dir)
    test_heatmap_figure(tables, args.output_dir)
    external_model_figure(tables, args.output_dir)
    combined_domain_tail_figure(args.output_dir, args.artifacts_dir, primary, seeds)
    cost_error_figure(tables, args.output_dir)
    sensitivity_figure(tables, args.output_dir)

    inventory_rows = [
        {"figure": number, "file": f"figure {number}.png", "source": "Code-generated from ANE experiment outputs", "doi": "", "license": "original author figure", "license_url": "", "status": "generated from reported data", "ai_generated": "no"}
        for number in range(3, 11)
    ]
    if (args.output_dir / "figure 1.png").exists():
        inventory_rows.insert(0, {"figure": 1, "file": "figure 1.png", "source": "Elter et al. (2020), Figure 1", "doi": "10.1016/j.dib.2020.106429", "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/", "status": "reproduced unchanged", "ai_generated": "no"})
    if (args.output_dir / "figure 2.png").exists():
        inventory_rows.insert(1 if inventory_rows and inventory_rows[0]["figure"] == 1 else 0, {"figure": 2, "file": "figure 2.png", "source": "Cuomo et al. (2022), Figure 2", "doi": "10.1007/s10915-022-01939-z", "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/", "status": "reproduced unchanged", "ai_generated": "no"})
    inventory = pd.DataFrame(inventory_rows)
    inventory.to_csv(args.output_dir / "figure_inventory.csv", index=False)


if __name__ == "__main__":
    main()
