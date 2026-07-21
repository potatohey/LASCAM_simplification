import glob
import os
import pandas as pd
import matplotlib.pyplot as plt

metrics = ["split_trotter", "nse_bias", "pbias_percent"]

metric_labels = {
    "split_trotter": "Split Trotter",
    "nse_bias": "NSE Bias",
    "pbias_percent": "PBIAS (%)",
}

period_labels = {
    "calibration": "Calibration (pre-2011)",
    "validation": "Validation (post-2011)"
}

files = glob.glob("*_calibration_metrics.csv") + glob.glob("*_validation_metrics.csv")

all_data = []

for file in files:
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip()

    filename = os.path.basename(file)

    if filename.endswith("_calibration_metrics.csv"):
        period = "calibration"
        model = filename.replace("_calibration_metrics.csv", "")
    elif filename.endswith("_validation_metrics.csv"):
        period = "validation"
        model = filename.replace("_validation_metrics.csv", "")
    else:
        continue

    df["model"] = model
    df["period"] = period

    all_data.append(df)

df_all = pd.concat(all_data, ignore_index=True)

for metric in metrics:
    df_all[metric] = pd.to_numeric(df_all[metric], errors="coerce")

preferred_order = ["GR4J", "Sacramento", "Lascam22", "Lascam15"]
models = [m for m in preferred_order if m in df_all["model"].unique()]

colors = {
    "GR4J": "#4E79A7",
    "Sacramento": "#F28E2B",
    "Lascam22": "#59A14F",
    "Lascam15": "#B07AA1"
}

for metric in metrics:
    label = metric_labels[metric]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)

    for i, (ax, period) in enumerate(zip(axes, ["calibration", "validation"])):
        data = [
            df_all[
                (df_all["model"] == model) &
                (df_all["period"] == period)
            ][metric].dropna()
            for model in models
        ]

        box = ax.boxplot(
            data,
            labels=models,
            patch_artist=True,
            showfliers=False,  # hides the outlier dots in the boxplot
            widths=0.55
        )

        for patch, model in zip(box["boxes"], models):
            patch.set_facecolor(colors.get(model, "lightgrey"))
            patch.set_alpha(0.85)
            patch.set_edgecolor("black")
            patch.set_linewidth(1.0)

        for median in box["medians"]:
            median.set_color("black")
            #median.set_linewidth(1.6)

        for whisker in box["whiskers"]:
            whisker.set_color("black")
            whisker.set_linewidth(1.0)

        for cap in box["caps"]:
            cap.set_color("black")
            cap.set_linewidth(1.0)

        ax.set_title(f"{period_labels[period]}", fontsize=13)
        ax.tick_params(axis="x", labelsize=12)

        if i == 0:
            ax.set_ylabel(label, fontsize=12)
        if metric == "pbias_percent":
            ax.axhline(0, color="black", linestyle="--", alpha=0.5, linewidth=1)
        if metric == "nse_bias":
            ax.set_ylim(top=1)
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    # plt.savefig(f"boxplot_{metric}_calibration_validation.png", dpi=300, bbox_inches="tight")
    plt.show()



# ----------------------------one figure----------------------------
metrics = ["split_trotter", "nse_bias", "pbias_percent"]

metric_labels = {
    "split_trotter": "Split Trotter",
    "nse_bias": "NSE Bias",
    "pbias_percent": "PBIAS (%)",
}

period_labels = {
    "calibration": "Calibration (pre-2011)",
    "validation": "Validation (post-2011)"
}

files = glob.glob("*_calibration_metrics.csv") + glob.glob("*_validation_metrics.csv")

all_data = []

for file in files:
    df = pd.read_csv(file)
    df.columns = df.columns.str.strip()

    filename = os.path.basename(file)

    if filename.endswith("_calibration_metrics.csv"):
        period = "calibration"
        model = filename.replace("_calibration_metrics.csv", "")
    elif filename.endswith("_validation_metrics.csv"):
        period = "validation"
        model = filename.replace("_validation_metrics.csv", "")
    else:
        continue

    df["model"] = model
    df["period"] = period
    all_data.append(df)

df_all = pd.concat(all_data, ignore_index=True)

for metric in metrics:
    df_all[metric] = pd.to_numeric(df_all[metric], errors="coerce")

preferred_order = ["GR4J", "Sacramento", "Lascam22", "Lascam15"]
models = [m for m in preferred_order if m in df_all["model"].unique()]

colors = {
    "GR4J": "#4E79A7",
    "Sacramento": "#F28E2B",
    "Lascam22": "#59A14F",
    "Lascam15": "#B07AA1"
}

periods = ["calibration", "validation"]
panel_labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]

fig, axes = plt.subplots(
    nrows=3,
    ncols=2,
    figsize=(10, 11),
    sharex=False
)

panel_i = 0

for row, metric in enumerate(metrics):
    for col, period in enumerate(periods):

        ax = axes[row, col]

        data = [
            df_all[
                (df_all["model"] == model) &
                (df_all["period"] == period)
            ][metric].dropna()
            for model in models
        ]

        box = ax.boxplot(
            data,
            labels=models,
            patch_artist=True,
            showfliers=False,
            widths=0.55
        )

        for patch, model in zip(box["boxes"], models):
            patch.set_facecolor(colors.get(model, "lightgrey"))
            patch.set_alpha(0.85)
            patch.set_edgecolor("black")
            patch.set_linewidth(1.0)

        for median in box["medians"]:
            median.set_color("black")
            median.set_linewidth(1.3)

        for whisker in box["whiskers"]:
            whisker.set_color("black")
            whisker.set_linewidth(1.0)

        for cap in box["caps"]:
            cap.set_color("black")
            cap.set_linewidth(1.0)

        # Column titles only on the first row
        if row == 0:
            ax.set_title(period_labels[period], fontsize=14)

        # Metric label on left side of each row
        if col == 0:
            ax.set_ylabel(metric_labels[metric], fontsize=13)

        # Panel labels: (a), (b), ...
        ax.text(
            0.92, 0.08,
            panel_labels[panel_i],
            transform=ax.transAxes,
            fontsize=14,
            fontweight="bold",
            va="top",
            ha="left"
        )

        panel_i += 1

        if metric == "pbias_percent":
            ax.axhline(
                0,
                color="black",
                linestyle="--",
                alpha=0.5,
                linewidth=1
            )

        if metric == "nse_bias":
            ax.set_ylim(top=1)

        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.tick_params(axis="x", labelsize=11)
        ax.tick_params(axis="y", labelsize=11)

plt.tight_layout()

# Save the full figure
plt.savefig(
    "boxplot_all.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()