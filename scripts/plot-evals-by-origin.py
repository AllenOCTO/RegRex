import numpy as np
import plotly.graph_objects as go
import polars as pl
import yaml
from eval import TARGET_NAMES, evaluate_model
from plotly.subplots import make_subplots

# global constants
NROWS = 10000
DATA_CONFIG = "conf/data/gosai_2024.yaml"  # adjust this file to evaluate on a different dataset.
ORIGIN_FILE = "scripts/41586_2024_8070_MOESM14_ESM.txt"

# load config for training
with open(DATA_CONFIG) as f:
    conf = yaml.safe_load(f)

GROUND_TRUTH_FILE = conf["csv_path"]
CELL_LINE_MAP = {
    "K562_l2fc": "K562",
    "HepG2_l2fc": "HepG2",
    "SKNSH_l2fc": "SKNSH",
}

MODEL_CHECKPOINTS = {
    "borzoi": "hydraruns/mpra/2026-03-27/06-35-29/checkpoints/last.ckpt",
    "enformer": "hydraruns/mpra/2026-03-27/04-53-38/checkpoints/last.ckpt",
}

# identify relevant columns
relevant_columns = conf["target_cols"] + [conf["sequence_col"]]

# load ground truth with origin column, drop duplicate sequences
df = (
    pl.read_csv(ORIGIN_FILE, separator="\t", columns=relevant_columns + ["origin"])
    .unique("sequence", keep="first")
    .sample(n=NROWS, seed=42)
    .drop_nulls()
)

unique_seqs = df["sequence"].to_list()
origins = sorted(df["origin"].unique().to_list())

# wide to long format, keep origin column
df_obs = (
    df.unpivot(
        on=conf["target_cols"],
        index=[conf["sequence_col"], "origin"],
        variable_name="cell_line",
        value_name="value",
    )
    .with_columns(pl.col("cell_line").replace(CELL_LINE_MAP))
    .with_columns(pl.lit("observed").alias("measurement"))
    .select(["sequence", "origin", "cell_line", "measurement", "value"])
)

df_all = df_obs.clone()

models = list(MODEL_CHECKPOINTS.keys())
MODEL_COLORS = dict(zip(models, ["#e07b39", "#6c4b9e"], strict=False))

for model, checkpoint in MODEL_CHECKPOINTS.items():
    print(f"Computing predictions for {model}")

    predictions = evaluate_model(model=model, checkpoint=checkpoint, seqs=unique_seqs)

    df_predicted = (
        pl.DataFrame(predictions, schema=TARGET_NAMES, orient="row")
        .with_columns(pl.Series("sequence", unique_seqs))
        .join(df.select(["sequence", "origin"]), on="sequence")
        .unpivot(on=TARGET_NAMES, index=["sequence", "origin"], variable_name="cell_line", value_name="value")
        .with_columns(pl.lit(model).alias("measurement"))
        .select(["sequence", "origin", "cell_line", "measurement", "value"])
    )

    df_all = pl.concat([df_all, df_predicted])

# one HTML file per cell line; subplots = rows:models × cols:origins
cell_lines = TARGET_NAMES
HIGHLIGHT_SEQ = df["sequence"].sample(n=1, seed=1)[0]

for cell_line in cell_lines:
    origin_counts = (
        df_all.filter((pl.col("cell_line") == cell_line) & (pl.col("measurement") == "observed"))
        .group_by("origin")
        .len()
        .sort("origin")
    )
    count_map = dict(zip(origin_counts["origin"].to_list(), origin_counts["len"].to_list(), strict=False))
    column_titles_with_counts = [f"{o} ({count_map.get(o, 0)})" for o in origins]

    fig = make_subplots(
        rows=len(models),
        cols=len(origins),
        row_titles=models,
        column_titles=column_titles_with_counts,
        shared_xaxes=True,
        shared_yaxes=True,
    )

    for row_idx, model in enumerate(models, start=1):
        for col_idx, origin in enumerate(origins, start=1):
            obs = df_all.filter(
                (pl.col("cell_line") == cell_line)
                & (pl.col("measurement") == "observed")
                & (pl.col("origin") == origin)
            )
            pred = df_all.filter(
                (pl.col("cell_line") == cell_line) & (pl.col("measurement") == model) & (pl.col("origin") == origin)
            )

            joined = (
                obs.join(
                    pred.select(["sequence", pl.col("value").alias("predicted")]),
                    on="sequence",
                    how="inner",
                )
                .drop_nulls()
                .sort("sequence")
            )

            x_vals = joined["value"].to_list()
            y_vals = joined["predicted"].to_list()
            seqs_sorted = joined["sequence"].to_list()

            if not x_vals:
                continue

            diag_min = min(x_vals + y_vals)
            diag_max = max(x_vals + y_vals)

            # split into regular and highlighted points
            reg_x, reg_y = [], []
            hi_x, hi_y = [], []
            for x, y, s in zip(x_vals, y_vals, seqs_sorted, strict=False):
                if s == HIGHLIGHT_SEQ:
                    hi_x.append(x)
                    hi_y.append(y)
                else:
                    reg_x.append(x)
                    reg_y.append(y)

            fig.add_trace(
                go.Scatter(
                    x=reg_x,
                    y=reg_y,
                    mode="markers",
                    marker={"color": MODEL_COLORS[model], "size": 4, "opacity": 0.6},
                    name=model,
                    showlegend=(col_idx == 1),
                    hovertemplate="observed: %{x:.3f}<br>predicted: %{y:.3f}<extra></extra>",
                ),
                row=row_idx,
                col=col_idx,
            )
            if hi_x:
                fig.add_trace(
                    go.Scatter(
                        x=hi_x,
                        y=hi_y,
                        mode="markers",
                        marker={
                            "color": MODEL_COLORS[model],
                            "size": 12,
                            "line": {"color": "black", "width": 2},
                        },
                        name=f"{model} (highlight)",
                        showlegend=False,
                        hovertemplate="observed: %{x:.3f}<br>predicted: %{y:.3f}<extra></extra>",
                    ),
                    row=row_idx,
                    col=col_idx,
                )
            fig.add_trace(
                go.Scatter(
                    x=[diag_min, diag_max],
                    y=[diag_min, diag_max],
                    mode="lines",
                    line={"dash": "dot", "color": "black", "width": 1},
                    showlegend=False,
                ),
                row=row_idx,
                col=col_idx,
            )

            # R² annotation
            x_arr, y_arr = np.array(x_vals), np.array(y_vals)
            ss_res = np.sum((x_arr - y_arr) ** 2)
            ss_tot = np.sum((x_arr - x_arr.mean()) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
            # fig.add_annotation(
            #     text=f"R²={r2:.3f}",
            #     xref="x domain", yref="y domain",
            #     x=0.05, y=0.95,
            #     showarrow=False,
            #     font=dict(size=11),
            #     row=row_idx, col=col_idx,
            # )

    fig.update_xaxes(title_text="observed")
    fig.update_yaxes(title_text="predicted")

    for row_idx in range(1, len(models) + 1):
        for col_idx in range(1, len(origins) + 1):
            fig.add_hline(y=0, line={"dash": "solid", "color": "gray", "width": 1}, row=row_idx, col=col_idx)
            fig.add_vline(x=0, line={"dash": "solid", "color": "gray", "width": 1}, row=row_idx, col=col_idx)

    highlight_title = "<br>".join(HIGHLIGHT_SEQ[i : i + 100] for i in range(0, len(HIGHLIGHT_SEQ), 100))
    fig.update_layout(
        height=400 * len(models),
        width=350 * len(origins),
        title_text=f"{highlight_title}",
    )

    fig.write_html(f"plot-evals-by-origin-{cell_line}-{NROWS}.html")
    print(f"Saved plot-evals-by-origin-{cell_line}-{NROWS}.html")
