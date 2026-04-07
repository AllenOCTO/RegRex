import plotly.graph_objects as go
import polars as pl
import yaml
from eval import TARGET_NAMES, evaluate_model
from plotly.subplots import make_subplots

# global constants
NROWS = 10000
DATA_CONFIG = "conf/data/gosai_2024.yaml"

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

# load logfc and sequence ground truths
df = pl.read_csv(GROUND_TRUTH_FILE, separator=conf["sep"], columns=relevant_columns).sample(n=NROWS, seed=42)

df = (
    df.unpivot(
        on=conf["target_cols"],
        index=[conf["sequence_col"]],
        variable_name="cell_line",
        value_name="value",
    )
    .with_columns(pl.col("cell_line").replace(CELL_LINE_MAP))
    .with_columns(pl.lit("observed").alias("measurement"))
    .select(["sequence", "cell_line", "measurement", "value"])
)

unique_seqs = df.filter(pl.col("measurement") == "observed")["sequence"].unique(maintain_order=True)

# list_df_predicted = []
for model, checkpoint in MODEL_CHECKPOINTS.items():
    print(f"Loading observed results for {model}")

    predictions = evaluate_model(model=model, checkpoint=checkpoint, seqs=unique_seqs)

    df_predicted = (
        pl.DataFrame(predictions, schema=TARGET_NAMES, orient="row")
        .with_columns(pl.Series("sequence", unique_seqs))
        .unpivot(on=TARGET_NAMES, index=["sequence"], variable_name="cell_line", value_name="value")
        .with_columns(pl.lit(model).alias("measurement"))
        .select(["sequence", "cell_line", "measurement", "value"])
    )

    df = pl.concat([df, df_predicted])

models = list(MODEL_CHECKPOINTS.keys())
cell_lines = TARGET_NAMES
MODEL_COLORS = {model: color for model, color in zip(models, ["#e07b39", "#6c4b9e"])}

# compute absolute difference between observed and each model's predictions
obs_df = df.filter(pl.col("measurement") == "observed").rename({"value": "observed"})

diff_frames = []
for model in models:
    pred_df = df.filter(pl.col("measurement") == model).rename({"value": "predicted"})
    merged = (
        obs_df.join(
            pred_df.select(["sequence", "cell_line", "predicted"]),
            on=["sequence", "cell_line"],
        )
        .with_columns((pl.col("predicted") - pl.col("observed")).alias("diff"))
        .with_columns(pl.lit(model).alias("model"))
    )
    diff_frames.append(merged)

diff_df = pl.concat(diff_frames)

fig = make_subplots(
    rows=1,
    cols=len(cell_lines),
    column_titles=cell_lines,
    shared_yaxes=True,
)

for col_idx, cell_line in enumerate(cell_lines, start=1):
    for model in models:
        vals = diff_df.filter((pl.col("cell_line") == cell_line) & (pl.col("model") == model))["diff"].to_list()
        fig.add_trace(
            go.Histogram(
                x=vals,
                name=model,
                marker_color=MODEL_COLORS[model],
                showlegend=(col_idx == 1),
                opacity=0.7,
                xbins=dict(size=0.10),
            ),
            row=1,
            col=col_idx,
        )

fig.update_layout(
    barmode="overlay",
    height=400,
    width=400 * len(cell_lines),
    # title_text="Absolute difference: predicted vs observed",
)
fig.update_xaxes(title_text="Log2FC(predicted) - Log2FC(observed)")
fig.update_yaxes(title_text="count", col=1)

fig.write_html(f"plot-hist-random-{NROWS}-asymmetric-supp-tbl-12.html")
