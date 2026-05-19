"""Submit experiments to Beaker using beaker-py.

This script demonstrates how to programmatically submit experiments to Beaker
instead of using YAML experiment configs. Adapt it to your own workflow.

Requirements:
    uv sync --group beaker
    # or: uv add --group beaker beaker-py

Authentication:
    Set BEAKER_TOKEN in your environment, or run `beaker configure` once.

Usage:
    python beaker/submit_experiment.py
"""

from beaker import (
    Beaker,
    BeakerEnvVar,
    BeakerExperimentSpec,
    BeakerJobPriority,
    BeakerTaskSpec,
)

# ── Configuration ────────────────────────────────────────────────────────────

# Adjust these to your workspace and cluster setup
WORKSPACE = "ai1/nautilex-ed"
BUDGET = "ai1/nautilex"
IMAGE = "kasia/ed-experiment"
CLUSTERS = ["ai1/octo-nautilex-aws-h100", "ai1/octo-hub-aws-h200"]

# Secrets (must be pre-created in your Beaker workspace)
WANDB_SECRET = BeakerEnvVar(name="WANDB_API_KEY", secret="KASIA_WANDB")

# ── Setup script that runs before the experiment command ─────────────────────

SETUP_SCRIPT = """\
cd /work/enhancer-designer
export HYDRA_FULL_ERROR=1
export HYDRA_OUTPUT_DIR=/output

# Optionally update to a specific branch:
# git fetch origin && git checkout -B my-branch origin/my-branch && uv sync

echo "Branch: $(git rev-parse --abbrev-ref HEAD)"
echo "Commit: $(git rev-parse --short HEAD)"

uv run wandb login --relogin ${WANDB_API_KEY}
"""

# ── Experiment definitions ───────────────────────────────────────────────────


def make_generation_task(
    name: str,
    command: str,
    gpu_count: int = 1,
    preemptible: bool = False,
) -> BeakerTaskSpec:
    """Create a Beaker task spec for a generation experiment."""
    return BeakerTaskSpec.new(
        name=name,
        beaker_image=IMAGE,
        cluster=CLUSTERS,
        priority=BeakerJobPriority.normal,
        command=["bash", "-c"],
        arguments=[SETUP_SCRIPT + command],
        env_vars=[WANDB_SECRET],
        resources={"gpuCount": gpu_count},
        result_path="/output",
        preemptible=preemptible,
    )


def submit_experiment(name: str, tasks: list[BeakerTaskSpec]) -> str:
    """Submit an experiment to Beaker and return its ID."""
    with Beaker.from_env(default_workspace=WORKSPACE) as beaker:
        spec = BeakerExperimentSpec(
            description=name,
            tasks=tasks,
            budget=BUDGET,
        )
        experiment = beaker.experiment.create(spec=spec)
        return str(experiment)


# ── Example: single generation run ──────────────────────────────────────────

if __name__ == "__main__":
    task = make_generation_task(
        name="example_generation",
        command=(
            "uv run python enhancerdesigner/generate.py "
            "model=enformer_pretrained "
            "name=example_generation_run "
            "logger.project=nautilex"
        ),
    )

    experiment_id = submit_experiment("example-generation", [task])
    print(f"Submitted: {experiment_id}")
