from pathlib import Path

from ruamel.yaml import YAML

# Configuration
schedulers = ["linear_warmup_linear_decay", "linear_warmup_cosine_annealing", "warmup"]  # , "cosine"]
random_seeds = [7, 9, 2311, 1234, 42, 2021]
description = "Run experiments with different learning rate schedulers."
gpu_count = 2
timeout = "360h0m0s"

# Initialize YAML handler
yaml = YAML()
yaml.preserve_quotes = True
yaml.default_flow_style = False

# Load the template
with open("/home/kasia/github/enhancer-designer/beaker/experiments/beaker_template.yaml") as f:
    template = yaml.load(f)

# Update top-level fields
template["description"] = description

# Get the base task
base_task = template["tasks"][0]

# Create tasks for each scheduler
tasks = []
for scheduler, seed in zip(schedulers, random_seeds[: len(schedulers)], strict=False):
    # Deep copy the base task
    import copy

    task = copy.deepcopy(base_task)

    # Update task name
    task["name"] = f"train_scheduler_{scheduler}"

    # Build the command
    command = (
        "uv run python enhancerdesigner/train.py "
        "data=single_species "
        "logger.project=s2f_enformer_exp "
        f"scheduler={scheduler} "
        "trainer.max_epochs=30 "
        "data.batch_size=12 "
        "data.zarr_root=/work/basal_ganglia_overlap/dataset.zarr "
        "data.index_dir=/work/basal_ganglia_overlap/index/ "
        "data.species=[Callithrix_jacchus] "
        "optimizer=adamw "
        f"name=scheduler_{scheduler} "
        f"seed={seed}"
    )

    # Replace the <COMMAND_TO_REPLACE> placeholder in the arguments
    task["arguments"][0] = task["arguments"][0].replace("<COMMAND_TO_REPLACE>", command)

    # Update resources
    task["resources"]["gpuCount"] = gpu_count

    # Update timeout
    task["timeout"] = timeout

    tasks.append(task)

# Replace tasks in template
template["tasks"] = tasks

# Save the populated YAML
output_path = Path("/home/kasia/github/enhancer-designer/beaker/experiments/scheduler_experiment.yaml")
output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w") as f:
    yaml.dump(template, f)

print(f"Generated YAML with {len(tasks)} tasks saved to {output_path}")
print(f"Tasks: {[task['name'] for task in tasks]}")
