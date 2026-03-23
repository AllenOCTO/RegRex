import itertools
from pathlib import Path

from ruamel.yaml import YAML

from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger(__name__)

which_one = "aipl"
which_one = "brain"

enformers = {"aipl": "enformer_pretrained", "brain": "enformer_from_checkpoint"}
# Configuration
base_command = f"uv run python enhancerdesigner/generate.py logger.project=ledidi_exp generator=ledidi_{which_one} model={enformers[which_one]} generator.ledidi_params.batch_size=8"

# Parameter combinations to test
l_values = [0.01, 0.05, 0.1]
l_values = [0]
lr_values = [0.001, 0.01, 0.05, 0.1]

# Loss configurations
loss_configs = [
    {"loss": "poisson", "delta": None},
    {"loss": "huber", "delta": 0.1},
    {"loss": "huber", "delta": 1.0},
    {"loss": "huber", "delta": 10},
    {"loss": "mse", "delta": None},
]

description = f"({which_one.upper()}) Testing generation output loss and more."
gpu_count = 1
timeout = "48h0m0s"

# Initialize YAML handler
yaml = YAML()
yaml.preserve_quotes = True
yaml.default_flow_style = False

# Load the template
with open("/home/kasia/github/enhancer-designer/beaker/experiments/beaker_generation_template.yaml") as f:
    template = yaml.load(f)

# Update top-level fields
template["description"] = description

# Get the base task
base_task = template["tasks"][0]

# Create tasks for each parameter combination
tasks = []
for loss_config in loss_configs:
    loss = loss_config["loss"]
    delta = loss_config["delta"]

    for l_val, lr_val in itertools.product(l_values, lr_values):
        # Deep copy the base task
        import copy

        task = copy.deepcopy(base_task)

        # Build task name
        if delta is not None:
            task_name = f"gen_loss_{loss}_delta{delta}_l{l_val}_lr{lr_val}"
        else:
            task_name = f"gen_loss_{loss}_l{l_val}_lr{lr_val}"

        task["name"] = task_name

        # Build the command
        command = (
            f"{base_command} "
            f"loss@generator.ledidi_params.output_loss={loss} "
            f"generator.ledidi_params.l={l_val} "
            f"generator.ledidi_params.lr={lr_val} "
            f"name={which_one}_{task_name}"
        )

        # Add delta parameter for huber loss
        if delta is not None:
            command += f" generator.ledidi_params.output_loss.delta={delta}"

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
output_path = Path(
    f"/home/kasia/github/enhancer-designer/beaker/experiments/generation_loss_experiment_{which_one}.yaml"
)
output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w") as f:
    yaml.dump(template, f)

logger.info(f"Generated YAML with {len(tasks)} tasks saved to {output_path}")
logger.info("Task breakdown:")
logger.info(f"  - Poisson loss: {len([t for t in tasks if 'poisson' in t['name']])} tasks")
logger.info(f"  - Huber loss: {len([t for t in tasks if 'huber' in t['name']])} tasks")
logger.info(f"  - MSE loss: {len([t for t in tasks if 'mse' in t['name']])} tasks")
logger.info("First few task names:")
for task in tasks[:5]:
    logger.info(f"  - {task['name']}")
logger.info("  ...")
