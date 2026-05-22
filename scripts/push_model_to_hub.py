"""Push a Lightning checkpoint to HuggingFace Hub.

Usage::

    python scripts/push_model_to_hub.py path/to/checkpoint.ckpt \\
        --repo org/model-name \\
        [--private] \\
        [--description "Model description"]
"""

import argparse

from dotenv import load_dotenv

from enhancerdesigner.hub.push import push_to_hub


def main() -> None:
    """Parse arguments and push checkpoint to HuggingFace Hub."""
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Push a Lightning checkpoint to HuggingFace Hub",
    )
    parser.add_argument(
        "checkpoint",
        type=str,
        help="Path to the Lightning .ckpt file",
    )
    parser.add_argument(
        "--repo",
        type=str,
        required=True,
        help="HuggingFace repository ID (e.g. org/model-name)",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        default=True,
        help="Create a private repository (default: True)",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        default=False,
        help="Create a public repository",
    )
    parser.add_argument(
        "--description",
        type=str,
        default=None,
        help="Optional description for the model card",
    )
    parser.add_argument(
        "--tags",
        type=str,
        nargs="*",
        default=None,
        help="Additional tags for the model card",
    )
    parser.add_argument(
        "--no-model-card",
        action="store_true",
        default=False,
        help="Skip model card generation",
    )
    parser.add_argument(
        "--wandb-run-dir",
        type=str,
        default=None,
        help="Path to W&B run directory for metrics (auto-discovered if not set)",
    )

    args = parser.parse_args()

    url = push_to_hub(
        checkpoint_path=args.checkpoint,
        repo_id=args.repo,
        private=not args.public,
        description=args.description,
        tags=args.tags,
        wandb_run_dir=args.wandb_run_dir,
        create_model_card=not args.no_model_card,
    )

    print(f"Model pushed: {url}")  # noqa: T201 - CLI output


if __name__ == "__main__":
    main()
