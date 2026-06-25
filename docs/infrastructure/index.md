# Infrastructure

!!! tip "TL;DR"
    The codebase is infrastructure-independent. Below are setup instructions for the two most commonly used platforms.

## Design principle

Enhancer Designer runs anywhere with Python 3.12+ and a GPU. The same `uv run python enhancerdesigner/train.py ...` command works on a laptop (well, save for Mac silicon), a lab server, or a cloud cluster. Infrastructure-specific configuration (Docker images, job specs, storage mounts) is kept separate from the core codebase.

For a portable starting point we ship a general-purpose GPU Docker image that runs anywhere. We also provide detailed setup instructions for the OCTO Beaker infrastructure (including prebuilt Beaker images) and CodeOcean (including how to configure capsules and data assets). The same principles apply to any other compute environment.

<div class="grid cards" markdown>

- :material-docker:{ .lg .middle } __Docker (portable GPU image)__

    ---

    Build the root `Dockerfile` and run enhancer-designer anywhere Docker and an NVIDIA runtime are available — no platform lock-in, no credentials.

    [:octicons-arrow-right-24: Docker setup](docker.md)

- :material-server:{ .lg .middle } __OCTO Infrastructure (Beaker)__

    ---

    Run experiments on OCTO infrastructure with prebuilt Docker images and programmatic Beaker submission.

    [:octicons-arrow-right-24: Beaker setup](beaker.md)

- :material-flask:{ .lg .middle } __CodeOcean__

    ---

    Reproducible compute capsules for scientific workflows with managed data assets.

    [:octicons-arrow-right-24: CodeOcean setup](code-ocean.md)

</div>
