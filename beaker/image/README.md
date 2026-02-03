# Beaker image setup guide

This guide covers setting up and using the Beaker image for the EnhancerDesigner project.

## Overview

The base image is built on `ai1-fab/cuda12.8-dev-ubuntu22.04-notorch` with timezone fixes and lightweight packages pre-installed.

> [!NOTE]
> This is intentionally a **minimal base image**. It provides the CUDA environment and system dependencies, but you'll need to install your Python environment (via `uv sync`) for each session or experiment. This design keeps the image lightweight and allows flexibility in managing dependencies.

### Environment Setup Differences

**Beaker sessions:**

- The home directory is persistent across executions
- Run `uv sync` once -- `uv` will track your environment and changes automatically

**Beaker experiments:**

- The environment is ephemeral and recreated for each run
- Always include environment setup in your experiment scripts

<details>
<summary>Example experiment setup script</summary>

```bash
# Set up working directory
mkdir -p /work

# Clone the repository using the GITHUB_TOKEN secret
git clone "https://${GITHUB_TOKEN}@github.com/AllenOCTO/enhancer-designer.git" /work/enhancer-designer
cd /work/enhancer-designer
git fetch origin
git checkout <branch_name>

# Record version information
echo -e "\n=== Code Version ==="
echo "Branch: $(git rev-parse --abbrev-ref HEAD)"
echo "Commit: $(git rev-parse HEAD)"
echo "Date: $(git log -1 --format=%cd)"

# Verify GPU availability
echo -e "\n=== GPU Verification ==="
echo "GPU Status:"
nvidia-smi --query-gpu=index,name,temperature.gpu,utilization.gpu,utilization.memory,memory.used,memory.total --format=csv,noheader

# Install Python dependencies
uv sync
```

</details>

**Default configuration:**

- Workspace: `ai1/EnhancerDesigner`
- Username: `kasia`
- Image: `base`

> [!NOTE]
> If you want to build your own image or the job slots are full, you can create your own workspace. Remember to update the username and workspace accordingly.

## Quick start

If you just want to use the pre-built image with available job slots:

### Interactive session

```bash
beaker session create --gpus N_GPUS --workspace ai1/EnhancerDesigner --image beaker://kasia/base --detach /bin/bash
```

> [!TIP]
> The `--detach` flag is optional. It starts the session in the background so you can attach later (e.g., with VSCode).

### Running experiments

In your experiment configuration file:

```yaml
image:
  beaker: kasiak/base
```

Then run:

```bash
beaker experiment create --workspace ai1/EnhancerDesigner -f beaker.yaml
```

## Building your own image

If you need to use a different budget or there are no available slots, follow these instructions.

### Set workspace budget

> [!IMPORTANT]
> When creating a new workspace, make sure you use the appropriate budget:
>
> ```bash
> beaker workspace set-budget ai1/EnhancerDesigner ai1/octo.ai
>  ```

### Build the image

We're using a AI2 base image `ai1-fab/cuda12.8-dev-ubuntu22.04-notorch` and fixing the timezone & install some lightweight packages.

```bash
cd beaker/image
beaker image pull ai1-fab/cuda12.8-dev-ubuntu22.04-notorch ai1-fab/cuda12.8-dev-ubuntu22.04-notorch
docker build . --tag base:cuda12.8-dev-ubuntu22.04-notorch
beaker image create --name base base:cuda12.8-dev-ubuntu22.04-notorch --workspace ai1/EnhancerDesigner
```

## Verifying your setup

### Check NVIDIA Drivers

Run an interactive session with 2 gpus for example:

```bash
beaker session create --gpus 2 --workspace ai1/EnhancerDesigner --image beaker://kasia/base /bin/bash
```

After starting a session, verify the GPU setup:

```console
$ nvidia-smi
Thu Oct 16 14:18:35 2025       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.95.05              Driver Version: 580.95.05      CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA H200                    On  |   00000000:53:00.0 Off |                    0 |
| N/A   27C    P0             73W /  700W |       0MiB / 143771MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+
|   1  NVIDIA H200                    On  |   00000000:64:00.0 Off |                    0 |
| N/A   28C    P0             73W /  700W |       0MiB / 143771MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
```

and

```console
$ nvcc --version
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2025 NVIDIA Corporation
Built on Wed_Jan_15_19:20:09_PST_2025
Cuda compilation tools, release 12.8, V12.8.61
Build cuda_12.8.r12.8/compiler.35404655_0
```

## Check GPU setup

I wrote a minimal [script](https://github.com/AllenOCTO/dynamic_octo/blob/main/scripts/check_gpu/test_single-node_multi-gpu_pytorch.sh) to check that the GPU setup is working. It can run it with:

```bash
bash ~/github/dynamic_octo/scripts/check_gpu/test_single-node_multi-gpu_pytorch.sh
```

<details>
<summary>Example output of GPU check</summary>

```console
[INFO] Starting GPU test suite
[INFO] Checking requirements...
[SUCCESS] Requirements check passed
[INFO] Setting up test environment...
[INFO] Using uv for fast package installation
[INFO] Installing PyTorch with uv...
[SUCCESS] Test environment ready at /tmp/gpu_test_7771
[INFO] Testing basic GPU detection...
[INFO] Detected 2 GPU(s)

[INFO] GPU Information:
  GPU 0:  NVIDIA H200 | Driver:  580.95.05 | Memory:  143771 MiB
  GPU 1:  NVIDIA H200 | Driver:  580.95.05 | Memory:  143771 MiB

[INFO] Checking for ECC errors...
[SUCCESS] No ECC errors detected
[INFO] Checking NVLink status...

GPU 0: NVIDIA H200 (UUID: GPU-58e09685-95d4-5c57-5e0a-02a32f9c502f)
         Link 0: 26.562 GB/s
         Link 1: 26.562 GB/s
         Link 2: 26.562 GB/s
         Link 3: 26.562 GB/s
         Link 4: 26.562 GB/s
         Link 5: 26.562 GB/s
         Link 6: 26.562 GB/s
         Link 7: 26.562 GB/s
         Link 8: 26.562 GB/s
         Link 9: 26.562 GB/s
         Link 10: 26.562 GB/s
         Link 11: 26.562 GB/s
         Link 12: 26.562 GB/s
         Link 13: 26.562 GB/s
         Link 14: 26.562 GB/s
         Link 15: 26.562 GB/s
         Link 16: 26.562 GB/s
         Link 17: 26.562 GB/s
GPU 1: NVIDIA H200 (UUID: GPU-1c7f95cf-fc24-2717-99a9-36b1be26636e)
         Link 0: 26.562 GB/s
         Link 1: 26.562 GB/s
         Link 2: 26.562 GB/s
         Link 3: 26.562 GB/s
         Link 4: 26.562 GB/s
         Link 5: 26.562 GB/s
         Link 6: 26.562 GB/s
         Link 7: 26.562 GB/s
         Link 8: 26.562 GB/s
         Link 9: 26.562 GB/s
         Link 10: 26.562 GB/s
         Link 11: 26.562 GB/s
         Link 12: 26.562 GB/s
         Link 13: 26.562 GB/s
         Link 14: 26.562 GB/s
         Link 15: 26.562 GB/s
         Link 16: 26.562 GB/s
         Link 17: 26.562 GB/s

[SUCCESS] NVLink information displayed above
[SUCCESS] Basic GPU info test passed
[INFO] Testing single GPU compute capability...

PyTorch version: 2.5.1+cu121
CUDA available: True
CUDA version: 12.1

Testing GPU 0: NVIDIA H200
Matrix multiplication (5000x5000): 0.0056 seconds
Result checksum: -553687.38

SUCCESS: Single GPU compute test passed

[SUCCESS] Single GPU compute test passed
[INFO] Testing multi-GPU communication...

Testing 2 GPUs

GPU 0: NVIDIA H200
  ✓ Computation successful
  Memory: 0.06GiB allocated, 0.06GiB reserved

GPU 1: NVIDIA H200
  ✓ Computation successful
  Memory: 0.06GiB allocated, 0.06GiB reserved

Testing DataParallel across 2 GPUs...
/tmp/gpu_test_7771/.venv/lib/python3.11/site-packages/torch/nn/modules/linear.py:125: UserWarning: Attempting to run cuBLAS, but there was no current CUDA context! Attempting to set the primary context... (Triggered internally at ../aten/src/ATen/cuda/CublasHandlePool.cpp:135.)
  return F.linear(input, self.weight, self.bias)
  ✓ DataParallel forward pass successful
  Output shape: torch.Size([64, 1000])
  Model using devices: {'cuda:0'}

SUCCESS: Multi-GPU communication test passed

[SUCCESS] Multi-GPU communication test passed
[INFO] Testing multi-GPU training (2 epochs)...

Training test with 2 GPUs
Using DataParallel across 2 GPUs

Training for 2 epochs...
/tmp/gpu_test_7771/.venv/lib/python3.11/site-packages/torch/nn/modules/linear.py:125: UserWarning: Attempting to run cuBLAS, but there was no current CUDA context! Attempting to set the primary context... (Triggered internally at ../aten/src/ATen/cuda/CublasHandlePool.cpp:135.)
  return F.linear(input, self.weight, self.bias)
Epoch 1/2: Loss=2.3111, Time=0.84s
  GPU 0 memory: 0.06GiB
  GPU 1 memory: 0.06GiB
Epoch 2/2: Loss=2.2104, Time=0.10s
  GPU 0 memory: 0.06GiB
  GPU 1 memory: 0.06GiB

SUCCESS: Multi-GPU training test passed
✓ Model trained successfully
✓ Gradients synchronized across GPUs
✓ No communication errors

[SUCCESS] Multi-GPU training test passed
[INFO] Running GPU burn-in test for 60 seconds...
[WARN] This will stress test all GPUs. Monitor temperatures with 'nvidia-smi' in another terminal.

Running GPU burn test on 2 GPUs for 60 seconds...
Press Ctrl+C to stop early

GPU 0: Allocated 5414x5414 tensor (0.11GiB)
GPU 1: Allocated 5414x5414 tensor (0.11GiB)

Stress testing...
  0.9s elapsed, 10 iterations
  Temperatures: GPU0:31°C, GPU1:35°C
  0.9s elapsed, 20 iterations
  Temperatures: GPU0:36°C, GPU1:35°C
  0.9s elapsed, 30 iterations
  Temperatures: GPU0:36°C, GPU1:35°C
  1.0s elapsed, 40 iterations
  Temperatures: GPU0:36°C, GPU1:39°C
  1.0s elapsed, 50 iterations
  Temperatures: GPU0:40°C, GPU1:39°C
  1.1s elapsed, 60 iterations
  Temperatures: GPU0:40°C, GPU1:39°C
  1.1s elapsed, 70 iterations
  Temperatures: GPU0:40°C, GPU1:40°C
  1.1s elapsed, 80 iterations
  Temperatures: GPU0:41°C, GPU1:40°C
  1.2s elapsed, 90 iterations
  Temperatures: GPU0:41°C, GPU1:40°C
  1.2s elapsed, 100 iterations
  Temperatures: GPU0:43°C, GPU1:41°C
  1.2s elapsed, 110 iterations
  Temperatures: GPU0:43°C, GPU1:41°C
  1.3s elapsed, 120 iterations
  Temperatures: GPU0:43°C, GPU1:41°C
  1.3s elapsed, 130 iterations
  Temperatures: GPU0:43°C, GPU1:41°C  (...truncated...)
SUCCESS: Burn test completed (3380 iterations)
qq
[SUCCESS] GPU burn test passed
[INFO] Checking for thermal issues...
[SUCCESS] GPU temperatures are acceptable (max: 34°C)
[INFO] Generating test report...

======================================
GPU Test Report
======================================
Timestamp: Thu Oct 16 02:21:58 PM PDT 2025
Hostname: squalus.tail2acc6.ts.net

index   name          driver_version   memory.total [MiB]   compute_cap
0       NVIDIA H200   580.95.05        143771 MiB           9.0
1       NVIDIA H200   580.95.05        143771 MiB           9.0

Tests Passed:
  ✓ Basic GPU detection
  ✓ Single GPU compute
  ✓ Multi-GPU communication
  ✓ Multi-GPU training
  ✓ GPU burn-in stress test

======================================

[SUCCESS] All GPU tests completed successfully!
[INFO] Your NVIDIA H200 GPUs are properly configured and ready for training
[INFO] Cleaning up test environment...
[SUCCESS] Cleanup completed
```

</details>

## Running Scripts

> [!WARNING]
> Be mindful to not run these commands in `~/github` to avoid messing up your development repository.

Each script execution should follow this pattern to ensure the latest code and environment:

```bash
# Pull the latest repository (in your execution directory)
git pull git@github.com:AllenOCTO/enhancer-designer.git
cd enhancer-designer

# Checkout the branch of interest
git checkout <branch_name>

# Record commit for reproducibility
git rev-parse HEAD

# Sync the environment
uv sync
```

> [!TIP]
> Always make a note of the commit hash for reproducibility.
