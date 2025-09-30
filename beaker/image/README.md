# Beaker image

For now, I am using `ai2/cuda12.8-dev-ubuntu22.04-notorch` as the base image.  

```console
$ nvidia-smi
Tue Sep 30 22:16:13 2025       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 570.133.20             Driver Version: 570.133.20     CUDA Version: 12.8     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA L40S                    On  |   00000000:36:00.0 Off |                    0 |
| N/A   35C    P8             33W /  350W |       0MiB /  46068MiB |      0%      Default |
|                                         |                        |                  N/A |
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

Each execution of the scripts should include the pull of the repository to ensure the latest version is used & the `uv sync` command to ensure the appropriate environment is set up.

```bash
# in the directory of the execution (be mindful to not run this in ~/github to not mess up the dev repo)
git pull git@github.com:AllenOCTO/EnhancerDesigner.git
cd EnhancerDesigner
# change to the branch of interest
git checkout <branch>
# make a note of the commit for reproducibility
git rev-parse HEAD
# sync the environment
uv sync
```
