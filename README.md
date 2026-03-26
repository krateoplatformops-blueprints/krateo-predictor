# Krateo MLOps Predictor & Scheduler

A Helm chart that deploys predictive models for GPU memory usage and job duration estimation, enabling cost-aware scheduling of MLOps pipelines on a Slurm cluster.

## Overview

Running ML training jobs on a GPU cluster involves two key unknowns before submission: **how much GPU memory the job will need** and **how long it will take**. Without this information, schedulers must rely on user-provided estimates, which are often inaccurate and lead to resource waste or job failures.

This project addresses this by:

1. **Training regression models** on historical job execution data collected from a real GPU cluster, covering three representative ML workload types (A, B, C)
2. **Serving the models** via [KServe](https://kserve.github.io/website/) inference services on Kubernetes
3. **Deploying a Krateo Blueprint** that queries the inference services and produces a prediction table for each experiment type, covering all combinations of parameters and hardware
4. **Feeding the predictions** to a Slurm-aware scheduler that assigns each incoming job to the most cost-efficient node with sufficient free GPU memory

```
┌─────────────────────┐        ┌──────────────────────┐        ┌─────────────────────┐
│   Training Phase    │        │   Serving Phase      │        │  Scheduling Phase   │
│                     │        │                      │        │                     │
│  Historical job     │──────▶ │  KServe Inference    │──────▶ │  Prediction Table   │
│  data (UNITN +      │        │  Services            │        │  (batch_size ×      │
│  FBK cluster)       │        │  - GPU memory model  │        │   model_size ×      │
│                     │        │  - Duration model    │        │   hardware)         │
│  GradientBoosting   │        │                      │        │         │           │
│  Regressor +        │        │  Deployed via        │        │         ▼           │
│  Optuna tuning      │        │  Helm chart          │        │  Slurm Job          │
│                     │        │                      │        │  Scheduler          │
└─────────────────────┘        └──────────────────────┘        └─────────────────────┘
```

## Experiments

Three representative MLOps workload types were used to collect training data and train separate models.

### Experiment A — Compute

Execution time is dominated by GPU math operations. **GPU utilization: high.**

| Parameter | Name | Values |
|---|---|---|
| `param1` | `batch_size` | 64, 128, 256, 512, 1024 |
| `param2` | `model_size` | 64, 256, 1024, 4096 |

Duration scales proportionally with `batch_size`. Faster GPUs yield proportionally shorter runtimes.

### Experiment B — I/O

Execution time is dominated by data movement (read, decode, transfer to GPU). **GPU utilization: low.** GPU type has little impact on total duration.

| Parameter | Name | Values |
|---|---|---|
| `param1` | `tform` | small (0), medium (1), large (2) |
| `param2` | `batch_size` | 64, 128, 256, 512, 1024 |

### Experiment C — ML Training

Full training loop, GPU engaged throughout. **GPU utilization: high.**

| Parameter | Name | Values |
|---|---|---|
| `param1` | `model_size` | 64, 256, 1024, 4096 |
| `param2` | `epochs` | 1, 3, 5, 7 |
| `param3` | `samples` | 1024, 4096, 16834 |

Duration scales with `epochs × samples × model_size`.

## Models

For each experiment type, two models are trained and served:

- **GPU memory model** — predicts peak GPU memory usage in **GB**, given job parameters. Hardware-agnostic: memory usage depends on the workload, not the GPU type.
- **Duration model** — predicts job execution time in **seconds**, given job parameters and target hardware. Hardware-aware: the same job runs at different speeds on different GPUs.

Both models use a `GradientBoostingRegressor` trained on `log1p`-transformed targets, with hyperparameters tuned via [Optuna](https://optuna.org/) sweep (depth, learning rate, iterations) minimizing MAE using 5-fold cross-validation.

### Model Performance — Experiment A

**GPU Memory Prediction**

| Metric | Value |
|---|---|
| MAE | 1.40 GB |
| RMSE | 1.73 GB |
| R² | 0.96 |

**Duration Prediction**

| Metric | Value |
|---|---|
| MAE | 14.20 s |
| RMSE | 15.07 s |
| R² | 0.94 |

## Prediction Table

The Blueprint deploys a table that queries both inference services for every combination of parameters and hardware, generating a table of the form:

![Krateo MLOps Predictor](resources/example_table.png)

This table would be used by the scheduler at job submission time.

## Scheduler

Given an incoming job and its parameters, the scheduler:

1. Looks up the predicted GPU memory requirement from the prediction table
2. Filters cluster nodes with sufficient free GPU memory
3. For each eligible node, retrieves the predicted duration and computes the estimated cost (`hardware_cost_per_second × predicted_duration`)
4. Assigns the job to the **minimum cost node**

Hardware costs (cents/hour, for demonstration):

| GPU | Cost |
|---|---|
| gpu-L40S | 9 |
| A40 | 6 |
| Quadro RTX 8000 | 3 |
| V100 | 8 |

### Example — Experiment A (`batch_size=64`, `model_size=256`)

| Node | Predicted Duration | Estimated Cost |
|---|---|---|
| gpu-L40S | 665 s | 5985 |
| A40 | 539 s | 3234 |
| V100 | 104 s | 832 |
| **Quadro RTX 8000** | **161 s** | **483** ✓ |

The scheduler selects **Quadro RTX 8000** as the optimal node.

## Deployment

### Prerequisites

- Kubernetes cluster with [KServe](https://kserve.github.io/website/) installed
- Envoy Gateway (or compatible ingress) configured for KServe
- Helm 3.x

### Install

```bash
helm install krateo-predictor ./chart \
  --set inferenceService.ingress=<kserve-ingress>
```

### Inference API

The models are served via KServe's sklearn server and accept `instances` payloads. To use the inference directly, you can call the configured ingress ip:

**GPU memory prediction (Experiment A):**
```bash
curl -X POST http://<ingress-ip>/v1/models/kserve-krateo-fbk-gpu:predict \
  -H "Content-Type: application/json" \
  -H "Host: kserve-krateo-fbk-gpu-kserve-test.example.com" \
  -d '{"instances": [[64, 256]]}'
```

**Duration prediction (Experiment A, hardware encoded as int):**
```bash
# Hardware encoding: gpu-L40S=0, A40=1, Quadro RTX 8000=2, V100=3
curl -X POST http://<ingress-ip>/v1/models/kserve-krateo-fbk-dura:predict \
  -H "Content-Type: application/json" \
  -H "Host: kserve-krateo-fbk-dura-kserve-test.example.com" \
  -d '{"instances": [[64, 256, 2]]}'
```

### Building and Applying the OCI images for KServe
Duration Model for Experiment A:
```sh
docker buildx build --tag ghcr.io/krateoplatformops/kserve-krateo-fbk-dura:0.1.0 --push --platform linux/amd64,linux/arm64 ./fbkpred/durA
```
Memory Model for Experiment A:
```sh
docker buildx build --tag ghcr.io/krateoplatformops/kserve-krateo-fbk-mema:0.1.0 --push --platform linux/amd64,linux/arm64 ./fbkpred/memA
```

Install the models in Kserve:
```sh
kubectl apply -f ./fbkpred/durA/dura-deploy.yaml
kubectl apply -f ./fbkpred/memA/mema-deploy.yaml
```