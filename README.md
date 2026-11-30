# RECAST reviewer experiments

This repository reproduces the submitted detector-transfer method and adds the reviewer-requested comparisons. Checkpoints, experiment results, and analyses are generated locally from public image benchmarks.

## Run on a Linux GPU server

Create or activate a Python 3.11 or 3.12 environment. In a fresh environment, install the CUDA-enabled PyTorch build and the project dependencies. The example uses the CUDA 12.6 wheels. Use a build supported by the server's NVIDIA driver.

    python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
    python -m pip install -r requirements.txt
    python -u run_study.py

The last command runs both protocols without arguments. It checks the GPUs visible to the process using NVIDIA utilization, breaking ties by free memory. It respects the scheduler's CUDA device mask. Datasets and the extension's initial classification weights download automatically if missing. Use a persistent allocation and terminal multiplexer if allowed. Repeat the same command from the same checkout to resume. A completed evaluation cell is reused, and interrupted training resumes at its last committed epoch. An interrupted evaluation cell starts again.

    python run_study.py --plan

Use `--data-dir /path/to/existing/data` to share torchvision's dataset cache. Leave `artifacts/` and `results/` in place when resuming. The full run is substantial, especially the 100-step evaluations and high-resolution transformer runs. The original 1,024-image protocol can also be run by itself with `python run_all.py`.

## Protocol

**Submitted method.** Two independent image classifiers are trained on clean data and frozen. Each of four intermediate stages is pooled and projected to 128 dimensions. The source detector trains a two-layer dynamic graph, pooling and readout using binary detection, contrastive and energy losses. The transferred graph and readout stay frozen. The target projections and two-layer rectifiers are optimized at the original scale of 0.1, using references from the frozen source. References are detached during detector training. Evaluation differentiates with respect to the pixels through both branches of the complete frozen detector. The three study seeds are 11, 22, and 33.

**Original matrix and expanded test sets.** CIFAR-10, STL-10 and SVHN use the submitted 32 × 32 inputs and disjoint 70/10/20 partitions. The original five variants, three architecture transfers, five data fractions (1%, 5%, 10%, 25%, 100%), and four evaluation perturbations are retained. The main matrix evaluates up to 4,096 held-out images (all 2,600 on STL-10) and separately records metrics from the same first 1,024 images for submitted-protocol comparisons. The direct baseline is evaluated once per dataset, transfer, seed and evaluation perturbation, and shared across fractions. No values are imported from prior studies.

**Baselines.** The five additional comparisons run at 1%, 25% and 100% for the submitted cross-family transfer on each dataset, and at 1% and 5% for all STL-10 transfers. The graph-free MLP concatenates the same four projected nodes, is trained on the source then frozen, and uses the same target rectifiers and adaptation budget. Its head has approximately the same parameter count as the graph head. It has no graph-energy signal. The fresh-graph control keeps the source inputs and rectifiers, initializes a fresh graph and readout, and trains those modules on target data alongside the interface. Distillation adds binary teacher soft labels (temperature 2, weight 1) to a fresh target detector. Paired feature alignment adds an MSE penalty (weight 1) between corresponding source and target nodes. CORAL aligns per-stage source and target covariances (weight 10). The two feature-alignment controls train target projections with the transferred graph fixed. Distillation, MSE and CORAL use source inputs during training only.

**Very low data.** The 1% STL-10 case exposes 91 target examples per seed. The results retain per-condition scores, seed-level differences, selected validation epoch, updates, and sample presentations. Correction scales 0.05 and 0.2 are compared with 0.1 at 1% and 5% for all STL-10 transfers, and at 25% for the original cross-family transfer. A small, fixed diagnostic batch records distances to the source nodes and saturation of the correction. These measurements describe the behavior under each scale and do not select a new main method.

**Evaluation strength.** For RECAST and target-only on the original cross-family transfer at 1% and 25% on each dataset, the evaluation records projected-gradient checkpoints at 20, 50 and 100 steps, one to three starts, and detector objective weights 0, 0.25, 1, 4 and 16. Each condition uses the same first 1,024 held-out images and paired random starts. Terminal metrics and convergence report evasion jointly with misclassification, among initially correct predictions, at the fixed detector logit threshold of zero. The sweep is reported by setting. The original suite separately records ROC-AUC, detection accuracy, classifier accuracy, and the empirical TPR at FPR caps of 0.1% and 1%. Score ties are kept together.

**Larger images and transformer.** A separate extension uses Food-101 images at 224 × 224 and a ResNet18 → Swin-T transfer. The classifiers are initialized from torchvision ImageNet weights and independently fine-tuned on clean data for five epochs (SGD learning rate 0.01), then frozen. For this extension use batch size 16, 10 source-detector epochs, five adaptation epochs, and 2,048 held-out images. Compare RECAST, target-only, the graph-free MLP and the fresh-graph control at 1%, 25% and 100% with the four original evaluation perturbations. The same detector equations and losses apply to the four Swin stage maps.

**Costs.** Record source-detector fit time separately from target adaptation. Report end-to-end classifier-plus-detector inference on clean images with shared target features, after warmup, at batch sizes 1 and 16. Metrics include synchronized median and p95 latency, throughput, deployed parameter storage, incremental peak CUDA allocation over loaded models, and profiler-counted FLOPs for supported operations. FLOPs are a partial count and latency is dependent on server load.

## Results and provenance

The consolidated file is `results/results.json`. Each run under `runs` contains its name, config, seed-level records and disaggregated summaries. An evaluation counts as complete only after its metrics are atomically saved. The final analysis also contains `by_setup`, paired ROC-AUC differences, and submitted-protocol summaries for the first 1,024 examples. Checkpoints and device/run information live in `artifacts/<run-id>/`. Record the server GPU and load when reporting cost. The label-efficiency comparison refers to examples available to the target adaptation stage. It does not measure labeling effort for the original classifier or source detector.
