# Anomaly Detection with Variational Autoencoders

This repo contains companion code for a thesis titled Variational Autoencoders for Anomaly Detection in Constraint Systems. The thesis investigates reconstruction-based anomaly detection using VAEs, evaluated on the MVTec-AD Hazelnut and VisA PCB datasets, applies architectural improvements, and benchmarks the models in ONNX format.


---

## Structure

```
models/         model definitions (VAE, VAE-Res, ViT-VAE-Base, ViT-VAE)
utils/          training utilities, ONNX export/eval, compression helpers
comparison_architecture/   architecture ablation notebooks (residual blocks, skip connections)
comparison_hyperparam/     hyperparameter ablation notebooks (z_dim, β, loss, LR)
performance_testing/       ONNX latency benchmarking script
compress_best_models.ipynb   pruning, quantisation, knowledge distillation
```

## Requirements

```
torch torchvision transformers torchmetrics
onnx onnxruntime onnxruntime-extensions onnxmltools onnxconverter-common
scikit-learn scikit-image umap-learn seaborn
```

## Toy Examples

Open `toy_example_hazelnut.ipynb` or `toy_example_pcb.ipynb` and run all cells to train the ViT-VAE model on either the Hazelnut or PCB dataset. Saved weights go to `weights_hazelnut/` or `weights_pcb/` respectively.

## Datasets

See links below to download the datasets needed to run the models.

MVTec AD dataset - https://www.mvtec.com/research-teaching/datasets/mvtec-ad

VisA dataset - https://github.com/amazon-science/spot-diff

## Compression & Benchmarking

`compress_best_models.ipynb` exports the best checkpoints to ONNX and applies dynamic/static INT8 quantisation, L1 pruning, and knowledge distillation.

`benchmark_all_onnx.py` runs the benchmarking script on all ONNX files. Compatible with ARM64 and x86_64 architectures. Run with:

```bash
python performance_testing/benchmark_all_onnx.py --num_runs 50 --warmup 10
```
