# Deep Neural Network Compression

**Team project (Group 1)** — implements the end-to-end "Deep Compression" pipeline (Han et al., 2016, *Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding*) on a ResNet18-feature MLP classifier.

## Pipeline

1. **Data loading & feature extraction** — a pretrained ResNet-18 is used as a fixed feature extractor (512-dim features), so the compression pipeline focuses purely on the classifier head (`data/loader.py`).
2. **Baseline MLP training** — a configurable MLP (`models/mlp.py`) is trained on the extracted features.
3. **Pruning** — magnitude-based weight pruning to a target sparsity (`compression/pruning.py`).
4. **Fine-tuning** — the pruned model is fine-tuned to recover accuracy.
5. **Quantization** — k-means based weight quantization (4-bit / 16 clusters by default) (`compression/quantization.py`).
6. **Serialization** — compressed weights saved as `.npz` (`utils/serialization.py`).
7. **Huffman coding** — lossless entropy coding of quantized weight indices for further compression (`compression/huffman.py`).
8. **Compression summary** — before/after comparison of model size, sparsity, and accuracy.

## Structure

```
deep_compression/
├── config.py              # hyperparameters, paths, pipeline settings
├── main.py                # orchestrates the full pipeline
├── data/
│   └── loader.py          # dataset loading + ResNet18 feature extraction
├── models/
│   └── mlp.py              # MLP definition, training, evaluation
├── compression/
│   ├── pruning.py          # magnitude-based pruning
│   ├── quantization.py     # k-means weight quantization
│   ├── huffman.py          # Huffman encoding of quantized weights
│   ├── linear.py           # compressed linear layer replacement
│   └── conv2d.py           # compressed conv2d layer support
└── utils/
    ├── serialization.py    # save/load compressed & original models
    └── visualization.py    # weight distribution, sparsity, training curve plots
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py --dataset cifar10 --epochs 30 --sparsity 0.6
```

Supported datasets: `cifar10`, `cifar100`, `mnist`, `fashion_mnist`.

## Reference

S. Han, H. Mao, W. J. Dally, *"Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding,"* ICLR 2016.
