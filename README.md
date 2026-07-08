# Deep Neural Network Compression & Computer Vision

Winter project work for **Electrical Engineers' Society, IIT Kanpur** (Winter Projects 25-26), covering computer vision fundamentals from scratch and a team-implemented deep neural network compression pipeline.

## Structure

- **`assignments/`** — six individual assignments building up core CV/ML concepts from scratch (NumPy-only implementations, verified against library functions): color spaces & frequency-domain filtering, histograms & custom image filters, convolution & edge detection, corner/edge/flat region analysis, linear/logistic regression & k-means, and an MLP built from scratch in PyTorch.
- **`group-project/`** — **team project (5 members, Group 1)**: an end-to-end implementation of the "Deep Compression" pipeline (Han et al., 2016) — pruning, k-means quantization, and Huffman coding applied to a ResNet18-feature MLP classifier. See `group-project/README.md` for pipeline details.

## Assignments

| Notebook | Topic |
|---|---|
| `01_color_spaces_fft_frequency_filtering.ipynb` | RGB/grayscale conversion, 2D FFT, low-pass filtering in the frequency domain |
| `02_histograms_hsv_custom_filters.ipynb` | Manual grayscale histogram, RGB→HSV conversion, custom image filters |
| `03_convolution_sobel_edge_detection.ipynb` | Manual 2D convolution, Sobel edge detection |
| `04_corner_edge_flat_region_analysis.ipynb` | Classifying image regions as flat, edge, or corner |
| `05_linear_logistic_regression_kmeans_from_scratch.ipynb` | Linear regression, logistic regression, and k-means clustering implemented from scratch (no scikit-learn) |
| `06_mlp_from_scratch_pytorch.ipynb` | Multilayer perceptron built from first principles in PyTorch |

All from-scratch implementations use only NumPy (and PyTorch for the MLP), with library functions (OpenCV/scikit-learn) used only for comparison/verification where noted in-notebook.
