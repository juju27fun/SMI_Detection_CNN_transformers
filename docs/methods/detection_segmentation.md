# Lightweight 1D CNNs for edge-deployed signal detection and segmentation

**Eight open-source, literature-backed CNN architectures can form a strong benchmark suite for 1D particle-signal classification and segmentation on edge hardware.** For detection (whole-window classification / event detection), the most compelling choices are InceptionTime, 1D ResNet, TCN, and FCN — all available in PyTorch via the `tsai` library with parameter counts ranging from **~200K to ~500K**. For segmentation (point-wise sample labeling), 1D U-Net variants (PhaseNet, ECG-DelNet), ED-TCN, and MS-TCN++ cover the architecture space from compact encoder-decoders to multi-stage refinement networks. Every model listed below has a published paper, a verified open-source implementation, and a track record on real 1D sensor data (ECG, seismic, accelerometer, audio).

The single most useful resource across both categories is the **tsai library** (`github.com/timeseriesAI/tsai`), which implements 25+ 1D architectures in PyTorch/fastai with consistent APIs — ideal for a benchmarking workflow where you need to swap models quickly. For FPGA-based edge deployment specifically, the **hls4ml** toolkit (`github.com/fastmachinelearning/hls4ml`) can compile any of these architectures to HLS C++ with sub-microsecond latency.

---

## Part A: Detection models for 1D signal classification

These four architectures take a fixed-length 1D waveform window as input and output a class label (or event probability). All are pure convolutional, require no manual feature engineering, and have been validated on the UCR/UEA time-series archive (128+ datasets).

### 1. InceptionTime — multi-scale temporal feature extraction

**Paper:** Fawaz et al., "InceptionTime: Finding AlexNet for Time Series Classification," *Data Mining and Knowledge Discovery* 34(6), 2020.

InceptionTime applies parallel 1D convolutions with different kernel sizes (**10, 20, 40 samples**) within each Inception module, capturing patterns at multiple temporal scales simultaneously. A bottleneck 1×1 convolution reduces dimensionality before the parallel branches, and a MaxPool branch adds robustness. Two residual blocks of three Inception modules each feed into Global Average Pooling and a softmax classifier. The original paper uses an ensemble of five such networks, but a **single network (~455K parameters, <2 MB)** achieves near-state-of-the-art accuracy and is the practical choice for edge deployment.

This architecture is particularly well-suited to SMI/OFI signals because particle events contain features at varying temporal scales — fast transients and slower envelope modulations. InceptionTime achieved the best overall accuracy on the UCR archive among deep learning methods, matching the heavyweight HIVE-COTE ensemble. The bottleneck layers keep MACs low, and the architecture quantizes cleanly to INT8. The `tsai` library also provides `InceptionTimePlus` with optional squeeze-excitation blocks and depthwise separable convolutions for further compression.

- **Parameters:** ~455K (default `nf=32`; scalable down to ~100K by reducing `nf`)
- **PyTorch:** `github.com/timeseriesAI/tsai` — `tsai.models.InceptionTime`
- **TensorFlow (original):** `github.com/hfawaz/InceptionTime`

### 2. 1D ResNet — the proven deep baseline

**Paper:** Wang, Yan & Oates, "Time Series Classification from Scratch with Deep Neural Networks: A Strong Baseline," *IEEE IJCNN*, 2017.

The 1D ResNet stacks three residual blocks, each containing three Conv1d layers with kernel sizes **7, 5, and 3**, followed by BatchNorm and ReLU. Filter counts progress as 64 → 128 → 128 across blocks. A linear shortcut connection (with 1×1 convolution for dimension matching) bypasses each block. Global Average Pooling collapses the temporal axis before a softmax head. The architecture is intentionally minimal — **no attention, no multi-scale branches, no pooling between blocks** — making it highly predictable in terms of latency and memory.

The landmark Fawaz et al. (2019) review of deep learning for time-series classification found ResNet to be **the single best deep learning architecture** across 85 UCR datasets. It supports Class Activation Maps (CAM) for interpretability, which is valuable for understanding which signal regions drive particle classification decisions. The `resnet1d` repo provides configurable depth (up to 48 blocks tested on ECG data), and `tsai` offers `ResNetPlus` with depthwise separable convolutions that cut parameters to **~115K**.

- **Parameters:** ~480K standard; **~115K with separable convolutions**
- **Model size:** <2 MB (FP32); <0.5 MB with separable convolutions
- **PyTorch:** `github.com/timeseriesAI/tsai` — `ResNet` / `ResNetPlus`
- **PyTorch (standalone):** `github.com/hsd1503/resnet1d` — includes ResNet1D, ResNeXt1D, RegNet1D

### 3. TCN — causal, streaming-capable dilated convolutions

**Paper:** Bai, Kolter & Koltun, "An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling," arXiv:1803.01271, 2018 (CMU/Intel Labs; 5,200+ citations).

The Temporal Convolutional Network uses **dilated causal 1D convolutions** with exponentially increasing dilation factors (1, 2, 4, 8, 16…), enabling an exponentially large receptive field with only linear growth in parameters. Each residual block contains two dilated Conv1d layers with weight normalization and dropout. The causal constraint ensures no future information leakage, enabling **real-time streaming inference** — a critical property for continuous sensor monitoring. The receptive field is fully configurable: `(kernel_size − 1) × Σ(dilations) + 1`.

TCN outperforms LSTM and GRU across diverse sequence tasks while being fully parallelizable. It has been deployed for radar gesture recognition at **21 mW on wearable hardware**, demonstrating genuine edge viability. For an SMI/OFI benchmarking pipeline, the TCN offers a fundamentally different inductive bias than ResNet or InceptionTime — it prioritizes temporal ordering and long-range dependencies over local pattern matching. The `pytorch-tcn` package adds ONNX export and streaming inference modes.

- **Parameters:** **50K–500K** (highly configurable via depth, channels, kernel size)
- **FLOPs:** ~0.1–0.5 GFLOPs for typical configurations
- **PyTorch (original):** `github.com/locuslab/TCN`
- **PyTorch (production):** `github.com/paul-krug/pytorch-tcn` — pip-installable, ONNX export, streaming inference
- **PyTorch (tsai):** `github.com/timeseriesAI/tsai`

### 4. FCN — the minimalist strong baseline

**Paper:** Wang, Yan & Oates, "Time Series Classification from Scratch with Deep Neural Networks: A Strong Baseline," *IEEE IJCNN*, 2017 (same paper as ResNet above).

The FCN is the simplest architecture in this list: just **three Conv1d-BatchNorm-ReLU blocks** (128 → 256 → 128 filters, kernels 8 → 5 → 3) followed by Global Average Pooling and softmax. No residual connections, no pooling layers between blocks, no fully-connected hidden layers. Despite this simplicity, FCN achieved the **best mean accuracy** among all methods tested in the original paper, including traditional approaches like COTE.

For a benchmarking workflow, FCN serves as the essential lower bound on architectural complexity. If FCN performs well on your SMI/OFI particle signals, more complex models need to justify their additional compute. The architecture is trivially quantizable (no skip connections to complicate graph optimization) and has the fastest inference of any model here. It also supports CAM-based interpretability.

- **Parameters:** **~200K–350K** depending on input/output dimensions
- **Model size:** <1.5 MB (FP32)
- **PyTorch:** `github.com/timeseriesAI/tsai` — `FCN` / `FCNPlus`
- **TensorFlow:** `github.com/hfawaz/dl-4-tsc`

---

## Part B: Segmentation models for point-wise signal labeling

These four architectures take a 1D waveform and produce a **per-sample class prediction** — labeling every point in the signal as belonging to a particular event type or background. This is exactly what you need for delineating particle events within continuous SMI/OFI traces.

### 5. PhaseNet (1D U-Net) — the canonical encoder-decoder for 1D signals

**Paper:** Zhu & Beroza, "PhaseNet: A Deep-Neural-Network-Based Seismic Arrival Time Picking Method," *Geophysical Journal International* 216(1), 2019.

PhaseNet is a clean **1D U-Net** with four downsampling stages (Conv1d kernel=7, stride=4) and four upsampling stages (transposed convolutions), connected by skip connections that concatenate encoder features to corresponding decoder layers. Encoder channel progression is compact: **8 → 16 → 32 → 64**, with a 128-channel bottleneck. Input is a multi-channel waveform (originally 3-component seismic at 100 Hz); output is a same-length probability map with one channel per class.

PhaseNet is one of the most widely deployed 1D semantic segmentation models in geophysics, with dozens of follow-up adaptations. Its architecture directly maps to SMI/OFI signal segmentation: replace seismic P/S-wave classes with particle-event classes. The compact channel widths keep it lightweight (**~0.1–0.5M parameters estimated**), and the stride-4 downsampling aggressively reduces computation in deeper layers. A PyTorch reimplementation is available via the SeisT project.

- **Parameters:** ~100K–500K (compact encoder channels)
- **TensorFlow (original):** `github.com/AI4EPS/PhaseNet`
- **PyTorch (SeisT):** `github.com/senli1073/SeisT` — includes PhaseNet among multiple seismic models

### 6. ECG-DelNet — configurable 1D U-Net with proven delineation performance

**Paper:** Jimenez-Perez, Alcaine & Camara, "Delineation of the electrocardiogram with a mixed-quality-annotations dataset using convolutional neural networks," *Scientific Reports* 11, 863, 2021.

ECG-DelNet is a 1D U-Net explicitly designed and validated for **waveform delineation** — segmenting ECG signals into P-wave, QRS, T-wave, and background regions at full temporal resolution. The key advantage for benchmarking is its **configurable depth (2–5 levels) and width (8–64 starting filters)**, allowing systematic exploration of the accuracy-vs-efficiency tradeoff. The shallowest configurations have only **tens of thousands of parameters**, while deeper variants reach ~1M.

This architecture is the most directly analogous to your SMI/OFI use case: it segments quasi-periodic 1D sensor waveforms into distinct event regions, exactly as you would segment particle signals. The paper includes detailed ablation studies on depth, width, and augmentation strategies — useful reference material for your own benchmark design. The newer "Switch and Compose" extension adds multi-dataset training.

- **Parameters:** **~10K to ~1M** (configurable depth/width — excellent for benchmarking across model sizes)
- **PyTorch:** `github.com/guillermo-jimenez/ECGDelNet`
- **PyTorch (extended):** `github.com/guillermo-jimenez/DelineatorSwitchAndCompose`

### 7. ED-TCN — temporal segmentation without pooling artifacts

**Paper:** Lea et al., "Temporal Convolutional Networks for Action Segmentation and Detection," *IEEE CVPR*, 2017.

This paper introduced two complementary architectures for temporal segmentation. The **Encoder-Decoder TCN (ED-TCN)** uses a symmetric structure with temporal 1D convolutions and max-pooling in the encoder, upsampling and 1D convolutions in the decoder — essentially a **1D SegNet**. The **Dilated TCN** variant stacks dilated 1D convolutions with exponentially increasing dilation rates (WaveNet-style) at full temporal resolution, avoiding pooling entirely. Both produce per-timestep class predictions.

The ED-TCN is particularly relevant because it was validated on raw sensor data (UCI Smartphone accelerometer dataset, JIGSAWS surgical robot kinematics) in addition to video features. The Dilated TCN variant avoids the information loss inherent in pooling, which matters when precise temporal boundaries between particle events are important. Both are very lightweight (**~100K–500K parameters**) and fully convolutional.

- **Parameters:** ~100K–500K
- **TensorFlow (original):** `github.com/colincsl/TemporalConvolutionalNetworks`
- **PyTorch (compatible):** `github.com/paul-krug/pytorch-tcn` — provides the dilated TCN building blocks with configurable causal/non-causal modes and ONNX export

### 8. MS-TCN++ — multi-stage refinement eliminates over-segmentation

**Paper:** Abu Farha & Gall, "MS-TCN: Multi-Stage Temporal Convolutional Network for Action Segmentation," *IEEE CVPR*, 2019; Li et al., "MS-TCN++: Multi-Stage Temporal Convolutional Network for Action Segmentation," *IEEE TPAMI*, 2020.

MS-TCN++ chains **multiple stages of dilated 1D convolution stacks**, where each subsequent stage takes the previous stage's per-sample predictions as input and refines them. Stage 1 generates an initial segmentation; stages 2–4 progressively correct over-segmentation errors — a common failure mode in single-stage models. Each stage uses ~10 dilated conv layers with 64 filters and kernel size 3, with dilation rates doubling at each layer (1, 2, 4, …, 512). The "++" version adds a dual-dilation design combining small and large dilation rates within each residual block.

The multi-stage refinement is especially valuable for particle signal segmentation where events may have ambiguous boundaries or variable morphology. The architecture operates at **full temporal resolution throughout** (no pooling/upsampling) — every convolution preserves the input length. Computational cost scales linearly with sequence length (not quadratically like attention), and the model is fully parallelizable.

- **Parameters:** **~0.5–1M** (4 stages × ~10 layers × 64 filters)
- **PyTorch (MS-TCN, official):** `github.com/yabufarha/ms-tcn`
- **PyTorch (MS-TCN++, official):** `github.com/sj-li/MS-TCN2`

---

## Quick-reference comparison across all eight models

| # | Model | Category | Paper / Year | Params (typical) | Architecture type | PyTorch source |
|---|-------|----------|-------------|-------------------|-------------------|---------------|
| 1 | InceptionTime | Detection | Fawaz et al., DMKD 2020 | ~455K | Multi-scale parallel Conv1d + residual | `tsai` library |
| 2 | 1D ResNet | Detection | Wang et al., IJCNN 2017 | ~480K (115K sep.) | Residual blocks, kernels 7-5-3 | `tsai` / `resnet1d` |
| 3 | TCN | Detection | Bai et al., arXiv 2018 | 50K–500K | Causal dilated Conv1d | `locuslab/TCN` / `pytorch-tcn` |
| 4 | FCN | Detection | Wang et al., IJCNN 2017 | ~200–350K | 3× Conv1d-BN-ReLU + GAP | `tsai` library |
| 5 | PhaseNet | Segmentation | Zhu & Beroza, GJI 2019 | ~100–500K | 1D U-Net (stride-4) | `SeisT` (PyTorch) |
| 6 | ECG-DelNet | Segmentation | Jimenez-Perez et al., Sci. Rep. 2021 | 10K–1M | 1D U-Net (configurable) | `ECGDelNet` |
| 7 | ED-TCN | Segmentation | Lea et al., CVPR 2017 | ~100–500K | Encoder-decoder / dilated Conv1d | `pytorch-tcn` |
| 8 | MS-TCN++ | Segmentation | Abu Farha & Gall, CVPR 2019 / TPAMI 2020 | ~500K–1M | Multi-stage dilated Conv1d | `ms-tcn` / `MS-TCN2` |

---

## Practical recommendations for your benchmarking workflow

**Start with `tsai` as your unified framework.** It implements InceptionTime, ResNet, FCN, and TCN under a single PyTorch/fastai API, letting you swap detection models with one line of code. For segmentation, you will need standalone repos (PhaseNet via SeisT, ECG-DelNet, MS-TCN++), but adapting them to a common data loader is straightforward since all accept `(batch, channels, length)` tensors.

**Benchmark in order of complexity.** Begin with FCN (simplest, fastest) and 1D ResNet (proven strongest baseline) to establish floor and ceiling performance. Add InceptionTime to test whether multi-scale features help, and TCN to test whether causal/long-range modeling helps. For segmentation, start with ECG-DelNet at its shallowest configuration (~10K params) and scale up, then compare against MS-TCN++ which takes a fundamentally different approach (no encoder-decoder, just iterative refinement).

**For edge deployment profiling**, all eight models can be exported via ONNX. The `pytorch-tcn` package has built-in ONNX export. For FPGA targets, the `hls4ml` toolkit (`github.com/fastmachinelearning/hls4ml`) — developed at CERN for particle physics triggers — can compile Conv1d architectures to HLS C++ with **sub-microsecond latency** and aggressive quantization (binary/ternary/fixed-point). INT8 quantization alone typically reduces model size by **4×** and improves inference speed by **2–3×** on ARM/RISC-V edge processors, with minimal accuracy loss for these compact architectures.

**A recent study comparing 1D CNNs vs. LSTMs on ESP32 microcontrollers** (arXiv:2603.04860, 2025) found that 1D CNNs consistently outperform LSTMs in accuracy, memory, and latency for time-series classification on MCU-class hardware — an INT8-quantized 1D CNN fit within **136 KB of RAM**. This confirms that the architectures above are viable targets for genuine embedded deployment.