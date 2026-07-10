#!/usr/bin/env python3
"""Generate an Anki CSV for the P1 thesis-defense revision deck."""

from __future__ import annotations

import csv
from pathlib import Path


OUT = Path(__file__).with_name("anki_thesis_revision.csv")
OUT_WITH_REVERSALS = Path(__file__).with_name("anki_thesis_revision_basic_manual_reversals.csv")
SOURCE = "P1/REVISION_IDEATION.md"
MAIN_DECK = "Thesis Defense::P1 Revision"


SECTIONS = [
    (
        "01 Vision Generale",
        "vision",
        [
            ("physical objective", "The project aims to detect particle events in 1D OFI/SMI temporal signals and identify the particle size."),
            ("1D temporal data", "The inputs are waveform arrays, usually `.npy` files, where the relevant information is carried by temporal structure."),
            ("particle classes", "The exposed particle classes are `2um`, `4um`, and `10um`; these are the foreground classes."),
            ("noise as background", "Noise is not a particle class. In training it is background; in evaluation it can be treated as OOD."),
            ("classification vs detection", "Classification predicts one label for a whole signal, while detection predicts what event is present and where it occurs."),
            ("detection vs segmentation", "Detection outputs intervals; segmentation outputs a dense label for every sample."),
            ("why detection", "Detection is a good compromise because it keeps localization and class information without requiring per-sample masks."),
            ("event localization", "Localization matters because the event timing can support physical interpretation such as passage time or speed."),
            ("thesis narrative", "The core story is data preparation, 1D event detection, model benchmarking, and robustness/OOD analysis."),
        ],
    ),
    (
        "02 Signal Processing",
        "signal",
        [
            ("1D signal", "A 1D signal is a sequence of samples indexed by time; the model sees shape `(channels, length)`."),
            ("sampling frequency", "Sampling frequency defines how many samples represent one second and converts sample widths into physical durations."),
            ("DC offset removal", "Removing DC offset centers the signal and prevents low-frequency bias from dominating preprocessing."),
            ("Butterworth bandpass", "A Butterworth bandpass keeps frequencies in a useful range while suppressing irrelevant low/high-frequency components."),
            ("Doppler band", "The Doppler band captures frequency content associated with particle passage through the optical system."),
            ("FFT", "FFT converts the temporal signal into the frequency domain to identify dominant frequency components."),
            ("STFT", "STFT gives localized frequency information over time, useful when the event frequency content changes across the signal."),
            ("spectrogram", "A spectrogram visualizes STFT power over time and frequency."),
            ("Hilbert envelope", "The Hilbert envelope estimates the amplitude envelope of an oscillatory burst."),
            ("peak detection", "Peak detection identifies candidate event centers in the processed signal or envelope."),
            ("Gaussian fit", "A Gaussian fit estimates event center and width from the burst envelope."),
            ("event width", "Event width defines the temporal extent of a particle event and becomes the YOLO `width` label."),
            ("SNR", "SNR measures how clearly the particle event rises above noise; low SNR makes detection harder."),
            ("decimation", "Decimation reduces sequence length to speed training/inference, but can lose temporal detail."),
            ("segment-wise decimation", "Segment-wise decimation preserves local structure better than one global operation on concatenated long sequences."),
        ],
    ),
    (
        "03 Dataset",
        "dataset",
        [
            ("YOLO 1D label format", "The label format is `class center width`, with center and width normalized by signal length."),
            ("normalized coordinates", "Normalized coordinates make labels independent of absolute signal length."),
            ("center-width to interval", "`start = center - width/2` and `end = center + width/2`, clamped to the valid signal range."),
            ("empty labels", "An empty label file means the signal contains no foreground particle event."),
            ("background samples", "Background samples train the model to avoid false positives on noise-only signals."),
            ("train/val/test split", "Train fits parameters, validation selects/checks models, and test estimates final generalization."),
            ("stratified split", "A stratified split preserves class proportions across train, validation, and test."),
            ("data leakage", "Data leakage happens when information from validation/test influences training, inflating reported performance."),
            ("train-only augmentation", "Augmentations are applied only to train so validation/test remain an unbiased estimate of real performance."),
            ("oversampling", "Oversampling increases the number of minority-class training examples, often through augmented copies."),
            ("amplitude augmentation", "Amplitude scaling simulates gain variability without changing event timing labels."),
            ("Gaussian noise augmentation", "Adding Gaussian noise simulates SNR variability while preserving event boundaries."),
            ("no time shift", "Time shift can introduce edge artifacts and requires label updates, so it was avoided."),
            ("no temporal warping", "Temporal warping changes event width, which may corrupt the physical meaning of particle size."),
            ("doublets", "Doublets are signals with multiple particle events and require multiple labels in one file."),
            ("dataset audit", "Dataset audits check label validity, lengths, class counts, boundary consistency, and preprocessing metadata."),
        ],
    ),
    (
        "04 Deep Learning 1D",
        "dl1d",
        [
            ("input tensor", "A 1D model usually receives tensors shaped `(batch, channels, length)`."),
            ("Conv1D", "Conv1D applies learnable filters along the time axis to extract local temporal patterns."),
            ("kernel size", "Kernel size controls how many neighboring samples each convolution sees."),
            ("stride", "Stride controls downsampling; larger stride reduces temporal resolution."),
            ("padding", "Padding controls output length and prevents excessive border shrinkage."),
            ("dilation", "Dilation spaces convolution taps apart, increasing receptive field without many extra parameters."),
            ("receptive field", "The receptive field is the input span that can influence one output activation."),
            ("BatchNorm1D", "BatchNorm1D stabilizes training by normalizing channel activations across batch/time."),
            ("ReLU", "ReLU introduces nonlinearity and keeps positive activations."),
            ("Dropout", "Dropout regularizes by randomly removing activations during training."),
            ("residual connection", "A residual connection adds the input to a block output, improving gradient flow."),
            ("1x1 bottleneck", "A 1x1 convolution changes channel dimension cheaply and can reduce computation."),
            ("global average pooling", "Global average pooling collapses time by averaging each channel."),
            ("fully convolutional network", "A fully convolutional model avoids dense layers tied to a fixed input position."),
            ("causal model", "A causal model uses only past/current samples, which matters for streaming inference."),
        ],
    ),
    (
        "05 Particle Detector Prototype",
        "prototype",
        [
            ("MiniYOLO1D", "`MiniYOLO1D` is the compact YOLO-style detector used in the prototype."),
            ("TinyBackbone1D", "`TinyBackbone1D` extracts temporal features through Conv1D stages."),
            ("ResBlock1D", "`ResBlock1D` uses residual learning to stabilize deeper Conv1D feature extraction."),
            ("hierarchical backbone", "The backbone progressively downsamples time while increasing channel capacity."),
            ("stride downsampling", "Stride downsampling reduces temporal length and creates a prediction grid."),
            ("dilated deep blocks", "Dilation in deeper blocks increases context without further downsampling."),
            ("DetectionHead1D", "`DetectionHead1D` maps features to YOLO-style raw predictions."),
            ("1D anchors", "Anchors represent typical normalized event widths."),
            ("prediction grid", "The grid divides the signal into cells where events can be predicted."),
            ("raw output shape", "The prototype output is organized as `(B, anchors, grid, prediction_channels)`."),
            ("tx", "`tx` is the predicted offset of the event center within a grid cell."),
            ("tw", "`tw` is the predicted log-scale width adjustment relative to an anchor."),
            ("objectness logit", "Objectness estimates whether an event is present at an anchor/cell location."),
            ("class logits", "Class logits are converted into class probabilities using softmax."),
            ("decode predictions", "Decoding converts logits into intervals, scores, and labels."),
        ],
    ),
    (
        "06 YOLO 1D",
        "yolo1d",
        [
            ("YOLO principle", "YOLO performs dense prediction over a grid instead of proposing regions first."),
            ("grid cell", "A grid cell is responsible for predicting events whose centers fall inside it."),
            ("objectness", "Objectness estimates whether a cell/anchor corresponds to a real event."),
            ("class prediction", "Class prediction assigns the detected event to `2um`, `4um`, or `10um`."),
            ("box regression", "Box regression predicts the event center and width."),
            ("anchor-based detection", "Anchor-based detection predicts offsets relative to predefined anchor widths."),
            ("anchor-free detection", "Anchor-free detection predicts event geometry directly from a point/cell."),
            ("1D anchors", "1D anchors encode typical event durations rather than 2D box shapes."),
            ("anchor matching", "Anchor matching assigns each ground-truth event to the anchor with closest width IoU."),
            ("IoU 1D", "1D IoU is intersection length divided by union length for two intervals."),
            ("ignore threshold", "Ignore thresholds prevent penalizing predictions that are close to a true object but not responsible."),
            ("false positive", "A false positive is a predicted event that does not match a ground-truth event."),
            ("false negative", "A false negative is a ground-truth event missed by the model."),
            ("NMS 1D", "NMS keeps high-score intervals and suppresses overlapping lower-score intervals."),
            ("YOLO 1D vs 2D", "YOLO 1D predicts temporal intervals rather than rectangular image boxes."),
            ("confidence threshold", "The confidence threshold filters weak predictions before evaluation or visualization."),
        ],
    ),
    (
        "07 Losses Et Entrainement",
        "loss training",
        [
            ("BCEWithLogitsLoss", "BCEWithLogitsLoss is used for binary objectness because it combines sigmoid and BCE stably."),
            ("CrossEntropyLoss", "CrossEntropyLoss trains mutually exclusive foreground class prediction."),
            ("MSE regression", "MSE can train center/width offsets in the simple prototype."),
            ("IoU loss", "IoU loss directly optimizes overlap between predicted and target intervals."),
            ("lambda_box", "`lambda_box` controls how strongly box localization contributes to total loss."),
            ("lambda_obj", "`lambda_obj` controls the weight of objectness positives."),
            ("lambda_noobj", "`lambda_noobj` controls the weight of background/no-object cells."),
            ("lambda_cls", "`lambda_cls` controls the weight of classification loss."),
            ("positive/negative imbalance", "Most grid cells contain no object, so negative cells can dominate training."),
            ("no-object dominance", "If no-object loss dominates, the model may learn to predict nothing."),
            ("focal loss", "Focal loss downweights easy examples and can help with class or objectness imbalance."),
            ("class weighting", "Class weighting changes loss contribution based on class frequency."),
            ("oversampling vs weighting", "Oversampling changes data exposure, while weighting changes gradient importance."),
            ("warmup", "Warmup starts with a small learning rate to stabilize early training."),
            ("cosine scheduler", "A cosine scheduler gradually decreases learning rate following a cosine curve."),
            ("AdamW", "AdamW is Adam with decoupled weight decay, often improving regularization."),
            ("overfitting", "Overfitting occurs when training performance improves but validation/test performance does not."),
        ],
    ),
    (
        "08 Metriques Detection",
        "metrics",
        [
            ("precision", "Precision is the fraction of predicted events that are correct."),
            ("recall", "Recall is the fraction of ground-truth events that are detected."),
            ("true positive", "A true positive is a prediction matched to a ground-truth event with sufficient IoU and correct class."),
            ("false positive", "A false positive is an unmatched or wrong-class prediction."),
            ("false negative", "A false negative is a ground-truth event with no valid prediction."),
            ("IoU threshold", "The IoU threshold defines how much overlap is required for a prediction to count as correct."),
            ("AP", "Average Precision summarizes the precision-recall curve for one class."),
            ("mAP", "Mean Average Precision averages AP over classes."),
            ("mAP@0.3", "mAP@0.3 is more tolerant of localization error than mAP@0.5 or mAP@0.7."),
            ("mAP@0.5", "mAP@0.5 is a common central detection metric requiring moderate localization quality."),
            ("mAP@0.7", "mAP@0.7 is stricter and emphasizes precise localization."),
            ("mAP mean", "mAP mean averages across multiple IoU thresholds for a broader quality view."),
            ("prediction matching", "Predictions are sorted by score and greedily matched to unused ground-truth events."),
            ("confidence threshold effect", "Increasing confidence threshold usually raises precision but lowers recall."),
            ("NMS threshold effect", "A low NMS threshold may remove valid nearby events; a high threshold may keep duplicates."),
            ("per-class analysis", "Per-class metrics reveal whether one particle size, such as `2um`, is much harder."),
            ("Delta center", "`Delta center` measures localization error of predicted event center."),
            ("Delta width", "`Delta width` measures error in predicted event duration."),
        ],
    ),
    (
        "09 Backbones Benchmark",
        "backbone",
        [
            ("FCN1D", "FCN1D is a simple fully convolutional baseline with low architectural complexity."),
            ("ResNet1D", "ResNet1D uses residual blocks to train deeper temporal feature extractors."),
            ("TCN", "TCN uses dilated temporal convolutions to capture long context efficiently."),
            ("causal TCN", "A causal TCN can support streaming because it does not use future samples."),
            ("InceptionTime", "InceptionTime uses parallel kernels to capture multiple temporal scales."),
            ("PatchTST", "PatchTST tokenizes time-series patches and models them with transformer-style attention."),
            ("Swin1D", "Swin1D uses local shifted-window attention in a hierarchical 1D transformer."),
            ("ConvNeXt1D", "ConvNeXt1D modernizes convolutional blocks using design ideas from transformers."),
            ("U-Net 1D", "U-Net 1D is an encoder-decoder with skip connections for dense segmentation."),
            ("MS-TCN", "MS-TCN refines temporal segmentation through multiple stages of dilated convolutions."),
            ("benchmark purpose", "Benchmarking backbones tests whether complexity improves accuracy enough to justify cost."),
            ("inductive bias", "Each backbone encodes a different assumption about useful temporal structure."),
            ("parameter budget", "Parameter count matters for memory, latency, and edge deployment feasibility."),
        ],
    ),
    (
        "10 Swin1D Transformers",
        "swin transformer",
        [
            ("self-attention", "Self-attention lets each token combine information from other tokens according to learned relevance."),
            ("multi-head attention", "Multi-head attention learns several attention patterns in parallel."),
            ("quadratic complexity", "Global attention is expensive because attention scores scale with token count squared."),
            ("local window attention", "Local window attention reduces cost by restricting attention to fixed-size neighborhoods."),
            ("shifted windows", "Shifted windows let information cross window boundaries across alternating layers."),
            ("relative position bias", "Relative position bias tells attention how far apart two tokens are within a window."),
            ("patch embedding", "Patch embedding converts chunks of the signal into token representations."),
            ("patch merging", "Patch merging downsamples the token sequence and increases channel dimension."),
            ("hierarchical transformer", "A hierarchical transformer builds multi-resolution features like a CNN pyramid."),
            ("LayerNorm", "LayerNorm stabilizes transformer activations along the channel dimension."),
            ("MLP block", "The MLP block applies per-token nonlinear channel mixing after attention."),
            ("residual branch", "Residual branches preserve gradient flow and combine old and new features."),
            ("DropPath", "DropPath randomly drops residual branches during training for regularization."),
            ("LayerScale", "LayerScale learns small residual scaling factors that stabilize deep transformers."),
            ("Swin scalability", "Swin is more scalable than global attention because each token attends locally."),
        ],
    ),
    (
        "11 Tetes Detection Avancees",
        "heads",
        [
            ("YOLO anchor-free head", "The anchor-free YOLO head predicts objectness, class logits, center offset, and width directly."),
            ("FCOS head", "FCOS predicts class, box distances, and centerness without anchors."),
            ("DETR head", "DETR uses a fixed set of learned queries and set prediction."),
            ("anchor-based vs anchor-free", "Anchor-based methods rely on predefined widths; anchor-free methods predict geometry from locations."),
            ("single-scale head", "A single-scale head predicts from one feature resolution, usually the deepest map."),
            ("multi-scale head", "A multi-scale head predicts from several resolutions to handle different event sizes."),
            ("FPN 1D", "FPN combines high-level semantics and higher temporal resolution across feature levels."),
            ("centerness", "Centerness downweights low-quality FCOS predictions far from event centers."),
            ("set prediction", "Set prediction treats detections as an unordered set rather than dense grid outputs."),
            ("Hungarian matching", "Hungarian matching assigns predictions to targets one-to-one using a global cost."),
            ("DETR no NMS", "DETR does not need NMS because one-to-one matching trains queries to avoid duplicates."),
            ("queries", "Queries are learned slots that each predict a potential object/event."),
            ("position encoding", "Position encoding gives transformer-based heads information about temporal location."),
            ("head choice", "The head choice affects matching, loss design, NMS, and small-event behavior."),
        ],
    ),
    (
        "12 Segmentation",
        "segmentation",
        [
            ("dense segmentation", "Dense segmentation predicts a class for every sample in the signal."),
            ("background class", "The background class marks samples that do not belong to a particle event."),
            ("temporal mask", "A temporal mask is a per-sample label sequence."),
            ("mIoU", "mIoU averages intersection-over-union across segmentation classes."),
            ("Dice score", "Dice score measures overlap and is often sensitive to small regions."),
            ("pixel accuracy", "Pixel accuracy is the fraction of correctly labeled samples."),
            ("Boundary F1", "Boundary F1 evaluates how accurately predicted segment boundaries match true boundaries."),
            ("mask to intervals", "Mask-to-interval conversion turns contiguous foreground regions into detection-style intervals."),
            ("native segmentation metric", "Native segmentation metrics judge per-sample labeling quality."),
            ("common mAP metric", "mAP allows detection and segmentation models to be compared on interval outputs."),
            ("segmentation advantage", "Segmentation can capture fine boundaries when dense labels are reliable."),
            ("segmentation drawback", "Segmentation requires denser labels and can be dominated by background samples."),
            ("U-Net style", "U-Net segmentation combines downsampled context with high-resolution skip features."),
        ],
    ),
    (
        "13 OOD Analysis",
        "ood",
        [
            ("in-distribution", "In-distribution samples are particle signals drawn from the task distribution."),
            ("out-of-distribution", "OOD samples are noise signals that should not trigger confident particle detections."),
            ("noise is not a class", "Noise is not a class because it has no localized particle event to label."),
            ("MSP", "MSP is the maximum softmax probability; higher MSP usually means more confidence and more ID-like."),
            ("Energy score", "Energy score uses `-logsumexp(logits)`; lower energy is usually more ID-like."),
            ("AUROC", "AUROC measures how well a score separates ID from OOD over all thresholds."),
            ("AUPR", "AUPR summarizes precision-recall for ID/OOD separation."),
            ("FPR@95", "FPR@95 reports the false positive rate when true positive rate is fixed at 95%."),
            ("score polarity", "MSP is higher-is-ID, while Energy is lower-is-ID."),
            ("segmentation MSP failure", "MSP can fail for dense segmenters because confident background predictions may appear ID-like."),
            ("post-training OOD", "Post-training OOD evaluates robustness after training without adding noise as a supervised class."),
            ("OOD in loss", "Putting OOD into the loss as a class changes the task and may contaminate particle semantics."),
            ("ODIN", "ODIN is an advanced OOD method using temperature scaling and input perturbations."),
            ("Mahalanobis", "Mahalanobis OOD scores use distance in feature space to class-conditional distributions."),
            ("cosine distance", "Cosine distance compares feature directions and is useful for embedding analysis."),
        ],
    ),
    (
        "14 Experimentation Benchmark",
        "experiment",
        [
            ("seed", "A seed controls randomness so experiments can be reproduced."),
            ("reproducibility", "Reproducibility requires controlled splits, seeds, configs, and saved outputs."),
            ("multi-seed evaluation", "Multi-seed evaluation estimates variability instead of trusting one lucky run."),
            ("best validation checkpoint", "The best validation checkpoint selects the model that generalizes best during training."),
            ("leaderboard", "A leaderboard ranks models using agreed metrics such as mAP@0.5."),
            ("mean/std aggregation", "Mean/std aggregation reports average performance and run-to-run stability."),
            ("compare by backbone", "Backbone comparison isolates the effect of feature extractor architecture."),
            ("compare by decimation", "Decimation comparison studies the tradeoff between speed and information loss."),
            ("latency", "Latency measures inference time and matters for real-time or edge deployment."),
            ("parameter count", "Parameter count approximates model size and capacity."),
            ("memory", "Memory footprint affects whether the model can run on limited hardware."),
            ("INT8 quantization", "INT8 quantization reduces model size and can improve inference speed."),
            ("ONNX export", "ONNX export enables deployment and inference outside the training framework."),
            ("Pareto analysis", "Pareto analysis compares accuracy, latency, and size to identify efficient models."),
            ("JSON logs", "JSON logs preserve metrics and metadata for aggregation and auditability."),
            ("W&B", "W&B can track experiments, metrics, artifacts, and visualizations across runs."),
        ],
    ),
    (
        "15 Points A Defendre",
        "defense",
        [
            ("detection over classification", "Detection is justified because the project needs both class and temporal localization."),
            ("detection over segmentation", "Detection avoids costly dense labels while still capturing event intervals."),
            ("noise as background/OOD", "Noise lacks a localizable particle event, so it is better treated as background and evaluated as OOD."),
            ("empty noise labels", "Empty labels tell YOLO that no foreground object should be predicted."),
            ("train-only augmentation", "Train-only augmentation avoids leakage and keeps validation/test realistic."),
            ("oversampling choice", "Oversampling makes minority classes appear more often and increases apparent diversity through augmentation."),
            ("2um difficulty", "`2um` is harder because weaker events tend to have lower SNR and less reliable localization."),
            ("bandpass importance", "Bandpass filtering suppresses irrelevant components and emphasizes the event frequency range."),
            ("mAP@0.5 centrality", "mAP@0.5 is a standard balance between detection and localization quality."),
            ("multiple IoU thresholds", "mAP@0.3/0.5/0.7 shows whether failures are coarse detection or precise localization problems."),
            ("CNNs vs transformers", "CNNs can outperform transformers on 1D signals when data is limited and local patterns dominate."),
            ("decimation tradeoff", "Decimation improves speed but may remove temporal details needed for precise localization."),
            ("segmentation OOD issue", "Dense background confidence can make segmenter OOD scores misleading."),
            ("edge deployment", "Edge deployment requires considering accuracy, latency, memory, and quantization."),
        ],
    ),
    (
        "16 Priorite Revision",
        "priority",
        [
            ("YOLO 1D first", "YOLO 1D is central because it defines the task output, loss, decoding, and evaluation."),
            ("labels and IoU", "Labels, interval conversion, IoU, NMS, and mAP are the core detection mechanics."),
            ("signal processing second", "Signal processing explains how raw OFI/SMI signals become reliable event labels."),
            ("architecture third", "Architecture explains how Conv1D backbones and heads transform signals into detections."),
            ("dataset fourth", "Dataset knowledge defends background handling, balancing, augmentation, and leakage prevention."),
            ("OOD fifth", "OOD knowledge defends robustness analysis and why noise is evaluated separately."),
            ("benchmark sixth", "Benchmark knowledge supports model comparison and practical tradeoff claims."),
            ("extensions last", "Segmentation, DETR, and FCOS are important extensions but secondary to the main detection pipeline."),
        ],
    ),
    (
        "17 Questions Presentation",
        "oral",
        [
            ("Why not classify the whole signal?", "Because whole-signal classification loses event localization, which is physically and operationally useful."),
            ("Why not create a noise class?", "Because noise has no localizable particle event; treating it as a class would mix background rejection with particle classification."),
            ("How are event bounds generated?", "They are estimated from signal-processing steps such as filtering, envelope extraction, peak detection, and Gaussian fitting."),
            ("How do we know a prediction is correct?", "A prediction is correct if it has the right class and enough IoU overlap with an unmatched ground-truth interval."),
            ("What does mAP@0.5 mean?", "It is mean Average Precision where predictions must overlap ground truth by at least 0.5 IoU."),
            ("Why use YOLO for 1D signals?", "YOLO's dense detection idea adapts naturally from 2D boxes to 1D temporal intervals."),
            ("Anchor-based vs anchor-free?", "Anchor-based predicts offsets from predefined sizes; anchor-free predicts geometry directly."),
            ("What does OOD measure?", "OOD measures whether the model can assign lower confidence or different scores to noise than to particle signals."),
            ("Why can MSP and Energy differ?", "They summarize logits differently and have different score polarity, so they can react differently to confidence patterns."),
            ("Why is 2um difficult?", "Its signal tends to be weaker and lower SNR, making localization and classification harder."),
            ("What is the accuracy-latency tradeoff?", "Larger or more complex models may improve accuracy but cost more inference time and memory."),
            ("Why compare detection and segmentation?", "A common interval metric such as mAP allows different task formulations to be compared fairly."),
            ("Which model for edge deployment?", "Choose a model on the Pareto frontier: good mAP with low latency, small memory, and quantization support."),
            ("What does decimation change?", "Decimation shortens inputs and speeds computation, but can degrade temporal detail and localization precision."),
        ],
    ),
]

MANUAL_REVERSALS = [
    ("01 Vision Generale", "What term describes samples that contain no foreground particle event?", "background"),
    ("01 Vision Generale", "What term describes samples outside the particle-signal distribution?", "OOD"),
    ("01 Vision Generale", "Which task predicts both what is present and where it occurs?", "detection"),
    ("01 Vision Generale", "Which task predicts one label for the whole signal?", "classification"),
    ("01 Vision Generale", "Which task predicts a dense label for every sample?", "segmentation"),
    ("02 Signal Processing", "Which preprocessing step removes a constant baseline from the waveform?", "DC offset removal"),
    ("02 Signal Processing", "Which filter keeps only a chosen frequency interval?", "bandpass filter"),
    ("02 Signal Processing", "Which transform converts a time signal into frequency components?", "FFT"),
    ("02 Signal Processing", "Which transform gives time-localized frequency content?", "STFT"),
    ("02 Signal Processing", "Which representation visualizes frequency power over time?", "spectrogram"),
    ("02 Signal Processing", "Which method estimates the amplitude envelope of an oscillatory burst?", "Hilbert envelope"),
    ("02 Signal Processing", "Which metric describes event strength relative to noise?", "SNR"),
    ("02 Signal Processing", "Which operation reduces signal length by downsampling?", "decimation"),
    ("03 Dataset", "What is the YOLO-style 1D label format used in this project?", "`class center width`"),
    ("03 Dataset", "What does an empty YOLO label file mean?", "background / no foreground event"),
    ("03 Dataset", "Which split should receive data augmentation?", "train split only"),
    ("03 Dataset", "What error happens when validation/test information influences training?", "data leakage"),
    ("03 Dataset", "Which sampling strategy increases minority-class exposure?", "oversampling"),
    ("04 Deep Learning 1D", "What tensor shape convention is used for 1D neural network batches?", "`(batch, channels, length)`"),
    ("04 Deep Learning 1D", "Which layer extracts local temporal patterns along the signal axis?", "Conv1D"),
    ("04 Deep Learning 1D", "Which hyperparameter controls convolution downsampling?", "stride"),
    ("04 Deep Learning 1D", "Which convolution setting increases receptive field without many extra parameters?", "dilation"),
    ("04 Deep Learning 1D", "Which architecture feature adds a block input to its output?", "residual connection"),
    ("04 Deep Learning 1D", "Which pooling operation averages each channel over time?", "Global Average Pooling"),
    ("05 Particle Detector Prototype", "What is the compact YOLO-style detector in the prototype called?", "`MiniYOLO1D`"),
    ("05 Particle Detector Prototype", "What is the prototype Conv1D feature extractor called?", "`TinyBackbone1D`"),
    ("05 Particle Detector Prototype", "Which prototype block uses residual learning?", "`ResBlock1D`"),
    ("05 Particle Detector Prototype", "Which head maps backbone features to raw YOLO-style predictions?", "`DetectionHead1D`"),
    ("05 Particle Detector Prototype", "What does `tx` represent in the prototype output?", "center offset inside a grid cell"),
    ("05 Particle Detector Prototype", "What does `tw` represent in the prototype output?", "log-scale width adjustment"),
    ("06 YOLO 1D", "Which score estimates whether a cell/anchor contains an event?", "objectness"),
    ("06 YOLO 1D", "Which post-processing method suppresses duplicate overlapping detections?", "NMS"),
    ("06 YOLO 1D", "Which overlap metric is used for 1D intervals?", "1D IoU"),
    ("06 YOLO 1D", "Which YOLO variant predicts offsets from predefined widths?", "anchor-based detection"),
    ("06 YOLO 1D", "Which YOLO variant predicts geometry directly from locations?", "anchor-free detection"),
    ("07 Losses Et Entrainement", "Which loss combines sigmoid and binary cross-entropy stably?", "`BCEWithLogitsLoss`"),
    ("07 Losses Et Entrainement", "Which loss is used for mutually exclusive class prediction?", "`CrossEntropyLoss`"),
    ("07 Losses Et Entrainement", "Which loss directly optimizes interval overlap?", "IoU loss"),
    ("07 Losses Et Entrainement", "Which scheduler follows a cosine-shaped learning-rate decay?", "cosine scheduler"),
    ("07 Losses Et Entrainement", "Which optimizer is Adam with decoupled weight decay?", "AdamW"),
    ("08 Metriques Detection", "Which metric is the fraction of predictions that are correct?", "precision"),
    ("08 Metriques Detection", "Which metric is the fraction of ground-truth events detected?", "recall"),
    ("08 Metriques Detection", "What does AP stand for?", "Average Precision"),
    ("08 Metriques Detection", "What does mAP stand for?", "mean Average Precision"),
    ("08 Metriques Detection", "What does mAP@0.5 require?", "IoU of at least 0.5 for a matched prediction"),
    ("08 Metriques Detection", "Which threshold makes mAP stricter: 0.3, 0.5, or 0.7?", "0.7"),
    ("09 Backbones Benchmark", "Which simple fully convolutional backbone is the baseline?", "FCN1D"),
    ("09 Backbones Benchmark", "Which backbone uses residual blocks?", "ResNet1D"),
    ("09 Backbones Benchmark", "Which backbone uses dilated temporal convolutions?", "TCN"),
    ("09 Backbones Benchmark", "Which backbone uses parallel multi-scale kernels?", "InceptionTime"),
    ("09 Backbones Benchmark", "Which backbone uses shifted-window attention?", "Swin1D"),
    ("09 Backbones Benchmark", "Which backbone modernizes CNN blocks with transformer-inspired design choices?", "ConvNeXt1D"),
    ("09 Backbones Benchmark", "Which architecture tokenizes time-series patches for transformer modeling?", "PatchTST"),
    ("10 Swin1D Transformers", "Which mechanism lets tokens mix information based on learned relevance?", "self-attention"),
    ("10 Swin1D Transformers", "Which Swin mechanism lets information cross local window boundaries?", "shifted windows"),
    ("10 Swin1D Transformers", "Which Swin component downsamples the token sequence?", "patch merging"),
    ("10 Swin1D Transformers", "Which Swin component converts signal chunks into tokens?", "patch embedding"),
    ("10 Swin1D Transformers", "Which regularizer randomly drops residual branches?", "DropPath / stochastic depth"),
    ("10 Swin1D Transformers", "Which normalization is standard inside transformer blocks?", "LayerNorm"),
    ("11 Tetes Detection Avancees", "Which detection head uses centerness?", "FCOS"),
    ("11 Tetes Detection Avancees", "Which detection head uses learned queries and set prediction?", "DETR"),
    ("11 Tetes Detection Avancees", "Which matching algorithm assigns DETR predictions one-to-one to targets?", "Hungarian matching"),
    ("11 Tetes Detection Avancees", "Which detection family does not require NMS because of set prediction?", "DETR"),
    ("11 Tetes Detection Avancees", "Which feature structure combines multiple temporal resolutions?", "FPN 1D"),
    ("12 Segmentation", "Which metric averages class-wise segmentation IoU?", "mIoU"),
    ("12 Segmentation", "Which metric measures overlap and is common for segmentation masks?", "Dice score"),
    ("12 Segmentation", "Which metric evaluates boundary alignment?", "Boundary F1"),
    ("12 Segmentation", "Which conversion lets segmentation models be evaluated with detection mAP?", "mask-to-interval conversion"),
    ("12 Segmentation", "Which class represents non-event samples in segmentation?", "background"),
    ("13 OOD Analysis", "What does OOD stand for?", "out-of-distribution"),
    ("13 OOD Analysis", "What does MSP stand for?", "Maximum Softmax Probability"),
    ("13 OOD Analysis", "Which OOD score is based on `-logsumexp(logits)`?", "Energy score"),
    ("13 OOD Analysis", "Which OOD metric measures separation over all thresholds?", "AUROC"),
    ("13 OOD Analysis", "Which OOD metric reports false positive rate at 95% true positive rate?", "FPR@95"),
    ("13 OOD Analysis", "For MSP, does higher score mean more ID or more OOD?", "more ID"),
    ("13 OOD Analysis", "For Energy, does lower score usually mean more ID or more OOD?", "more ID"),
    ("13 OOD Analysis", "Which feature-space OOD method uses class-conditional distance?", "Mahalanobis"),
    ("13 OOD Analysis", "Which embedding distance compares vector directions?", "cosine distance"),
    ("14 Experimentation Benchmark", "Which value controls randomness for reproducible runs?", "seed"),
    ("14 Experimentation Benchmark", "Which evaluation estimates run-to-run variability?", "multi-seed evaluation"),
    ("14 Experimentation Benchmark", "Which artifact saves the best model according to validation performance?", "best validation checkpoint"),
    ("14 Experimentation Benchmark", "Which analysis compares accuracy, latency, and model size?", "Pareto analysis"),
    ("14 Experimentation Benchmark", "Which export format helps deploy models outside PyTorch?", "ONNX"),
    ("14 Experimentation Benchmark", "Which compression technique commonly uses 8-bit integer weights/activations?", "INT8 quantization"),
    ("15 Points A Defendre", "What is the best short justification for detection over classification?", "Detection preserves temporal localization."),
    ("15 Points A Defendre", "What is the best short justification for not using a noise class?", "Noise has no localizable particle event."),
    ("15 Points A Defendre", "What is the best short justification for train-only augmentation?", "It avoids leakage and keeps validation/test realistic."),
    ("15 Points A Defendre", "Why is `2um` harder in one phrase?", "lower SNR"),
    ("15 Points A Defendre", "What is the central tradeoff introduced by decimation?", "speed versus temporal localization detail"),
    ("16 Priorite Revision", "What should be revised first for the defense?", "YOLO 1D and detection mechanics"),
    ("16 Priorite Revision", "What should be revised second?", "signal processing"),
    ("16 Priorite Revision", "What should be revised before OOD?", "dataset construction and model architecture"),
    ("17 Questions Presentation", "What is the concise answer to 'Why use YOLO for 1D signals?'", "YOLO dense detection adapts naturally from 2D boxes to 1D temporal intervals."),
    ("17 Questions Presentation", "What is the concise answer to 'What does OOD measure?'", "Whether noise receives lower ID confidence than particle signals."),
]


CORE_TEMPLATES = [
    ("What is {concept} in this project?", "{answer}"),
    ("Why does {concept} matter for defending the thesis?", "{answer} In the defense, connect it to detection quality, physical interpretability, or robustness."),
    ("Where does {concept} appear in the pipeline?", "{answer} Place it in the data, model, training, evaluation, or deployment stage as appropriate."),
    ("What can go wrong if {concept} is misunderstood?", "The risk is giving a misleading explanation of the model behavior or reporting inflated/incorrect performance. Core idea: {answer}"),
]

ORAL_TEMPLATES = [
    ("Defense question: {concept}", "{answer}"),
    ("Short answer for oral defense: {concept}", "{answer}"),
]


def difficulty(index: int) -> str:
    if index % 4 == 0:
        return "defense"
    if index % 4 == 1:
        return "core"
    if index % 4 == 2:
        return "pipeline"
    return "risk"


def row(deck: str, front: str, back: str, tags: str, diff: str, source: str) -> dict[str, str]:
    return {
        "Deck": deck,
        "Front": front,
        "Back": back,
        "Tags": tags,
        "Difficulty": diff,
        "Source": source,
    }


def build_cards() -> list[dict[str, str]]:
    cards: list[dict[str, str]] = []
    for section_number, (section_name, tag, concepts) in enumerate(SECTIONS, start=1):
        deck = f"{MAIN_DECK}::{section_name}"
        source = f"{SOURCE}#{section_number}"
        templates = ORAL_TEMPLATES if section_name.startswith("17 ") else CORE_TEMPLATES
        for concept_index, (concept, answer) in enumerate(concepts):
            for template_index, (front_t, back_t) in enumerate(templates):
                front = front_t.format(concept=concept)
                back = back_t.format(concept=concept, answer=answer)
                tags = f"p1 thesis {tag} {concept.replace(' ', '_').replace('/', '_')}"
                cards.append(row(deck, front, back, tags, difficulty(template_index), source))

        while sum(1 for c in cards if c["Deck"] == deck) < 25:
            n = sum(1 for c in cards if c["Deck"] == deck) + 1
            concept, answer = concepts[(n - 1) % len(concepts)]
            front = f"Defense drill {n}: explain {concept} in one minute."
            back = f"Start from the project role, then give the key mechanism. Core answer: {answer}"
            tags = f"p1 thesis {tag} oral_drill {concept.replace(' ', '_')}"
            cards.append(row(deck, front, back, tags, "defense", source))
    return cards


def add_manual_reversals(cards: list[dict[str, str]]) -> list[dict[str, str]]:
    """Append curated reverse-direction cards that still work as Basic notes."""
    section_to_tag = {section_name: tag for section_name, tag, _ in SECTIONS}
    section_to_num = {section_name: i for i, (section_name, _, _) in enumerate(SECTIONS, start=1)}
    out = list(cards)
    for section_name, front, back in MANUAL_REVERSALS:
        deck = f"{MAIN_DECK}::{section_name}"
        tag = section_to_tag[section_name]
        source = f"{SOURCE}#{section_to_num[section_name]}"
        out.append(row(
            deck,
            front,
            back,
            f"p1 thesis {tag} manual_reverse",
            "reverse",
            source,
        ))
    return out


def write_csv(path: Path, cards: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Deck", "Front", "Back", "Tags", "Difficulty", "Source"])
        writer.writeheader()
        writer.writerows(cards)


def main() -> None:
    cards = build_cards()
    cards_with_reversals = add_manual_reversals(cards)
    write_csv(OUT, cards)
    write_csv(OUT_WITH_REVERSALS, cards_with_reversals)

    counts = {}
    for card in cards_with_reversals:
        counts[card["Deck"]] = counts.get(card["Deck"], 0) + 1
    print(f"Wrote {len(cards)} cards to {OUT}")
    print(f"Wrote {len(cards_with_reversals)} cards to {OUT_WITH_REVERSALS}")
    for deck, count in counts.items():
        print(f"{count:3d}  {deck}")
    too_small = {deck: count for deck, count in counts.items() if count < 25}
    if too_small:
        raise SystemExit(f"Subdecks below 25 cards: {too_small}")


if __name__ == "__main__":
    main()
