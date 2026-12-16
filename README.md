<div align="center">

# YOLO ArXiv Daily

[![Daily Papers](https://img.shields.io/badge/📅-每日更新-blue)]()
[![arXiv](https://img.shields.io/badge/arXiv-最新论文-red)](https://arxiv.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](https://www.python.org/)

*自动追踪 YOLO 相关最新论文，提供中英文双语摘要*

</div>

---

## 📑 论文列表

> ### 1. From State Frames to Event Intervals: Anchor\-Free 1D and 2D Heart Sound Localization with Partial\-Span Auditing, Edge Trade\-Offs, and Exploratory Systolic Murmur Probing
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-15 |
> | 👤 作者 | Aolin Zhou |
>
> **📄 英文摘要：**
> Portable stethoscopes in community screening record standalone phonocardiogram \(PCG\) audio without synchronized electrocardiograms. Automated analysis therefore requires direct localization of first and second heart sounds \(S1 and S2\) to separate weak systolic murmurs from valve closures. Frame\-wise segmentation scores discrete time bins independently and loses boundary precision at strict intersection\-over\-union \(IoU >= 0.75\). In addition, partial\-span annotations in clinical archives distort full\-recording evaluation. Here we formulate heart sound localization as single\-stage, anchor\-free continuous interval regression across phase\-aligned log\-Mel spectrograms \(2D\-MelRes\-YOLO\) and raw waveforms \(YOLO\-1D\), paired with an exploratory systolic multiple instance learning probe \(MurmurMIL\). On subject\-disjoint CirCor strict\-union windows, 2D\-MelRes\-YOLO and YOLO\-1D\-Res achieve mAP@0.75 scores of 0.6449 and 0.6322. Both models outperform weighted, unweighted, and boundary\-calibrated 2D segmentation \(p < 0.001\) primarily by regressing geometric interval midpoints instead of skewed envelope peaks. Simulated partial\-span masking on PhysioNet/CinC 2016 confirms that 93.7%\-95.8% of detections in unannotated intervals reflect genuine hidden heartbeats. In zero\-shot cross\-center testing, 2D\-MelRes\-YOLO transfers more reliably across unfamiliar stethoscopes \(mAP@0.75 = 0.6303\). By contrast, native 1D detection reduces multiply\-accumulate operations by 7.91x, speeds single\-core Jetson Orin ARM inference by 5.80x, cuts intrinsic tensor memory by 4.24x, and supports systolic murmur probing at 0.8788 AUC.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.24056v1)

---

> ### 2. Enhancing Trust in Automated Banking: An Explainable Deep Learning Approach to Forged Cheque Signature Verification
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-15 |
> | 👤 作者 | Gopinath Behera |
>
> **📄 英文摘要：**
> Signature verification on cheques is still central to how banks confirm a transaction is legitimate. Despite the rise of digital payments, cheques remain common, especially among corporate and institutional users. Manual verification is slow, depends on the reviewer's judgment, and doesn't hold up when banks process large volumes daily. An automated system that produces consistent, explainable decisions would help. This paper presents a two\-stage framework for cheque signature verification: detection, then verification. The detection stage uses a YOLO\-based object detector trained to locate cheque components \(signature, date, payee, legal amount, courtesy amount\). One risk with this setup is positional bias: the model learns where a field usually appears instead of what it looks like. To prevent that, we trained on ten cheque layouts with fields in different positions, forcing the model to learn each component's visual and semantic features rather than its typical location. Once a signature is detected, we crop it, convert it to RGB, resize it while preserving aspect ratio, and normalise it using ImageNet statistics. A fine\-tuned ResNet50 then classifies it as genuine or forged in a writer\-dependent setup. We also apply XAI methods so decisions come with a visual explanation instead of a black\-box output.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.23970v1)

---

> ### 3. YOLOEZ: A Graphical Interface for Data Labeling, Training, and Inference with YOLO
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-14 |
> | 👤 作者 | Michael Holm |
>
> **📄 英文摘要：**
> YOLOEZ is an open\-source, cross\-platform desktop application that provides a complete, no\-code pipeline for developing and deploying YOLO11 \(You Only Look Once\) computer vision models. The application guides users through three independent workflows, including dataset labeling, model training, and inference. All functionality is exposed through a graphical interface built with PyQt5, eliminating the need for command\-line interaction or Python programming. YOLOEZ supports both bounding\-box object detection and polygon\-based instance segmentation tasks, and is distributed as a standalone executable for Windows and Linux that requires no Python installation.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.22727v1)

---

> ### 4. Milliseconds Matter: Pushing YOLO to the Limit for Real\-time Object Detection
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-13 |
> | 👤 作者 | Çağlayan Can Çakırgöz |
>
> **📄 英文摘要：**
> This study focuses on optimizing object detection networks for real\-time performance in edge devices, specifically targeting the YOLO family \(YOLOv5, YOLOv8, and YOLOv10\). Our experiments were structured into three key stages: pre\-processing, model execution, and post\-processing. Notable improvements include manipulations of resize and activation functions, along with transferring max\-class score and index evaluations from the CPU to the NPU. These optimizations significantly accelerate the object detection process with minimal accuracy trade\-offs, enhancing real\-time performance, and making the system more suitable for low\-latency applications, such as security and intelligent transportation systems.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.20960v1)

---

> ### 5. Enhancing RT\-DETR Efficiency with Mixture of Experts Approach and Matrix Decomposition
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-12 |
> | 👤 作者 | Thanh\-Thien Nguyen |
>
> **📄 英文摘要：**
> In real\-time object detection, convolutional neural networks \(CNNs\) have traditionally dominated the field. Recently, however, RT\-DETR \- a transformer\-based object detection model \- has emerged as a competitor to the CNN\-based YOLO series by tackling limitations introduced by non\-maximum suppression \(NMS\) in YOLO. Despite its strong potential, RT\-DETR requires extensive runtime optimizations, such as conversion to a TensorRT environment, to achieve competitive processing speeds. Additionally, RT\-DETR's scaling approach focuses solely on adjustments within the decoder stage. In this paper, we propose a novel enhancement by integrating Mixture of Experts \(MoE\) and matrix decomposition techniques into RT\-DETR's encoder stage. This enhanced encoder significantly reduces computational complexity while preserving accuracy. Our model achieves a 50% reduction in FLOPs of encoder for a 640x640 input size, with only a minimal 0.4% drop in average precision \(AP\) on the COCO dataset, compared to the original RT\-DETR. The official implementation code of our method is available at https://github.com/quoccuonglqd/RT\-DETR
>
> **💻 代码链接：** https://github.com/quoccuonglqd/RT-DETR
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.20065v1)

---

<div align="center">

*由 [YOLO-Arxiv-Daily](https://github.com/WangQvQ/YOLO-Arxiv-Daily) 自动生成*

</div>