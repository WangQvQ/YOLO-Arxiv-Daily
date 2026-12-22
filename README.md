<div align="center">

# YOLO ArXiv Daily

[![Daily Papers](https://img.shields.io/badge/📅-每日更新-blue)]()
[![arXiv](https://img.shields.io/badge/arXiv-最新论文-red)](https://arxiv.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](https://www.python.org/)

*自动追踪 YOLO 相关最新论文，提供中英文双语摘要*

</div>

---

## 📑 论文列表

> ### 1. DRDF\-Det: A Mixture\-of\-Experts Architecture for Aerial Object Detection
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-19 |
> | 👤 作者 | Boqian Wen |
>
> **📄 英文摘要：**
> Object scale and density vary across aerial images and within individual scenes, so recognizing different objects requires different amounts of spatial context. Repeated downsampling expands the receptive field but can erase the edges needed to localize small objects precisely. We present DRDFDet, a new mixture\-of\-experts \(MoE\) architecture for small object detection in aerial images. Its experts share a convolutional chain and produce features at different depths. Our detail\-gated routing module \(DG\-MoE\) selects and mixes two experts at each location. At the finest detection level, the same routing weights control the contribution of P2 detail, which fuzzy memberships for local contrast and semantic support modulate at each location. Mixed aggregation preserves shallow features, and a cross\-scale fusion neck combines feature differences measured before and after routing. DRDF\-Det achieves 34.90% and 46.41% mAP50 on the VisDrone and AI\-TOD validation sets, respectively, exceeding the YOLO\-Master\-N baseline by 5.18 and 7.81 percentage points.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.31905v1)

---

> ### 2. Propose, Refine and Merge: A Cascade for Solar Filament Instance Segmentation
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-18 |
> | 👤 作者 | Richmond Azumah |
>
> **📄 英文摘要：**
> Solar filaments are thin, faint structures on full\-disk H$α$ images, and the Solar Filament Segmentation Challenge 2026 scores each one as a separate instance with Panoptic Quality \(PQ\). The labels are noisy: one expert scored against the others reaches only PQ 0.344. We describe how our team moved from semantic baselines \(a U\-Net with Dice 0.631 but public PQ 0.23\) to a cascade that separates the three decisions an instance segmenter must make. A YOLO11 model and a native\-resolution U\-Net propose candidates generously; a ResNet\-34 U\-Net refines each candidate's mask from a 5\-channel crop and predicts that mask's IoU; and a score\-ranked merge keeps the best non\-overlapping set. On a 5\-fold out\-of\-fold evaluation over all 707 training images the cascade reaches PQ 0.460 \(95% CI 0.451\-\-0.468\), against 0.421 for YOLO alone, and it is better on all five folds. An analysis of how the masks are ranked shows that, on YOLO proposals, the gain comes from redrawn masks rather than from the predicted IoU, which matters only for the weaker U\-Net proposals and the final merge. The system placed 132nd of 1,458 teams \(private PQ 0.37, public 0.40\); we discuss why validation overestimates the hidden\-test score. Code, weights and an end\-to\-end notebook are public.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.31520v1)

---

> ### 3. Image segmentation under weak supervision with DNNs: New Augmentation Strategy for Analyzing digitized Historical Documents
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-17 |
> | 👤 作者 | Rubén Martos |
>
> **📄 英文摘要：**
> This paper introduces an Informed Data Augmentation \(IDA\) framework for training deep neural networks under severe annotation constraints in the context of Statistical Codicology. Based on a YOLO instance segmentation architecture, the proposed methodology combines a modular library of object\-aware transformations with a progressive three\-phase data augmentation strategy, incorporating exhaustive augmentation, importance sampling, and entropy\-driven diversification to address both data scarcity and class imbalance. A custom early\-stopping criterion is further introduced to account for the specific requirements of the segmentation task. Experimental analyses investigate training dynamics, the contribution of the successive augmentation phases, and the resulting segmentation performance. Finally, the trained model is applied to a collection of twelve medieval Castilian legal manuscripts to extract quantitative descriptors of document layout, supporting systematic and comparative codicological analysis.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.32396v1)

---

> ### 4. Trail Detection in night sky images on HPC
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-17 |
> | 👤 作者 | Olivier Parisot |
>
> **📄 英文摘要：**
> Smartphone photography has advanced considerably over the years, particularly in low\-light conditions. With improved sensors, advanced noise reduction and night modes, smartphones can now capture detailed widefield astronomical images, from the Moon to deep sky objects. These innovations have transformed them into pocket telescopes, making astrophotography more accessible than ever. In this paper, we describe AstroSmartphoneDataset, a collection of widefield astronomical images acquired since 2021 using recent smartphones. We demonstrate how this dataset enables the training of Deep Learning models for detecting satellite trails. Specifically, we describe the training and evaluation of models based on different architectures \(YOLO, RET\-DETR\), and we highlight the use of High\-Performance Computing \(HPC\) to parallelize computations, particularly for conducting robustness assessments.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.28171v1)

---

> ### 5. QDTer: A quantized distilled ternary decomposition for onboard object detection on Nano\-UAVs
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-16 |
> | 👤 作者 | Phu\-Truong Le |
>
> **📄 英文摘要：**
> Nano unmanned aerial vehicles \(UAVs\) operate in confined spaces shared with humans, but strict size, weight and power limits force perception onto lightweight companion single\-board computers, where even nano YOLO variants strain memory and latency budgets. We propose Quantized Distilled Ternary Decomposition \(QDTer\), a mixed\-precision scheme that compresses most convolutional kernels to ternary precision and leaves a few precision\-sensitive layers, such as pointwise and DFL layers, at full precision. Each eligible kernel is factorized into a single separable pair of ternary factors, one for the kernel width and one for all remaining dimensions, modulated by a per\-output\-channel scaling vector and optimized with a straight\-through estimator. This avoids the matrix inversion and fragile Hessian\-based coefficient estimation of Binary Quadratic Quantization \(BQQ\). A relational feature\-distillation stage transfers the channel\-correlation structure of a frozen full\-precision teacher to mitigate accuracy loss. At deployment, a reconstruction\-free separable engine executes each decomposed layer as two sequential ternary convolutions without materializing dense kernels. On the nano variants of YOLOv8, YOLOv11 and YOLOv12, QDTer reduces serialized model size by up to 49% \(YOLOv8n\) and achieves up to 2.16x the single\-thread CPU throughput, with an explicit trade\-off between accuracy and resource footprint. Deployed end\-to\-end on a custom\-built nano\-UAV with a Raspberry Pi 5, the compressed detectors reduce peak RAM usage and remain deployable on a single CPU core. QDTer thus provides a practical path for low\-bit object detection on resource\-constrained nano\-UAVs while preserving computational headroom for other onboard autonomy functions.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.32390v1)

---

<div align="center">

*由 [YOLO-Arxiv-Daily](https://github.com/WangQvQ/YOLO-Arxiv-Daily) 自动生成*

</div>