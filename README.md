<div align="center">

# YOLO ArXiv Daily

[![Daily Papers](https://img.shields.io/badge/📅-每日更新-blue)]()
[![arXiv](https://img.shields.io/badge/arXiv-最新论文-red)](https://arxiv.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](https://www.python.org/)

*自动追踪 YOLO 相关最新论文，提供中英文双语摘要*

</div>

---

## 📑 论文列表

> ### 1. CarboSAMY: An automated deep\-learning workflow for characterizing carbonaceous particles in transmission electron microscopy images
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-22 |
> | 👤 作者 | Ethan T. Xiong |
>
> **📄 英文摘要：**
> Transmission electron microscopy \(TEM\) images provide direct information on nanoparticle morphology, but quantitative analysis remains labor\-intensive, with image segmentation being particularly challenging for heterogeneous particles and complex grid backgrounds. Carbonaceous particles, displaying complex morphologies, often with low contrast on carbon substrates, are especially challenging. Recent advances in machine learning have opened new opportunities for automated image processing. Here, we present CarboSAMY, two\-stage deep\-learning technique combining You Only Look Once \(YOLO\) with the Segment Anything Model for Microscopy \($μ$SAM\) to address these challenges in TEM image analysis. YOLO identifies particle\-containing regions of interest and classifies objects \(e.g., tar balls and aggregates\), after which CarboSAM, a $μ$SAM model fine\-tuned for nanoparticle aggregates, generates binary segmentation masks. CarboSAMY is implemented at two levels, namely CarboSAMY\-agg and CarboSAMY\-pp. CarboSAMY\-agg segments the images at the aggregate level with a mean intersection\-over\-union \(IoU\) score of ~93% on carbon film grids and ~89% on lacey carbon grids. CarboSAMY\-pp segments individual primary particles with a mean bias of 11% in primary particle diameter relative to manual measurements, compared to 40% and 57% for the CHT and SAGE, respectively. The novel 2\-stages workflow appears to be adaptable to other nanoparticle systems with complex morphologies, such as welding fumes and metal oxide nanoparticles, with modest additional training data.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.37530v1)

---

> ### 2. How Stable Are the Baselines? A Reproducibility and Generalization Audit of YOLO Detectors on SCB\-Dataset3\-S
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-21 |
> | 👤 作者 | Tryfon Sivenas |
>
> **📄 英文摘要：**
> Automatic detection of student behaviour with YOLO\-family detectors is an active strand of multimodal learning analytics, in which new models are usually reported to outperform a baseline by 2 to 5 points after a single training run. This study examines how reliable the baselines, and the behaviour counts derived from them, are on SCB\-Dataset3\-S. Six YOLO models were each trained with five seeds, on the split distributed with the dataset and on a recording\-level split \(60 runs\). On the distributed split, a model varied by up to 1.75 mAP50 points across seeds, and the ranking of the nano models changed between seeds. Judging by file names, all validation images come from recordings that also appear in training. On separate recordings, mAP50 fell by 7.7 to 8.6 points in all six models. Of 25 published baselines, 23 were below our weakest run on the distributed split and 24 above our best run on the recording\-level split. Behaviour counts were unstable: two runs of the same model disagreed on the number of raised hands in about one third of the images, and the instability persisted at all four confidence thresholds examined. We propose a reporting protocol for classroom behaviour detection studies.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.35898v1)

---

> ### 3. DriveCache: On\-Board Compute Caching for Scalable Vehicular Edge Computing Networks
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-21 |
> | 👤 作者 | Suvarthi Sarkar |
>
> **📄 英文摘要：**
> The growing demand for autonomous vehicles \(AVs\) has led to a surge in real\-time sensor data. This demands high computational power for safe navigation. Vehicular edge computing \(VEC\) enables AVs to offload such computational tasks to roadside base stations \(BSs\), but frequent redundant processing of similar scenes unnecessarily increases latency, energy use, and limits scalability. This paper proposes textit\{DriveCache\}, a compute caching\-enabled framework that performs on\-board computational reuse in AVs. Unlike traditional methods of compute caching, where caching occurs only at the BS, textit\{DriveCache\} introduces a lightweight profile\-based similarity\-matching module on the vehicle. Each AV pre\-downloads video data and the corresponding perception outputs for to\-be\-travelled routes if not cached. During travel, the AV compares real\-time frames with pre\-downloaded frames indexed by location and direction. Similar frames reuse pre\-downloaded results, while dissimilar ones are sent to the BS for YOLO\-based object detection and depth estimation. This approach reduces redundant offloading, is computationally efficient, requires minimal on\-board processing resources, and lowers average latency and energy consumption. It also improves BS scalability by reducing the request load from AVs, making it a practical, low\-overhead, and easily deployable enhancement to existing VEC systems. Based on our experiments on a real\-world testbed, textit\{DriveCache\} reduces overall mean latency by 66.26\-78.22% and increases the scalability of BS bandwidth and processing by 3.94\-6.75 times compared to vanilla VEC without AV\-side caching and pre\-processing across diverse road and traffic scenarios.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.34149v1)

---

> ### 4. Locating the Root Apex and Root\-Filling End on Periapical Radiographs:Heatmap Regression Vs YOLO Baseline
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-20 |
> | 👤 作者 | Muhammad Mustafa Shaha |
>
> **📄 英文摘要：**
> The distance from the end of a root canal filling to the radiographic apex is the main radiographic criterion of endodontic technical quality, yet published deep\-learning tools mostly output a quality class rather than the two endpoints. We treat this as multi\-instance landmark localisation \(root apex and filling end for every root in a periapical radiograph\) and ask whether heatmap regression or a YOLO detector is the better representation, as a methods comparison without clinical validation. On 261 public radiographs of undocumented origin we compare a bottom\-up heatmap network with nine pseudo\-box YOLO configurations and a keypoint\-pose model, using 5x5\-fold cross\-validation grouped by tooth, validation\-selected operating points and bootstrap confidence intervals. The median apex\-to\-filling distance is 21.6 px, so only strict matching radii bear on measurement. At those radii a heatmap advantage over the best detector, YOLOv8n, is not established: F1 66.9% vs. 64.5% at 8 px \(difference 2.4, 95% CI 0.5 to 4.3; p = 0.19 after adjustment for 18 tests\) and 49.1% vs. 48.7% at 4 px. At the loose, pre\-specified 20 px radius the heatmap network leads \(81.4% vs. 76.9%; difference 4.5, CI 2.8 to 6.3\), in all five repeats and when each source set is held out. Pose regression is clearly worse at strict radii; a learned pairing head and a larger encoder do not help. The filling end is located far more reliably than the apex \(mean error 2.7 vs. 7.0 px\), which cannot simply be inferred from it \(F1 42\-46%\); root recovery falls from 75% of pairs below 10 px to 38% at 40 px or more. On 1233 external radiographs \(RCT\-PEARL\), F1 at 20 px fell to 73.7% \(heatmap\) and 70.6% \(YOLOv8n\), and under\-filling screening reached only 20\-30% sensitivity. No clinical utility is established: the data lack documented provenance, pixel spacing, a second annotator and patient identifiers.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.33550v1)

---

> ### 5. DRDF\-Det: A Mixture\-of\-Experts Architecture for Aerial Object Detection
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

<div align="center">

*由 [YOLO-Arxiv-Daily](https://github.com/WangQvQ/YOLO-Arxiv-Daily) 自动生成*

</div>