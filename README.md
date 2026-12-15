<div align="center">

# YOLO ArXiv Daily

[![Daily Papers](https://img.shields.io/badge/📅-每日更新-blue)]()
[![arXiv](https://img.shields.io/badge/arXiv-最新论文-red)](https://arxiv.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](https://www.python.org/)

*自动追踪 YOLO 相关最新论文，提供中英文双语摘要*

</div>

---

## 📑 论文列表

> ### 1. YOLOEZ: A Graphical Interface for Data Labeling, Training, and Inference with YOLO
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

> ### 2. Milliseconds Matter: Pushing YOLO to the Limit for Real\-time Object Detection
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

> ### 3. Enhancing RT\-DETR Efficiency with Mixture of Experts Approach and Matrix Decomposition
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

> ### 4. From single junctions to networks: margination of rigid particles in blood flow in a low\-cost biomimetic microvascular network\-on\-a\-chip
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-11 |
> | 👤 作者 | Mehdi Abbasi |
>
> **📄 英文摘要：**
> Margination\-\-\-the lateral migration of particles toward vessel walls\-\-\-governs the transport of circulating cells and drug carriers in the microcirculation, yet most microfluidic studies remain limited to single straight channels with rectangular cross section that lack the geometry and the connected topology of real vascular networks. Here, we present a low\-cost biomimetic microfluidic platform with rounded cross\-sections that combines a diverging arteriolar network and a converging venular network with physiological junction spacing. We integrated tunable multispectral illumination with a YOLO\-based deep learning model for automated particle tracking, enabling us to quantify rigid particle margination in red blood cell suspensions across reservoir hematocrits from 5 per cent to 40 per cent. We find that margination develops non\-uniformly across the network: the margination index increases monotonically along successive arteriolar bifurcations but drops at each venular confluence, where streamline mixing resets the cell\-free layer. Velocity analysis reveals that near\-wall and centreline particle speeds respond differently to hematocrit depending on local branch geometry, with the velocity ratio Vc/Vw decreasing from 4 to 1.5 as hematocrit rises. Optimal margination occurs at an intermediate hematocrit of approximately 20 per cent, reflecting a competition between steric expulsion from the red blood cell core and viscous damping at high cell concentrations. These results demonstrate that network topology modulates margination in ways that single\-channel models cannot capture, with implications for the design of particulate drug carriers and the interpretation of cell transport in vivo.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.18283v1)

---

> ### 5. SCOUT: A Robot\-Aware Deployment Framework for Open\-Vocabulary Detection on Resource\-Constrained Mobile Robots
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-11 |
> | 👤 作者 | Abdul Basit |
>
> **📄 英文摘要：**
> Open\-vocabulary detectors \(OVDs\) promise language\-specified object search on mobile robots, but benchmark accuracy alone does not determine whether a model can close the perception\-navigation loop on embedded hardware. We present SCOUT, a robot\-aware deployment framework and evaluation protocol that couples three gates into a deploy/reject decision: open\-vocabulary benchmark performance, embedded runtime/resource feasibility, and closed\-loop robot behavior. The embedded gate measures the physical consequences of perception through detector rate, latency tails, resource use, and perception gap, the distance traveled between semantic updates. SCOUT is instantiated on an AgileX LIMO object\-search stack combining RGB\-D perception, target localization, exploration, and recovery behaviors. Across benchmarks, Unity indoor simulation, Jetson Orin Nano profiling, and 40 real\-robot trials on the AgileX Simulation Table over four object classes, we find that transformer compression that preserves benchmark performance does not imply deployability: OWLv2/OWL\-style FP32 and 10\-layer FP16 variants run at 0.32\-0.39 Hz on the robot, producing 0.52\-0.63 m perception gaps at 0.2 m/s. By contrast, YOLO\-World\-S FP16 reaches 6.67 Hz with 136.9 ms p95 latency and a 3.0 cm perception gap, making it the only evaluated configuration that satisfies the robot\-derived physical deployment gate \(5 Hz/200 ms\). The real\-robot trials separate semantic deployability from navigation robustness: for the configuration that passes SCOUT's gate, residual failures are dominated by collision, immobilization, and timeout events rather than semantic false\-goal selection. These results show that OVD deployment for mobile robots is a robot\-level co\-design problem: model selection must account for perception gap, latency tails, resource envelopes, and downstream navigation failures rather than benchmark accuracy alone.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.18078v1)

---

<div align="center">

*由 [YOLO-Arxiv-Daily](https://github.com/WangQvQ/YOLO-Arxiv-Daily) 自动生成*

</div>