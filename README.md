<div align="center">

# YOLO ArXiv Daily

[![Daily Papers](https://img.shields.io/badge/📅-每日更新-blue)]()
[![arXiv](https://img.shields.io/badge/arXiv-最新论文-red)](https://arxiv.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](https://www.python.org/)

*自动追踪 YOLO 相关最新论文，提供中英文双语摘要*

</div>

---

## 📑 论文列表

> ### 1. A Hybrid Vision Framework for Autonomous Driving in the FIRA Urban Challenge
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-03 |
> | 👤 作者 | Walter Iran Amador Valenzuela |
>
> **📄 英文摘要：**
> Autonomous driving remains a challenging problem in mobile robotics due to the need for reliable perception, decision making, and control under limited computational resources. This paper presents a lightweight hybrid vision framework for autonomous driving in the FIRA Urban Challenge using the AGILEX LIMO platform. The proposed system combines classical computer vision techniques for lane and obstacle detection with a YOLOv8n\-based traffic sign recognition module. A hierarchical finite state machine architecture coordinates line following, junction handling, traffic sign interpretation, and obstacle avoidance, while a proportional\-derivative controller generates real\-time steering commands. To evaluate the suitability of learning\-based perception for embedded robotic platforms, a comparative study between AprilTag and YOLO\-based traffic sign recognition was conducted. Experimental results demonstrate that although AprilTags provide superior geometric accuracy, the YOLO\-based approach offers greater robustness under partial occlusion, varying illumination conditions, and non\-ideal viewing angles. Operating entirely on onboard CPU resources using only the RGB stream from an RGB\-D camera, the proposed framework achieved an average processing rate of 14.5 FPS while successfully performing autonomous navigation tasks in FIRA\-style environments. The results demonstrate that combining lightweight deep learning with classical vision methods provides an effective solution for embedded autonomous driving applications.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.06035v1)

---

> ### 2. AngleDrone: Benchmarking Full\-Range Viewpoint Robustness in UAV Optical Object Detection
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-01 |
> | 👤 作者 | Xianping Ma |
>
> **📄 英文摘要：**
> Object detection benchmarks for unmanned aerial vehicles \(UAVs\) cover limited viewing angles, making it difficult to assess how detectors perform across viewpoints. We present AngleDrone, a benchmark for optical detection of traffic objects across pitch angles from $0^circ$ to $90^circ$. AngleDrone integrates seven subsets from six public datasets and harmonizes their annotations into eight object categories. It contains 99,271 images and 2,198,848 annotated instances across four viewpoint domains: grazing, low\-oblique, high\-oblique, and near\-nadir. We evaluate thirteen real\-time detectors, including YOLO and RT\-DETR models. Detection performance varies substantially across viewpoint domains, with accuracy increasing toward nadir for cars and decreasing for pedestrians and cyclists. To examine how geometry relates to these patterns, we compute the normalized projected silhouette area \(NPSA\) of representative 3D models for the three categories. NPSA measures the orthographic silhouette area at a given view relative to the largest silhouette area of the same model over the sampled views. The resulting profiles follow the overall direction of the corresponding detection trends. AngleDrone provides a protocol for evaluating detector performance across the full pitch\-angle range and examining how viewpoint sensitivity varies by category.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.01321v1)

---

> ### 3. StealthDrift: Stealthy Physical Mislocation Attack against Vision\-based Autonomous Driving Systems
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-11-30 |
> | 👤 作者 | Jiarui Li |
>
> **📄 英文摘要：**
> Spatiotemporal consistency defenses aim to detect physical adversarial attacks on vision\-based autonomous driving systems using reconstructed object components, triangulated scene geometry, or ego\-vehicle kinematics. These defenses report high detection rates, but each calibrates its alarm threshold on benign driving data, implicitly assuming that an attack will cause an abrupt change in the perceived scene.   We present StealthDrift, an attack that uses dynamic adversarial patches to gradually shift an object's detected location. Its optimization limits both the magnitude and rate of the target shift and accounts for the defenses' alarm criteria. We evaluate StealthDrift against four defenses across YOLO\-based and bird's\-eye\-view perception systems. Average attack success rates are 73.2% on nuScenes, 89.8% in closed\-loop CARLA\-Apollo simulation, and 70% in physical driving experiments involving two vehicles. The closed\-loop trials show that object mislocalization can lead to unsafe control actions.   Our analysis shows that detection continuity and bounding\-box stability are important for sustained evasion. However, controlled directional drift transfers less readily across the tested models than object hiding does. Guided by these observations, we develop a prototype defense that uses model diversification to disrupt cross\-model transfer and monitors the resulting temporal inconsistencies to detect and mitigate the attack. The prototype detects 100% of attacks at a 3% false\-positive rate in the evaluated setting. These results extend the study of adversarial attacks on object detection to stealthy drift and identify a way to mitigate it.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.00358v1)

---

> ### 4. Borrowing Shapes Across Instruments: Synthetic Training Images for Solar Filament Instance Segmentation
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-11-28 |
> | 👤 作者 | Ikjoo Oh |
>
> **📄 英文摘要：**
> Solar filament masks from different instruments encode useful shape information, but image contrast and annotation conventions vary. We study two ways to construct training images for full\-disk GONG H\-alpha instance segmentation. The first transfers annotated GONG filament cutouts and their masks onto a GONG background. The second transfers filament outlines from CHASE and renders their contrast using attenuation profiles measured from GONG training observations. In early YOLO experiments, internal validation panoptic quality \(PQ\) was 0.39 with real GONG images alone and 0.43 with GONG copy\-paste. We evaluated subsequent configurations on 91 GONG development frames with 101 annotator\-image groups and 708 reference instances. At identical decoding settings, a ConvNeXt\-Tiny U\-Net trained with CHASE\-shape composites obtained 0.431117 PQ compared with 0.429419 for GONG copy\-paste. It produced 6.65% fewer false positives and 3.04% more false negatives, with nearly unchanged mean IoU among matched masks. Selecting a separate decoding threshold gave 0.431339 PQ. In a separate experiment, continuing both branches of a GONG ensemble on CHASE observations alone reduced GONG PQ from 0.471930 to 0.106709 under the original fusion rules. The full YOLO \+ U\-Net pipeline trained with real GONG images and both synthetic sources achieved 0.4819 PQ compared with 0.4719 for the original ensemble on the same 91 frames. Differences in sampling, optimization history, decoding, and execution environment limit attribution of the observed gains to synthesis alone.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2611.38633v1)

---

> ### 5. Eye laterality classification from retinal laser Doppler holography images using YOLO
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-11-27 |
> | 👤 作者 | Matthis Guillet |
>
> **📄 英文摘要：**
> Quantitative retinal hemodynamic analysis requires correct anatomical orientation for longitudinal consistency and clinical reporting. Traditionally, laterality \(left vs. right eye\) has been recorded manually by operators, a process prone to human error that can compromise large\-scale data analysis. We present an automated approach for laterality classification using an Ultralytics YOLO11n\-cls convolutional neural network trained on moment\-0 \(M0\) structural images. Our model correctly classified 82 of 84 images \(97.62%\) in a held\-out test set of 42 subjects, supporting automated metadata verification in Doppler holography pipelines. The proposed method enables automatic assignment of eye laterality metadata, reducing reliance on manual entry while providing an independent verification mechanism to detect potential labeling errors.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2611.37475v1)

---

<div align="center">

*由 [YOLO-Arxiv-Daily](https://github.com/WangQvQ/YOLO-Arxiv-Daily) 自动生成*

</div>