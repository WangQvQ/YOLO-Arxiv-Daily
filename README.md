<div align="center">

# YOLO ArXiv Daily

[![Daily Papers](https://img.shields.io/badge/📅-每日更新-blue)]()
[![arXiv](https://img.shields.io/badge/arXiv-最新论文-red)](https://arxiv.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](https://www.python.org/)

*自动追踪 YOLO 相关最新论文，提供中英文双语摘要*

</div>

---

## 📑 论文列表

> ### 1. From single junctions to networks: margination of rigid particles in blood flow in a low\-cost biomimetic microvascular network\-on\-a\-chip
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

> ### 2. SCOUT: A Robot\-Aware Deployment Framework for Open\-Vocabulary Detection on Resource\-Constrained Mobile Robots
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

> ### 3. FAU CAAI at FathomNetCLEF 2026: Multi\-Architecture Ensembling with Distribution\-Aware Test\-Time Augmentation
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-11 |
> | 👤 作者 | Dan Zimmerman |
>
> **📄 英文摘要：**
> We describe our entry to the FathomNetCLEF 2026 challenge: object detection in deep\-sea imagery under positive\-unlabeled \(PU\) supervision with a substantial train/test distribution shift. In a 5\-week sprint we identify three positive levers: \(i\) supplementing the 6,463\-image train set with external FathomNet mining \(\+0.153 mAP@\[.5:.95\] over baseline\), \(ii\) adding MBARI VARS\-pretrained YOLO models from FathomNet's HuggingFace hub as zero\-shot ensemble members \(\+0.032 aggregate\), and \(iii\) multi\-scale test\-time augmentation \(TTA\) at the test set's native bimodal resolutions \(\+0.004\). The third lever follows from parsing coco\_url fields: training images come only from Schmidt Ocean Institute and NOAA cruises, while test images are exclusively MBARI VARS framegrabs at 720x486 and 1920x1080. Soft\-NMS ensembling \($σ$=0.7\) over 21 prediction streams scores 0.3035 mAP on the public leaderboard and 0.2964 on the private one, ranking 2nd of 102 teams on both, so our public\-guided choices did not overfit. For transparency, we also report a post\-deadline variant without one member trained on Claude\-API\-relabeled test images; it scores 0.3031 \(\-0.0004\). The rules permit relabeling provided data, but the test/training boundary is ambiguous, so we document both. We also find that a member's standalone proxy F1 is rank\-anti\-correlated with its ensemble contribution \(Spearman $ρ$=\-0.74, p=0.0017\): the highest\-F1 model supplies 0.6% of fused detections and the three lowest\-F1 RT\-DETR variants 65.8%, so pruning by standalone metrics misleads; we frame this as a hypothesis given proxy instability. Finally, we catalog negative results, including fine\-tuning MBARI checkpoints on external plus self\-labeled test data \(\-0.025\) and TTA at non\-native scales \(\-0.0035 to \-0.0038\).
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.17893v1)

---

> ### 4. UniTabBank: A Large Scale Multi\-Lingual, Multi\-Layout, Multi\-Type, Multi\-Format Dataset for Table Detection
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-09 |
> | 👤 作者 | Ajoy Mondal |
>
> **📄 英文摘要：**
> Tables play a key role in conveying structured data across documents. Accurate table detection is crucial for downstream tasks such as structure recognition and information extraction. However, current datasets lack diversity in format, language, and layout, limiting their generalization to real\-world scenarios. This underscores the need for well\-annotated datasets that are multilingual, layout diverse, document agnostic, and format rich.   To address these limitations, we introduce UniTabBank, a large\-scale and diverse table detection dataset designed to reflect realistic use cases. UniTabBank is characterized by five key attributes: \(i\) Multi\-Lingual: supporting 28 languages, including Arabic, English, and Hindi; \(ii\) Multi\-Layout: encompassing both single\-column and multi\-column documents; \(iii\) Multi\-Type: covering a wide range of document genres, such as annual reports, books, newspapers, and magazines; \(iv\) Multi\-Format: comprising scanned documents, photographed pages, and PDFs; and \(v\) Scale and Annotation Quality: consisting of 55,443 document page images with 82,114 accurately annotated table instances, providing both scale and annotation precision.   Additionally, we introduce UniTabDet, a YOLO\-based model for table detection, which outperforms state\-of\-the\-art methods on eight out of nine table detection benchmarks. Cross\-benchmark evaluation highlights the strong generalization capability of UniTabBank compared to existing benchmarks. The dataset and models are publicly available.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.14386v1)

---

> ### 5. Ultralytics Tracker: Online Multi\-Object Tracking with Detector\-Native Appearance and Motion Uncertainty
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-08 |
> | 👤 作者 | Glenn Jocher |
>
> **📄 英文摘要：**
> Ultralytics develops YOLO, its inference runtime, and Ultralytics Tracker as one system. The tracker samples four points per box from detector features, so re\-identification needs no separate encoder or training. It estimates diagonal appearance covariance online, grows it during gaps, and compares returns with track and scene distributions. Finer per\-point descriptors rank known candidates. A damped motion filter propagates box uncertainty. We compare seven presets on five datasets with YOLO26n and YOLO26x and all five sizes on MOT17. Ultralytics Tracker leads IDF1 and HOTA in all six development groups with YOLO26x and in four with YOLO26n. Its YOLO26x MOT17 lead depends on extra low\-confidence candidates. On MOT20, it has the lowest median latency at every size. Code is at https://github.com/ultralytics/ultralytics
>
> **💻 代码链接：** https://github.com/ultralytics/ultralytics
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.14102v1)

---

<div align="center">

*由 [YOLO-Arxiv-Daily](https://github.com/WangQvQ/YOLO-Arxiv-Daily) 自动生成*

</div>