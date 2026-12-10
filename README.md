<div align="center">

# YOLO ArXiv Daily

[![Daily Papers](https://img.shields.io/badge/📅-每日更新-blue)]()
[![arXiv](https://img.shields.io/badge/arXiv-最新论文-red)](https://arxiv.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](https://www.python.org/)

*自动追踪 YOLO 相关最新论文，提供中英文双语摘要*

</div>

---

## 📑 论文列表

> ### 1. UniTabBank: A Large Scale Multi\-Lingual, Multi\-Layout, Multi\-Type, Multi\-Format Dataset for Table Detection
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

> ### 2. Ultralytics Tracker: Online Multi\-Object Tracking with Detector\-Native Appearance and Motion Uncertainty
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

> ### 3. A robust and efficient vehicle velocity estimation pipeline based on short\-term memory with object simplification
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-08 |
> | 👤 作者 | Jiuxuan Tang |
>
> **📄 英文摘要：**
> Neuromorphic computing offers an energy\-efficient route for processing temporal information, and has been applied widely, especially in situations where encoding and decoding temporal information are needed. However, its potential in motion perception is yet to be fully discovered and conventional methods such as optical flow usually require huge computing power and fail under changing illumination, making implementation on edge devices difficult. To solve this bottleneck, we have designed a perception pipeline that includes a YOLO detector, a short\-term memory layer and a Hybrid\-m neural network, whose stages can be trained separately on different datasets. The mechanism and capacity of short\-term memory on motion encoding are tested on a series of Moving\-MNIST\-based datasets, revealing the advantages of short\-term memory in processing temporal and spatial information: the encoder classifies motion direction with 99.75% accuracy, and removing the short\-term memory collapses it \(11x\). Further, we confirm that this pipeline produces robust results in regressing the radial and tangential velocity of vehicles under illumination shifts and sensor noise in driving scenes: radial MAE degrades by 70\-119% where optical flow degrades by over 400%, and the tangential estimate stays immune; system\-wide, the pipeline reduces energy by 75% and parameters by 47% relative to the optical\-flow baseline.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.13143v1)

---

> ### 4. From Words to Rows: Prompt\-Conditioned Real\-Time Semantic Mapping for Agricultural Robots
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-07 |
> | 👤 作者 | Travimadox Webb |
>
> **📄 英文摘要：**
> Plant\-level agricultural tasks require maps that preserve crop geometry while remaining adaptable to changes in crop type, growth stage, and deployment objective. Conventional semantic mapping systems typically inherit a fixed detector vocabulary, while many open\-vocabulary perception models remain too computationally expensive for continuous onboard use. This paper presents Semantic Agricultural Navigation Agent map \(SANA\-map\), a real\-time open\-vocabulary semantic mapping system that constructs a multichannel bird's\-eye\-view \(BEV\) map from RGB\-D observations, robot pose, and user\-specified semantic categories. Open\-vocabulary instance masks are fused with depth, back\-projected into a semantic point cloud, voxelised, and collapsed into a metric BEV representation. We evaluate SANA\-map on a controlled 20\-plant indoor test bed and at Greendale Berry Farm in Klapmuts, South Africa. Onboard benchmarking shows that YOLOE reaches 30.3 fps, while proxy prompts recover a usable crop signal when direct crop prompts fail. The complete pipeline operates at 13.7 Hz indoors and 20.9 Hz outdoors; a controlled logging comparison shows that exporting the map every frame reduces throughput to 6.5 Hz, whereas exporting every 30th frame sustains 22.4 Hz. Conditioned on successful row recovery, SANA\-map matches indoor inter\-row spacing with 0.062 m mean absolute error \(12 of 15 runs\) and outdoor within\-bed spacing with 0.134 m mean absolute error \(3 of 5 traverses\) on traversals with coherent pose estimates. Separate drift\-degraded traversals show that odometry error propagates directly into global row distortion. These results demonstrate real\-time, reconfigurable semantic mapping via visually grounded proxy prompting, without farm\- or crop\-specific detector retraining.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.11650v1)

---

> ### 5. Benchmarking Deep Learning and Classical Computer Vision for Mosquito Detection: Accuracy, Localization, and Computational Trade\-offs
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-04 |
> | 👤 作者 | Nouman Javed |
>
> **📄 英文摘要：**
> Accurate mosquito detection supports automated behavioral analysis, but detector rankings depend on the measurement used and available computing resources. We compared 23 approaches for detecting Aedes aegypti in controlled laboratory recordings: four YOLO models, six TorchVision detectors, and 13 classical computer vision methods. Separate recordings provided 7,000 training, 1,500 validation, and 1,500 test images, with 50,000 annotated mosquito instances. Evaluation covered ranked detection without count information, detection at a validation\-selected operating point, and localization with a known count of five mosquitoes per image. Bounding\-box accuracy, centroid localization, and CPU and GPU throughput were compared. YOLOv8n achieved the highest mAP50\-95 \(0.8995\), with AP50 of 0.9899 and GPU throughput of 65.1454 frames per second. Mask R\-CNN was the strongest TorchVision detector \(mAP50\-95 = 0.8778\). Median\-background differencing, Laplacian\-of\-Gaussian detection, and adaptive Gaussian thresholding achieved AP50 values of 0.9884, 0.9866, and 0.9863, respectively, but performed less well at stricter IoU thresholds. Median\-background differencing achieved the highest classical operating\-point F1\-score \(0.9868\), increasing to 0.9903 in the known\-count analysis, and processed 73.0763 frames per second on CPU. Several classical methods achieved mean centroid errors below one pixel for matched detections. Precise bounding\-box geometry accounts for an important part of the advantage of leading deep\-learning models, while classical methods remain useful in controlled imaging when centroid position or CPU throughput is the main requirement. Reporting complementary metrics and separating unknown\-count from known\-count evaluation provides a clearer basis for selecting mosquito detection methods.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.08378v1)

---

<div align="center">

*由 [YOLO-Arxiv-Daily](https://github.com/WangQvQ/YOLO-Arxiv-Daily) 自动生成*

</div>