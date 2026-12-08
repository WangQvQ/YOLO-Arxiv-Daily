<div align="center">

# YOLO ArXiv Daily

[![Daily Papers](https://img.shields.io/badge/📅-每日更新-blue)]()
[![arXiv](https://img.shields.io/badge/arXiv-最新论文-red)](https://arxiv.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](https://www.python.org/)

*自动追踪 YOLO 相关最新论文，提供中英文双语摘要*

</div>

---

## 📑 论文列表

> ### 1. From Words to Rows: Prompt\-Conditioned Real\-Time Semantic Mapping for Agricultural Robots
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

> ### 2. Benchmarking Deep Learning and Classical Computer Vision for Mosquito Detection: Accuracy, Localization, and Computational Trade\-offs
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

> ### 3. Faster Mask\-Aware Label Assignment for YOLO Instance Segmentation without Changing a Single Bit
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-04 |
> | 👤 作者 | Hao\-Ting Lee |
>
> **📄 英文摘要：**
> Mask\-aware label assignment in Ultralytics YOLO decodes and compares predicted masks, creating large temporaries. We describe a crop\-window method with bit\-identical output to the original on the same hardware and software stack. It preserves the operands, shape and chunking of the logit matrix product. It uses exact counts after thresholding and cropping, restricted to box windows or computed by a dense route when needed. The supported domain requires boolean ground\-truth masks and grids of at most 2^24 pixels. Grid coordinates must be exactly representable in the box data type, and autocasting must be disabled outside CUDA. Other inputs use the original method. Synthetic timings use an RTX 5080 at 640 px and batch 8 with automatic mixed precision. Large calls take 5.6 ms versus 7.8 ms for the current Ultralytics implementation and 12.8 ms for the original. Small calls take 2.0 versus 6.1 and 9.9 ms, respectively. The peak allocation increase for large calls falls from 780 to 553 MiB relative to the current implementation. The equality claim does not extend across machines. GB10 tests find no mismatches in 615 suite runs and 1680 adversarial calls. An earlier chunking scheme failed 33 of 90 cancellation\-prone CUDA tests. Replayed Common Objects in Context \(COCO\) calls from yolo26n\-seg at this setting take 1.88 ms versus 3.42 ms for the current implementation and 5.33 ms for the original. Three\-epoch fine\-tuning matches metrics and checkpoint tensors. A separate upstream implementation on SpaceNet 7 reduces replay time from 7.59 to 3.12 ms, with identical outputs, losses and checkpoints. Every route uses five host synchronizations per call. At 224 px, batch 8 with automatic mixed precision, small calls take 1.175 times as long as the current implementation.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.06804v1)

---

> ### 4. From Dynamic Gating to Static Masks: Learned Channel Pruning for YOLO, Measured from Consumer GPUs to the Edge
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-12-04 |
> | 👤 作者 | Hector Andres Acosta Pozo |
>
> **📄 英文摘要：**
> Detectors on fixed cameras run every channel of a network trained for all scenes. We learn which channels a deployment can drop and measure what removing them buys, from consumer GPUs to embedded Jetson Orin Nano and TX2 devices, on YOLOv6\-N, S and M. One learned logit per channel, initialized from Taylor importance and trained under a gradual budget on the deployed network, gives a static mask that we fold into the re\-parameterized weights and remove exactly with dependency\-graph pruning. On VOC the pruned YOLOv6\-N keeps 62.1 mAP@0.5:0.95 at 12% fewer MACs against 63.5 unpruned, where magnitude pruning to the same MACs reaches 42 and masks from a per\-image gating network 57. With silenced alignment and percentile calibration, quantization\-aware INT8 engines lose 0.8 to 1.4 points against floating point. What the removed channels buy depends on the device. On consumer GPUs a nano detector is launch\-bound at batch 1 and pruning buys no latency. On a Jetson Orin Nano the pruned models are only 1.5\-7% faster in FP16, and in INT8 the nano model must be aligned to 32 channels to tie the unpruned one. On the older, compute\-bound Jetson TX2 the pruned models are up to 13% faster in FP16 and use up to 15% less energy per image. Pruning gives operating points between the released YOLOv6 widths without new pretraining, though below the interpolated line. Dynamic gating, where the work started, is a negative result: the gating network costs 2.6 times YOLOv6\-N and its masks lose 7\-14 points. On the fixed\-camera dataset ROAD\-SEC one static mask removes 24% of the MACs for 1.2 mAP; per\-camera masks remove no more. Code, logs and scripts are released.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2612.06692v1)

---

> ### 5. A Hybrid Vision Framework for Autonomous Driving in the FIRA Urban Challenge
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

<div align="center">

*由 [YOLO-Arxiv-Daily](https://github.com/WangQvQ/YOLO-Arxiv-Daily) 自动生成*

</div>