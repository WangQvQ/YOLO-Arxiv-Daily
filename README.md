<div align="center">

# YOLO ArXiv Daily

[![Daily Papers](https://img.shields.io/badge/📅-每日更新-blue)]()
[![arXiv](https://img.shields.io/badge/arXiv-最新论文-red)](https://arxiv.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](https://www.python.org/)

*自动追踪 YOLO 相关最新论文，提供中英文双语摘要*

</div>

---

## 📑 论文列表

> ### 1. RF\-Florence: Unified RF Detection and Physical Grounding with a Foundation Model
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-11-22 |
> | 👤 作者 | Mu Jia |
>
> **📄 英文摘要：**
> Reliable signal detection is essential for spectrum sharing and intelligent sensing in sixth\-generation \(6G\) wireless networks. Wideband radio\-frequency \(RF\) monitoring must locate emissions and identify those satisfying waveform\-family and physical constraints. The latter task, physical grounding, requires query meaning to agree with measurable signal attributes. RF\-Florence unifies three tasks\-\-\-full\-scene detection, physical grounding, and supplied\-region recognition\-\-\-through a shared pretrained foundation model. Calibrated spectrograms connect localization coordinates to time and frequency, while common event targets and explicit predicates align task outputs with requests. On synthetic mixtures with family\-\-attribute combinations withheld from training, structured queries improve mean grounding F1 by 7.66 percentage points over natural language. Under the tested two\-path channel, direct grounding with structured queries exceeds a You Only Look Once \(YOLO\) detector followed by rule\-based filtering by 3.44 points in mean F1. These results show the value of aligning query expressions with the signal families and physical variables that define the requested event set.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2611.29496v1)

---

> ### 2. PruneNAS: Constraint Aware Neural Architecture Search based Pruning
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-11-21 |
> | 👤 作者 | Sudhakar Sah |
>
> **📄 英文摘要：**
> Neural Architecture Search \(NAS\) has achieved state\-of\-the\-art performance across diverse tasks, but its high computational cost remains a major barrier. We introduce PruneNAS, a novel framework that integrates structured pruning into NAS to efficiently explore high\-performing architectures while leveraging pretrained models. Unlike conventional NAS methods that train each candidate from scratch, PruneNAS generates a candidate pool by pruning pretrained networks at multiple granularity levels and formulates the selection as a global optimization problem using training\-free importance metrics. This approach enables rapid evaluation of candidate architectures under strict resource constraints, dramatically reducing search time from hundreds of GPU hours to mere minutes. Experiments on standard benchmarks demonstrate that PruneNAS discovers compact, high\-accuracy architectures that nearly halve the computational cost \(MACs\) of prior methods on ResNet\-50, while also showing strong generalization on object detection tasks with YOLO. Our method bridges structured pruning and NAS, offering a practical solution for resource\-constrained model deployment.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2611.28964v1)

---

> ### 3. Ref\-YOLO\-World: Decoupling Text\-Side Computation for Efficient Referring Expression Comprehension on Edge Devices
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-11-20 |
> | 👤 作者 | Yuki Aoki |
>
> **📄 英文摘要：**
> Many high\-accuracy referring expression comprehension \(REC\) methods produce image\-dependent multimodal representations. These representations must be recomputed for every video frame, even when the referring expression remains unchanged. Fast open\-vocabulary detectors such as YOLO\-World instead pre\-encode text once and reuse it throughout the stream. However, encoding each referring expression as a single embedding prevents explicit token\-level correspondence. We propose Ref\-YOLO\-World, which separates text\-side computation that depends only on the referring expression from image processing and reuses its outputs across frames. Two lightweight modules inject cached per\-token text features into YOLO\-World's detection path. Ref\-YOLO\-World achieves 81.29% Acc@0.5 on RefCOCOg val, the highest among REC models with a decoupled text branch, and consistently outperforms a fine\-tuned YOLO\-World. Precomputation reduces per\-image inference time by 18.5%, yielding 47.0 FPS. A Core ML version runs at 15.73 FPS on an iPhone 15 Pro, demonstrating efficient on\-device REC. Code is available at https://github.com/sakusaku3939/Ref\-YOLO\-World.
>
> **💻 代码链接：** https://github.com/sakusaku3939/Ref-YOLO-World.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2611.27756v1)

---

> ### 4. Generalization of Text Line Segmentation for HTR in Historical Documents
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-11-18 |
> | 👤 作者 | Gayan H. Pathirage |
>
> **📄 英文摘要：**
> In this paper we investigate the generalization capability of state\-of\-the\-art object detection models \(Hi\-SAM, YOLO, and RT\-DETR\) for the automatic segmentation of text lines in historical documents. Generalization is needed because it is not practical for museums and archives to produce large amounts of labeled samples for each new collection. We also evaluate the few\-shot setting by fine\-tuning the networks with only a small number of training samples per target dataset. To this end, we use nine different datasets that differ significantly in visual layout and language. Additionally, we discuss why mean average precision \(mAP\), a classic evaluation metric for object detection, is insufficient for assessing the quality of a text line segmentation model. Depending on the dataset, our CRNN models achieve character error rates \(CER\) ranging from 2.48% to 7.07% per page for the segmented text lines. This is sufficient for reading comprehension and simple text searches. Finally, we quantify the resource and time requirements of training and inference in different use case settings. This forms the basis for more informed decisions about model and hardware choices based on available resources.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2611.24726v1)

---

> ### 5. Enhancing Active Learning Performance with Initial Data Selection Based on Foundation Models
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-11-18 |
> | 👤 作者 | Mohammad Mirzaee |
>
> **📄 英文摘要：**
> In active object detection, selecting the initial labeled pool is essential, especially in complex datasets with expensive labeling and low resource budget. This study presents an active learning framework designed to optimize the initial training cycle of active learning for the object detection task. Our approach diverges from traditional methods by utilizing feature\-based clustering from the YOLO\-World model and refining images based on objectness scores rather than relying on uncertainty sampling in the initial cycle. This approach focuses on finding samples with various features and emphasizes training in areas where the foundation model is most confident. Doing so helps the model better understand different types of objects. For subsequent cycles, we employ a consistency\-based sampling technique to maintain the robustness of the training process. To evaluate our method, we use two complex datasets called Aquarium and NWPU VHR\-10, which are well known for their diverse object sizes and challenging conditions. In the NWPU dataset, our method increases mAP50 by an average of 6.6% in image\-based evaluation. Moreover, the image refinement method shows an improvement of approximately 11% in object\-based evaluation. The results show improvements in model performance and labeling time, demonstrating the advantages of using foundation models in early cycles of active learning. An implementation of the algorithm is available at https://github.com/Mhrshd\-fllh/ALBoost\-FM
>
> **💻 代码链接：** https://github.com/Mhrshd-fllh/ALBoost-FM
>
> 🔗 [阅读论文](http://arxiv.org/abs/2611.24384v1)

---

<div align="center">

*由 [YOLO-Arxiv-Daily](https://github.com/WangQvQ/YOLO-Arxiv-Daily) 自动生成*

</div>