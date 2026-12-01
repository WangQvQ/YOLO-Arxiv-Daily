<div align="center">

# YOLO ArXiv Daily

[![Daily Papers](https://img.shields.io/badge/📅-每日更新-blue)]()
[![arXiv](https://img.shields.io/badge/arXiv-最新论文-red)](https://arxiv.org/)
[![Python](https://img.shields.io/badge/Python-3.10+-green)](https://www.python.org/)

*自动追踪 YOLO 相关最新论文，提供中英文双语摘要*

</div>

---

## 📑 论文列表

> ### 1. Borrowing Shapes Across Instruments: Synthetic Training Images for Solar Filament Instance Segmentation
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

> ### 2. Eye laterality classification from retinal laser Doppler holography images using YOLO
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

> ### 3. A Paired RGB\-Thermal Benchmark and the MaxSPD\-YOLO Detector for Small Road\-User Detection
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-11-26 |
> | 👤 作者 | Muhammad Rizwan |
>
> **📄 英文摘要：**
> Detecting distant pedestrians, cyclists, and cars remains challenging for lightweight detectors, as these objects often occupy only a few pixels in driving images. This study investigates whether architectural changes that improve small\-object detection can benefit both RGB and thermal modalities. We construct a paired benchmark from FLIR ADAS v1.3, annotating 52,857 objects in RGB images across 9,598 paired frames with shared data splits. Using this benchmark, we evaluate eleven YOLO configurations in both modalities with three training seeds each \(66 runs\). The configuration selected on validation, MaxSPD\-YOLO11n, combines higher\-resolution \(P2\-P4\) detection heads, space\-to\-depth downsampling, and a MaxViT block. Compared with YOLO11n, it improves test AP50:95 from 37.9% to 40.3% in RGB and from 28.2% to 29.9% in thermal. Small\-object AP also increases from 31.5% to 36.0% in RGB and from 21.0% to 22.8% in thermal. The model has 43% fewer parameters but requires more computation and has a higher forward\-pass latency \(13.8 vs. 6.4 GFLOPs; 1.68 vs. 0.92 ms\). Ablation results suggest that the P2\-P4 detection layout accounts for much of the small\-object improvement.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2611.38072v1)

---

> ### 4. QRNet: QR\-Specific Representation Learning for Direct Image\-Based Quishing Detection
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-11-26 |
> | 👤 作者 | John Harb |
>
> **📄 英文摘要：**
> QR codes are widely used for payments, authentication, advertising and information sharing, yet their visual form hides destination links and makes phishing attacks difficult to recognize. This study presents QRNet, a novel image\-based deep learning architecture for detecting QR code phishing attacks or quishing, without decoding the embedded URL. QRNet was trained and evaluated on 1,005,738 QR images resized to \($224 times 224$\) pixels. QRNet achieved, on the test set, 90.53% accuracy, 93.23% precision, 89.98% recall, a 91.58% F1\-score, a 90.37% macro\-F1 score and a 96.81% ROC\-AUC. QRNet numerically and statistically outperformed all twelve evaluated machine learning and deep learning baselines, including XGBoost, LightGBM, ResNet50, DenseNet121, EfficientNetB0 and a YOLO\-based classifier. Its improvement over the strongest baseline was also highly significant according to DeLong test \($p = 5.36 times 10^\{\-47\}$\) and McNemar test \($p = 3.66 times 10^\{\-30\}$\). Robustness was evaluated under 27 distorted conditions involving blur, noise, JPEG compression, brightness and contrast changes, resizing, downscaling and occlusion, where QRNet remained stable under most distortions. Structural transfer experiments achieved macro\-F1 scores of 97.56% for mask pattern detection and 97.62% for QR version detection, indicating that the learned representation captures meaningful QR specific structural information and can support tasks beyond phishing detection. For explainability analysis, QRNet decisions were examined using Grad\-CAM, occlusion sensitivity, Integrated Gradients, LIME, local SHAP and global SHAP. Finally, QRNet was evaluated on an independent external dataset, showing strong zero\-shot performance and further improvement after supervised fine\-tuning, highlighting its ability to generalize and to adapt to unseen QR code images.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2611.38069v1)

---

> ### 5. Ask to Land: Learning a Mask\-Conditioned Open\-Vocabulary Landing Policy via Differentiable Physics
>
> | 属性 | 内容 |
> |:---:|:---|
> | 📅 发布日期 | 2026-11-25 |
> | 👤 作者 | Fangyu Sun |
>
> **📄 英文摘要：**
> Existing drone landing systems, whether model\-based or learning\-based, typically rely on predefined visual markers \(e.g., ArUco tags\) or are trained for specific platform categories, and often assume structured target motion. Recent open\-vocabulary studies enable text\-prompted target selection, but integrating this capability with learned closed\-loop landing control remains underexplored. To this end, we present textit\{Ask to Land\}, a mask\-conditioned framework that enables a quadrotor to land on various platforms described by a user in natural language, including randomly moving platforms. The core of our approach is the integration of a frozen state\-of\-the\-art open\-vocabulary perception frontend \(YOLO\-World with MobileSAM\) and a control policy learned by differentiable physics. By providing real\-time, task\-agnostic semantic segmentation masks as policy inputs, our framework enables the drone to land on prompt\-selected targets without target\-specific fine\-tuning while continuously tracking dynamic target motion during descent. The frozen frontend processes the prompt, while the policy receives the mask without text embeddings or category labels. To efficiently optimize the control policy, we leverage differentiable physics learning via Backpropagation\-Through\-Time \(BPTT\), and employ a carefully designed reward that enforces visual alignment with the landing target and altitude\-adaptive descent speed, together with stable control. Real\-world deployments validate that our approach achieves landings on diverse user\-specified objects, including static and moving platforms.
>
> 🔗 [阅读论文](http://arxiv.org/abs/2611.34020v1)

---

<div align="center">

*由 [YOLO-Arxiv-Daily](https://github.com/WangQvQ/YOLO-Arxiv-Daily) 自动生成*

</div>