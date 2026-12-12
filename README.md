# Integrating Segmentation and Vision-Language Model for Automated and Interpretable Building Damage Assessment

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![GitHub Stars](https://img.shields.io/github/stars/WangYong921/BDAChat?style=social)](https://github.com/WangYong921/BDAChat)

This repository contains the official implementation of the paper: **"Integrating segmentation and vision-language model for automated and interpretable building damage assessment from satellite imagery"**.

**This work** is a novel three-stage framework that integrates instance segmentation with a temporal vision-language model (VLM) for automated, object-level, and interpretable assessment of structural assets from satellite imagery.

## 😮 Highlights

*   **Three-Stage Framework:** Synergizes high-precision segmentation, spatiotemporal data pairing, and VLM-based reasoning.
*   **Modified SAM:** A Multi-LoRA fine-tuned Segment Anything Model (SAM) adapted for high-performance building and road extraction in remote sensing imagery.
*   **Interpretable Reasoning:** Unlike black-box models, **BDAChat** (based on Video-LLaVA) provides damage classification, disaster recognition, and *causal explanations* in natural language.
*   **SOTA Performance:** Achieves state-of-the-art results on the xBD dataset (MF1 0.763) and demonstrates robust generalization on the unseen event.

## 🏗️ Framework Overview

The proposed framework consists of three main stages:
1.  **Segmentation:** Building and road extraction using **Modified SAM** with Multi-LoRA.
2.  **Alignment:** Spatial grouping and temporal sorting of building instances.
3.  **Assessment:** Multi-task visual question answering using **BDAChat**.

![Framework](assets/framework_diagram.jpg)

[Run the verified tools](#tested-workflows) · [Original paper version](https://github.com/WangYong921/BDAChat/tree/v1.0-paper)

## 💾 Model Weights & Dataset Access

We provide the **OLBDA** dataset and pre-trained weights for both **Modified SAM** and **BDAChat** via Baidu Netdisk.

### 📚 Dataset
**OLBDA (Object-Level Building Damage Assessment)**
*   The first bitemporal image dataset for object-level building damage assessment based on remote sensing imagery, integrating multi-hazard generalization.
*   🔗 **Download:** [Baidu Netdisk](https://pan.baidu.com/s/1e6nw7auDnT81GB-u0ezwWQ?pwd=sbqm) (Extraction code: `sbqm`)

### 🤖 Model Weights
| Model | Description | Download Link |
| :--- | :--- | :--- |
| **Modified SAM** | Multi-LoRA fine-tuned SAM for high-precision segmentation | [Baidu Netdisk](https://pan.baidu.com/s/1Y795X0yZsI2mMzLneFQq5A?pwd=7qk7) (Code: `7qk7`) |
| **BDAChat-7B** | Fine-tuned Video-LLaVA for object-level damage assessment | [Baidu Netdisk](https://pan.baidu.com/s/1m1lHnq1a6hlqPYPBPuuMFg?pwd=qedm) (Code: `qedm`) |

## Tested workflows

[Paper snapshot](https://github.com/WangYong921/BDAChat/tree/v1.0-paper) · [Full pipeline under review](https://github.com/WangYong921/BDAChat/pull/4)

This update covers paired image tiling, Modified SAM training and prediction, and offline checks of archived results. Run the commands from the repository root. The full 7B pipeline and case mapping are still under review. The [historical commands](https://github.com/WangYong921/BDAChat/blob/v1.0-paper/README.md) describe the original setup. Keep data and checkpoints outside the repository.

### 1. Check the offline tools

Create a clean Python 3.10 environment and run

```bash
python -m pip install -r requirements-cpu.txt
python tests/test_offline.py
```

The tests use synthetic images and predictions. They check edge tiles, input pairing, scoring denominators, missing references and the Table 2 summary row.

### 2. Tile aligned pre-event and post-event images

```bash
python blocks_generation.py --pre pre.jpg --post post.jpg --size 1024 --out outputs/tiles
```

Use a new or empty destination. Register the images geographically before running this step. The script checks their dimensions, retains smaller edge tiles and records each bounding box in `tiles.json`. Block numbers run down each column before moving to the next one.

### 3. Run Modified SAM

Use a separate Python 3.10 environment. The SAM requirements specify the tested PyTorch and torchvision versions. Use matching wheels for your device.

```bash
python -m pip install -r requirements-sam.txt
python Modified_SAM/test_build.py --weights /models/building/b_adapter_sam_multi_lora32_sp24_60.th \
  --val_img_dir outputs/tiles --viz_dir outputs/buildings
python Modified_SAM/test_road.py --weights /models/road/b_adapter_sam_multi_lora32_60.th \
  --val_img_dir outputs/tiles --viz_dir outputs/roads
```

Replace the example paths with your full trained state dictionaries. The loader checks all parameter keys and derives the input size from the checkpoint. The tested building and road Multi-LoRA models use 1024 and 768 pixels respectively. Predictions are resized to the original tile dimensions. Building inference reads pre-event tiles. Road inference reads post-event tiles or DeepGlobe `*_sat.jpg` images. Add `--val_gt_dir` for optional mask scores. Use separate output folders for each run. One historical road Adapter checkpoint has a different decoder and remains unsupported.

For training, supply the original SAM ViT-B initialization and the intended training split. Building data require matching `images/*_pre_disaster.png` and `masks/*_pre_disaster.png` files. For roads, put `*_sat.jpg` and `*_mask.png` pairs or matching JPG and PNG stems in one folder.

```bash
python Modified_SAM/train_sam_adapter_build.py --name b_adapter_sam_multi_lora32_sp24 \
  --data_dir /data/building --SAM_pretrained_path /models/sam_vit_b_01ec64.pth
python Modified_SAM/train_sam_adapter_road.py --name b_adapter_sam_multi_lora \
  --data_dir /data/road --SAM_pretrained_path /models/sam_vit_b_01ec64.pth
```

The current decoders return sigmoid probabilities. The default objective combines binary cross-entropy on those probabilities with Dice loss. The optional `--legacy_logits` switch reproduces an archived loss implementation that passed the same outputs to BCEWithLogitsLoss. The loss used for the published checkpoints is unconfirmed. Both Multi-LoRA training entry points completed a synthetic CPU batch and saved checkpoints. Full training was not repeated.

### 4. Check archived results

These commands use Python's standard library. The paper-specific scripts require the original archive layouts. The repository does not include raw predictions or expert annotations.

```bash
python analysis/check_table2.py /data/original_segmentation_csv
python BDAChat/videollava/eval/olbda_metrics.py predictions.json
python BDAChat/videollava/eval/compare_archives.py /data/original_outputs --out comparison.json
```

- The Table 2 script reads the original grouped CSV columns, checks the final summary row and excludes it from the mean.
- The standalone scorer expects a JSON list with `task`, `response` and `ground_truth` for each labeled record. It groups `question_answering` and `damage_classification` together and scores `disaster_recognition` separately. A missing reference in a labeled task is an error. Case queries and free-form reasoning are counted separately.
- The five-model comparison checks the original filenames, row count and reference order. It reports both the historical keyword score and a score that counts unmatched responses as errors across all 6,000 damage questions. Check the excluded counts when comparing models.

## 📸 Case Studies
*   **Lahaina Wildfire, Hawaii**
![alt text](assets/Case1.jpg)
*   **Hurricane Ian, Florida**
![alt text](assets/Case2.jpg)

## 👍 Acknowledgement

This work heavily relies on the contributions of the following excellent open-source projects and datasets:

*   **Dataset:**
    *   **xBD Dataset:** For dataset construction. [[Link](https://xview2.org/)]
*   **Foundation Models & Frameworks:**
    *   **Segment Anything (SAM):** For high-precision instance segmentation in Stage 1. [[GitHub](https://github.com/facebookresearch/segment-anything)]
    *   **Video-LLaVA:** Serving as the base architecture for the temporal VLM, BDAChat. [[Link](https://github.com/PKU-YuanGroup/Video-LLaVA)]
    *   **TEOChat:** For inspiration on handling temporal visual sequences in VLM context. [[GitHub](https://github.com/ermongroup/TEOChat)]

## ✏️ Citation
If you find our work useful in your research, please consider citing: Wang, Y., Cui, J., Zhai, C., et al. (2026). Integrating segmentation and vision-language model for automated and interpretable building damage assessment from satellite imagery. Advanced Engineering Informatics, 71, 104320.

```Bibtex
@article{wang2025BDAChat,
  title={Integrating segmentation and vision-language model for automated and interpretable building damage assessment from satellite imagery},
  author={Wang, Yong and Cui, Jiawei and Zhai, Changhai and Tao, Xigui and Li, Yuhao},
  journal={Advanced Engineering Informatics},
  volume={71},
  pages={104320},
  doi={10.1016/j.aei.2026.104320},
  year={2026}
}
```
## 📜 License
See the [project license](LICENSE) and [upstream notices](notices). Data and model weights have separate terms.
