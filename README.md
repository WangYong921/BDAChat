# BDAChat

**Integrating segmentation and vision-language model for automated and interpretable building damage assessment from satellite imagery**

Yong Wang, Jiawei Cui, Changhai Zhai, Xigui Tao and Yuhao Li. *Advanced Engineering Informatics* **71** (2026), 104320. [Article](https://doi.org/10.1016/j.aei.2026.104320) · [Original release](https://github.com/WangYong921/BDAChat/tree/72abdf4a3c38a878feb33657d4039d6593652245)

![Overview](assets/framework_diagram.jpg)

This working copy repairs the public entry points, restores the SAM data loaders and loss, and adds offline checks for the hand-off from paired images to mapped predictions. It retains the pre-existing network definitions. See [review notes](REVIEW.md) for what was exercised and where behavior has changed. The full VLM training and evaluation sequence still needs a compatible GPU environment and a complete dataset.

## Start with an offline test

From this repository's root in a clean Python environment, run

```bash
python -m pip install -r requirements-cpu.txt
python tests/test_offline.py
python smoke_test.py
```

The first test suite checks paired tiling and archived scoring rules. The second tests a synthetic pair with an edge tile, instance crops, query construction, data loading, reordered predictions, rejection of missing or invalid labels, both map renderers and classification metrics. Predictions in this test are simulated.

## Data and weights

[OLBDA](https://pan.baidu.com/s/1e6nw7auDnT81GB-u0ezwWQ?pwd=sbqm) · [Modified SAM](https://pan.baidu.com/s/1Y795X0yZsI2mMzLneFQq5A?pwd=7qk7) · [BDAChat-7B](https://pan.baidu.com/s/1m1lHnq1a6hlqPYPBPuuMFg?pwd=qedm)

The links come from the original release. Check your local files before starting a GPU run. A reachable share page does not guarantee that the archive contains every referenced file. Keep dataset and checkpoint directories outside Git.

```bash
python check_dataset.py /data/train.json --root /data --report train-check.json
python check_dataset.py /data/eval/olbda_qa.json --decode --report test-check.json
```

The checker counts both references and unique paths. A missing file, bad record or decode error returns a failing exit status. Resolve video paths from the specified root. The evaluation root is the directory containing `olbda_qa.json`. Use the intended image crop version for every example.

## Segmentation and case inference

The examples use Bash and Python 3.10. Install the SAM dependencies in a separate environment with `python -m pip install -r requirements-sam.txt`. Use a matched CUDA build for GPU execution. All commands below run from the project root. Pair images must be pixel-aligned before tiling. The scripts use image space and do not perform geographic registration.

```bash
python blocks_generation.py --pre pre.jpg --post post.jpg --size 1024 --out outputs/tiles
python Modified_SAM/test_build.py --weights /models/building/b_adapter_sam_multi_lora32_sp24_60.th \
  --val_img_dir outputs/tiles --viz_dir outputs/buildings
python Modified_SAM/test_road.py --weights /models/road/b_adapter_sam_multi_lora32_60.th \
  --val_img_dir outputs/tiles --viz_dir outputs/roads
python Sgts.py --tiles outputs/tiles --masks outputs/buildings --out outputs/eval --expand 0.8
python check_dataset.py outputs/eval/olbda_qa.json --decode
```

The first command keeps partial edge tiles. Each image pair has the same block number. The building model reads pre-event tiles. The road model reads post-event tiles or DeepGlobe `*_sat.jpg` images. The predictors use the input size in the model's positional embeddings, load full state dictionaries strictly and return masks at native resolution. Supply `--val_gt_dir` for optional per-image mask scores. Ground truth is unnecessary for case prediction. Road masks provide separate context and are not an input to the building classifier.

`Sgts.py` extracts matched crops from each external pre-event contour. It writes `olbda_qa.json` and `instances.json` with stable, block-specific IDs. Unlabeled case queries carry only the user turn. No synthetic reference category is assigned. The crop expansion is per side. Inspect and change it for a new experiment.

### SAM training

The default loss combines binary cross-entropy on sigmoid probabilities with Dice loss. The archived `--legacy_logits` option applies BCEWithLogitsLoss to the same outputs. The loss used for the published checkpoints is unconfirmed. One legacy road Adapter checkpoint is incompatible with the decoder.

Supply the original SAM ViT-B checkpoint and the proper training split. Building data use matching `images/*_pre_disaster.png` and `masks/*_pre_disaster.png` files. Road data use paired `*_sat.jpg` and `*_mask.png` or matching JPG and PNG stems in one directory.

```bash
python Modified_SAM/train_sam_adapter_build.py --name b_adapter_sam_multi_lora32_sp24 \
  --data_dir /data/building --SAM_pretrained_path /models/sam_vit_b_01ec64.pth
python Modified_SAM/train_sam_adapter_road.py --name b_adapter_sam_multi_lora \
  --data_dir /data/road --SAM_pretrained_path /models/sam_vit_b_01ec64.pth
```

### Vision-language model

For the historical GPU stack, use a separate Linux environment. The declared versions are a starting point for the VLM, and have not been tested end to end here. Prepare local Video-LLaVA-7B, LanguageBind image tower and [pretraining projector](https://huggingface.co/LanguageBind/Video-LLaVA-Pretrain-7B/tree/main). Check the model names, cache and CUDA toolchain. Enable offline flags only after all assets have been cached.

```bash
python -m pip install -r requirements.txt
export MODEL_BASE=/models/Video-LLaVA-7B PROJECTOR=/models/mm_projector.bin
export TRAIN_JSON=/data/train.json TRAIN_ROOT=/data OUTPUT_DIR=/models/adapter
bash BDAChat/scripts/train_bdachat.sh
python BDAChat/scripts/merge_lora_weights.py --model-path "$OUTPUT_DIR" \
  --model-base "$MODEL_BASE" --save-model-path /models/BDAChat-7B
```

For inference alone, use the merged checkpoint directly. The wrapper keeps the caller's CUDA device setting. It defaults to 8-bit inference. The output name adds the prompt strategy and chronological flag. Use a new run name to keep separate evaluations.

```bash
CUDA_VISIBLE_DEVICES=0 bash BDAChat/scripts/eval_bdachat.sh olbda_qa \
  /models/BDAChat-7B outputs/eval --out_name case --out_dir outputs/results
PRED=outputs/results/olbda_qa/case_prompt_strategy_interleave_chronological_prefix_True.json
python fine-grained_damagemap.py --tiles outputs/tiles --instances outputs/eval/instances.json \
  --predictions "$PRED" --out outputs/maps
python damage-aware_heatmap.py --tiles outputs/tiles --instances outputs/eval/instances.json \
  --predictions "$PRED" --out outputs/maps
```

Maps require one recognized prediction per saved ID. Review unknown outputs instead of treating them as undamaged. Legacy per-block files may restart their IDs at 1. Do not mix those outputs with newly generated manifests.

## Recheck archived results

For a labeled split use the inference command with the actual test directory. Each row has an ID, task, a two-image `video` list, a user question containing `<video>`, and a reference answer in the second conversation turn. Tasks `question_answering` and `damage_classification` use the four damage labels. A missing or empty reference for a labeled task raises an error. The six disaster classes are scored separately. Case queries and free-form reasoning are unscored.

```bash
python BDAChat/videollava/eval/olbda_metrics.py predictions.json
python BDAChat/videollava/eval/compare_archives.py /data/original_outputs --out comparison.json
python analysis/check_table2.py /data/original_segmentation_csv
```

The first command uses exact normalized categories. The second requires the five original prediction filenames, checks reference alignment, and shows the effect of excluding unmatched keyword responses. The third expects the original mixed raw/summary CSV layout and checks the final summary row before excluding it.

## Credits and scope

The original work uses [xBD](https://xview2.org/), DeepGlobe, [SAM](https://github.com/facebookresearch/segment-anything), SAM_MLoRA, [Video-LLaVA](https://github.com/PKU-YuanGroup/Video-LLaVA) and [TEOChat](https://github.com/ermongroup/TEOChat). See the [project license](LICENSE) and [upstream notices](notices). Check the original terms for datasets, models and third-party components before redistribution. Training data generation notebooks, model files, original scenes, human annotations and closed-source services are outside this source package.

![Lahaina case from the original release](assets/Case1.jpg)
![Hurricane Ian case from the original release](assets/Case2.jpg)
