# Changes and verification

This is a local review candidate based on the public revision `72abdf4`. Its scripts are maintenance changes, not an archived copy of the exact experiment.

- Restored the two imported SAM utility modules, removed unused experiment copies and archive headers, and repaired syntax in the model and evaluation entry points.
- The active SAM decoders end in a sigmoid. The default objective uses the local probability-based BCE convention plus Dice with a small stabilizer. The server backup uses BCEWithLogitsLoss on the same outputs. Pass `--legacy_logits` to select that archived loss. The historical checkpoint's actual training objective is unconfirmed.
- Building and road predictors use full checkpoints. For the two local Multi-LoRA copies the actual input sizes are 1024 and 768. Both ran on a real tile on CPU. One historical road **Adapter** comparison checkpoint had an incompatible decoder. It remains unsupported. Do not use partial loading to hide that difference.
- Both Multi-LoRA training entry points completed a single 128-pixel synthetic CPU batch with the ViT-B initialization and saved weights. This is a startup test. It does not evaluate model quality.
- The historical training loader could substitute another sample after an input error. It now reports the failed index. Training uses the explicit image root. Evaluation rejects stale output paths and supports unlabeled case queries.
- The case scripts keep the historical column-first tile order and the original bounding-box padding convention. They carry saved contours through to mapping, require unique IDs, and use the maximum severity when heatmap boxes overlap. These choices may change legacy maps. The heatmap is a qualitative overlay. It is not a calibrated probability.
- Classification metrics use a fixed set of classes and zero for undefined class scores. The historical comparison also reports how many unparsed answers were dropped. The assessment of open-ended causal explanations needs separate review.
- GPU VLM installation, full training, merging, large model generation, complete public download bundles, the original training split and expert case labels have not all been independently verified. Validate these before a replacement release.
