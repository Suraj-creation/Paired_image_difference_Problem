<p align="center">
  <img src="docs/readme/project-art.webp" alt="Stereoscope pinpoints a change between two image slides" width="220">
</p>

<h1 align="center">Paired Image Difference Understanding</h1>

<p align="center"><strong>Describe what changed between two images with localization and evidence that can be reviewed.</strong></p>

An alignment-aware computer vision research project. It estimates whether a pair is comparable, localizes a change in both source images, and checks proposed claims against visual or textual evidence. The pipeline keeps a classical baseline available when optional specialist stages fail.

## Follow a comparison

The [pipeline](idu/pipeline.py) orchestrates validation, alignment, classical differences, OCR, optional visual specialists, and claim verification. Start with the [real evaluation notebook](notebooks/Fine_Grained_Image_Difference_Real_Evaluation.ipynb) or [upgrade evaluation](notebooks/Fine_Grained_Image_Difference_Upgrade_Evaluation.ipynb).

## Understand the benchmarks

[The independent research workspace](fine_grained_difference_research/README.md) documents constructed diagnostics, metrics, and repeatable manifest-based runs. Its diagnostics help isolate failure modes such as lighting shifts and camera translation. Broader comparative claims still require representative benchmark evidence.

## Author

[Suraj Kumar](https://github.com/Suraj-creation) maintains the image-difference experiments. Pretrained model and dataset credit is retained in the respective research materials.
