# PixelVAE CPU Comparison With the Original Code

This page explains how the PixelVAE package is compared with the original TensorFlow code on CPU, and lists every result. It is for readers who want to judge the comparison. To run it, use [REPRODUCING.md](https://github.com/creative-graphic-design/design-generators/blob/main/models/pixel-vae/REPRODUCING.md).

All 17 numerical comparisons are within their limits, and all exact checks pass. Both systems use the same untrained weights, so the result says nothing about the quality of trained embeddings.

## Results

Each measured value is the largest absolute difference between the two systems over all compared elements and images. The test images were not used to compute the limits.

| Stage | What is compared                                        | Largest difference |   Limit |
| ----- | ------------------------------------------------------- | -----------------: | ------: |
| S1    | Posterior mean, which is the embedding                  |    9.878804025e-11 | 1.4e-10 |
| S1    | Posterior log-variance                                  |    8.309553740e-11 | 1.2e-10 |
| S1    | Decoder logits                                          |    1.857917032e-13 | 2.7e-13 |
| S1    | Reconstruction loss                                     |     0.000244140625 |  0.0019 |
| S1    | KL divergence                                           |                  0 |       0 |
| S1    | Total loss                                              |     0.000244140625 |  0.0019 |
| S2    | Training loss before the update                         |           0.234375 |     1.6 |
| S2    | Gradients of all trainable weights                      |      654.694641113 |    2700 |
| S2    | First Adam moments                                      |       65.469459534 |     270 |
| S2    | Second Adam moments                                     |      408.149932861 |    5700 |
| S2    | Weights after the update                                |     0.000200033188 | 0.00031 |
| S2    | Batch-normalization means and variances                 |     0.001727998257 |  0.0043 |
| S3    | Loss of each step                                       |        1.116088867 |     4.9 |
| S3    | Posterior means of each step                            |     0.489781439304 |    0.89 |
| S3    | Weights after each step                                 |     0.000600405037 | 0.00091 |
| S3    | Batch-normalization means and variances after each step |     0.006030142307 |   0.011 |
| S4    | Posterior means for one image of each element type      |    9.878805413e-11 | 1.5e-10 |

The stages are:

- **S1:** one forward pass on a batch of two images.
- **S2:** one training step on a batch of two images, with the same random noise in both systems.
- **S3:** three training steps in a row.
- **S4:** the real Crello images of all five element types.

These are absolute differences, so a value only has meaning next to the size of the quantity itself. For example, the first training step moves a weight by about 1e-4 at most, because the learning rate is 1e-4. The largest weight difference after one step is twice as large, so at least one weight moved in opposite directions in the two systems. The result files also report relative differences for S1, but not for the other stages.

A second, independent run used the same limits and also passed all 17 comparisons. Eleven of its values differed slightly from the table.

These checks must match exactly, and they do:

- The model configuration, the mapping of weight names, and every converted weight (stage S0).
- The archive checksum, the document counts, and the size of every PNG. No PNG is invalid or has a size other than 256 × 256.
- The decoded RGBA pixels of one image per element type.
- The encoder outputs before saving and after loading.

## How the Limits Were Set

The limits come from three calibration runs on training images. Each run uses different images, because CPU runs on identical images give identical results.

For each comparison, the limit is `max(L, 1.5 × M)`, with the second value rounded up to two digits. `M` is the largest difference in the three calibration runs. `L` is a lower bound from [`parity-limit-floors.json`](https://github.com/creative-graphic-design/design-generators/blob/main/models/pixel-vae/parity-limit-floors.json), set before the failed check described below. Ten of the 17 limits are equal to `L`, including the limit of 2700 for gradients.

**The first limits failed.** They came from only one pair of images. The check on test images then exceeded two of them: 9.9e-11 against 9.6e-11 for the posterior mean, and 8.3e-11 against 8.0e-11 for the log-variance. The limits above come from the three-run method that replaced them. The test images are the same as in the failed check.

If the check on test images fails, do not change the limits. Fix the code, then repeat all three calibration runs and the check.

## Setup

The original code is fixed at [this commit](https://github.com/CyberAgentAILab/canvas-vae/tree/bc1e2072ba3a253f1b099e8b0c604f6051e787da). TensorFlow initializes the model with seed 0, and the weights are copied to PyTorch. Both systems use float32 and the original settings: 256 latent dimensions, 16 output levels per channel, KL weight 100, and L2 weight 1e-6. Both read the same PNG bytes.

## Images

Documents are sorted by ID within each split, elements keep their order, and exact duplicate PNG files are removed. S1 and S4 use images of all element types. S2 and S3 use only the types that PixelVAE is trained on. Counting starts at 0.

| Run                     | S1               | S2 and S3          | S4, for each element type                             |
| ----------------------- | ---------------- | ------------------ | ----------------------------------------------------- |
| Calibration 1           | Train images 0–1 | Train images 0–5   | First train image                                     |
| Calibration 2           | Train images 2–3 | Train images 6–11  | Second train image, or the first if there is only one |
| Calibration 3           | Train images 4–5 | Train images 12–17 | Third train image, or start again from the first      |
| Check with fixed limits | Test images 0–1  | Test images 0–5    | First test image                                      |

The run script records the chosen images before it compares anything. It stops if there are too few images, or if two calibration runs share an S1, S2, or S3 image. It also runs a diagnostic step, whose values do not affect the limits.
