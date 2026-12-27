# Reproducing Layout FID

This walkthrough converts the RICO25 and PubLayNet evaluators released with LayoutFlow and compares them with the original code. If everything works, the last step passes without skipped tests: the converted evaluators return the same features as the original ones.

Run the steps in the order below, from the repository root. No GPU is needed.

## Prerequisites

Check out the original code of LayoutFlow and LayoutDM. The LayoutFlow repository already contains the weights and statistics to convert; LayoutDM is only used to compare the metric functions.

```bash
git submodule update --init vendor/layout-flow vendor/layout-dm
```

All generated files go under `.cache/layout-fid` and are not committed.

| Step                | Availability and required inputs   | Runtime and extras   | Resources and evidence | Outputs                                             |
| ------------------- | ---------------------------------- | -------------------- | ---------------------- | --------------------------------------------------- |
| Get Assets          | Runnable                           | `uv`                 | CPU                    | Printed list of expected files                      |
| Check Data          | Not applicable: no dataset is used | None                 | None                   | None                                                |
| Generate References | Runnable                           | `uv`                 | CPU                    | `.cache/layout-fid/references/tiny-layout-batch.pt` |
| Convert Checkpoints | Runnable                           | `uv`, `vendor` extra | CPU                    | `.cache/layout-fid/converted/`                      |
| Smoke-Test Loading  | Runnable                           | `uv`                 | CPU                    | Printed feature shapes                              |
| Run Parity Checks   | Runnable                           | `uv`, `vendor` extra | CPU                    | Pytest results                                      |

## Get Assets

This prints the files that the next steps expect. It does not download or check anything.

```bash
bash models/layout-fid/reproduce/get-assets.sh
```

Make sure that these six files are in `vendor/layout-flow/pretrained`:

```text
fid_rico.pth.tar
fid_publaynet.pth.tar
FIDNet_musig_val_rico.pt
FIDNet_musig_test_rico.pt
FIDNet_musig_val_publaynet.pt
FIDNet_musig_test_publaynet.pt
```

The first two are the weights. The others hold the mean and covariance of the features of real layouts. If a file is missing, get it from [JulianGuerreiro/LayoutFlow](https://huggingface.co/JulianGuerreiro/LayoutFlow).

The script also prints locations for LayoutDM and RALF evaluators. These are not converted yet, and you can ignore them here.

## Check Data

Not applicable: the real layouts are already summarized in the released statistics, so no dataset is needed.

## Generate References

This writes a small batch of two made-up layouts for debugging. The checks below do not read it; they run the original code directly.

```bash
bash models/layout-fid/reproduce/generate-references.sh
```

## Convert Checkpoints

This writes `.cache/layout-fid/converted/layout-fid-rico25-layoutflow` and `.cache/layout-fid/converted/layout-fid-publaynet-layoutflow`. Each contains the weights and the statistics for the validation and test splits.

```bash
bash models/layout-fid/reproduce/convert-checkpoints.sh
```

## Smoke-Test Loading

This loads both converted evaluators and extracts the features of one layout.

```bash
bash models/layout-fid/reproduce/smoke-test-loading.sh
```

It should print the feature shape once per evaluator:

```text
(1, 256)
(1, 256)
```

## Run Parity Checks

This runs the package's ordinary tests, then five tests against the original code. Missing original files make the second part fail instead of being skipped.

```bash
bash models/layout-fid/reproduce/run-parity-checks.sh
```

The five tests are:

- Two tests, one per dataset, load the released weights into the original LayoutFlow network and into this package. They compare the features of one small batch, check that the validation statistics are read unchanged, and compare the FID calculation with the `pytorch-fid` library.
- Two tests compare this package's Alignment, Overlap, average IoU and FID calculations with those of LayoutDM. They must be identical.
- One test only confirms that two FID values from earlier LayoutFlow training runs are still recorded in `models/layout-fid/tests/vendor_parity/metadata/s5_rico25.json`. It computes nothing.

## Results and Limitations

The recorded run found no difference in the features for either dataset. The [README](https://github.com/creative-graphic-design/design-generators/blob/main/models/layout-fid/README.md#parity-results) lists the results.

The tests read the original files directly, so the converted folders are only checked by the loading step. The test-split statistics are used in the FID calculation but not compared with the original file. The LayoutDM and RALF evaluators are not covered.
