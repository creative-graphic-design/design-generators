# PixelVAE Encoder Contract

CanvasVAE describes each image in a Crello document with a PixelVAE embedding. This page is for anyone who creates or reads the embedding file that connects the two models. It states how images are decoded, what the encoder returns, and how rows are matched to images.

The PixelVAE package decodes images and computes embeddings. The CanvasVAE package selects the records, assigns the image IDs, and writes and checks the file. To create the file, follow the Crello part of the [CanvasVAE walkthrough](https://github.com/creative-graphic-design/design-generators/blob/main/models/canvas-vae/REPRODUCING.md).

## Input

Every Crello element has a PNG preview of 256 × 256 pixels.

- Decode it to RGBA with 8 bits per channel. The result must equal TensorFlow's `tf.io.decode_png(image_bytes, channels=4)` for every pixel.
- Do not resize, crop, blend the alpha channel, or normalize. Reject any image with another size.
- Divide the byte values by 255 to get float32 values between 0 and 1.
- Pass a tensor of shape `[batch, 4, 256, 256]`. The original TensorFlow model takes the same values as `[batch, 256, 256, 4]`.

`PixelVAEImageProcessor` does all of this. In the Crello v1 archive, every element PNG is valid and has the right size.

Encode the elements of all types. PixelVAE is trained only on `imageElement`, `maskElement`, and `svgElement`, and CanvasVAE counts the embedding loss only for these types, but the other elements still need a row.

## Output

`PixelVAEEncoder.encode` returns the mean of the latent distribution, without sampling, as float32 values of shape `[batch, 256]`. Row `i` belongs to input image `i`. Do not normalize or round the values.

## Image IDs

An image ID is `crello-v1/{split}/{sha256(image_bytes)}`. The split is `train`, `val`, or `test`, and the SHA-256 covers the exact PNG bytes. Two elements in the same split with identical PNG files share one ID and one row.

## Embedding File

The CanvasVAE package writes three files:

| File                  | Content                                                                                                            |
| --------------------- | ------------------------------------------------------------------------------------------------------------------ |
| `posterior_means.npy` | Little-endian float32 array of shape `[N, 256]`, one row per image ID                                              |
| `manifest.json`       | Row order, a SHA-256 for each row and for the array, and the SHA-256 of the source archive and the encoder weights |
| `manifest.sha256`     | SHA-256 of `manifest.json`                                                                                         |

To find the row order, go through the splits in the order `train`, `val`, `test`. Within a split, sort the documents by `document_id` as UTF-8 bytes, and keep the element order of each document. Each image ID gets a row where it first appears.

Encode the distinct images in this order in batches of 32. TensorFlow can return slightly different values for the same image in batches of different sizes, so a fixed batch size keeps the file repeatable.

The two CanvasVAE scripts that write the file treat the last batch differently:

- [`write_crello_fixture.py`](https://github.com/creative-graphic-design/design-generators/blob/main/models/canvas-vae/scripts/write_crello_fixture.py), used for the comparison with the original code, fills it by repeating the last image and drops the extra rows.
- [`prepare_crello_s5_embeddings.py`](https://github.com/creative-graphic-design/design-generators/blob/main/models/canvas-vae/scripts/prepare_crello_s5_embeddings.py), used for full training, encodes it as a smaller batch.

The files contain no images, but they are derived from Crello. Do not redistribute them.

## Original Code

These files in the [CanvasVAE repository](https://github.com/CyberAgentAILab/canvas-vae/tree/bc1e2072ba3a253f1b099e8b0c604f6051e787da) define the behavior above:

- [`generate_crello_image.py`](https://github.com/CyberAgentAILab/canvas-vae/blob/bc1e2072ba3a253f1b099e8b0c604f6051e787da/src/preprocess/preprocess/transforms/generate_crello_image.py) selects the training images.
- [`generate_crello_document.py`](https://github.com/CyberAgentAILab/canvas-vae/blob/bc1e2072ba3a253f1b099e8b0c604f6051e787da/src/preprocess/preprocess/transforms/generate_crello_document.py) decodes and encodes every element of a document.
- [`model.py`](https://github.com/CyberAgentAILab/canvas-vae/blob/bc1e2072ba3a253f1b099e8b0c604f6051e787da/src/pixel-vae/pixelvae/model.py) scales the input and computes the mean.
- [`train.py`](https://github.com/CyberAgentAILab/canvas-vae/blob/bc1e2072ba3a253f1b099e8b0c604f6051e787da/src/pixel-vae/pixelvae/train.py) exports an encoder that returns only the mean.
