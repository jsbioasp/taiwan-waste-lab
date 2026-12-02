# Path A: dataset comparison and normalization

*Last updated 2026-12-02. Proposed approaches, not results: every experiment below is still to run.*

## Starting point

These are proposed training approaches for Path A, starting from the prep settings below. None has been tested by a training run yet, so every claim below about `IMGSZ` and `RESIZE_LONG_SIDE` is still untested by an actual result.

| Setting | Value | Reason |
| --- | --- | --- |
| `MODEL` | `yolo26n.pt` | Small YOLO, as the prep asks; the newest Ultralytics family |
| `IMGSZ` | 1280 | Litter is tiny; 640 loses most of it |
| `RESIZE_LONG_SIDE` | 2048 | Images stored at this size to speed up loading; labels unaffected |
| `BATCH` | 8 | Fits a T4 at 1280 px |
| `EPOCHS` / `PATIENCE` | 150 / 25 | Upper limit; stop when validation mAP stops improving |
| Split | 70 / 15 / 15 by capture batch | Keep images of the same place out of two splits |

## Claims to probe

Three of the nine claims hold up against the data so far; the rest wait on a GPU run or a closer look at the images.

| Claim | Where it comes from | Evidence so far | Status | How to test |
| --- | --- | --- | --- | --- |
| 640 px loses most of the litter | `IMGSZ` setting | At 640, 69% of boxes are under 16 px and 21% under 8 px | Verified | Done (Measured facts) |
| 1280 px is enough for UAVVaste | The choice of 1280 | At 1280, 21% of boxes are still under 16 px and 4% under 8 px | Hypothesis | Train 640 vs 1280 on the same split; compare recall by box size |
| Resizing to 2048 leaves the labels intact | Label conversion | YOLO labels are fractions of the image width and height, so a uniform resize keeps them | Verified | Draw the converted labels on a few images and check them by eye |
| Storing at 2048 speeds up loading | `RESIZE_LONG_SIDE` setting | 3840×2160 to 2048×1152 is 3.5× fewer pixels; load time never measured | Hypothesis | Time an epoch from 2048 vs original files, Drive vs session disk |
| A median box is about N px in a 3840×2160 frame | Assumed frame size | Only 384 of 772 images are 3840×2160; 338 are 3668×1628 | Partly verified | Use each image's own size (Measured facts does) |
| Batch 8 fits a T4 at 1280 px | `BATCH` setting | Not measured yet | Unverified | One short GPU run; watch `GPU_mem` |
| Each capture batch is one flight at one place | Split design | Not checked; all GoPro shots share one group, and `s01`–`s05` may be one site | Unverified | Look at sample images per batch; check the UAVVaste paper |
| The official split mixes batches across train, val and test | Split design | Checked here: 16 of 17 batches appear in more than one official split | Verified | Done |
| Default `scale=0.5` augmentation shrinks tiny boxes further | Our hypothesis | At the 0.5× end, a 25 px box becomes about 12 px | Hypothesis | Train with `scale` 0.5 vs 0.2; compare small-box recall |

## Measured facts

UAVVaste litter is tiny: the median box covers 0.072% of the frame, about 72 px across in the original image (10th percentile 32 px, 90th 139 px).

![At 640 px, 69% of litter boxes are under 16 px; at 1280 px, 21%](img/path-a-small-boxes-by-input-size.png)

<sub>Computed from UAVVaste annotations/annotations.json on GitHub · 3,718 boxes · box size = √(width × height), scaled by each image's own long side</sub>

Image sizes vary: 384 images are 3840×2160, 338 are 3668×1628, 38 are 4000×3000 and 12 are other sizes.

## IMGSZ = 1280

1280 is a sound choice but a midpoint: it cuts the share of litter boxes under 16 px from 69% (at 640) to 21%, for roughly 4× the compute.

- **Why 16 px matters:** YOLO26's finest detection grid has one cell per 8×8 pixels (the Detect head reads layers at strides 8, 16 and 32). A box under 8 px sits inside one cell; under about 16 px, the model has very little to recognise.
- **Cost:** 1280 has 4× the pixels of 640, so expect about 4× the time and memory per epoch. T4 speed is not yet measured.
- **Wasted input on wide frames:** 338 images are 3668×1628. At 1280 they are only 568 px tall, so 56% of the 1280×1280 input is padding. Mosaic augmentation fills some of it.
- **Augmentation:** Ultralytics' default `scale=0.5` zooms training images by 0.5–1.5×, so a 25 px box can shrink to about 12 px while training. That's a hypothesis to test, not a known effect.
- **Train and predict must match:** predict at `IMGSZ` too, the same size you trained at.

## RESIZE\_LONG\_SIDE = 2048

2048 is a storage and speed choice that quietly caps the detail any later experiment can use: a median box at most 39 px, against 72 px in the originals.

- **What it buys:** the originals are 4K-class JPEGs, 3 GB for 772 images. At 2048 the pixel count drops about 3.5×, which matters because training reads images straight from a free 15 GB Google Drive.
- **Headroom:** 2048 is above 1280, so trying `IMGSZ` 1600 or 1920 later still works.
- **What it rules out:** tiling the full-resolution image into crops, the main remedy for tiny objects (the YOLO + SAHI option in the [Path A model menu](PATHS.md#models-to-choose-from-path-a)), needs the originals. If they live only on a session disk, which is wiped each session, tiling means downloading 3 GB again.
- **Quality:** each image is resized twice, 4K to 2048 (saved as JPEG at quality 92), then 2048 to 1280 at load. A small loss, but not zero for objects a few pixels wide.
- **Labels:** unaffected, because YOLO labels are fractions of the image size.

## Comparison with COCO and HAIDA

At YOLO's default 640 px input, the median UAVVaste box is 12 px, a fifth of the 59 px median in COCO, the dataset YOLO's pretrained weights learned from. Even at 1280, UAVVaste (25 px) is smaller than COCO at 640, and about where HAIDA sits at 640 (23 px).

![At 640 px, the median UAVVaste box is 12 px against COCO's 59 px](img/path-a-box-sizes-vs-coco.png)

<sub>Computed from COCO val2017 instances\_val2017.json (36,335 non-crowd boxes), HAIDA label files (8,037 boxes) and UAVVaste annotations.json (3,718 boxes) · box size = √(width × height), scaled by input size ÷ image long side</sub>

- **Large objects barely exist here:** at 640, 34% of COCO boxes reach 96 px or more (COCO's large-object size), against 7.5% of HAIDA boxes and 0.1% of UAVVaste boxes.
- **HAIDA may not need 1280:** at 640, a quarter of HAIDA boxes are under 16 px, close to UAVVaste at 1280 (21%).
- **COCO's own size bands are stricter:** COCO measures size by object mask area, about 59% of the box area here. By mask area, 42% of val2017 objects count as small, against 31% by box area.

## Ideas to test: tiling, upscaling, matched degradation

Tiling at full resolution (idea 1) closes most of the size gap on its own. At native resolution, UAVVaste and HAIDA boxes are 72 and 74 px, slightly larger than COCO's 59 px at 640, so upscaling (idea 2) and pixelation matching (idea 3) become mostly unnecessary.

| Idea | What it changes | Median box at the model | Cost vs a 1280 whole-image pass | Main risk | Verdict |
| --- | --- | --- | --- | --- | --- |
| 1. Tile, don't downsize | Cut each original into 640 px tiles with 20% overlap; train and predict per tile; merge predictions across tiles | UAVVaste 72 px, HAIDA 74 px | About 7× per epoch with every tile; about 2.6× keeping the litter tiles plus as many empty ones | Boxes cut by tile edges; less context per tile; needs the originals, not the 2048 px copies | Test first |
| 2. Upscale to COCO or TACO object sizes | Resize images so boxes match the pretraining data | Matching COCO's 59 px needs about 0.8× native, a slight downscale | Whole UAVVaste frames at native scale mean a 3840 px input, 9× the 1280 input: too big for a T4 at batch 8 | Interpolation adds no new detail | Covered by idea 1; for HAIDA, simply try `IMGSZ` 1920, its native size |
| 3. Super-resolution, or degrade COCO/TACO to match | Super-resolution invents detail when upscaling; degrading makes clean training data look like upscaled litter | Same as the scale chosen | Super-resolution adds a model at training and at deployment; degrading is a cheap augmentation | Super-resolution can invent or erase tiny litter; re-pretraining on degraded COCO is out of reach | Only needed if you upscale; prefer blur, JPEG and scale augmentation on the litter data |

**Tiling in numbers (640 px tiles, 20% overlap):** UAVVaste becomes 21,534 tiles (27.9 per image), of which 18.9% contain litter, and 2.4% of boxes don't fit whole in any tile. HAIDA becomes 14,135 tiles (8.3 per frame), 35% with litter, but 8.7% of boxes don't fit, because its large garbage piles outgrow a 640 tile. HAIDA's frames are only 1920×1080, so a whole-frame pass at 1920 may beat tiling there.

**TACO as a middle step:** its 1,500 phone photos of litter have a native median box of 171 px, but at 640 the median is 32 px, between HAIDA (23 px) and COCO (59 px). Fine-tuning COCO weights on TACO before HAIDA would add litter classes at sizes close to HAIDA's. Its repo is MIT-licensed; the research notes give the data as CC BY 4.0, not checked here.

- [ ] **Tiled vs whole image on UAVVaste:** 640 px tiles at native resolution vs `IMGSZ` 1280, same grouped split, recall by box size. Keep a box cut by a tile edge only if most of it is inside the tile.
- [ ] **HAIDA at native size:** `IMGSZ` 1920 vs 640, no tiling.
- [ ] **TACO middle step:** COCO weights, then TACO, then HAIDA, against COCO weights straight to HAIDA.
- [ ] **Degradation augmentation:** raise Ultralytics' blur probability (1% by default) and add JPEG compression; compare on held-out flights.

## Tiling analysis: grid vs box-anchored tiles

Placing tiles from box edges or centres removes the cut for the box each tile is built around, but not for its neighbours, and it only works for training: at prediction time there are no boxes to anchor on, so a grid with enough overlap is still needed.

| Box-anchored 640 px tiles (training) | UAVVaste | HAIDA |
| --- | --- | --- |
| Anchor box too big to fit a tile | 0.2% of boxes | 3.7% of boxes |
| Tile centred on a box cuts at least one neighbour | 18.9% of tiles | 69.3% of tiles |
| Neighbours overlapping a centred tile that get cut | 24.9% | 32.7% |
| Tile shifted to its best position, still cuts a neighbour | 3.4% of tiles | 38.9% of tiles |

Shifting each tile while keeping its anchor box whole (searched in 16 px steps) avoids nearly all cuts for UAVVaste, where litter is small and scattered. HAIDA's litter is dense and includes large garbage piles, so cuts remain in about 4 tiles of 10.

![At 30% overlap, grid tiles cut 1.1% of UAVVaste boxes; HAIDA stays above 5%](img/path-a-grid-overlap-tradeoff.png)

<sub>Computed from UAVVaste annotations.json (3,718 boxes, 772 images) and HAIDA label files (8,037 boxes, 1,187 frames with litter) · 640 px tiles at native resolution</sub>

- **Training:** use box-anchored tiles shifted to the position with the fewest cut neighbours, plus random jitter so litter isn't always centred (at prediction it can sit anywhere in a tile). Keep a cut neighbour only if most of it is inside, otherwise mark it as ignored. Add empty grid tiles as negatives.
- **Prediction:** grid tiles, merging boxes found twice in overlapping tiles. For UAVVaste, 30% overlap cuts 1.1% of boxes at 40 tiles per image.
- **HAIDA:** neither placement handles its large piles at 640. Use 1280 px tiles, or skip tiling and run whole 1920×1080 frames.
- **Note:** HAIDA counts here cover the 1,187 frames with litter; its 523 empty frames add negatives, not cuts.

* [ ] **Anchored vs grid training on UAVVaste:** same number of tiles, both predicted on a 30% overlap grid; compare recall by box size and false alarms.

## Composed tiles: packing litter regions

Composing tiles works for training: cutting each litter region out with a 32 px margin and packing the pieces into 640 px canvases cuts no box and needs 293 canvases for all of UAVVaste, against 21,534 grid tiles. At prediction time the boxes aren't known yet, so a coarse first pass has to find the regions, which is what UFPMP-Det does.

| Composed 640 px canvases (training) | UAVVaste, 32 px margin | UAVVaste, 64 px margin | HAIDA, 32 px margin | HAIDA, 64 px margin |
| --- | --- | --- | --- | --- |
| Litter regions, after merging overlaps | 3,096 | 2,885 | 3,301 | 2,397 |
| Regions too big for a 640 canvas | 15 | 34 | 371 | 466 |
| Share of image pixels kept | 1.7% | 3.0% | 19.7% | 25.8% |
| Canvases needed for the regions that fit | 293 | 594 | 480 | 575 |
| Canvases per image | 0.38 | 0.77 | 0.40 | 0.48 |

For UAVVaste that's 73× fewer canvases than a 20% overlap grid, and about 10× fewer pixels than one 1280 pass per image, while keeping full resolution. HAIDA saves less: its litter covers far more of each frame, and 11% of its regions (371) outgrow a 640 canvas.

**At prediction time:** [UFPMP-Det](https://arxiv.org/abs/2112.10415) (Huang, Chen and Huang, AAAI 2022) runs a coarse detector, merges its regions by clustering, packs them into one mosaic and detects in a single pass, tested on the VisDrone and UAVDT drone datasets. Code: [PuAnysh/UFPMP-Det](https://github.com/PuAnysh/UFPMP-Det) (Apache-2.0, last updated 2022). The catch here: the coarse pass sees a downscaled image, where 21% of UAVVaste boxes are under 16 px at 1280, so it can miss exactly the tiny litter that packing is meant to rescue.

- **No backgrounds:** packed canvases hold almost nothing but litter, so the model never learns what an empty beach or field looks like. Add background patches, especially look-alikes such as stones, leaves and shadows, and mix in ordinary grid tiles.
- **Seams:** pieces joined edge to edge create artificial borders the model may learn. Place pieces with random gaps, flips and positions.
- **Context:** a 32 px margin shows only the litter's immediate surroundings; 64 px roughly doubles the canvases.
- **HAIDA's large clusters:** use 1280 px canvases for the 371 regions that don't fit, or downscale just those.
- **Copy-paste is the same idea, with masks:** UAVVaste has a mask for every box (3,718 of 3,718), so litter can be pasted onto empty backgrounds. Ultralytics has a `copy_paste` option (off by default); check how it handles detection labels before relying on it.

* [ ] **Packed vs grid training on UAVVaste:** packed canvases (32 px margin) plus background patches vs grid tiles, both predicted on a 30% overlap grid.
* [ ] **Two-stage prediction:** a coarse 1280 pass, then candidate regions packed at full resolution, against a 30% overlap grid; compare recall and time.
* [ ] **Copy-paste:** paste UAVVaste litter onto empty backgrounds and compare against the packed canvases.

## Experiments to run

Start with a short GPU run: it prices every other experiment in Kaggle or Colab hours. Then compare input sizes on the same grouped split, scoring by box size, not just overall mAP.

- [ ] **GPU sanity run:** 3 epochs at 1280, batch 8, on a T4. Record peak `GPU_mem` and minutes per epoch. Tests: batch 8 fits; the cost of 1280.
- [ ] **640 vs 1280 (then 1920 if time allows):** same split, seed and epoch budget. Report mAP@0.5, mAP@0.5:0.95 and recall for boxes under 32, 32–64 and over 64 px in the original image. Tests: whether 1280 is enough.
- [ ] **Loading speed:** time one epoch reading images from Drive, from the session disk, and with `cache='ram'`. Tests: whether 2048 storage, or Drive itself, is the bottleneck.
- [ ] **Augmentation scale:** at 1280, `scale` 0.5 vs 0.2. Compare recall on boxes under 32 px. Tests: the shrinking hypothesis.
- [ ] **Full-resolution tiling:** keep the originals, run SAHI tiled inference with the 1280 model, compare small-box recall with plain 1280. Tests: what the 2048 cap costs.
- [ ] **Batch = place:** view six images from each capture batch, and check how the UAVVaste paper describes its capture sessions. Tests: whether the split is truly by place.
- [ ] **HAIDA box sizes:** measure the per-frame distribution at 640 and 1280. Tests: whether 1280 should carry over to Path A.

## Open questions

- **The project PRD:** it sets YOLO26, a checkpoint every epoch and `epoch_0001.pt` naming, but it isn't in the repo. Where is it, and should it override the repo's docs?
- **GPU access:** free Colab GPUs aren't guaranteed. Should Kaggle's weekly allowance be the default for long runs?
- **Drive space:** a checkpoint every epoch plus a copy of each into `checkpoints/` is two files per epoch on a free 15 GB Drive. Is every-epoch saving needed, or is every 10 enough?
- **Keeping the originals:** storing the 3 GB of full-resolution images on Drive would make tiling possible without re-downloading. Is that worth the space?
- **When to move to HAIDA:** UAVVaste is practice for Path A. How many UAVVaste experiments before switching to the real dataset?
- **The coco8 practice run:** coco8 is an 8-image subset of COCO train2017, which the pretrained model already learned from, so a high mAP there shows no learning. Score the model before training as well, so the difference is visible.

## Reproducing these numbers

Every number here comes from [`scripts/aerial_box_stats.py`](../scripts/aerial_box_stats.py) in the repo. It needs only the annotation files, not the images; the download commands are at the top of the script.

| Section | Command |
| --- | --- |
| Measured facts, Comparison with COCO and HAIDA (TACO included) | `python scripts/aerial_box_stats.py sizes` |
| Tiling in numbers, Tiling analysis | `python scripts/aerial_box_stats.py tiling` |
| Composed tiles | `python scripts/aerial_box_stats.py packing` |
| Claims to probe: the official split mixes batches | `python scripts/aerial_box_stats.py split` |
