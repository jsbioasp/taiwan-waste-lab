"""Box-size, tiling and packing statistics behind docs/PATH_A_TRAINING.md.

Each subcommand reproduces one part of that doc:

    python scripts/aerial_box_stats.py sizes     # box sizes at each input size (UAVVaste, HAIDA, TACO, COCO)
    python scripts/aerial_box_stats.py tiling    # grid tiles vs box-anchored tiles
    python scripts/aerial_box_stats.py packing   # litter regions packed into 640 px canvases
    python scripts/aerial_box_stats.py split     # does UAVVaste's official split mix capture batches?

Only annotation files are needed, never images. Put them in data/raw/ (git-ignored):

    mkdir -p data/raw/uavvaste data/raw/taco data/raw/coco
    for f in annotations.json train_val_test_distribution_file.json; do
      curl -L -o data/raw/uavvaste/$f https://raw.githubusercontent.com/UAVVaste/UAVVaste/main/annotations/$f
    done
    curl -L -o data/raw/taco/annotations.json https://raw.githubusercontent.com/pedropro/TACO/master/data/annotations.json
    curl -L -o data/raw/coco/annotations_trainval2017.zip \
      http://images.cocodataset.org/annotations/annotations_trainval2017.zip      # about 250 MB
    unzip -j data/raw/coco/annotations_trainval2017.zip annotations/instances_val2017.json -d data/raw/coco

HAIDA's labels go under data/raw/haida/ (see the README's Path A "Get started"). Any dataset
that's missing is skipped, and every path can be changed with a flag (--help).

Box size = sqrt(width * height) in original pixels. YOLO resizes an image so its long side
equals the input size N, so at input N a box becomes size * N / long_side.
"""
import argparse
import collections
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
INPUT_SIZES = (640, 960, 1280, 1600, 1920, 2048)
CDF_THRESHOLDS = (4, 6, 8, 11, 16, 23, 32, 45, 64, 91, 128, 181, 256, 362)
OVERLAPS = (0.0, 0.2, 0.3, 0.5)
MARGINS = (32, 64)
WHOLE_IMAGE_INPUT = 1280  # tiling and packing costs are compared with one pass at this input size
SHIFT_STEP = 16  # px between candidate positions when shifting a box-anchored tile


@dataclass
class Image:
    name: str
    width: float
    height: float
    boxes: np.ndarray  # shape (n, 4): x0, y0, x1, y1 in original pixels

    @property
    def long_side(self):
        return max(self.width, self.height)


# ---------------------------------------------------------------- loading

def load_coco_json(path):
    """COCO-format annotations (UAVVaste, TACO, COCO) -> one Image per image. Crowd boxes are skipped."""
    data = json.loads(Path(path).read_text())
    boxes = collections.defaultdict(list)
    for ann in data["annotations"]:
        x, y, w, h = ann["bbox"]
        if ann.get("iscrowd") or w <= 0 or h <= 0:
            continue
        boxes[ann["image_id"]].append((x, y, x + w, y + h))
    return [Image(im.get("file_name", str(im["id"])), im["width"], im["height"],
                  np.array(boxes[im["id"]], dtype=float).reshape(-1, 4))
            for im in data["images"]]


def load_voc_dir(root):
    """Pascal VOC XML labels (HAIDA) -> one Image per labelled frame, frames with no litter included."""
    images = []
    for path in sorted(Path(root).rglob("*.xml")):
        if path.name.startswith("."):  # skip macOS ._ files
            continue
        tree = ET.parse(path).getroot()
        width = float(tree.findtext("size/width") or 0)
        height = float(tree.findtext("size/height") or 0)
        if not width or not height:
            continue
        boxes = []
        for obj in tree.findall("object"):
            box = obj.find("bndbox")
            x0, y0, x1, y1 = (float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            if x1 > x0 and y1 > y0:
                boxes.append((x0, y0, x1, y1))
        images.append(Image(path.name, width, height, np.array(boxes, dtype=float).reshape(-1, 4)))
    return images


def load_datasets(args, names):
    sources = {
        "UAVVaste": (args.uavvaste, load_coco_json),
        "HAIDA": (args.haida, load_voc_dir),
        "TACO": (args.taco, load_coco_json),
        "COCO val2017": (args.coco, load_coco_json),
    }
    datasets = {}
    for name in names:
        path, loader = sources[name]
        if Path(path).exists():
            datasets[name] = loader(path)
        else:
            print(f"Skipping {name}: {path} not found (download commands are at the top of this script)\n")
    return datasets


def with_litter(images):
    return [im for im in images if len(im.boxes)]


# ---------------------------------------------------------------- sizes

def box_sizes(images, input_size=None):
    """sqrt(w * h) of every box, in original pixels or as YOLO sees it at `input_size`."""
    sizes = []
    for im in images:
        widths = im.boxes[:, 2] - im.boxes[:, 0]
        heights = im.boxes[:, 3] - im.boxes[:, 1]
        size = np.sqrt(widths * heights)
        sizes.append(size if input_size is None else size * input_size / im.long_side)
    return np.concatenate(sizes)


def frame_shares(images):
    """Share of the frame each box covers."""
    return np.concatenate([
        (im.boxes[:, 2] - im.boxes[:, 0]) * (im.boxes[:, 3] - im.boxes[:, 1]) / (im.width * im.height)
        for im in images])


def print_sizes(name, images):
    native = box_sizes(images)
    frame_sizes = collections.Counter((int(im.width), int(im.height)) for im in images)
    print(f"== {name}: {len(images):,} images, {len(native):,} boxes")
    print(f"   native box size: median {np.median(native):.0f} px "
          f"(10th percentile {np.percentile(native, 10):.0f}, 90th {np.percentile(native, 90):.0f}); "
          f"the median box covers {np.median(frame_shares(images)):.3%} of the frame")
    print("   image sizes:", ", ".join(f"{w}x{h} ({n})" for (w, h), n in frame_sizes.most_common(4)))
    print(f"   {'input':>6} {'median':>8} {'<8 px':>7} {'<16 px':>7} {'<32 px':>7} {'>=96 px':>8}")
    for n in INPUT_SIZES:
        s = box_sizes(images, n)
        print(f"   {n:>6} {np.median(s):>8.1f} {np.mean(s < 8):>7.1%} {np.mean(s < 16):>7.1%} "
              f"{np.mean(s < 32):>7.1%} {np.mean(s >= 96):>8.1%}")


def print_coco_area_bands(path):
    """COCO's small/medium/large bands use mask area, not box area."""
    anns = [a for a in json.loads(Path(path).read_text())["annotations"] if not a.get("iscrowd")]
    mask = np.array([a["area"] for a in anns])
    box = np.array([a["bbox"][2] * a["bbox"][3] for a in anns])
    print(f"   COCO's size bands use mask area, {np.median(mask / np.maximum(box, 1e-9)):.2f} of the box area "
          f"at the median: small (<32x32 px) is {np.mean(mask < 32 ** 2):.1%} of objects by mask area, "
          f"{np.mean(box < 32 ** 2):.1%} by box area")


def sizes_command(args):
    datasets = load_datasets(args, ["UAVVaste", "HAIDA", "TACO", "COCO val2017"])
    for name, images in datasets.items():
        print_sizes(name, images)
        if name == "COCO val2017":
            print_coco_area_bands(args.coco)
        print()
    if args.cdf_out:
        rows = [{"px": t, "series": f"{name} at {n}", "pct": round(float(np.mean(box_sizes(images, n) < t)) * 100, 1)}
                for name, images in datasets.items() for n in (640, 1280) for t in CDF_THRESHOLDS]
        Path(args.cdf_out).write_text(json.dumps(rows, indent=1))
        print(f"Wrote {len(rows)} rows (share of boxes under each size) to {args.cdf_out}")


# ---------------------------------------------------------------- tiling

def tile_starts(length, tile, overlap):
    """Left (or top) edges of grid tiles along one axis. The last tile is moved back to end at the edge."""
    step = int(tile * (1 - overlap))
    starts = list(range(0, max(1, int(length - tile) + 1), step))
    if starts[-1] + tile < length:
        starts.append(int(length - tile))
    return np.array(starts)


def grid_stats(images, tile, overlap):
    stats = collections.Counter()
    for im in images:
        xs, ys = tile_starts(im.width, tile, overlap), tile_starts(im.height, tile, overlap)
        stats["tiles"] += len(xs) * len(ys)
        if not len(im.boxes):
            continue
        stats["tiles_in_litter_frames"] += len(xs) * len(ys)
        x0, y0, x1, y1 = im.boxes.T
        # A box is whole in some tile if one column of tiles holds its x-range and one row holds its y-range.
        whole_x = ((xs[:, None] <= x0) & (x1 <= xs[:, None] + tile)).any(axis=0)
        whole_y = ((ys[:, None] <= y0) & (y1 <= ys[:, None] + tile)).any(axis=0)
        stats["cut_boxes"] += int(np.sum(~(whole_x & whole_y)))
        # A tile has litter if a box centre falls inside it.
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        in_column = (xs[:, None] <= cx) & (cx < xs[:, None] + tile)  # (columns, boxes)
        in_row = (ys[:, None] <= cy) & (cy < ys[:, None] + tile)  # (rows, boxes)
        stats["litter_tiles"] += int(np.count_nonzero(in_column.astype(int) @ in_row.T.astype(int)))
    return stats


def neighbours_cut(others, xs, ys, tile):
    """For tiles with top-left corners (xs[k], ys[k]): how many neighbour boxes each tile cuts, and touches."""
    if not len(others):
        return np.zeros(len(xs), int), np.zeros(len(xs), int)
    ox0, oy0, ox1, oy1 = (others[:, k][None, :] for k in range(4))
    x, y = xs[:, None], ys[:, None]
    touches = (np.minimum(ox1, x + tile) > np.maximum(ox0, x)) & (np.minimum(oy1, y + tile) > np.maximum(oy0, y))
    inside = (ox0 >= x) & (ox1 <= x + tile) & (oy0 >= y) & (oy1 <= y + tile)
    return (touches & ~inside).sum(axis=1), touches.sum(axis=1)


def anchored_stats(images, tile):
    """One training tile per box: centred on it, then shifted to the position that cuts the fewest neighbours."""
    stats = collections.Counter()
    for im in images:
        for i, (x0, y0, x1, y1) in enumerate(im.boxes):
            stats["boxes"] += 1
            if x1 - x0 > tile or y1 - y0 > tile:
                stats["too_big"] += 1
                continue
            stats["tiles"] += 1
            others = np.delete(im.boxes, i, axis=0)
            cx = np.clip((x0 + x1) / 2 - tile / 2, 0, max(0, im.width - tile))
            cy = np.clip((y0 + y1) / 2 - tile / 2, 0, max(0, im.height - tile))
            cut, touching = neighbours_cut(others, np.array([cx]), np.array([cy]), tile)
            stats["centred_cuts"] += int(cut[0] > 0)
            stats["neighbours_cut"] += int(cut[0])
            stats["neighbours_touching"] += int(touching[0])
            # Every position (in SHIFT_STEP px steps) that still holds the anchor box whole.
            lo_x, hi_x = max(0, x1 - tile), min(x0, max(0, im.width - tile))
            lo_y, hi_y = max(0, y1 - tile), min(y0, max(0, im.height - tile))
            xs = np.arange(lo_x, hi_x + 1, SHIFT_STEP) if hi_x >= lo_x else np.array([cx])
            ys = np.arange(lo_y, hi_y + 1, SHIFT_STEP) if hi_y >= lo_y else np.array([cy])
            grid_x, grid_y = np.meshgrid(xs, ys)
            cut, _ = neighbours_cut(others, grid_x.ravel(), grid_y.ravel(), tile)
            stats["shifted_still_cuts"] += int(cut.min() > 0)
    return stats


def tiling_command(args):
    tile = args.tile
    whole_image_px = WHOLE_IMAGE_INPUT ** 2
    for name, images in load_datasets(args, ["UAVVaste", "HAIDA"]).items():
        litter = with_litter(images)
        n_boxes = sum(len(im.boxes) for im in images)
        print(f"== {name}: {len(images):,} images ({len(litter):,} with litter), {n_boxes:,} boxes, "
              f"{tile} px tiles at native resolution")
        print(f"   Grid tiles. Cost = pixels per epoch compared with one {WHOLE_IMAGE_INPUT} px pass per image.")
        print(f"   {'overlap':>7} {'tiles/img':>9} {'(litter frames)':>15} {'with litter':>11} {'boxes cut':>9} "
              f"{'cost: all':>9} {'cost: litter + as many empty':>28}")
        for overlap in OVERLAPS:
            g = grid_stats(images, tile, overlap)
            cost_all = g["tiles"] * tile ** 2 / (len(images) * whole_image_px)
            cost_balanced = 2 * g["litter_tiles"] * tile ** 2 / (len(images) * whole_image_px)
            print(f"   {overlap:>7.0%} {g['tiles'] / len(images):>9.1f} {g['tiles_in_litter_frames'] / len(litter):>15.1f} "
                  f"{g['litter_tiles'] / g['tiles']:>11.1%} {g['cut_boxes'] / n_boxes:>9.1%} "
                  f"{cost_all:>8.1f}x {cost_balanced:>27.1f}x")
        a = anchored_stats(litter, tile)
        print("   Box-anchored tiles (training only):")
        print(f"     anchor box too big for a tile:                {a['too_big'] / a['boxes']:.1%} of boxes")
        print(f"     tile centred on a box cuts a neighbour:       {a['centred_cuts'] / a['tiles']:.1%} of tiles")
        print(f"     neighbours touching a centred tile, cut:      "
              f"{a['neighbours_cut'] / max(1, a['neighbours_touching']):.1%}")
        print(f"     tile shifted to its best position still cuts: {a['shifted_still_cuts'] / a['tiles']:.1%} of tiles")
        print()


# ---------------------------------------------------------------- packing

def overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def litter_regions(im, margin):
    """Each box plus a margin, with overlapping regions merged until none overlap, so no box is ever split."""
    regions = [[max(0, x0 - margin), max(0, y0 - margin), min(im.width, x1 + margin), min(im.height, y1 + margin)]
               for x0, y0, x1, y1 in im.boxes.tolist()]
    merged = True
    while merged:
        merged = False
        done = []
        while regions:
            a = regions.pop()
            for b in regions[:]:
                if overlap(a, b):
                    a = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    regions.remove(b)
                    merged = True
            done.append(a)
        regions = done
    return regions


def shelf_pack(sizes, canvas):
    """Number of canvas x canvas images needed to hold (w, h) pieces: tallest first, in rows ("shelves")."""
    canvases = 0
    x = y = shelf_height = canvas + 1  # forces a new canvas for the first piece
    for w, h in sorted(sizes, key=lambda s: -s[1]):
        if x + w > canvas:  # start a new shelf
            x, y, shelf_height = 0, y + shelf_height, h
        if y + h > canvas:  # start a new canvas
            canvases += 1
            x, y, shelf_height = 0, 0, h
        x += w
    return canvases


def packing_command(args):
    tile = args.tile
    for name, images in load_datasets(args, ["UAVVaste", "HAIDA"]).items():
        litter = with_litter(images)
        frame_px = sum(im.width * im.height for im in litter)
        grid_tiles = grid_stats(images, tile, 0.2)["tiles"]
        print(f"== {name}: {len(litter):,} images with litter, packed into {tile} px canvases")
        for margin in MARGINS:
            regions = [(r[2] - r[0], r[3] - r[1]) for im in litter for r in litter_regions(im, margin)]
            fits = [(w, h) for w, h in regions if w <= tile and h <= tile]
            canvases = shelf_pack(fits, tile)
            kept = sum(w * h for w, h in regions) / frame_px
            pixels_vs_whole = canvases * tile ** 2 / (len(litter) * WHOLE_IMAGE_INPUT ** 2)
            print(f"   margin {margin} px: {len(regions):,} regions ({len(regions) - len(fits)} too big for a canvas), "
                  f"{kept:.1%} of image pixels kept, {canvases:,} canvases ({canvases / len(litter):.2f} per image)")
            print(f"     {grid_tiles / canvases:.0f}x fewer than {grid_tiles:,} grid tiles at 20% overlap; "
                  f"{1 / pixels_vs_whole:.1f}x fewer pixels than one {WHOLE_IMAGE_INPUT} px pass per image")
        print()
    if Path(args.uavvaste).exists():
        anns = json.loads(Path(args.uavvaste).read_text())["annotations"]
        print(f"UAVVaste boxes with a mask polygon (usable for copy-paste): "
              f"{sum(1 for a in anns if a.get('segmentation')):,} of {len(anns):,}")


# ---------------------------------------------------------------- split

def capture_batch(file_name):
    """'batch_s02_img_116.jpg' -> 'batch_s02_img'. Every GoPro shot ('GOPR0028.JPG') lands in 'gopr'."""
    return re.sub(r"[_-]?\d+\.(jpe?g|png)$", "", file_name, flags=re.I).lower()


def split_command(args):
    path = Path(args.uavvaste_split)
    if not path.exists():
        print(f"{path} not found (download commands are at the top of this script)")
        return
    splits = json.loads(path.read_text())
    counts = collections.defaultdict(collections.Counter)
    for split, names in splits.items():
        for name in names:
            counts[capture_batch(name)][split] += 1
    mixed = [b for b, c in counts.items() if len(c) > 1]
    print(f"UAVVaste official split: {', '.join(f'{s} {len(n)}' for s, n in splits.items())} images")
    print(f"{len(mixed)} of {len(counts)} capture batches appear in more than one split\n")
    print(f"   {'batch':<16} {'train':>5} {'val':>5} {'test':>5}")
    for batch, c in sorted(counts.items(), key=lambda kv: -sum(kv[1].values())):
        print(f"   {batch:<16} {c['train']:>5} {c['val']:>5} {c['test']:>5}")


# ---------------------------------------------------------------- main

def main():
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--uavvaste", default=RAW / "uavvaste/annotations.json", help="UAVVaste annotations.json")
    shared.add_argument("--uavvaste-split", default=RAW / "uavvaste/train_val_test_distribution_file.json",
                        help="UAVVaste's official train/val/test file")
    shared.add_argument("--haida", default=RAW / "haida", help="folder holding HAIDA's VOC XML labels (searched recursively)")
    shared.add_argument("--taco", default=RAW / "taco/annotations.json", help="TACO annotations.json")
    shared.add_argument("--coco", default=RAW / "coco/instances_val2017.json", help="COCO instances_val2017.json")
    shared.add_argument("--tile", type=int, default=640, help="tile / canvas size in px (default 640)")

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sizes = commands.add_parser("sizes", parents=[shared], help="box sizes at each input size")
    sizes.add_argument("--cdf-out", help="also write share-of-boxes-under-each-size rows (for a chart) to this JSON file")
    commands.add_parser("tiling", parents=[shared], help="grid tiles vs box-anchored tiles")
    commands.add_parser("packing", parents=[shared], help="litter regions packed into canvases")
    commands.add_parser("split", parents=[shared], help="capture batches across UAVVaste's official split")

    args = parser.parse_args()
    {"sizes": sizes_command, "tiling": tiling_command, "packing": packing_command, "split": split_command}[args.command](args)


if __name__ == "__main__":
    main()
