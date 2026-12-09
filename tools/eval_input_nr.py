r""" No-reference scores of input frames for TABLE III ("Raw APS (input)" /
"E2VID (input)" rows): NIQE / BRISQUE / MUSIQ on the cropped human region,
at native brightness (no alignment), with the same crop protocol as eval.py:
gray, pixels outside the human mask set to white, human bounding box grown
to >= 128 px.

    python tools/eval_input_nr.py --subjects s1_walk_romp s1_fast_romp
    # frames reconstructed by another method (e.g. E2VID), named like the APS frames:
    python tools/eval_input_nr.py --subjects s1_walk_romp --image_dir /path/to/e2vid/s1_walk --tag e2vid
"""
import os
import sys
import json
import argparse

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.utils.eval_util import human_crop, NoReferenceIQA, NR_METRICS  # noqa: E402


def to_gray(path):
    # same gray conversion as the dataloader: PIL RGB -> cv2 BGR2GRAY
    rgb = np.array(Image.open(path).convert('RGB'))
    return cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)


def eval_subject(subject, nr, data_root, image_dir):
    data_dir = os.path.join(data_root, subject)
    image_dir = image_dir or os.path.join(data_dir, 'images')
    frames = sorted(f[:-4] for f in os.listdir(os.path.join(data_dir, 'images')) if f.endswith('.png'))
    rows = []
    for fr in tqdm(frames, desc=subject):
        mask = cv2.imread(os.path.join(data_dir, 'masks', f'{fr}.png'), cv2.IMREAD_GRAYSCALE) > 127
        if not mask.any():
            continue
        path = os.path.join(image_dir, f'{fr}.png')
        if not os.path.exists(path):
            continue
        gray = to_gray(path)
        if gray.shape != mask.shape:
            gray = cv2.resize(gray, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_AREA)
        rows.append(nr(human_crop(gray, mask, bg=255)))
    return {'n_frames': len(rows), **{n: float(np.mean([r[n] for r in rows])) for n in NR_METRICS}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subjects', nargs='+', required=True)
    parser.add_argument('--data_root', default='dataset/self_capture')
    parser.add_argument('--image_dir', default=None,
                        help='frames to score (default: the raw APS frames of the subject)')
    parser.add_argument('--tag', default='raw_aps')
    parser.add_argument('--out', default='experiments/input_nr')
    args = parser.parse_args()

    nr = NoReferenceIQA()
    os.makedirs(args.out, exist_ok=True)
    for s in args.subjects:
        res = eval_subject(s, nr, args.data_root, args.image_dir)
        print(f'[{args.tag}] {s}: ' + '  '.join(f'{k} {v:.4f}' for k, v in res.items()))
        with open(os.path.join(args.out, f'{args.tag}_{s}.json'), 'w') as f:
            json.dump({'subject': s, 'source': args.tag, **res}, f, indent=2)


if __name__ == '__main__':
    main()
