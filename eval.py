r""" Quantitative evaluation.

zju_mocap   : novel views (22 held-out cameras, every 30th frame). Gray renders
              are brightness-aligned (Eq. 9) with one (a, b) fitted jointly
              over all full-image pixels of all evaluation frames; reports
              PSNR / SSIM / LPIPS (TABLE I).
self_capture: observed view of the real DAVIS captures. (a, b) is fitted on
              the human-mask pixels of all frames; reports in-mask PSNR / SSIM
              and the no-reference NIQE / BRISQUE / MUSIQ on the cropped human
              region (TABLE III).

    python eval.py --cfg configs/zju_mocap/392.yaml [load_net latest]
    python eval.py --cfg configs/self_capture/walk.yaml
"""
import os
import json

import cv2
import torch
import numpy as np
from tqdm import tqdm
from skimage import metrics

from configs import cfg
from core.data import create_dataloader
from core.nets import create_network
from core.utils.train_util import cpu_data_to_gpu
from core.utils.image_util import to_8b_image
from core.utils.eval_util import psnr_metric, LogAffineAligner, \
    human_crop, NoReferenceIQA, NR_METRICS
from third_parties.lpips import LPIPS

EXCLUDE_KEYS_TO_GPU = ['frame_name', 'img_width', 'img_height', 'ray_mask', 'target_rgbs']


def load_network():
    model = create_network()
    ckpt_path = os.path.join(cfg.logdir, f'{cfg.load_net}.tar')
    ckpt = torch.load(ckpt_path, map_location='cuda:0')
    model.load_state_dict(ckpt['network'], strict=False)
    print('load network from ', ckpt_path, ' iter ', ckpt.get('iter'))
    return model.cuda().deploy_mlps_to_secondary_gpus(), ckpt.get('iter')


def render_dataset(model, loader, frame_ids=None):
    ''' render every evaluation frame; returns gray uint8 predictions / references '''
    bg = np.array(cfg.bgcolor, dtype='float32') / 255.
    preds, gts, names = [], [], []
    for idx, (batch, _) in enumerate(tqdm(loader)):
        if frame_ids is not None and idx not in frame_ids:
            continue
        for k, v in batch.items():
            batch[k] = v[0]
        data = cpu_data_to_gpu(batch, exclude_keys=EXCLUDE_KEYS_TO_GPU)
        with torch.no_grad():
            net_output = model(**data, iter_val=cfg.eval_iter)

        H, W = batch['img_height'], batch['img_width']
        ray_mask = batch['ray_mask'].numpy()
        pred = np.full(H * W, bg[0], dtype='float32')
        gt = np.full(H * W, bg[0], dtype='float32')
        pred[ray_mask] = net_output['rgb'][..., 0].cpu().numpy()
        gt[ray_mask] = batch['target_rgbs'][..., 0].numpy()
        preds.append(to_8b_image(pred.reshape(H, W)))
        gts.append(to_8b_image(gt.reshape(H, W)))
        names.append(batch['frame_name'])
    return preds, gts, names


def load_masks(names, shape):
    mask_dir = os.path.join('dataset', cfg.task, cfg.subject, 'masks')
    masks = []
    for name in names:
        m = cv2.imread(os.path.join(mask_dir, f'{name}.png'), cv2.IMREAD_GRAYSCALE)
        assert m is not None, f'mask not found: {name}'
        if m.shape != shape:
            m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
        masks.append(m > 127)
    return masks


def aligned_predictions(preds, gts, masks, mode):
    aligner = LogAffineAligner(cfg.event.gamma, cfg.event.eps)
    if mode == 'sequence':
        for p, g, m in zip(preds, gts, masks):
            aligner.add(p, g, m)
        a, b = aligner.fit()
        return [aligner.apply(p, a, b) for p in preds], [(a, b)] * len(preds)
    out, params = [], []
    for p, g, m in zip(preds, gts, masks):
        aligner.hist[:] = 0
        aligner.add(p, g, m)
        a, b = aligner.fit()
        out.append(aligner.apply(p, a, b))
        params.append((a, b))
    return out, params


def evaluate_zju(preds, gts, names, out_dir):
    lpips_model = LPIPS(net='vgg').cuda().eval()

    def lpips_metric(pred, gt):
        to_t = lambda x: torch.from_numpy(np.repeat(x[..., None], 3, -1)).float() \
            .permute(2, 0, 1)[None].cuda() / 255. * 2 - 1
        with torch.no_grad():
            return float(lpips_model(to_t(pred), to_t(gt)).mean().item())

    primary = cfg.eval.align
    assert primary in ('sequence', 'frame'), f'invalid eval.align: {primary}'
    results = {}
    no_mask = [None] * len(preds)
    for mode in ['sequence', 'frame', 'none']:
        if mode == 'none':
            aligned, params = preds, [(1., 0.)] * len(preds)
        else:
            aligned, params = aligned_predictions(preds, gts, no_mask, mode)
        rows = []
        for p, g, name in zip(aligned, gts, names):
            pn, gn = p / 255., g / 255.
            rows.append({
                'frame': name,
                'psnr': psnr_metric(pn, gn),
                'ssim': float(metrics.structural_similarity(pn, gn, data_range=cfg.eval.ssim_data_range)),
                'lpips': lpips_metric(p, g) if mode == primary else float('nan'),
            })
        results[mode] = {
            'psnr': float(np.mean([r['psnr'] for r in rows])),
            'ssim': float(np.mean([r['ssim'] for r in rows])),
            'lpips': float(np.mean([r['lpips'] for r in rows])),
            'a_b': params[0] if mode == 'sequence' else None,
        }
        if mode == primary:
            save_frames(out_dir, preds, aligned, gts, names)
            write_csv(os.path.join(out_dir, 'per_frame.csv'), rows)
    return results


def evaluate_real(preds, gts, names, out_dir):
    H, W = preds[0].shape
    masks = load_masks(names, (H, W))
    keep = [i for i, m in enumerate(masks) if m.any()]
    if len(keep) < len(masks):
        print(f'skip {len(masks) - len(keep)} frames with an empty human mask')
    preds, gts, names, masks = [[x[i] for i in keep] for x in (preds, gts, names, masks)]
    bg = int(cfg.bgcolor[0])

    primary = cfg.eval.align
    assert primary in ('sequence', 'frame'), f'invalid eval.align: {primary}'
    nr = NoReferenceIQA()
    results = {}
    for mode in ['sequence', 'frame']:
        aligned, params = aligned_predictions(preds, gts, masks, mode)
        rows = []
        clean_all = []
        for p, g, m, name in zip(aligned, gts, masks, names):
            clean = p.copy()
            clean[~m] = bg
            clean_all.append(clean)
            pn, gn = clean / 255., g / 255.
            gn = gn.copy(); gn[~m] = bg / 255.
            row = {
                'frame': name,
                'psnr': psnr_metric(pn, gn, m),
                'ssim': float(metrics.structural_similarity(pn, gn, data_range=1.0)),
            }
            row.update(nr(human_crop(p, m, bg=bg)))
            rows.append(row)
        results[mode] = {k: float(np.mean([r[k] for r in rows]))
                         for k in ['psnr', 'ssim'] + NR_METRICS}
        results[mode]['a_b'] = params[0] if mode == 'sequence' else None
        if mode == primary:
            save_frames(out_dir, preds, clean_all, gts, names)
            write_csv(os.path.join(out_dir, 'per_frame.csv'), rows)
    return results


def save_frames(out_dir, raw, aligned, gts, names):
    img_dir = os.path.join(out_dir, 'images')
    os.makedirs(img_dir, exist_ok=True)
    for r, a, g, name in zip(raw, aligned, gts, names):
        cv2.imwrite(os.path.join(img_dir, f'{name}.png'), np.concatenate([r, a, g], axis=1))


def write_csv(path, rows):
    keys = list(rows[0].keys())
    with open(path, 'w') as f:
        f.write(','.join(keys) + '\n')
        for r in rows:
            f.write(','.join(str(r[k]) if isinstance(r[k], str) else f'{r[k]:.6f}' for k in keys) + '\n')


def main():
    cfg.evaluation = True
    cfg.perturb = 0.

    model, ckpt_iter = load_network()
    model.eval()
    loader = create_dataloader('movement')

    n_total = len(loader)
    frame_ids = None
    if cfg.eval.num_frames > 0 and n_total > cfg.eval.num_frames:
        frame_ids = set(np.linspace(0, n_total - 1, cfg.eval.num_frames).round().astype(int).tolist())
        print(f'evaluate on {len(frame_ids)}/{n_total} uniformly-sampled frames')

    out_dir = os.path.join(cfg.logdir, 'eval', cfg.load_net)
    os.makedirs(out_dir, exist_ok=True)

    preds, gts, names = render_dataset(model, loader, frame_ids)
    if cfg.task == 'zju_mocap':
        results = evaluate_zju(preds, gts, names, out_dir)
    else:
        results = evaluate_real(preds, gts, names, out_dir)

    summary = {'task': cfg.task, 'subject': cfg.subject, 'experiment': cfg.experiment,
               'checkpoint': cfg.load_net, 'iter': ckpt_iter, 'n_frames': len(names),
               'results': results}
    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
