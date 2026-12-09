r""" Qualitative rendering (raw gray renders, no brightness alignment).

    python run.py --type freeview --cfg configs/zju_mocap/392.yaml freeview.frame_idx 128
    python run.py --type tpose    --cfg configs/zju_mocap/392.yaml
    python run.py --type movement --cfg configs/zju_mocap/392.yaml   # evaluation views
"""
import os

import torch
import numpy as np
from tqdm import tqdm

from configs import cfg, args
from core.data import create_dataloader
from core.utils.train_util import cpu_data_to_gpu
from core.utils.image_util import ImageWriter, to_8b_image

EXCLUDE_KEYS_TO_GPU = ['frame_name', 'img_width', 'img_height', 'ray_mask',
                       'target_rgbs', 'ray_img']


def render(data_type, folder_name):
    from eval import load_network

    cfg.perturb = 0.
    model, _ = load_network()
    model.eval()
    loader = create_dataloader(data_type)
    writer = ImageWriter(output_dir=os.path.join(cfg.logdir, cfg.load_net),
                         exp_name=folder_name)
    bg = np.array(cfg.bgcolor, dtype='float32') / 255.

    for item in tqdm(loader):
        batch = item[0] if isinstance(item, (list, tuple)) else item
        for k, v in batch.items():
            batch[k] = v[0]
        data = cpu_data_to_gpu(batch, exclude_keys=EXCLUDE_KEYS_TO_GPU)
        with torch.no_grad():
            net_output = model(**data, iter_val=cfg.eval_iter)

        H, W = batch['img_height'], batch['img_width']
        ray_mask = batch['ray_mask'].numpy()
        rgb = np.full(H * W, bg[0], dtype='float32')
        rgb[ray_mask] = net_output['rgb'][..., 0].cpu().numpy()
        alpha = np.zeros(H * W, dtype='float32')
        alpha[ray_mask] = net_output['alpha'].cpu().numpy()
        img = np.concatenate([to_8b_image(rgb.reshape(H, W)),
                              to_8b_image(alpha.reshape(H, W))], axis=1)
        writer.append(np.repeat(img[..., None], 3, -1),
                      img_name=batch.get('frame_name') if data_type == 'movement' else None)
    writer.finalize()


if __name__ == '__main__':
    cfg.evaluation = True
    assert args.type in ['freeview', 'tpose', 'movement'], args.type
    render(args.type, cfg.render_folder_name or args.type)
