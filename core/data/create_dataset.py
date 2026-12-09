import os
import importlib

import cv2
import numpy as np
import torch

from configs import cfg


def get_dataset_path(data_type):
    r""" Training view vs. evaluation views of a sequence.

    zju_mocap   : train on camera 0 (dataset/zju_mocap/<subject>); evaluate on
                  the other 22 cameras every 30th frame
                  (dataset/zju_mocap/processed/<subject>_eval).
    self_capture: single static DAVIS camera; train and evaluate on the
                  observed view (dataset/self_capture/<subject>).
    """
    if cfg.task == 'zju_mocap':
        if cfg.evaluation and data_type == 'movement':
            return os.path.join('dataset/zju_mocap/processed', f'{cfg.subject}_eval')
        return os.path.join('dataset/zju_mocap', cfg.subject)
    if cfg.task == 'self_capture':
        return os.path.join('dataset/self_capture', cfg.subject)
    raise ValueError(f'unknown task: {cfg.task}')


def create_dataset(data_type='train'):
    is_train = data_type == 'train'
    args = {
        'dataset_path': get_dataset_path(data_type),
        'keyfilter': cfg.train_keyfilter if is_train else cfg.test_keyfilter,
        'ray_shoot_mode': cfg.train.ray_shoot_mode if is_train else 'image',
        'data_type': 'train' if is_train else 'test',
        'src_type': cfg.task,
        'continuous': cfg.train.continuous if is_train else False,
    }
    # training composites the learned pixel-aligned background
    # (bgcolor=None -> BackGroundDecoder); background.type == 'fixed' trains
    # with the constant cfg.bgcolor instead (w/o background representation).
    # All rendering for evaluation/visualization uses the constant cfg.bgcolor.
    if is_train and cfg.background.type != 'fixed':
        args['bgcolor'] = None
    else:
        args['bgcolor'] = cfg.bgcolor

    if is_train and cfg.train.get('skip', 1) > 1:
        args['skip'] = cfg.train.skip
    if data_type == 'progress':
        args['maxframes'] = 4
    if data_type in ['freeview', 'tpose']:
        args['skip'] = cfg.render_skip

    module = importlib.import_module(cfg[data_type].dataset_module)
    return module.Dataset(**args)


def _worker_init_fn(worker_id):
    # one thread per worker: the per-item work is small, and BLAS / OpenCV
    # thread pools in every worker oversubscribe the CPU
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    # torch gives every worker (and epoch) a distinct seed derived from cfg.seed
    np.random.seed(torch.initial_seed() % 2**32)


def create_dataloader(data_type='train'):
    cfg_node = cfg[data_type]

    dataset = create_dataset(data_type=data_type)
    data_loader = torch.utils.data.DataLoader(dataset=dataset,
                                              batch_size=cfg_node.batch_size,
                                              shuffle=cfg_node.shuffle,
                                              drop_last=cfg_node.drop_last,
                                              num_workers=cfg.num_workers,
                                              worker_init_fn=_worker_init_fn,
                                              persistent_workers=(data_type == 'train' and cfg.num_workers > 0))

    return data_loader
