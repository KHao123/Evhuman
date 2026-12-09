import gc
import os
import random

import numpy as np
import torch

from configs import cfg

from core.utils.log_util import Logger
from core.data import create_dataloader
from core.nets import create_network
from core.train import create_trainer, create_optimizer
from core.train.trainers.human_nerf.trainer import TrainingCollapsed


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_once(train_loader, seed):
    model = create_network()
    optimizer = create_optimizer(model)
    trainer = create_trainer(model, optimizer)
    if trainer.iter == 1:
        # fresh run (not resumed): record the seed that produced it
        with open(os.path.join(cfg.logdir, 'seed.txt'), 'w') as f:
            f.write(f'{seed}\n')

    # estimate start epoch
    epoch = trainer.iter // len(train_loader) + 1
    while True:
        if trainer.iter > cfg.train.maxiter:
            break

        trainer.train(epoch=epoch,
                      train_dataloader=train_loader)
        epoch += 1

    trainer.finalize()


def main():
    log = Logger()
    log.print_config()

    seed = cfg.seed
    for attempt in range(cfg.train.max_collapse_restarts + 1):
        print(f'random seed: {seed}')
        set_seed(seed)
        train_loader = create_dataloader('train')
        try:
            train_once(train_loader, seed)
            break
        except TrainingCollapsed as e:
            print(f'[restart] {e}; retrying with seed {seed + 1}')
            for name in ['latest.tar', 'init.tar']:
                path = os.path.join(cfg.logdir, name)
                if os.path.exists(path):
                    os.remove(path)
            cfg.resume = False
            seed += 1
            del train_loader
            gc.collect()
            torch.cuda.empty_cache()
    else:
        raise RuntimeError('training failed after max_collapse_restarts retries')


if __name__ == '__main__':
    main()
