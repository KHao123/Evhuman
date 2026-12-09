import importlib

from configs import cfg


def create_trainer(network, optimizer):
    return importlib.import_module(cfg.trainer_module).Trainer(network, optimizer)
