import importlib

from configs import cfg


def create_optimizer(network):
    return importlib.import_module(cfg.optimizer_module).get_optimizer(network)
