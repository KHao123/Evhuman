import importlib

from configs import cfg


def create_network():
    return importlib.import_module(cfg.network_module).Network()
