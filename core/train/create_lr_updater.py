import importlib

from configs import cfg


def create_lr_updater():
    return importlib.import_module(cfg.lr_updater_module).update_lr
