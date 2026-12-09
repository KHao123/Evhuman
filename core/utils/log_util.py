import sys
import os

from configs import cfg


class Logger(object):
    r"""Duplicates all stdout to a file."""
    def __init__(self):
        path = os.path.join(cfg.logdir, 'logs.txt')

        if not cfg.resume and os.path.exists(os.path.join(cfg.logdir, 'latest.tar')):
            print(f'log dir "{cfg.logdir}" already holds a run; '
                  f'pass "resume True" to continue it or remove the directory.')
            sys.exit(1)

        os.makedirs(cfg.logdir, exist_ok=True)

        self.log = open(path, "a")
        self.stdout = sys.stdout
        sys.stdout = self

    def write(self, message):
        self.stdout.write(message)
        self.stdout.flush()
        self.log.write(message)
        self.log.flush()

    def flush(self):
        pass

    def print_config(self):
        print("\n\n######################### CONFIG #########################\n")
        print(cfg)
        print("\n##########################################################\n\n")
