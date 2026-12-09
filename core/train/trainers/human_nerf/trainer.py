import os

import torch
import numpy as np
from PIL import Image
from tqdm import tqdm

from core.train import create_lr_updater
from core.data import create_dataloader
from core.utils.train_util import cpu_data_to_gpu, Timer
from core.utils.image_util import tile_images, to_8b_image
from configs import cfg

img2mse = lambda x, y : torch.mean((x - y) ** 2)

EXCLUDE_KEYS_TO_GPU = ['frame_name', 'img_width', 'img_height']


class TrainingCollapsed(Exception):
    pass


def log_intensity(rgb):
    ''' log(I^g + eps): log of the (linearized) intensity seen by the sensor '''
    return torch.log(rgb ** cfg.event.gamma + cfg.event.eps)


def event_to_rgb(event_map):
    ''' visualize a signed event-count map: red = positive, green = negative '''
    vis = np.zeros_like(event_map)
    pos = event_map[:, :, 0] > 0
    neg = event_map[:, :, 0] < 0
    vis[pos, :] = (event_map[pos, :] / 10) * np.array([255, 0, 0])
    vis[neg, :] = (event_map[neg, :] / 10) * np.array([0, -255, 0])
    return vis


class Trainer(object):
    def __init__(self, network, optimizer):
        print('\n********** Init Trainer ***********')

        network = network.cuda().deploy_mlps_to_secondary_gpus()
        self.network = network

        self.optimizer = optimizer
        self.update_lr = create_lr_updater()

        if cfg.resume and Trainer.ckpt_exists(cfg.load_net):
            self.load_ckpt(f'{cfg.load_net}')
        else:
            self.iter = 0
            self.save_ckpt('init', with_optimizer=False)
            self.iter = 1

        self.timer = Timer()

        print("Load Progress Dataset ...")
        self.prog_dataloader = create_dataloader(data_type='progress')

        print('************************************')
        self.reload_times = 0

    @staticmethod
    def get_ckpt_path(name):
        return os.path.join(cfg.logdir, f'{name}.tar')

    @staticmethod
    def ckpt_exists(name):
        return os.path.exists(Trainer.get_ckpt_path(name))

    ######################################################3
    ## Training

    @staticmethod
    def get_img_rebuild_loss(loss_names, rgb, pre_rgb, target_event):
        losses = {}

        if "mse_event" in loss_names:
            # event reconstruction loss (Eq. 8): the predicted log-intensity
            # change between the two renders should match the event integral
            # sum(p) * C_opt. Gradients flow through one timestamp at a time.
            target = target_event * cfg.event.threshold
            pred_event_1 = log_intensity(rgb) - log_intensity(pre_rgb.detach())
            pred_event_2 = log_intensity(rgb.detach()) - log_intensity(pre_rgb)
            losses["mse_event"] = \
                (img2mse(pred_event_1, target) + img2mse(pred_event_2, target)) / 2

        if "range" in loss_names:
            # avoid the trivial constant-intensity solution
            losses["range"] = torch.relu(0.7 - (torch.max(rgb) - torch.min(rgb)))

        return losses

    def get_loss(self, net_output, pre_net_output, target_event):
        lossweights = cfg.train.lossweights
        loss_names = list(lossweights.keys())

        # events encode brightness only: supervise the gray channel
        rgb = net_output['rgb'][..., :1]
        pre_rgb = pre_net_output['rgb'][..., :1]
        losses = self.get_img_rebuild_loss(loss_names, rgb, pre_rgb, target_event)

        train_losses = [
            weight * losses[k] for k, weight in lossweights.items()
        ]

        return sum(train_losses), \
               {loss_names[i]: train_losses[i].item() for i in range(len(loss_names))}

    def train_begin(self, train_dataloader):
        assert train_dataloader.batch_size == 1

        self.network.train()
        cfg.perturb = cfg.train.perturb

    def train_end(self):
        pass

    def train(self, epoch, train_dataloader):
        self.train_begin(train_dataloader=train_dataloader)

        self.timer.begin()
        for batch_idx, (batch, pre_batch) in enumerate(train_dataloader):
            if self.iter > cfg.train.maxiter:
                break

            self.optimizer.zero_grad()

            # only access the first batch as we process one image one time
            for k, v in batch.items():
                batch[k] = v[0]
            for k, v in pre_batch.items():
                pre_batch[k] = v[0]

            batch['iter_val'] = torch.full((1,), self.iter)
            data = cpu_data_to_gpu(
                batch, exclude_keys=EXCLUDE_KEYS_TO_GPU)
            net_output = self.network(**data)

            pre_batch['iter_val'] = torch.full((1,), self.iter)
            pre_data = cpu_data_to_gpu(
                pre_batch, exclude_keys=EXCLUDE_KEYS_TO_GPU)
            pre_net_output = self.network(**pre_data)

            train_loss, loss_dict = self.get_loss(
                net_output=net_output,
                pre_net_output=pre_net_output,
                target_event=pre_data['target_event'])

            train_loss.backward()
            self.optimizer.step()
            loss_dict.update({'train_loss': train_loss.item()})
            if self.iter % cfg.train.log_interval == 0:
                loss_str = f"Loss: {train_loss.item():.4f} ["
                for k, v in loss_dict.items():
                    loss_str += f"{k}: {v:.4f} "
                loss_str += "]"

                log_str = 'Epoch: {} [Iter {}, {}/{} ({:.0f}%), {}] {}'
                log_str = log_str.format(
                    epoch, self.iter,
                    batch_idx * cfg.train.batch_size, len(train_dataloader.dataset),
                    100. * batch_idx / len(train_dataloader),
                    self.timer.log(),
                    loss_str)
                print(log_str)

            is_reload_model = False
            if self.iter in [100, 300, 1000, 2500] or \
                self.iter % cfg.progress.dump_interval == 0:
                coverage = self.progress()
                if self.iter in cfg.train.collapse_check_iters and \
                        coverage < cfg.train.collapse_min_coverage:
                    raise TrainingCollapsed(
                        f'iter {self.iter}: human coverage {coverage:.2e}')

            if torch.isnan(train_loss):
                print("Produce non loss; reload the latest model.")
                self.load_ckpt('latest')
                self.reload_times += 1
                is_reload_model = True
                print(f"Reloaded for {self.reload_times} times!")

            if not is_reload_model:
                if self.iter % cfg.train.save_checkpt_interval == 0:
                    self.save_ckpt('latest')

                if cfg.save_all:
                    if self.iter % cfg.train.save_model_interval == 0:
                        self.save_ckpt(f'iter_{self.iter}', with_optimizer=False)

                self.update_lr(self.optimizer, self.iter)

                self.iter += 1

    def finalize(self):
        self.save_ckpt('latest')

    ######################################################3
    ## Progress

    def progress_begin(self):
        self.network.eval()
        cfg.perturb = 0.

    def progress_end(self):
        self.network.train()
        cfg.perturb = cfg.train.perturb

    def render_full(self, batch):
        ''' render the rays of a progress batch into a full gray image '''
        width, height = batch['img_width'], batch['img_height']
        ray_mask = batch['ray_mask']
        bg = np.array(cfg.bgcolor) / 255.

        batch['iter_val'] = torch.full((1,), self.iter)
        data = cpu_data_to_gpu(
            batch, exclude_keys=EXCLUDE_KEYS_TO_GPU + ['target_rgbs', 'target_event'])
        with torch.no_grad():
            net_output = self.network(**data)

        rendered = np.full((height * width, 3), bg, dtype='float32')
        truth = np.full((height * width, 3), bg, dtype='float32')
        rendered[ray_mask, :] = net_output['rgb'].data.to("cpu").numpy()[..., :1]
        truth[ray_mask, :] = batch['target_rgbs'][..., :1]
        # fraction of the image covered by the (opaque) human
        coverage = float((net_output['alpha'] > 0.5).sum().item()) / (height * width)
        return rendered.reshape((height, width, -1)), truth.reshape((height, width, -1)), coverage

    def progress(self):
        ''' [render | predicted events | gt events | events from gt frames | gt frame] '''
        self.progress_begin()

        print('Evaluate Progress Images ...')
        g, eps, thr = cfg.event.gamma, cfg.event.eps, cfg.event.threshold
        images, coverages = [], []
        for _, (batch, pre_batch) in enumerate(tqdm(self.prog_dataloader)):
            for k, v in batch.items():
                batch[k] = v[0]
            for k, v in pre_batch.items():
                pre_batch[k] = v[0]
            width, height = batch['img_width'], batch['img_height']

            rendered, truth, coverage = self.render_full(batch)
            pre_rendered, pre_truth, _ = self.render_full(pre_batch)
            coverages.append(coverage)

            truth_event = np.zeros((height * width, 3), dtype='float32')
            truth_event[batch['ray_mask']] = pre_batch['target_event'].numpy()[..., :1]
            truth_event = truth_event.reshape((height, width, -1))
            pred_event = (np.log(rendered ** g + eps) - np.log(pre_rendered ** g + eps)) / thr
            computed_event = (np.log(truth ** g + eps) - np.log(pre_truth ** g + eps)) / thr

            images.append(np.concatenate([
                to_8b_image(rendered),
                event_to_rgb(pred_event),
                event_to_rgb(truth_event),
                event_to_rgb(computed_event),
                to_8b_image(truth)], axis=1))

        tiled_image = tile_images(images, imgs_per_row=1)
        Image.fromarray(np.uint8(np.clip(tiled_image, 0, 255))).save(
            os.path.join(cfg.logdir, "prog_{:06}.jpg".format(self.iter)))

        coverage = float(np.mean(coverages))
        print(f'progress: human coverage {coverage:.4f}')
        self.progress_end()
        return coverage

    ######################################################3
    ## Utils

    def save_ckpt(self, name, with_optimizer=True):
        path = Trainer.get_ckpt_path(name)
        print(f"Save checkpoint to {path} ...")
        self.reload_times = 0
        ckpt = {'iter': self.iter, 'network': self.network.state_dict()}
        if with_optimizer:
            ckpt['optimizer'] = self.optimizer.state_dict()
        # write-then-rename so that a crash never leaves a truncated checkpoint
        torch.save(ckpt, path + '.tmp')
        os.replace(path + '.tmp', path)

    def load_ckpt(self, name):
        path = Trainer.get_ckpt_path(name)
        print(f"Load checkpoint from {path} ...")

        ckpt = torch.load(path, map_location='cuda:0')
        self.iter = ckpt['iter'] + 1

        self.network.load_state_dict(ckpt['network'], strict=False)
        self.optimizer.load_state_dict(ckpt['optimizer'])
