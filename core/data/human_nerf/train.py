import os
import re
import math
import pickle

import numpy as np
import cv2
import torch
import torch.utils.data
from scipy.spatial.transform import Slerp
from scipy.spatial.transform import Rotation as R
from scipy.interpolate import interp1d

from core.utils.image_util import load_image
from core.utils.body_util import \
    body_pose_to_body_RTs, \
    get_canonical_global_tfms, \
    approx_gaussian_bone_volumes
from core.utils.camera_util import \
    apply_global_tfm_to_camera, \
    get_rays_from_KRT, \
    rays_intersect_3d_bbox
from core.data.events import EventStream

from configs import cfg


def frame_id_of(frame_name):
    ''' 'frame_000123' / 'camera_02_frame_000123' / '0123' -> 123 '''
    return int(re.search(r'(\d+)$', frame_name).group(1))


class SlerpPoses():
    ''' per-joint Slerp of the 24 SMPL axis-angle rotations '''
    def __init__(self, times, poses):
        self.slerp = []
        for i in range(24):
            pose = [p[3*i:3*i+3] for p in poses]
            self.slerp.append(Slerp(times, R.from_rotvec(pose)))

    def __call__(self, t):
        poses = np.zeros(72).astype('float32')
        for i in range(24):
            poses[3*i:3*i+3] = self.slerp[i](t).as_rotvec()
        return poses


class Dataset(torch.utils.data.Dataset):
    r""" Monocular event dataset.

    Each item is a pair (results, pre_results) for two timestamps
    t_start < t_end; the event integral E(t_start, t_end) of every sampled ray
    is stored in pre_results['target_event'].

    continuous=True  (EvHuman, time-continuous pose interpolation):
        t_end is the timestamp of the current frame, t_start lies a random
        fraction {0.1, ..., 2.0} of a frame before it. Pose / camera / bbox at
        t_start are interpolated from the sparse per-frame pose prior (Slerp
        for rotations, linear otherwise).
    continuous=False (sparse pose prior only / evaluation):
        both timestamps are frame timestamps (previous 1 or 2 frames).
    """
    def __init__(
            self,
            dataset_path,
            keyfilter=None,
            maxframes=-1,
            bgcolor=None,
            ray_shoot_mode='image',
            skip=1,
            continuous=False,
            data_type='train',
            **_):

        print('[Dataset Path]', dataset_path)

        self.dataset_path = dataset_path
        self.image_dir = os.path.join(dataset_path, 'images')
        self.data_type = data_type
        self.evaluation = cfg.evaluation
        self.keyfilter = keyfilter
        self.ray_shoot_mode = ray_shoot_mode
        assert self.ray_shoot_mode == 'image', \
            f"Invalid Ray Shoot Mode: {self.ray_shoot_mode}"

        self.canonical_joints, self.canonical_bbox = \
            self.load_canonical_joints()

        if 'motion_weights_priors' in keyfilter:
            self.motion_weights_priors = \
                approx_gaussian_bone_volumes(
                    self.canonical_joints,
                    self.canonical_bbox['min_xyz'],
                    self.canonical_bbox['max_xyz'],
                    grid_size=cfg.mweight_volume.volume_size).astype('float32')

        self.cameras = self.load_train_cameras()
        self.mesh_infos = self.load_train_mesh_infos()

        framelist = list(self.mesh_infos.keys())[::skip]
        if maxframes > 0:
            framelist = framelist[:maxframes]
        self.framelist = framelist
        self.skip = skip
        print(f' -- Total Frames: {len(self.framelist)}')

        imagepath = os.path.join(self.image_dir, '{}.png'.format(self.framelist[0]))
        orig_img = np.array(load_image(imagepath))
        self.height, self.width = orig_img.shape[:2]

        self.bgcolor = bgcolor
        print(' -- bgcolor: ', self.bgcolor)
        if self.bgcolor is not None:
            self.bgcolor = np.array(self.bgcolor, dtype='float32')

        # pre_results (second timestamp + event integral) are only needed for
        # training and the training progress images
        self.need_pre = not self.evaluation

        self.events = EventStream(
            os.path.join(dataset_path, 'event_info.pkl'),
            height=self.height, width=self.width,
            load_events=self.need_pre)
        # timestamp of every frame in framelist
        self.frame_ts = self.events.tF[[frame_id_of(f) for f in self.framelist]]

        self.continuous = continuous and not self.evaluation
        print(' -- continuous: ', self.continuous)
        if self.continuous:
            self.build_interpolators()

    def build_interpolators(self):
        kind = 'linear'
        tF = self.frame_ts.astype('float64')
        frames = self.framelist
        assert np.all(np.diff(tF) > 0), 'frame timestamps must be increasing'

        intrinsics = [self.cameras[f]['intrinsics'][:3, :3] for f in frames]
        trans = [self.cameras[f]['extrinsics'][:3, 3] for f in frames]
        rot = [self.cameras[f]['extrinsics'][:3, :3] for f in frames]
        self.cameras_interpolator = {
            'intrinsics': interp1d(x=tF, y=intrinsics, axis=0, kind=kind, bounds_error=True),
            'trans': interp1d(x=tF, y=trans, axis=0, kind=kind, bounds_error=True),
            'rot': Slerp(tF, R.from_matrix(rot))
        }

        poses = [self.mesh_infos[f]['poses'].astype('float32') for f in frames]
        dst_tpose_joints = [self.mesh_infos[f]['tpose_joints'].astype('float32') for f in frames]
        bbox_max = [self.mesh_infos[f]['bbox']['max_xyz'].copy() for f in frames]
        bbox_min = [self.mesh_infos[f]['bbox']['min_xyz'].copy() for f in frames]
        Rh = [self.mesh_infos[f]['Rh'].astype('float32') for f in frames]
        Th = [self.mesh_infos[f]['Th'].astype('float32') for f in frames]
        self.mesh_infos_interpolator = {
            'poses': SlerpPoses(tF, poses),
            'tpose_joints': interp1d(x=tF, y=dst_tpose_joints, axis=0, kind=kind, bounds_error=True),
            'bbox_max': interp1d(x=tF, y=bbox_max, axis=0, kind=kind, bounds_error=True),
            'bbox_min': interp1d(x=tF, y=bbox_min, axis=0, kind=kind, bounds_error=True),
            'Rh': Slerp(tF, R.from_rotvec(Rh)),
            'Th': interp1d(x=tF, y=Th, axis=0, kind=kind, bounds_error=True),
        }
        # fractional position in framelist -> timestamp
        self.ts_interpolator = interp1d(
            x=np.arange(len(frames)), y=tF, kind=kind, bounds_error=True)

    def load_canonical_joints(self):
        cl_joint_path = os.path.join(self.dataset_path, 'canonical_joints.pkl')
        with open(cl_joint_path, 'rb') as f:
            cl_joint_data = pickle.load(f)
        canonical_joints = cl_joint_data['joints'].astype('float32')
        canonical_bbox = self.skeleton_to_bbox(canonical_joints)

        return canonical_joints, canonical_bbox

    def load_train_cameras(self):
        with open(os.path.join(self.dataset_path, 'cameras.pkl'), 'rb') as f:
            cameras = pickle.load(f)
        return cameras

    @staticmethod
    def skeleton_to_bbox(skeleton):
        min_xyz = np.min(skeleton, axis=0) - cfg.bbox_offset
        max_xyz = np.max(skeleton, axis=0) + cfg.bbox_offset

        return {
            'min_xyz': min_xyz,
            'max_xyz': max_xyz
        }

    def load_train_mesh_infos(self):
        with open(os.path.join(self.dataset_path, 'mesh_infos.pkl'), 'rb') as f:
            mesh_infos = pickle.load(f)

        for frame_name in mesh_infos.keys():
            bbox = self.skeleton_to_bbox(mesh_infos[frame_name]['joints'])
            mesh_infos[frame_name]['bbox'] = bbox

        return mesh_infos

    def query_dst_skeleton(self, frame_name):
        return {
            'poses': self.mesh_infos[frame_name]['poses'].astype('float32'),
            'dst_tpose_joints': \
                self.mesh_infos[frame_name]['tpose_joints'].astype('float32'),
            'bbox': self.mesh_infos[frame_name]['bbox'].copy(),
            'Rh': self.mesh_infos[frame_name]['Rh'].astype('float32'),
            'Th': self.mesh_infos[frame_name]['Th'].astype('float32')
        }

    def query_dst_skeleton_at(self, ts):
        interp = self.mesh_infos_interpolator
        return {
            'poses': interp['poses'](ts),
            'dst_tpose_joints': interp['tpose_joints'](ts),
            'bbox': {'min_xyz': interp['bbox_min'](ts),
                     'max_xyz': interp['bbox_max'](ts)},
            'Rh': interp['Rh'](ts).as_rotvec(),
            'Th': interp['Th'](ts)
        }

    def query_camera(self, frame_name):
        K = self.cameras[frame_name]['intrinsics'][:3, :3].copy()
        E = self.cameras[frame_name]['extrinsics']
        return K, E

    def query_camera_at(self, ts):
        K = self.cameras_interpolator['intrinsics'](ts)
        E = np.eye(4)
        E[:3, 3] = self.cameras_interpolator['trans'](ts)
        E[:3, :3] = self.cameras_interpolator['rot'](ts).as_matrix()
        return K, E

    def load_image(self, frame_name, bg_color=None):
        imagepath = os.path.join(self.image_dir, '{}.png'.format(frame_name))
        orig_img = np.array(load_image(imagepath))
        # events only encode brightness: work on grayscale (replicated to 3ch)
        orig_img = cv2.cvtColor(orig_img, cv2.COLOR_BGR2GRAY)
        orig_img = np.tile(orig_img[:, :, None], (1, 1, 3))

        maskpath = os.path.join(self.dataset_path,
                                'masks',
                                '{}.png'.format(frame_name))
        if os.path.isfile(maskpath):
            alpha_mask = np.array(load_image(maskpath))
            alpha_mask = alpha_mask / 255.
        else:
            alpha_mask = np.ones_like(orig_img)

        if self.evaluation:
            # masks are only used to build the evaluation reference
            if bg_color is None:
                bg_color = np.zeros(3, dtype='float32')
            img = alpha_mask * orig_img + (1.0 - alpha_mask) * bg_color[None, None, :]
        else:
            img = orig_img
        if cfg.resize_img_scale != 1.:
            img = cv2.resize(img, None,
                             fx=cfg.resize_img_scale,
                             fy=cfg.resize_img_scale,
                             interpolation=cv2.INTER_LANCZOS4)
            alpha_mask = cv2.resize(alpha_mask, None,
                                    fx=cfg.resize_img_scale,
                                    fy=cfg.resize_img_scale,
                                    interpolation=cv2.INTER_LINEAR)

        return img, alpha_mask

    def __len__(self):
        return len(self.framelist)

    def sample_timestamps(self, idx_r):
        ''' returns (start_ts, end_ts, pre_frame_name, use_interpolation) '''
        end_ts = int(self.frame_ts[idx_r])
        if self.continuous:
            winsize = self.skip * np.random.choice(list(range(1, 21, 1)), 1)[0] / 10
            pre_pos = max(idx_r - winsize, 0.)
            start_ts = int(self.ts_interpolator(pre_pos).item())
            pre_frame_name = self.framelist[math.floor(pre_pos)]
            return start_ts, end_ts, pre_frame_name, True

        winsize = np.random.randint(1, 3)
        pre_pos = max(idx_r - winsize, 0)
        start_ts = int(self.frame_ts[pre_pos])
        return start_ts, end_ts, self.framelist[pre_pos], False

    def build_view(self, frame_name, ts, use_interpolation, H, W):
        ''' skeleton + camera rays of one timestamp '''
        if use_interpolation:
            skel = self.query_dst_skeleton_at(ts)
            K, E = self.query_camera_at(ts)
        else:
            skel = self.query_dst_skeleton(frame_name)
            K, E = self.query_camera(frame_name)
        K[:2] *= cfg.resize_img_scale

        # world -> SMPL-local camera (the body is assumed not rotated/translated)
        E = apply_global_tfm_to_camera(E=E, Rh=skel['Rh'], Th=skel['Th'])
        rays_o, rays_d = get_rays_from_KRT(H, W, K, E[:3, :3], E[:3, 3])
        return skel, rays_o.reshape(-1, 3), rays_d.reshape(-1, 3)

    def pack_body(self, results, skel):
        if 'motion_bases' in self.keyfilter:
            dst_Rs, dst_Ts = body_pose_to_body_RTs(
                    skel['poses'], skel['dst_tpose_joints'])
            cnl_gtfms = get_canonical_global_tfms(self.canonical_joints)
            results.update({
                'dst_Rs': dst_Rs,
                'dst_Ts': dst_Ts,
                'cnl_gtfms': cnl_gtfms
            })

        if 'motion_weights_priors' in self.keyfilter:
            results['motion_weights_priors'] = self.motion_weights_priors.copy()

        # get the bounding box of canonical volume
        if 'cnl_bbox' in self.keyfilter:
            min_xyz = self.canonical_bbox['min_xyz'].astype('float32')
            max_xyz = self.canonical_bbox['max_xyz'].astype('float32')
            results.update({
                'cnl_bbox_min_xyz': min_xyz,
                'cnl_bbox_max_xyz': max_xyz,
                'cnl_bbox_scale_xyz': 2.0 / (max_xyz - min_xyz)
            })
            assert np.all(results['cnl_bbox_scale_xyz'] >= 0)

        if 'dst_posevec_69' in self.keyfilter:
            # 1. ignore global orientation
            # 2. add a small value to avoid all zeros
            results['dst_posevec'] = skel['poses'][3:] + 1e-2

    def __getitem__(self, idx_r):
        frame_name = self.framelist[idx_r]
        start_ts, end_ts, pre_frame_name, use_interp = self.sample_timestamps(idx_r)
        assert start_ts <= end_ts

        # the event loss never looks at frame pixels: training skips decoding them
        load_frames = self.data_type != 'train'
        H = int(round(self.height * cfg.resize_img_scale))
        W = int(round(self.width * cfg.resize_img_scale))
        if load_frames:
            img, _ = self.load_image(frame_name, self.bgcolor)
            img = (img / 255.).astype('float32')
            assert img.shape[:2] == (H, W)
        else:
            img = np.zeros((H, W, 3), dtype='float32')

        # the current frame always sits on a pose-prior keyframe
        skel, rays_o, rays_d = self.build_view(frame_name, end_ts, False, H, W)
        ray_img = img.reshape(-1, 3)

        # (selected N_samples, ), (selected N_samples, ), (N_samples, )
        near, far, ray_mask = rays_intersect_3d_bbox(skel['bbox'], rays_o, rays_d)
        rays_o = rays_o[ray_mask]
        rays_d = rays_d[ray_mask]
        ray_img = ray_img[ray_mask]
        near = near[:, None].astype('float32')
        far = far[:, None].astype('float32')

        # normalized pixel coordinates used to query the pixel-aligned background
        uv = np.mgrid[:H, :W]
        uv = uv.transpose(1, 2, 0).astype(np.float32)
        uv = uv.reshape(-1, 2) / np.array([H, W])[None, :]
        uv = uv[ray_mask]

        if self.need_pre:
            if load_frames:
                pre_img, _ = self.load_image(pre_frame_name, self.bgcolor)
                pre_img = (pre_img / 255.).astype('float32')
            else:
                pre_img = img
            pre_skel, pre_rays_o, pre_rays_d = self.build_view(
                pre_frame_name, start_ts, use_interp, H, W)
            # both timestamps are rendered for the same set of pixels
            pre_rays_o = pre_rays_o[ray_mask]
            pre_rays_d = pre_rays_d[ray_mask]
            pre_ray_img = pre_img.reshape(-1, 3)[ray_mask]

            event_target = self.events.integrate(start_ts, end_ts)
            if cfg.resize_img_scale != 1.:
                event_target = cv2.resize(event_target, None,
                                          fx=cfg.resize_img_scale,
                                          fy=cfg.resize_img_scale,
                                          interpolation=cv2.INTER_NEAREST)
            ray_event = event_target.reshape(-1, 1)[ray_mask]

        if self.data_type == 'train':
            pnum = rays_o.shape[0]
            select_inds = (torch.rand(pnum) < float(cfg.train.n_rays) / float(pnum)).numpy()
            rays_o, rays_d, ray_img = rays_o[select_inds], rays_d[select_inds], ray_img[select_inds]
            near, far, uv = near[select_inds], far[select_inds], uv[select_inds]
            pre_rays_o, pre_rays_d = pre_rays_o[select_inds], pre_rays_d[select_inds]
            pre_ray_img, ray_event = pre_ray_img[select_inds], ray_event[select_inds]

        results = {
            'frame_name': frame_name,
            'event_ts': self.events.embed_time(end_ts),
            'img_width': W,
            'img_height': H,
            'ray_mask': ray_mask,
            'rays': np.stack([rays_o, rays_d], axis=0),
            'near': near,
            'far': far,
            'uv': uv,
            'target_rgbs': ray_img,
        }
        if self.bgcolor is not None:
            results['bgcolor'] = self.bgcolor
        self.pack_body(results, skel)

        if not self.need_pre:
            return results, {}

        pre_results = {
            'frame_name': pre_frame_name,
            'event_ts': self.events.embed_time(start_ts),
            'img_width': W,
            'img_height': H,
            'ray_mask': ray_mask,
            'rays': np.stack([pre_rays_o, pre_rays_d], axis=0),
            'near': near,
            'far': far,
            'uv': uv,
            'target_event': ray_event,
            'target_rgbs': pre_ray_img,
        }
        if self.bgcolor is not None:
            pre_results['bgcolor'] = self.bgcolor
        self.pack_body(pre_results, pre_skel)

        return results, pre_results
