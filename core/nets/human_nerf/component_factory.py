import importlib


def _load(module_name, attr):
    return getattr(importlib.import_module(module_name), attr)


def load_positional_embedder(module_name):
    return _load(module_name, 'get_embedder')


def load_canonical_mlp(module_name):
    return _load(module_name, 'CanonicalMLP')


def load_mweight_vol_decoder(module_name):
    return _load(module_name, 'MotionWeightVolumeDecoder')


def load_pose_decoder(module_name):
    return _load(module_name, 'BodyPoseRefiner')


def load_non_rigid_motion_mlp(module_name):
    return _load(module_name, 'NonRigidMotionMLP')
