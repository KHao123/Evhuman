# EvHuman

Official implementation of the **IEEE Transactions on Image Processing (TIP) 2026** paper:

> **EvHuman: Learning Continuous Space-Pose Neural Field of Human in Motion From a Static Event Camera**  
> Kanghao Chen, Xu Zheng, Zeyu Wang, and Lin Wang  
> *IEEE Transactions on Image Processing*, vol. 35, pp. 12179–12192, 2026.  
> [[Paper (IEEE Xplore)]](https://ieeexplore.ieee.org/document/11814426) | [[DOI]](https://doi.org/10.1109/TIP.2026.3753557)

EvHuman learns a canonical neural radiance field of a moving human purely from a
monocular event stream, combining:

* **Event reconstruction loss**: supervises predicted log-intensity differences
  between pairs of timestamps against the accumulated event polarities.
* **Pixel-aligned background representation**: a CNN decodes a learnable latent
  code into a 128 x 128 image-plane grid queried per ray and composited behind
  the human foreground.
* **Time-continuous pose interpolation**: Slerp between sparse pose-prior
  keyframes plus an MLP residual conditioned on a sinusoidal time embedding.

## Repository Structure

```
configs/
  default.yaml                  default network, event model, and training hyper-parameters
  zju_mocap/<id>.yaml           ZJU-MoCap subjects 377, 386, 387, 392, 393, 394
  self_capture/{walk,run}.yaml  real DAVIS-346 captures
core/
  data/events.py                event stream loading, O(log n) integration, time embedding
  data/human_nerf/              training, evaluation, free-view, and T-pose datasets
  nets/human_nerf/              canonical MLP, motion field, pose decoder, background CNN
  train/                        event loss, optimizer, LR schedule, trainer
  utils/                        geometry, camera, rendering, and evaluation utilities
tools/
  eval_input_nr.py              no-reference IQA on input frames (NIQE / BRISQUE / MUSIQ)
  prepare_zju_mocap/            ZJU-MoCap image / SMPL preprocessing scripts and configs
third_parties/                  vendored yacs, LPIPS (VGG weights), and SMPL numpy loader
train.py / eval.py / run.py     training, quantitative evaluation, and qualitative rendering
```

## Installation

Install PyTorch and torchvision matching your CUDA version, then install the
remaining dependencies:

```bash
pip install -r requirements.txt
```

If you plan to run ZJU-MoCap preprocessing (`tools/prepare_zju_mocap/`),
download the neutral SMPL model (`basicModel_neutral_lbs_10_207_0_v1.0.0.pkl`)
from the [SMPL website](https://smpl.is.tue.mpg.de/) and place it at:

```
third_parties/smpl/models/basicModel_neutral_lbs_10_207_0_v1.0.0.pkl
```

## Data Preparation

Place (or symlink) datasets under `dataset/`:

```
dataset/
  zju_mocap/
    <id>/                       training view (camera 0)
    processed/<id>_eval/        22 held-out cameras, every 30th frame
  self_capture/
    s1_walk_romp/               DAVIS-346 normal-motion sequence
    s1_fast_romp/               DAVIS-346 fast-motion sequence
```

Each sequence directory contains `images/`, `masks/`, `cameras.pkl`,
`mesh_infos.pkl`, `canonical_joints.pkl`, and `event_info.pkl`:

* `event_info.pkl` is a Python dict containing:
  * `tE` (`int64`): event timestamps
  * `xE`, `yE` (`int16`): event pixel coordinates
  * `pE` (`int8`): event polarities (`+1` / `-1`)
  * `tF` (`int64`): frame timestamps (pose-prior keyframes)
* For ZJU-MoCap, set `zju_mocap_path` in `tools/prepare_zju_mocap/*.yaml` to
  your local ZJU-MoCap download directory and run:

```bash
python tools/prepare_zju_mocap/prepare_dataset.py --cfg tools/prepare_zju_mocap/392.yaml
python tools/prepare_zju_mocap/prepare_dataset_eval.py --cfg tools/prepare_zju_mocap/392_eval.yaml
```

  Synthetic events for ZJU-MoCap are simulated from the grayscale frames using
  [v2e](https://github.com/SensorsINI/v2e) (`--dvs_params noisy`) and packed
  into `event_info.pkl`. Masks are only used during evaluation and are never
  used for training.

## Usage

### Training

```bash
# ZJU-MoCap (e.g. subject 392)
CUDA_VISIBLE_DEVICES=0 python train.py --cfg configs/zju_mocap/392.yaml

# Real DAVIS capture (walk / run)
CUDA_VISIBLE_DEVICES=0 python train.py --cfg configs/self_capture/walk.yaml

# Resume from the latest checkpoint
CUDA_VISIBLE_DEVICES=0 python train.py --cfg configs/zju_mocap/392.yaml resume True

# Override any config option from the CLI
CUDA_VISIBLE_DEVICES=0 python train.py --cfg configs/zju_mocap/392.yaml train.maxiter 200000 train.lrate_decay 250
```

Ablation switches available via CLI overrides:
* `background.type fixed`: disable the learned pixel-aligned background
* `train.continuous False`: disable continuous-time interpolation (sparse keyframes only)
* `pose_decoder.kick_in_iter 1000000`: Slerp interpolation only (no learned pose residual)

### Evaluation

```bash
# ZJU-MoCap novel views (PSNR / SSIM / LPIPS)
CUDA_VISIBLE_DEVICES=0 python eval.py --cfg configs/zju_mocap/392.yaml

# Real DAVIS capture observed view (NIQE / BRISQUE / MUSIQ + in-mask PSNR / SSIM)
CUDA_VISIBLE_DEVICES=0 python eval.py --cfg configs/self_capture/walk.yaml

# No-reference metrics on raw APS input frames
python tools/eval_input_nr.py --subjects s1_walk_romp s1_fast_romp
```

Evaluation outputs (`metrics.json`, `per_frame.csv`, and side-by-side renders
`images/` showing `[raw | aligned | reference]`) are written to
`experiments/<task>/<subject>/<experiment>/eval/<ckpt>/`.

Because absolute brightness is unobservable from events, `eval.py` fits the
log-space affine alignment `f(I) = exp(a log I + b)` on `I = (x / 255)^2.2`
jointly per sequence (`eval.align: 'sequence'`; per-frame and unaligned metrics
are also logged in `metrics.json`).

### Qualitative Rendering

```bash
# Free-viewpoint orbit around a chosen frame
CUDA_VISIBLE_DEVICES=0 python run.py --type freeview --cfg configs/zju_mocap/392.yaml freeview.frame_idx 128

# Canonical T-pose turntable
CUDA_VISIBLE_DEVICES=0 python run.py --type tpose --cfg configs/zju_mocap/392.yaml

# Evaluation trajectory (raw gray + alpha)
CUDA_VISIBLE_DEVICES=0 python run.py --type movement --cfg configs/zju_mocap/392.yaml
```

## Citation

If you find this work or code useful in your research, please consider citing:

```bibtex
@article{chen2026evhuman,
  author={Chen, Kanghao and Zheng, Xu and Wang, Zeyu and Wang, Lin},
  journal={IEEE Transactions on Image Processing},
  title={EvHuman: Learning Continuous Space-Pose Neural Field of Human in Motion From a Static Event Camera},
  year={2026},
  volume={35},
  pages={12179-12192},
  doi={10.1109/TIP.2026.3753557}
}
```

## Acknowledgements

This codebase builds on [HumanNeRF](https://github.com/chungyiweng/humannerf)
and includes components from [LPIPS](https://github.com/richzhang/PerceptualSimilarity),
[YACS](https://github.com/rbgirshick/yacs), [SMPL](https://smpl.is.tue.mpg.de/),
and [v2e](https://github.com/SensorsINI/v2e).

## License

Released under the [MIT License](LICENSE). Third-party components under
`third_parties/` remain subject to their respective licenses.
