import pickle

import numpy as np


class EventStream(object):
    r""" Event stream of one sequence (event_info.pkl).

    event_info.pkl stores
        tE, xE, yE, pE : per-event timestamp / pixel / polarity (+1, -1)
        tF             : timestamp of every video frame (pose-prior keyframes)
    Timestamps may be relative (synthetic ZJU-MoCap, tF[0] == 0) or absolute
    (DAVIS recordings, tF[0] ~ 1.7e15 us).
    """
    # time embedding: t is normalized to [0, 1] over the sequence and scaled by
    # TS_SCALE before the sinusoidal encoding of the pose decoder
    TS_SCALE = 16 * np.pi

    def __init__(self, path, height, width, load_events=True):
        with open(path, 'rb') as f:
            info = pickle.load(f)

        self.height, self.width = height, width
        self.tF = np.asarray(info['tF'], dtype=np.int64)
        self.t_begin = int(self.tF[0])
        self.t_end = int(self.tF[-1])

        if not load_events:
            return

        tE = np.asarray(info['tE'], dtype=np.int64)
        xE = np.asarray(info['xE'], dtype=np.int16)
        yE = np.asarray(info['yE'], dtype=np.int16)
        pE = np.asarray(info['pE'], dtype=np.int8)
        del info

        # the simulator does not write events in strict temporal order;
        # sort once so that any time window is a contiguous slice
        if np.any(tE[1:] < tE[:-1]):
            order = np.argsort(tE, kind='stable')
            tE, xE, yE, pE = tE[order], xE[order], yE[order], pE[order]
        self.tE, self.xE, self.yE, self.pE = tE, xE, yE, pE

    def embed_time(self, ts):
        t = (float(ts) - self.t_begin) / float(self.t_end - self.t_begin)
        return np.array(self.TS_SCALE * t, dtype='float32').reshape(-1, 1)

    def integrate(self, t_start, t_stop):
        ''' sum of polarities of the events with t_start <= t < t_stop,
            returns an (H, W) float32 image '''
        i0 = np.searchsorted(self.tE, t_start, side='left')
        i1 = np.searchsorted(self.tE, t_stop, side='left')
        index = self.yE[i0:i1].astype(np.int64) * self.width \
            + self.xE[i0:i1].astype(np.int64)
        acc = np.bincount(index, weights=self.pE[i0:i1],
                          minlength=self.height * self.width)
        return acc.reshape(self.height, self.width).astype('float32')
