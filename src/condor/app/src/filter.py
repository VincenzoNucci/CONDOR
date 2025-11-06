import pandas as pd
from skimage.restoration import denoise_tv_chambolle

class TVDenoise:
    def __init__(self, ws, ws_rolling, threshold=1.) -> None:
        #self.matrix_filter = np.r_[np.zeros((ws//2,)), np.ones((ws//2,))]
        self.signals = []
        self.intervals = []
        self.ws = ws
        self.ws_rolling = ws_rolling
        self.threshold = threshold
        self.warning_flag = False
        self.actual_flag = False
        self.actual_index = 0
        self.n_points = 0
        self.cnt = 0

    def update(self, x, weight=0.1):
        """x is a frobenius curve"""
        self.n_points += 1
        if self.n_points < self.ws+self.ws_rolling:
            # self.signals.append(0.)
            return [0.] * self.n_points
        filt = denoise_tv_chambolle(x, weight=weight)
        # return filt
        # this is pre-update rolling series, update at end of method
        # if conv[-1] - self.s.mean() > self.threshold * self.s.std():
        mu = pd.Series(filt[self.ws:]).rolling(window=self.ws_rolling).mean().iloc[self.n_points-self.ws-1]
        std = pd.Series(filt[self.ws:]).rolling(window=self.ws_rolling).std().iloc[self.n_points-self.ws-1]
        if filt[-1] - mu > self.threshold * std:
            self.warning_flag = True
            self.cnt = 0

        if self.warning_flag:
            if filt[-1] < mu:
                if self.cnt > 0:
                    self.cnt -= 1
                    # self.signals.append(0.5)
                else:
                    # self.signals.append(0.)
                    self.warning_flag = False
                    self.cnt = 0
                    if self.actual_flag and (self.n_points - self.actual_index) >= int(self.ws / 2):
                        self.intervals.append((self.actual_index-1, self.n_points))
                    self.actual_flag = False
            else:
                if not self.actual_flag:
                    self.actual_flag = True
                    self.actual_index = self.n_points
                self.cnt += 1
                # self.signals.append(0.5)
        else:
            pass
            # self.signals.append(0.)
        return filt

    def has_change(self):
        return self.warning_flag

    def get_k(self):
        return len(self.intervals)
    
    def get_intervals(self):
        return self.intervals
