import numpy as np
from abc import ABC, abstractmethod
from tslearn.metrics import cdist_dtw
from pyinform import mutual_info
from cutnorm import compute_cutnorm

class SlidingFrobenius(ABC):
    def __init__(self, ws=50, stride=1):
        self.idx = -1
        self.queue = []
        self.dist = [np.nan]
        self.ws = ws
        self.stride = stride

    @abstractmethod
    def compute_correlation(self, X, first=True):
        pass

    @abstractmethod
    def compute_norm(self, W1, W2, **kwargs):
        pass

    def update(self, x):
        self.idx += 1
        self.queue.append(x)

        if len(self.queue) == self.ws + self.stride:
            W1 = self.compute_correlation(self.queue[0:self.ws], first=True)
            W2 = self.compute_correlation(self.queue[self.stride:self.ws+self.stride], first=False)
            U = self.compute_norm(W1, W2)
            self.dist.append(U)

            for _ in range(self.stride):
                self.queue.pop(0)
        else:
            self.dist.append(self.dist[-1])

    def getfrob(self):
        return np.asarray(self.dist)

class FrobeniusCorrelation(SlidingFrobenius):
    def __init__(self, ws=50, stride=1):
        super().__init__(ws=ws, stride=stride)
        self.nc = np.sqrt(2 * 4 * ((self.ws * self.stride) - ((self.stride + 1) * self.stride)/2))

    # def vcorrcoef(self, X, first=True):
    #     if first:
    #         return np.corrcoef(X, rowvar=True)[:self.stride]
    #     else:
    #         return np.corrcoef(X, rowvar=True)[-self.stride:]

    def compute_correlation(self, X, first=True):
        kccm = np.corrcoef(X, rowvar=True)
        if first:
            return kccm
        else:
            F = kccm[::-1,::-1]
            Z = np.zeros_like(kccm)
            Z[:,:self.stride] = np.r_[F[:self.stride,:self.stride], F[self.stride:,:self.stride][::-1]]
            Z[:self.stride,:] = np.c_[F[:self.stride,:self.stride], F[:self.stride,self.stride:][:,::-1]]
            Z[self.stride:,self.stride:] = kccm[:-self.stride,:-self.stride]
            return Z
            # return np.roll(kccm, shift=self.stride, axis=1)


    def compute_norm(self, W1, W2, **kwargs):
        R = np.sum((W1-W2)**2)
        U = np.sqrt(R)
        U /= self.nc
        return U
    
class FrobeniusDTW(FrobeniusCorrelation):

    def compute_correlation(self, X, first=True):
        if first:
            X1 = X[:self.stride]
        else:
            X1 = X[-self.stride:]
        
        d = self.ws * np.array(X).max(1)

        mat = cdist_dtw(X1, X, global_constraint='sakoe_chiba', sakoe_chiba_radius=3, n_jobs=-1)

        return (d - mat)/d


class SpectralCorrelation(SlidingFrobenius):
    def __init__(self, ws=50, stride=1):
        super().__init__(ws, stride)

    def compute_correlation(self, X, first=True):
        return np.corrcoef(X, rowvar=True)

    def compute_norm(self, W1, W2, **kwargs):
        nc = max(np.linalg.eigvalsh(W1)) # normalizing constant is largest eigenvalue of first matrix
        R = np.linalg.norm(W1-W2, ord=2) # ord=2 means spectral norm
        U = R / nc
        return U

    
class EnergyCorrelation(SlidingFrobenius):
    def __init__(self, ws=50, weight=0.5, stride=1):
        super().__init__(ws=ws, stride=stride)
        self.weight=weight
        W = np.eye(ws) * self.weight
        self.Q = np.sqrt(W)
        self.P = np.linalg.inv(self.Q)
        #self.nc = np.sqrt(2 * 4 * ((self.ws * self.stride) - ((self.stride + 1) * self.stride)/2))

    def compute_correlation(self, X, first=True):
        return np.corrcoef(X, rowvar=True)

    def compute_norm(self, W1, W2, **kwargs):
        Diff = W1-W2
        nc = max(np.linalg.eigvalsh(W1))
        U = np.linalg.norm(self.Q @ Diff @ self.P)
        return U / nc
    

class FrobeniusMutualInfo(FrobeniusCorrelation):
    
    def compute_correlation(self, X, first=True):
        # normalize to avoid negative values in timeseries
        if first:
            start = 0
            stop = self.stride
        else:
            start = -self.stride
            stop = 0

        mat = np.zeros((self.stride, self.ws))

        for i in range(start, stop):
            for j in range(0, self.ws):
                mat[i, j] = mutual_info(X[i], X[j])

        return mat
    
class CutCorrelation(SlidingFrobenius):
    
    def compute_correlation(self, X, first=True):
        return np.corrcoef(X, rowvar=True)

    def compute_norm(self, W1, W2, **kwargs):
        #R = (W1-W2)**2
        #w1 = w2 = 0.5 * np.ones((len(W1),))
        U, _, _ = compute_cutnorm(W1, W2)
        return U

