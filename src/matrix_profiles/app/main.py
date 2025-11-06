import os
import time
import stumpy
from stumpy import config
import dill as pickle
import numpy as np
from sklearn.metrics import rand_score
from dotenv import load_dotenv

load_dotenv()

def run_matrix_profiles(data, labels, out_prefix):
    m = data.shape[1]
    n = data.shape[0]
    np.random.seed(208478)
    Ts = data.ravel()
    y_true = labels.flatten()
    y_pred = np.zeros_like(y_true, dtype=int)
    single_execs = []


    config.STUMPY_EXCL_ZONE_DENOM = 1 # set stride equal to m
    start = time.time()
    mp = stumpy.stump(Ts, m) # compute matrix profile of timeseries
    max_distance = mp[:, 0].max()
    motifs_p, motifs_idx = stumpy.motifs(
        Ts, mp[:, 0], min_neighbors=1, max_matches=10, max_motifs=len(set(y_true)), max_distance=float(max_distance)
    ) # discover top-10 matches for 10 motifs for Ts
    # take earliest motif in the 10 matches
    motif_partial_time = time.time() - start
    subsequence_idx = motifs_idx[:, 1:].min(1)
    # assign to each motif a change behavior
    n_motifs = len(subsequence_idx)
    print(f"Found {n_motifs} motifs in Ts")
    for k in range(n_motifs):
        start_partial = time.time()
        Q = Ts[subsequence_idx[k]: subsequence_idx[k] + m]
        matches_p = stumpy.match(Q, Ts, max_distance=float(max_distance))
        idx = np.array(matches_p[:, 1] // m, dtype=int)
        y_pred[idx] = k+1
        single_execs.append(time.time() - start_partial)
    elapsed = time.time() - start

    avg = (np.sum(single_execs) + motif_partial_time) / n
    single_exec_time = avg
    single_exec_std = np.sqrt(1/n * np.sum(((np.array(single_execs) - avg) + motif_partial_time)**2)) / n

    if not os.path.exists("Results"):
        os.mkdir("Results")
        
    pickle.dump({
        'rand_score': rand_score(y_true, y_pred),
        'labels': y_pred,
        'elapsed_total': elapsed,
        'elapsed_single_avg': single_exec_time,
        'elapsed_single_std': single_exec_std
    }, open(f"/app/results/{out_prefix}_matrix_profile.pkl", "wb"))


if __name__ == '__main__':
    DATAFILE=os.getenv('DATAFILE')
    datapath = f"data/{DATAFILE}"
    data = np.loadtxt(datapath)
    run_matrix_profiles(data[:, 1:], data[:, 0], DATAFILE)