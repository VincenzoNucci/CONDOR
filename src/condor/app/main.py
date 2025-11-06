import time
import os
import dill as pickle
from dotenv import load_dotenv
from tqdm import tqdm
from src.norm import *
from src.filter import TVDenoise
from sklearn.metrics import rand_score
load_dotenv()

if __name__ == "__main__":
    data_file_name = os.getenv("DATAFILE")
    weight = float(os.getenv("WEIGHT", 0.1))
    ws = int(os.getenv("WINDOW_SIZE", 250))
    ws_rolling = int(os.getenv("ROLLING_SIZE", 100))
    threshold = float(os.getenv("THRESHOLD", 1))
    stride = int(os.getenv("STRIDE", 1))

    timing1 = []
    timing4 = []
    timing5 = []
    timing6 = []
    filter_timing1 = []
    filter_timing4 = []
    filter_timing5 = []
    filter_timing6 = []

    data = np.loadtxt("data/" + data_file_name)
    y = data[:, 0]
    data = data[:, 1:]
    
    frob1 = FrobeniusCorrelation(ws, stride=stride)
    # frob2 = SlidingFrobeniusDTW(ws, stride=stride)
    # frob3 = SlidingFrobeniusMI(ws, stride=stride)
    frob4 = SpectralCorrelation(ws, stride=stride)
    frob5 = EnergyCorrelation(ws, weight=1, stride=stride)
    frob6 = CutCorrelation(ws, stride=stride)
    filt1 = TVDenoise(ws, ws_rolling, threshold=threshold)
    # filt2 = TVDenoise(ws, ws_rolling, threshold=threshold)
    # filt3 = TVDenoise(ws, ws_rolling, threshold=threshold)
    filt4 = TVDenoise(ws, ws_rolling, threshold=threshold)
    filt5 = TVDenoise(ws, ws_rolling, threshold=threshold)
    filt6 = TVDenoise(ws, ws_rolling, threshold=threshold)
    K = []

    for ts in tqdm(data):
        time1 = time.time()
        frob1.update(ts)
        elapsed1 = time.time() - time1
        timing1.append(elapsed1)
        # frob2.update(ts)
        # frob3.update(ts)
        time4 = time.time()
        frob4.update(ts)
        elapsed4 = time.time() - time4
        timing4.append(elapsed4)

        time5=time.time()
        frob5.update(ts)
        elapsed5 = time.time() - time5
        timing5.append(elapsed5)
           
        time6 = time.time()
        frob6.update(ts)
        elapsed6 = time.time() - time6
        timing6.append(elapsed6)
        
        F1 = frob1.getfrob()
        # F2 = frob2.getfrob()
        # F3 = frob3.getfrob()
        F4 = frob4.getfrob()
        F5 = frob5.getfrob()
        F6 = frob6.getfrob()
        
        time1 = time.time()
        FF1 = filt1.update(F1, weight=weight)
        elapsed1 = time.time() - time1
        filter_timing1.append(elapsed1)

        time4 = time.time()
        FF4 = filt4.update(F4, weight=weight)
        elapsed4 = time.time() - time4
        filter_timing4.append(elapsed4)

        time5 = time.time()
        FF5 = filt5.update(F5, weight=weight)
        elapsed5 = time.time() - time5
        filter_timing5.append(elapsed5)

        time6 = time.time()
        FF6 = filt6.update(F6, weight=weight)
        elapsed6 = time.time() - time6
        filter_timing6.append(elapsed6)

    labels1 = []
    i = 0
    start = 0
    for interv in filt1.get_intervals():
        labels1.extend([i] * (interv[0] - start))
        i += 1
        start = interv[0]
    labels1.extend([i] * (len(data) - start))

    labels4 = []
    i = 0
    start = 0
    for interv in filt4.get_intervals():
        labels4.extend([i] * (interv[0] - start))
        i += 1
        start = interv[0]
    labels4.extend([i-1] * (len(data) - start))

    labels5 = []
    i = 0
    start = 0
    for interv in filt5.get_intervals():
        labels5.extend([i] * (interv[0] - start))
        i += 1
        start = interv[0]
    labels5.extend([i-1] * (len(data) - start))

    labels6 = []
    i = 0
    start = 0
    for interv in filt6.get_intervals():
        labels6.extend([i] * (interv[0] - start))
        i += 1
        start = interv[0]
    labels6.extend([i-1] * (len(data) - start))



    frob1_results = {
        'params': {
            'data': data_file_name,
            'weight': weight,
            'ws': ws,
            'ws_rolling': ws_rolling,
            "threshold": threshold,
            "stride": stride
        },
        'norm': F1,
        'filter': FF1,
        'intervals': filt1.get_intervals(),
        'elapsed_single_no_filter': np.mean(timing1),
        'elapsed_single_no_filter_std': np.std(timing1),
        'elapsed_total_no_filter': np.sum(timing1),
        'elapsed_single_filter_only': np.mean(filter_timing1),
        'elapsed_single_filter_only_std': np.std(filter_timing1),
        'elapsed_single_and_filter': (np.array(timing1) + np.array(filter_timing1)).mean(),
        'elapsed_single_and_filter_std': (np.array(timing1) + np.array(filter_timing1)).std(),
        'elapsed_single_and_filter_total': (np.array(timing1) + np.array(filter_timing1)).sum(),
        'labels': labels1,
        'rand_score': rand_score(y, labels1)
    }

    frob4_results = {
        'params': {
            'data': data_file_name,
            'weight': weight,
            'ws': ws,
            'ws_rolling': ws_rolling,
            "threshold": threshold,
            "stride": stride
        },
        'norm': F4,
        'filter': FF4,
        'intervals': filt4.get_intervals(),
        'elapsed_single_no_filter': np.mean(timing4),
        'elapsed_single_no_filter_std': np.std(timing4),
        'elapsed_total_no_filter': np.sum(timing4),
        'elapsed_single_filter_only': np.mean(filter_timing4),
        'elapsed_single_filter_only_std': np.std(filter_timing4),
        'elapsed_single_and_filter': (np.array(timing4) + np.array(filter_timing4)).mean(),
        'elapsed_single_and_filter_std': (np.array(timing4) + np.array(filter_timing4)).std(),
        'elapsed_single_and_filter_total': (np.array(timing4) + np.array(filter_timing4)).sum(),
        'labels': labels4,
        'rand_score': rand_score(y, labels4)
    }

    frob5_results = {
        'params': {
            'data': data_file_name,
            'weight': weight,
            'ws': ws,
            'ws_rolling': ws_rolling,
            "threshold": threshold,
            "stride": stride
        },
        'norm': F5,
        'filter': FF5,
        'intervals': filt5.get_intervals(),
        'elapsed_single_no_filter': np.mean(timing5),
        'elapsed_single_no_filter_std': np.std(timing5),
        'elapsed_total_no_filter': np.sum(timing5),
        'elapsed_single_filter_only': np.mean(filter_timing5),
        'elapsed_single_filter_only_std': np.std(filter_timing5),
        'elapsed_single_and_filter': (np.array(timing5) + np.array(filter_timing5)).mean(),
        'elapsed_single_and_filter_std': (np.array(timing5) + np.array(filter_timing5)).std(),
        'elapsed_single_and_filter_total': (np.array(timing5) + np.array(filter_timing5)).sum(),
        'labels': labels5,
        'rand_score': rand_score(y, labels5)
    }

    frob6_results = {
        'params': {
            'data': data_file_name,
            'weight': weight,
            'ws': ws,
            'ws_rolling': ws_rolling,
            "threshold": threshold,
            "stride": stride
        },
        'norm': F6,
        'filter': FF6,
        'intervals': filt6.get_intervals(),
        'elapsed_single_no_filter': np.mean(timing6),
        'elapsed_single_no_filter_std': np.std(timing6),
        'elapsed_total_no_filter': np.sum(timing6),
        'elapsed_single_filter_only': np.mean(filter_timing6),
        'elapsed_single_filter_only_std': np.std(filter_timing6),
        'elapsed_single_and_filter': (np.array(timing6) + np.array(filter_timing6)).mean(),
        'elapsed_single_and_filter_std': (np.array(timing6) + np.array(filter_timing6)).std(),
        'elapsed_single_and_filter_total': (np.array(timing6) + np.array(filter_timing6)).sum(),
        'labels': labels6,
        'rand_score': rand_score(y, labels6)
    }

    pickle.dump(frob1_results, open("/app/results/frobenius_results.pkl", "wb"))
    pickle.dump(frob4_results, open("/app/results/spectral_results.pkl", "wb"))
    pickle.dump(frob5_results, open("/app/results/energy_results.pkl", "wb"))
    pickle.dump(frob6_results, open("/app/results/cutnorm_results.pkl", "wb"))

