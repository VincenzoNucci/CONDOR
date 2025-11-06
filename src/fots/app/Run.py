import os
import json
import numpy as np
import dill as pickle
from RunManyClusters_Fast import Run
from dotenv import load_dotenv
load_dotenv()

datasets = (
    "Experiment_II",
    "Experiment_I",
    "Experiment_III"
)

lenSubsequences_dict = {
    "Experiment_I": {
        "FOTS": [200]
    },
    "Experiment_II": {
        "FOTS": [200]
    },
    "Experiment_III": {
        "FOTS": [450]
    }
}

def load_dataset(dataset_name):
    dataset_path = os.path.join("data", dataset_name)
    dataset = np.loadtxt(dataset_path)
    timeseries = dataset[:, 1:].copy()
    labels = dataset[:, 0].copy()

    return timeseries, labels


def run_on_dataset(dataset_name, similarity_measure):
    print('run_on_dataset')
    print('dataset:', dataset_name)
    print('similarity_measure:', similarity_measure)

    timeseries, labels = load_dataset(dataset_name)

    results_file_txt = dataset_name + '_' + similarity_measure + '.pkl'

    if os.path.exists(results_file_txt):
        os.remove(results_file_txt)

    lenSubsequences = lenSubsequences_dict[dataset_name][similarity_measure]

    results = {}
    for lenSubsequence in lenSubsequences:
        print('lenSubsequence:', lenSubsequence)
        results[lenSubsequence] = {}

        RI, num_clusters, uShapelets, clusters, totalTime, singleTimeAvg, singleTimeStd = Run(timeseries, labels, lenSubsequence, similarity_measure)

        results[lenSubsequence]['RI'] = RI
        results[lenSubsequence]['num_clusters'] = num_clusters
        results[lenSubsequence]['uShapelets'] = uShapelets
        results[lenSubsequence]['clusters'] = clusters
        results[lenSubsequence]['elapsed_total'] = totalTime
        results[lenSubsequence]['elapsed_single_avg'] = singleTimeAvg
        results[lenSubsequence]['elapsed_single_std'] = singleTimeStd
        

        try:
            with open("/app/results/" + results_file_txt, 'wb') as f:
                pickle.dump(results, f)
        except Exception as e:
            print(e)

        print("DONE")


if __name__ == '__main__':
    dataset_name = os.getenv("DATAFILE")
    run_on_dataset(dataset_name, "FOTS")