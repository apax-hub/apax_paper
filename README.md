# Data for the Manuscript: `Apax: A Flexible and Performant Framework For The Development of Machine-Learned Interatomic Potentials`


This repository is organized as follows.
The workflow code and analysis scripts are contained in a separate branches for each experiment.
By checking out the branch and running `dvc pull`, all data and analysis results are pulled from the object storage.
Alternatively, the experiments can be reproduced by running `dvc repro`

`environment.yaml` can be used to create a conda environment with the necessary dependencies via `conda env create -f environment.yml`

- Experiment-branch correspondence:
- Batch Data Selection -> `bal`
- Continuous Learning -> `continuous_learning`
- Training Parallelization -> `dp1`, ..., `dp8`
- Inference Performance (shallow ensembles) -> `perf_bench`
- Inference Performance (Li3PO4) -> `perf_bench_li3po4`
- Uncertainty Driven Dynamics -> `udd`