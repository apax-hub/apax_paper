# Data for the Manuscript: `Apax: A Flexible and Performant Framework For The Development of Machine-Learned Interatomic Potentials`


This repository is organized as follows.
The workflow code and analysis scripts are contained in a separate branches for each experiment.
By checking out the branch and running `dvc pull`, all data and analysis results are pulled from the object storage.
Alternatively, the experiments can be reproduced by running `dvc repro`

`environment.yaml` can be used to create a conda environment with the necessary dependencies via `conda env create -f environment.yml`

- Experiment-branch correspondence:
- Batch Data Selection -> `bal`
- Continuous Learning:
    - 150 Epochs Training -> `cl150_training`
    - 300 Epochs Training -> `cl300_training`
    - 500 Epochs Training -> `cl500_training`
    - Retraining Baseline -> `r1000_training`
    - Emim BF4 RDF calculations -> `emim_rdf_calc`
- Training Parallelization -> `dp1`, ..., `dp8`
- Inference Performance:
      - Jax Performance -> `jax_performance`
      - ASE Performance -> `ase_performance`
- Inference Performance (Li3PO4) and RDF calculations-> `li3po4_rdfs`
- Uncertainty Driven Dynamics -> `udd`
