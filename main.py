import ipsuite as ips
import apax.nodes

seed=0
project = ips.Project(automatic_node_names=True, remove_existing_graph=True)


with project.group("data") as datagrp:
    keys = ["Ac-Ala3-NHMe"]

    datasets = {}
    for key in keys:
        data = ips.datasets.MD22Dataset(key, name=f"{key}_data")
        test = ips.configuration_selection.RandomSelection(data=data.atoms, n_configurations=1000, name=f"{key}_test")
        val = ips.configuration_selection.RandomSelection(data=test.excluded_atoms, n_configurations=100, name=f"{key}_val")
        train = ips.configuration_selection.RandomSelection(data=val.excluded_atoms, n_configurations=1000, name=f"{key}_train")

        datasets[key] = (train, val, test)


with project.group("train") as traingrp:

    for key, data in datasets.items():
        train, val, test = data

        model = apax.nodes.Apax(
            data=train.atoms,
            validation_data=val.atoms,
            config="configs/train.yaml",
            name=f"{key}_model",
        )

        pred = apax.nodes.ApaxBatchPrediction(
            data=test.atoms,
            model=model,
            batch_size=1,
            name=f"{key}_pred",
        )

        metrics = ips.analysis.PredictionMetrics(
            x=pred.atoms,
            y=test.atoms,
            name=f"metrics_{key}",
        )

thermo = ips.calculators.LangevinThermostat(
    time_step=0.5,
    temperature=300,
    friction=0.005,
)

with project.group("md") as mdgrp:

    md = ips.calculators.ASEMD(
        model=model,
        data=train.atoms,
        data_id=0,
        thermostat=thermo,
        steps=20_000,
        sampling_rate=20,
    )
    opt = ips.calculators.ASEGeoOpt(
        model=model,
        data=md.atoms,
        data_id=-1,
        run_kwargs={"fmax": 0.05},
    )

    mds = ips.configuration_selection.UniformArangeSelection(data=md.atoms, step=10)

with project.group("bal") as balgrp:
    selection = apax.nodes.BatchKernelSelection(
        models=model,
        data=mds.atoms + opt.atoms,
        train_data=train.atoms,
        # base_feature_map={"name": "full_grad_rp", "num_rp": 512},
        base_feature_map={"name": "ll_grad", "layer_name": "dense_2"},
        n_configurations=20,
        min_distance_threshold=20.0,
        rank_all=True,
    )


project.build()