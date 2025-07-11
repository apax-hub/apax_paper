import ipsuite as ips
from ase import units
import apax.nodes


project = ips.Project(automatic_node_names=True, remove_existing_graph=False)


with project.group("models"):
    data = ips.datasets.MD22Dataset(dataset="Ac-Ala3-NHMe")
    train_atoms = ips.configuration_selection.RandomSelection(data=data.atoms, n_configurations=1000)
    val_atoms = ips.configuration_selection.RandomSelection(data=train_atoms.excluded_atoms, n_configurations=100)

    model = apax.nodes.Apax(
        config="configs/config_shallow_pre.yaml",
        data=train_atoms.atoms,
        validation_data=val_atoms.atoms,
    )
    
    model = apax.nodes.Apax(
        config="configs/config_shallow.yaml",
        data=train_atoms.atoms,
        validation_data=val_atoms.atoms,
        model=model,
    )

with project.group("eval"):
    pred = ips.analysis.Prediction(data=val_atoms.atoms, model=model)
    uq = ips.analysis.PredictionMetrics(x=val_atoms.atoms, y=pred.atoms)


thermo = ips.calculators.LangevinThermostat(
    time_step = 0.5,
    temperature = 300,
    # friction = 0.001,
    friction = 0.00001,
)


with project.group("md"):
    md0 = ips.calculators.ASEMD(
        data=train_atoms.atoms,
        thermostat=thermo,
        data_id=0,
        model=model,
        steps=200_000,
        sampling_rate=200,
        # steps=50_000,
        # sampling_rate=200,
        seed=0,
    )


    md_atoms = md0.atoms

    udds = {}
    for factor in [1]:

        model_udd = apax.nodes.ApaxCalibrate(
            model=model,
            validation_data=train_atoms.atoms,
            shared_factor=True,
            batch_size=2,
            transformations={"udd": {"height": 82 * 480.0, "width": 1.2}},
            name=f"model_{factor}",
        )

        md_udd0 = ips.calculators.ASEMD(
            data=train_atoms.atoms,
            thermostat=thermo,
            data_id=0,
            model=model_udd,
            steps=200_000,
            sampling_rate=200,
            dump_rate=10,
            seed=0,
            name=f"udd_{factor}_seed_0",
        )


        udds[factor] = md_udd0.atoms

    combined = md_atoms
    for k,v in udds.items():
        combined = combined +  v


with project.group("analysis"):
    bal = apax.nodes.BatchKernelSelection(
        models=model,
        data=combined,
        train_data=train_atoms.atoms,
        n_configurations = 10,
        processing_batch_size=4,
        base_feature_map = {"name": "ll_grad", "layer_name": "dense_1"},
        name="bal"
    )

project.build()