import ipsuite as ips
import apax.nodes
import numpy as np
import mace_models

project = ips.Project(automatic_node_names=True, remove_existing_graph=False)

mp0 = mace_models.load()

nvt_thermostat = ips.calculators.LangevinThermostat(
    temperature=373, friction=0.001, time_step=0.5
)
nvt_400 = ips.calculators.LangevinThermostat(
    temperature=400, friction=0.001, time_step=0.5
)

temp_oscillator = ips.calculators.TemperatureOscillatingRampModifier(
    start_temperature=373,
    end_temperature=523,
    temperature_amplitude=100,
    num_oscillations=3,
    interval=1,
)

nan_check = ips.analysis.NaNCheck()
temperatur_check = ips.analysis.TemperatureCheck(max_temperature=700)
f_uncertainty_check2 = ips.analysis.ThresholdCheck(
    value = "forces_uncertainty",
    max_value = 3.0,
)

checks = [nan_check, temperatur_check, f_uncertainty_check2]


with project.group("setup"):
    train_data = ips.data_loading.AddData('data/train_atoms.extxyz')
    val_data = ips.data_loading.AddData('data/val_atoms.extxyz')
    geo_opt = ips.data_loading.AddDataH5MD('data/geo_opt_pbc.h5')
    
    train_atoms = train_data.atoms
    val_atoms = val_data.atoms
    
    apax_model = apax.nodes.Apax(
        config=f"config.yaml",
        data=train_atoms,
        validation_data=val_atoms,
    )

    pred = ips.analysis.Prediction(
        data=val_atoms,
        model=apax_model,
        )

    metrics = ips.analysis.PredictionMetrics(
        x=val_atoms, 
        y=pred.atoms,
        )
    
    nvt_md_apax = ips.calculators.ASEMD(
         data=geo_opt.atoms,
         data_id=-1,
         model=apax_model,
         thermostat=nvt_thermostat,
         checks=checks,
         modifiers=[temp_oscillator],
         steps=200_000,
         sampling_rate=50,
         pop_last = True,
         name="apax_sample_md"
     )

    md_samples = nvt_md_apax.atoms
    
for al_idx in range(10):
    with project.group(f"cycle_{al_idx}"):
        
        bal_selection = apax.nodes.BatchKernelSelection(
            data = md_samples,
            train_data = train_atoms,
            models = apax_model,
            base_feature_map = {"name": "ll_grad", "layer_name": "dense_2"},
            selection_method = "max_dist",
            n_configurations = 30,
            # min_distance_threshold=5.0,
            name="bal_selection"
        )
        
        label_strucs = ips.analysis.Prediction(
            model=mp0,
            data=bal_selection.atoms, 
            name="label_data"
        )

        train_selection = ips.configuration_selection.RandomSelection(
            data=label_strucs.atoms,
            n_configurations=20
        )

        train_atoms += train_selection.atoms
        val_atoms += train_selection.excluded_atoms
        
        apax_model = apax.nodes.Apax(
            config=f"config_tl.yaml",
            model=apax_model,
            data=train_atoms,
            validation_data=val_atoms,
        )

        pred = ips.analysis.Prediction(
            data=val_atoms,
            model=apax_model,
            )

        metrics = ips.analysis.PredictionMetrics(
            x=val_atoms, 
            y=pred.atoms,
            )
        
        nvt_md_apax = ips.calculators.ASEMD(
             data=geo_opt.atoms,
             data_id=-1,
             model=apax_model,
             thermostat=nvt_thermostat,
             checks=checks,
             modifiers=[temp_oscillator],
             steps=200_000,
             sampling_rate=50,
             pop_last = True,
             name="apax_sample_md"
        )
        
        md_samples = nvt_md_apax.atoms
        
with project.group("PROD_MD") as data:

    init_struc = ips.data_loading.AddDataH5MD('data/tmp_equip.h5')

    equil = ips.calculators.ASEMD(
            data=init_struc.atoms,
            data_id=-1,
            model=apax_model,
            checks=[],
            thermostat=nvt_400,
            modifiers=[],
            steps=50_000,
            sampling_rate=1000,
            use_momenta=True,
            name="T_MD_373K",
        )

    prod_md = ips.calculators.ASEMD(
            data=equil.atoms,
            data_id=-1,
            model=apax_model,
            checks=[],
            thermostat=nvt_400,
            modifiers=[],
            steps=2_000_000,
            sampling_rate=1000,
            use_momenta=True,
            name="production_MD_373K",
        )
        
project.run()