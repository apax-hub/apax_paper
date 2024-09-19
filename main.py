import ipsuite as ips
from ase import units
import apax.nodes


project = ips.Project(automatic_node_names=True, remove_existing_graph=False)


with project.group("data"):
    train_atoms = ips.data_loading.AddData('train_atoms.extxyz')
    val_atoms = ips.data_loading.AddData('val_atoms.extxyz')

    train_data = ips.configuration_selection.RandomSelection(data=train_atoms.atoms, n_configurations=256)
    val_data = ips.configuration_selection.RandomSelection(data=val_atoms.atoms, n_configurations=128)


names = [
    "gm_bs8",
    "gm_bs32",
    "gm_bs16",
    "gm_bs64",
    "equiv_bs8",
    "equiv_bs16",
    "equiv_bs32",
    "equiv_bs64",
]

configs = [f"configs/{c}.yaml" for c in names]

with project.group("models", "ngpus_1"):
    for name, config in zip(names, configs):
        apax_model = apax.nodes.Apax(
            config=config,
            data=train_atoms.atoms,
            validation_data=val_atoms.atoms,
            name=name,
        )
        
project.build()