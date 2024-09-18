import ipsuite as ips
from ase import units
import apax.nodes


project = ips.Project(automatic_node_names=True, remove_existing_graph=False)

with project.group("load_model"):
    train_atoms = ips.data_loading.AddData('train_atoms.extxyz')
    val_atoms = ips.data_loading.AddData('val_atoms.extxyz')
    
    apax_model = apax.nodes.Apax(
            config=f"configs/config_full.yaml",
            data=train_atoms.atoms,
            validation_data=val_atoms.atoms,
        )
    
    apax_model_full_2 = apax.nodes.Apax(
            config=f"configs/config_full_2.yaml",
            data=train_atoms.atoms,
            validation_data=val_atoms.atoms,
        )
        
    apax_model_full_4 = apax.nodes.Apax(
            config=f"configs/config_full_4.yaml",
            data=train_atoms.atoms,
            validation_data=val_atoms.atoms,
        )
    
    apax_model_full_8 = apax.nodes.Apax(
            config=f"configs/config_full_8.yaml",
            data=train_atoms.atoms,
            validation_data=val_atoms.atoms,
        )
    
    apax_model_shallow_8 = apax.nodes.Apax(
            config=f"configs/config_shallow_8.yaml",
            data=train_atoms.atoms,
            validation_data=val_atoms.atoms,
        )
    
    apax_model_shallow_16 = apax.nodes.Apax(
            config=f"configs/config_shallow_16.yaml",
            data=train_atoms.atoms,
            validation_data=val_atoms.atoms,
        )

    apax_model_shallow_32 = apax.nodes.Apax(
            config=f"configs/config_shallow_32.yaml",
            data=train_atoms.atoms,
            validation_data=val_atoms.atoms,
        )
    
    
x = 480
for _ in range(5):
    with project.group(f"md_{x}"):
        init_struc = ips.data_loading.AddData(f'emim_bf4/init_struc_{x}.extxyz')
    
        md_1_model = apax.nodes.ApaxJaxMD(
            data=init_struc.atoms,
            data_id=-1,
            model=apax_model,
            config='md_config.yaml',
            name="md_1_model"
        )
        
        md_full_2 = apax.nodes.ApaxJaxMD(
            data=init_struc.atoms,
            data_id=-1,
            model=apax_model_full_2,
            config='md_config.yaml',
            name="md_full_2"
        )
        
        md_full_4 = apax.nodes.ApaxJaxMD(
            data=init_struc.atoms,
            data_id=-1,
            model=apax_model_full_4,
            config='md_config.yaml',
            name="md_full_4"
        )
        
        md_full_8 = apax.nodes.ApaxJaxMD(
            data=init_struc.atoms,
            data_id=-1,
            model=apax_model_full_8,
            config='md_config.yaml',
            name="md_full_8"
        )
        
        md_shallow_8 = apax.nodes.ApaxJaxMD(
            data=init_struc.atoms,
            data_id=-1,
            model=apax_model_shallow_8,
            config='md_config.yaml',
            name="md_shallow_8"
        )
        
        md_shallow_16 = apax.nodes.ApaxJaxMD(
            data=init_struc.atoms,
            data_id=-1,
            model=apax_model_shallow_16,
            config='md_config.yaml',
            name="md_shallow_16"
        )
        
        md_shallow_32 = apax.nodes.ApaxJaxMD(
            data=init_struc.atoms,
            data_id=-1,
            model=apax_model_shallow_32,
            config='md_config.yaml',
            name="md_shallow_32"
        )

    x *= 2

project.build()