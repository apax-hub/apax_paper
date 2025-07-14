import numpy as np
from ase.io import read
import znh5md
# from apax.md import ASECalculator
# from ase.units import kB

import MDAnalysis as mda
from MDAnalysis.analysis.base import Results
from MDAnalysis.analysis.rdf import InterRDF
from MDAnalysis.transformations.boxdimensions import set_dimensions

from tqdm import tqdm
import pathlib
import h5py
from MDAnalysis.coordinates.H5MD import H5MDReader
from ase.data import chemical_symbols
import tempfile
from ase.io import write, read

from concurrent.futures import ProcessPoolExecutor


def get_universe(file) -> mda.Universe:
    if pathlib.Path(file).suffix in [".h5", ".hdf5", ".h5md"]:
        with h5py.File(file) as f:
            # read the types
            keys = list(f["particles"].keys())
            types = f["particles"][keys[0]]["species/value"][0]
        u = mda.Universe.empty(len(types), trajectory=True)
        reader = H5MDReader(file, convert_units=False)
        u.trajectory = reader
        # set atoms types
        u.add_TopologyAttr("types", types)
        # use ase to convert atomic numbers to names
        u.add_TopologyAttr("names", [chemical_symbols[int(t)] for t in types])
    else:
        universe_params = dict(format="Chemfiles", topology_format="XYZ", guess_bonds=True)
        u = mda.Universe(file, **universe_params)

    return u

def get_inter_rdf(u, lens_angles, bins=200, rmax=6.0, start= 0, step=1):
    results = Results()
    results.ml = Results()
    results.ml.u = u
    results.ml.u.trajectory.add_transformations(
        set_dimensions(lens_angles)
    )

    params = {"nbins": bins, "range": (0, rmax)}

    int_rdf_HF = []
    int_rdf_HB = []
    int_rdf_NF = []
    int_rdf_NB = []

    N = results.ml.u.select_atoms("name N")
    H = results.ml.u.select_atoms("name H")
    F = results.ml.u.select_atoms("name F")
    B = results.ml.u.select_atoms("name B")
    
    rdf_HF = InterRDF(H, F, **params)
    rdf_HB = InterRDF(H, B, **params)
    rdf_NF = InterRDF(N, F, **params)
    rdf_NB = InterRDF(N, B, **params)
    

    # for ts in tqdm(range(start,len(results.ml.u.trajectory),step)):
        
    rdf_HF.run()
    rdf_HB.run()
    rdf_NF.run()
    rdf_NB.run()
    
    int_rdf_HF.append((rdf_HF.bins, rdf_HF.rdf))    
    int_rdf_HB.append((rdf_HB.bins, rdf_HB.rdf))
    int_rdf_NF.append((rdf_NF.bins, rdf_NF.rdf))
    int_rdf_NB.append((rdf_NB.bins, rdf_NB.rdf))


    grid = int_rdf_HF[0][0]
    int_rdf_HF = np.hstack([x[1][:,np.newaxis] for x in int_rdf_HF])
    int_rdf_HB = np.hstack([x[1][:,np.newaxis] for x in int_rdf_HB])
    int_rdf_NF = np.hstack([x[1][:,np.newaxis] for x in int_rdf_NF])
    int_rdf_NB = np.hstack([x[1][:,np.newaxis] for x in int_rdf_NB])
    
    return int_rdf_HF, int_rdf_HB, int_rdf_NF, int_rdf_NB, grid

def compute_rdf(h5atoms, bins, rmax, step):
    tmp =  tempfile.NamedTemporaryFile(suffix=".xyz")
    write(tmp.name, h5atoms)
    
    u = get_universe(tmp.name)
    rdf_HF, rdf_HB, rdf_NF, rdf_NB, grid = get_inter_rdf(u, h5atoms[0].cell.cellpar(), bins, rmax, 0, step)
    tmp.close() 
    return rdf_HF, rdf_HB, rdf_NF, rdf_NB, grid

def analyze_single_traj(input):
    h5, name, bins, rmax, step = input
    print(name)
    h5atoms = znh5md.IO(h5)[:]#.get_atoms_list()

    rdf_HF, rdf_HB, rdf_NF, rdf_NB, grid = compute_rdf(h5atoms, bins, rmax, step)
    # results = [a.calc.results for a in h5atoms]
    # energy = np.array([r["energy"] for r in results])
    # energy_ensemble = np.array([r["energy_ensemble"] for r in results])
    np.savez(name, rdf_HF= rdf_HF, rdf_HB= rdf_HB, rdf_NF= rdf_NF, rdf_NB= rdf_NB, grid= grid)#, energy_ensemble=energy_ensemble)


bins = 75
rmax = 15.0
step = 10

h5s = [
    "../../retraining/nodes/PROD_MD/production_MD_373K/structures.h5",
    # "../../retraining/data/retrain_750ps.h5",
    "../../tl150/nodes/PROD_MD/production_MD_373K/structures.h5",
    "../../tl300/nodes/PROD_MD/production_MD_373K/structures.h5",
    "../../tl500/nodes/PROD_MD/production_MD_373K/structures.h5",
    "../mace_md/mace750_wrap.h5",
]

#out file name for rdfs
names = [
    "apax_retrain_75.npz",
    "apax_tl150_75.npz",
    "apax_tl300_75.npz",
    "apax_tl500_75.npz",
    "mace_750ps_75.npz",
]

inputs = [(h5, name, bins, rmax, step) for h5, name in zip(h5s, names)]
# analyze_single_traj(h5, bins, rmax, step, name)
with ProcessPoolExecutor(len(names)) as exe:
    for result in exe.map(analyze_single_traj, inputs):
        print("done")