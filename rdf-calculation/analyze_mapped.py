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

    int_rdf_HN = []
    int_rdf_HB = []

    N = results.ml.u.select_atoms("name He")
    H = results.ml.u.select_atoms("name H")
    B = results.ml.u.select_atoms("name He")
    rdf_HN = InterRDF(H, N, **params)
    rdf_HB = InterRDF(H, B, **params)

    # for ts in tqdm(range(start,len(results.ml.u.trajectory),step)):
        
    rdf_HN.run()
    rdf_HB.run()
    int_rdf_HN.append((rdf_HN.bins, rdf_HN.rdf))    
    int_rdf_HB.append((rdf_HB.bins, rdf_HB.rdf))


    grid = int_rdf_HN[0][0]
    int_rdf_HN = np.hstack([x[1][:,np.newaxis] for x in int_rdf_HN])
    int_rdf_HB = np.hstack([x[1][:,np.newaxis] for x in int_rdf_HB])
    return int_rdf_HN, int_rdf_HB, grid

def compute_rdf(h5atoms, bins, rmax, step):
    tmp =  tempfile.NamedTemporaryFile(suffix=".xyz")
    write(tmp.name, h5atoms)

    u = get_universe(tmp.name)
    rdf_HN, rdf_HB, grid = get_inter_rdf(u, h5atoms[0].get_cell_lengths_and_angles(), bins, rmax, 0, step)
    tmp.close() 
    return rdf_HN, rdf_HB, grid

def analyze_single_traj(input):
    h5, name, bins, rmax, step = input
    print(name)
    h5atoms = znh5md.IO(h5)[:]#.get_atoms_list()

    rdf_HN, rdf_HB, grid = compute_rdf(h5atoms, bins, rmax, step)
    # results = [a.calc.results for a in h5atoms]
    # energy = np.array([r["energy"] for r in results])
    # energy_ensemble = np.array([r["energy_ensemble"] for r in results])
    np.savez(name, rdf_mapped= rdf_HN, grid= grid)#, energy_ensemble=energy_ensemble)


bins = 150
rmax = 15.0
step = 1

h5s = [
    "../nodes/MAPPING/mapped_md_193K/atoms.h5",
    "../nodes/MAPPING/mapped_md_293K/atoms.h5",
    "../nodes/MAPPING/mapped_md_493K/atoms.h5",
]

#out file name for rdfs
names = [
    "193k_mapped.npz",
    "293k_mapped.npz",
    "493k_mapped.npz",
]

inputs = [(h5, name, bins, rmax, step) for h5, name in zip(h5s, names)]
# analyze_single_traj(h5, bins, rmax, step, name)
with ProcessPoolExecutor(len(names)) as exe:
    for result in exe.map(analyze_single_traj, inputs):
        print("done")