from ase.io import read, write
from ase import units
from ase.md.langevin import Langevin
from ase.io.trajectory import Trajectory
from ase.optimize import BFGS, FIRE
from apax.md.ase_calc import ASECalculator

atoms = read("data/li3po4-joint-together.xyz", -1)

atoms *= [4,3,3]
atoms.rattle(0.02)

model_path = "test_li3po4/higher_lr_longer_basis12_p50"
calc = ASECalculator(model_path)
atoms.calc = calc
atoms.get_potential_energy()

# # dyn = BFGS(atoms)
dyn = FIRE(atoms)
dyn.run(fmax=0.01)

write("data/li3po4_opt_433.extxyz", atoms)