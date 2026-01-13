from ase import units
from ase.md.langevin import Langevin
from ase.md.bussi import Bussi
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.constraints import FixAtoms
from ase.constraints import FixedLine
from ase.md import MDLogger
from ase.io import read, write
from ase.io.extxyz import read_extxyz
import numpy as np
import time
import os
import ssl
from mace.calculators.mace import MACECalculator


############################
# UPDATE OUTPUTS
############################
# Define the path to the file
file_path = 'RESTART_COUNT'

def read_restart_count():                                                                                                                                                                                                             
    # Open the file to read the last entry
    with open(file_path, 'r') as file:
        lines = file.readlines()
        # Extract the last entry if the file is not empty
        last_entry = float(lines[-1].strip()) if lines else 0
    print(f"RESTART_COUNT initial value: {last_entry}")
    return last_entry

# Execute the function to update the RESTART_COUNT
init_restart = read_restart_count()


############################
# SET SIMULATION TIMES
############################
equilibration_1_steps = 15000
equilibration_2_steps = 60000
production_steps = 350000
timestep = 1.0
production_track = (production_steps * timestep)/1000

############################
# EQUILIBRATION 1
############################
# Initial configuration
init_conf =  read('init.pdb', '0')
init_conf.set_calculator(MACECalculator('./c-h2o-revPBE-D30_stagetwo.model', device='cuda', default_dtype='float64'))

velocities = init_conf.get_velocities()
init_conf.set_velocities(velocities)

# Freeze C atoms
fixed_atoms = FixAtoms(mask=[atom.symbol == 'C' for atom in init_conf])
init_conf.set_constraint(fixed_atoms)

# Equilibration at 330K
MaxwellBoltzmannDistribution(init_conf, temperature_K=330)
dyn = Bussi(init_conf, timestep * units.fs, temperature_K=330, taut=50 * units.fs )
def write_frame():
    dyn.atoms.write('equi-1-traj.xyz', append=True)
dyn.attach(write_frame, interval=200)
dyn.attach(MDLogger(dyn, init_conf, 'equi-1-md.log', header=True, stress=False, peratom=False, mode="a"), interval=200)
dyn.run(equilibration_1_steps)

write('end-1.pdb', init_conf)

############################
# EQUILIBRATION 2
############################
# Initial configuration
init_conf =  read('equi-1-traj.xyz', '-1')

# Remove C atoms upper layer
positions = init_conf.get_positions()
cell = init_conf.get_cell()

# assume box vector along z is cell[2, 2] (standard orthorhombic cell)
half_z = cell[2, 2] / 2.0

indices_to_delete = [
    i for i, atom in enumerate(init_conf)
    if atom.symbol == 'C' and positions[i, 2] > half_z
]

if indices_to_delete:
    print(f"Removing {len(indices_to_delete)} C atoms with z > {half_z:.3f} Å")
    for i in sorted(indices_to_delete, reverse=True):
        del init_conf[i]
else:
    print("No C atoms above half the box in z to remove.")

init_conf.set_calculator(MACECalculator('./c-h2o-revPBE-D30_stagetwo.model', device='cuda', default_dtype='float64'))
velocities = init_conf.get_velocities()
init_conf.set_velocities(velocities)

# Freeze C atoms
fixed_atoms = FixAtoms(mask=[atom.symbol == 'C' for atom in init_conf])
init_conf.set_constraint(fixed_atoms)

# Equilibration at 300K
dyn = Bussi(init_conf, timestep * units.fs, temperature_K=300, taut=50 * units.fs )
def write_frame():
    dyn.atoms.write('equi-2-traj.xyz', append=True)
dyn.attach(write_frame, interval=200)
dyn.attach(MDLogger(dyn, init_conf, 'equi-2-md.log', header=True, stress=False, peratom=False, mode="a"), interval=200)
dyn.run(equilibration_2_steps)

write('end-2.pdb', init_conf)

############################
# PRODUCTION
############################
# Initial configuration
init_conf =  read('equi-2-traj.xyz', '-1')
init_conf.set_calculator(MACECalculator('./c-h2o-revPBE-D30_stagetwo.model', device='cuda', default_dtype='float64'))

velocities = init_conf.get_velocities() 
init_conf.set_velocities(velocities)

# Freeze C atoms
fixed_atoms = FixAtoms(mask=[atom.symbol == 'C' for atom in init_conf])
init_conf.set_constraint(fixed_atoms)

# Production run at 300K
dyn = Bussi(init_conf, timestep * units.fs, temperature_K=300, taut=50 * units.fs )
def write_frame():
    dyn.atoms.write(f'prod-traj-{init_restart}.xyz', append=True)
dyn.attach(write_frame, interval=4)
dyn.attach(MDLogger(dyn, init_conf, f'prod-md-{init_restart}.log', header=True, stress=False, peratom=False, mode="a"), interval=4)
dyn.run(production_steps)

write(f'end-prod-{init_restart}.pdb', init_conf)



############################
# UPDATE OUTPUTS
############################
# Define the path to the file
file_path = 'RESTART_COUNT'

def update_restart_count(production_track):
    try:
        # Open the file to read the last entry
        with open(file_path, 'r') as file:
            lines = file.readlines()
            # Extract the last entry if the file is not empty
            last_entry = float(lines[-1].strip()) if lines else 0
    except FileNotFoundError:
        # If the file doesn't exist, start with 0
        last_entry = 0

    # Add to the last entry
    new_entry = last_entry + production_track

    # Append the new entry to the file
    with open(file_path, 'a') as file:
        file.write(f"{new_entry}\n")

    print(f"Updated RESTART_COUNT with new value: {new_entry}")

# Execute the function to update the RESTART_COUNT
update_restart_count(production_track)

hint_file='SWITCH_RES'
with open(hint_file, 'a') as file:
        file.write(f"File printed to let HPC know we should restart") 
