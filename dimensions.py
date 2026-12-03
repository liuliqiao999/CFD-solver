import numpy as np
dimensionless      = np.array([0, 0, 0, 0, 0, 0, 0])
mass               = np.array([1, 0, 0, 0, 0, 0, 0])
length             = np.array([0, 1, 0, 0, 0, 0, 0])
time               = np.array([0, 0, 1, 0, 0, 0, 0])
temperature        = np.array([0, 0, 0, 1, 0, 0, 0])
electric_current   = np.array([0, 0, 0, 0, 1, 0, 0])
amount_of_substance= np.array([0, 0, 0, 0, 0, 1, 0])
luminous_intensity = np.array([0, 0, 0, 0, 0, 0, 1])

def dimension_multiply(dim_a, dim_b):
    return dim_a + dim_b

def dimension_divide(dim_a, dim_b):
    return dim_a - dim_b

def dimension_power(dim, exponent):
    return exponent * dim

def dimension_equal(dim_a, dim_b):
    return np.allclose(dim_a, dim_b, rtol = 0.0, atol = 1e-12)


########## /////----------Derived dimensions----------///// ##########
# Geometry
area = dimension_power(length, 2)
volume = dimension_power(length, 3)

# Kinematics
velocity = dimension_divide(length, time)
acceleration = dimension_divide(velocity, time)

# Mechanics
density = dimension_divide(mass, volume)
momentum = dimension_multiply(mass, velocity)
force = dimension_multiply(mass, acceleration)
pressure = dimension_divide(force, area)
specific_volume = dimension_power(density, -1)
compressibility = dimension_power(pressure, -1)

# Energy
energy = dimension_multiply(force, length)
power = dimension_divide(energy, time)

# Fluid mechanics
dynamic_viscosity = dimension_multiply(pressure, time)
kinematic_viscosity = dimension_divide(dynamic_viscosity, density)
shear_rate = dimension_power(time, -1)

# Generalised Newtonian Fluid (GNF)
def consistency_index(n):
    return dimension_multiply(pressure, dimension_power(time, n))


########## /////----------Thermal properties----------///// ##########
specific_heat_capacity = energy - mass - temperature
thermal_conductivity = power - length - temperature
thermal_diffusivity = thermal_conductivity - density - specific_heat_capacity
thermal_expansion = - temperature
thermal_effusivity = 0.5 * (thermal_conductivity + density + specific_heat_capacity)
specific_energy = dimension_divide(energy, mass)
specific_entropy = dimension_divide(specific_energy, temperature)
molar_mass = dimension_divide(mass, amount_of_substance)
molar_energy = dimension_divide(energy, amount_of_substance)
molar_entropy = dimension_divide(molar_energy, temperature)


########## /////----------Transport properties----------///// ##########
mass_diffusivity = dimension_divide(area, time)


########## /////----------Interfacial properties----------///// ##########
surface_tension = dimension_divide(force, length)
surface_tension_temperature_derivative = dimension_divide(surface_tension, temperature)
surface_tension_pressure_derivative = dimension_divide(surface_tension, pressure)


########## /////----------Electromagnetic quantities----------///// ##########
electric_charge = dimension_multiply(electric_current, time)
electric_potential = dimension_divide(energy, electric_charge)
electric_resistance = dimension_divide(electric_potential, electric_current)
electric_conductance = dimension_power(electric_resistance, -1)
electric_capacitance = dimension_divide(electric_charge, electric_potential)
magnetic_flux_density = dimension_divide(force, dimension_multiply(electric_current, length))
magnetic_field_strength = dimension_divide(electric_current, length)
magnetic_flux = dimension_multiply(magnetic_flux_density, area)
electric_inductance = dimension_divide(magnetic_flux, electric_current)

# Electromagnetic material properties
electrical_conductivity = dimension_divide(electric_conductance, length)
electrical_resistivity = dimension_multiply(electric_resistance, length)
electric_permittivity = dimension_divide(electric_capacitance, length)
magnetic_permeability = dimension_divide(magnetic_flux_density, magnetic_field_strength)
magnetisation = magnetic_field_strength.copy()
magnetic_diffusivity = dimension_power(dimension_multiply(magnetic_permeability, electrical_conductivity), -1)

# Electromagnetic field quantities
electric_field_strength = dimension_divide(electric_potential, length)
electric_charge_density = dimension_divide(electric_charge, volume)
electric_current_density = dimension_divide(electric_current, area)
electric_displacement = dimension_divide(electric_charge, area)
force_density = dimension_divide(force, volume)
volumetric_heat_source = dimension_divide(power, volume)

