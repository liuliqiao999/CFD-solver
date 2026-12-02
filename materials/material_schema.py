"""
Material Schema
===============

Defines material classifications, property statuses,
physical dimensions and the unified property registry
used throughout the CFD solver.

This module is shared by both compressible and
incompressible fluid models.

Property evaluation and physical validation are handled
by separate modules.
"""
import dimensions as dim

########## /////----------Material classification----------///// ##########
# Physical phases of matter
phase = {"solid": 0, "liquid": 1, "gas": 2}

# Fluid rheological classification
rheology = {"newtonian": 0, "non_newtonian": 1}

# Material composition
composition = {"pure": 0, "mixture": 1}

# Density treatment in the governing equations
density_model = {"constant": 0, "boussinesq": 1, "variable_density": 2, "compressible": 3}


########## /////----------Property status----------///// ##########
property_status = ["valid", "undefined", "invalid", "out_of_range"]


########## /////----------Material model variables----------///// ##########
thermodynamic_variables = {
   "temperature": dim.temperature,
   "pressure": dim.pressure,
   "density": dim.density
}

composition_variables = {
   # Extensive quantities
   "mass": dim.mass,
   "volume": dim.volume,
   "amount_of_substance": dim.amount_of_substance,
   # Intensive quantities
   "mass_fraction": dim.dimensionless,
   "volume_fraction": dim.dimensionless,
   "mole_fraction": dim.dimensionless
}


kinematic_variables = {"shear_rate": dim.shear_rate}

########## /////----------Mechanical properties----------///// ##########
mechanical_properties = {
   "density": dim.density,
   "specific_volume": dim.specific_volume,
   "isothermal_compressibility": dim.compressibility,
   "isentropic_compressibility": dim.compressibility,
   "isothermal_bulk_modulus": dim.pressure,
   "isentropic_bulk_modulus": dim.pressure,
   "speed_of_sound": dim.velocity
}

########## /////----------Rheological properties----------///// ##########
rheological_properties = {
   # Newtonian fluid
   "dynamic_viscosity": dim.dynamic_viscosity,
   "kinematic_viscosity": dim.kinematic_viscosity,
   "bulk_viscosity": dim.dynamic_viscosity,
   # Generalised Newtonian fluid
   "apparent_viscosity": dim.dynamic_viscosity,
   "zero_shear_viscosity": dim.dynamic_viscosity,
   "infinite_shear_viscosity": dim.dynamic_viscosity,
   "plastic_viscosity": dim.dynamic_viscosity,
   "flow_behaviour_index": dim.dimensionless,
   "consistency_index": dim.consistency_index,
   "cross_index": dim.dimensionless,
   "yield_stress": dim.pressure,
   "characteristic_time": dim.time
}

########## /////----------Thermal properties----------///// ##########
thermal_properties = {
   "specific_heat_capacity_p": dim.specific_heat_capacity,
   "specific_heat_capacity_v": dim.specific_heat_capacity,
   "thermal_conductivity": dim.thermal_conductivity,
   "thermal_diffusivity": dim.thermal_diffusivity,
   "thermal_expansion_coefficient": dim.thermal_expansion,
   "specific_heat_capacity_ratio": dim.dimensionless,
   "thermal_effusivity": dim.thermal_effusivity
}

########## /////----------Thermodynamic properties----------///// ##########
thermodynamic_properties = {
   # Specific thermodynamic potentials
   "specific_internal_energy": dim.specific_energy,
   "specific_enthalpy": dim.specific_energy,
   "specific_helmholtz_free_energy": dim.specific_energy,
   "specific_gibbs_free_energy": dim.specific_energy,
   # Entropy
   "specific_entropy": dim.specific_entropy,
   # Molecular properties
   "molar_mass": dim.molar_mass,
   # Equation of state properties
   "specific_gas_constant": dim.specific_entropy,
   "compressibility_factor": dim.dimensionless
}



########## /////----------Phase transition properties----------///// ##########
phase_transition_properties = {
   # Phase transition conditions
   "melting_temperature": dim.temperature,
   "boiling_temperature": dim.temperature,
   "sublimation_temperature": dim.temperature,
   # Liquid-vapour equilibrium
   "saturation_temperature": dim.temperature,
   "saturation_pressure": dim.pressure,
   # Specific latent heat
   "latent_heat_of_fusion": dim.specific_energy,
   "latent_heat_of_vaporisation": dim.specific_energy,
   "latent_heat_of_sublimation": dim.specific_energy,
    # Critical point
   "critical_temperature": dim.temperature,
   "critical_pressure": dim.pressure,
   "critical_density": dim.density,
   "critical_specific_volume": dim.specific_volume,
   "critical_compressibility_factor": dim.dimensionless,
   # Triple point
   "triple_point_temperature": dim.temperature,
   "triple_point_pressure": dim.pressure,
   # Saturated liquid properties
   "saturated_liquid_density": dim.density,
   "saturated_liquid_enthalpy": dim.specific_energy,
   "saturated_liquid_entropy": dim.specific_entropy,
   # Saturated vapour properties
   "saturated_vapour_density": dim.density,
   "saturated_vapour_enthalpy": dim.specific_energy,
   "saturated_vapour_entropy": dim.specific_entropy
}

########## /////----------Transport and interfacial properties----------///// ##########
transport_properties = {
   # Mass transport
   "mass_diffusivity": dim.mass_diffusivity,
   "self_diffusivity": dim.mass_diffusivity,
   "binary_diffusivity": dim.mass_diffusivity
}

interfacial_properties = {
   # Interfacial tension
   "surface_tension": dim.surface_tension,
   "interfacial_tension": dim.surface_tension,
   # Wettability
   "equilibrium_contact_angle": dim.dimensionless,
   "advancing_contact_angle": dim.dimensionless,
   "receding_contact_angle": dim.dimensionless,
   "contact_angle_hysteresis": dim.dimensionless,
   # Marangoni effect
   "surface_tension_temperature_derivative": dim.surface_tension_temperature_derivative,
   "surface_tension_pressure_derivative": dim.surface_tension_pressure_derivative
}


########## /////----------Electromagnetic properties----------///// ##########
electromagnetic_properties = {
   # Electrical transport
   "electrical_conductivity": dim.electrical_conductivity,
   "electrical_resistivity": dim.electrical_resistivity,
   # Dielectric properties
   "electric_permittivity": dim.electric_permittivity,
   "relative_permittivity": dim.dimensionless,
   "electric_susceptibility": dim.dimensionless,
   # Magnetic properties
   "magnetic_permeability": dim.magnetic_permeability,
   "relative_permeability": dim.dimensionless,
   "magnetic_susceptibility": dim.dimensionless,
   "saturation_magnetisation": dim.magnetisation,
   # Magnetic transport
   "magnetic_diffusivity": dim.magnetic_diffusivity
}

########## /////----------Unified property registry----------///// ##########
property_categories = {
   "mechanical": mechanical_properties,
   "rheological": rheological_properties,
   "thermal": thermal_properties,
   "thermodynamic": thermodynamic_properties,
   "phase_transition": phase_transition_properties,
   "transport": transport_properties,
   "interfacial": interfacial_properties,
   "electromagnetic": electromagnetic_properties
}

property_registry = {}
for category, properties in property_categories.items():
    for name, dimension in properties.items():
         if name in property_registry:
            raise ValueError(f"Duplicate property name: {name}")
         property_registry[name] = {"category": category, "dimension": dimension}

def is_registered_property(name): #Check whether a property is registered.
   return name in property_registry

def get_property_category(name): #Return the category of a registered property.
   return property_registry[name]["category"]

def get_property_dimension(name, **parameters): # Return the physical dimension of a property.
   dimension = property_registry[name]["dimension"]
   if callable(dimension):
      return dimension(**parameters)
   return dimension.copy()

def validate_property_dimension(name, dimension, **parameters):# Check the dimensional consistency of a property.
   expected_dimension = get_property_dimension(name, **parameters)
   return dim.dimension_equal(dimension, expected_dimension)


