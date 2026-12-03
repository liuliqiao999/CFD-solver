from pathlib import Path
import configparser
from .. import material_schema
import numpy as np
import CoolProp as CP

directory = Path(__file__).resolve().parent
index_file = directory / "incompressible.txt"

def load_material_index():
    materials = {}
    with index_file.open("r", encoding = "utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, filename = line.split("=", 1)
            name = name.strip()
            filename = filename.strip()
            if not name or not filename:
                raise ValueError("Invalid material entry.")
            if name in materials:
                raise ValueError(f"Duplicate material: {name}")
            materials[name] = directory / filename
    return materials

def load_material(name):
    materials = load_material_index()
    if name not in materials:
        raise ValueError(f"Unknown material: {name}")
    config = configparser.ConfigParser()
    with materials[name].open("r", encoding="utf-8") as file:
        config.read_file(file)
    return config

def get_material_value(data, section, key):
    return data.get(section, {}).get(key, "undefined")

def parse_value(value):
    value = value.strip()
    if not value or value.lower() == "undefined":
        return "undefined"
    if value.lower() == "invalid":
        return "invalid"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value

def extract_material_data(config):
    return {section: {key: parse_value(value) for key, value in config[section].items()} for section in config.sections()}

def validate_material_data(data):
    classifications = {"phase": material_schema.phase, "composition": material_schema.composition, "rheology": material_schema.rheology}
    for key, classification in classifications.items():
        value = get_material_value(data, "material", key)
        if value == "undefined":
            continue
        if type(value) is not int or value not in classification.values():
            data["material"][key] = "invalid"
    numeric_fields = {
        "reference_state": {"temperature": (0, np.inf), "pressure": (0, np.inf)},
        "validity": {"temperature_min": (0, np.inf), "temperature_max": (0, np.inf), "pressure_min": (0, np.inf), "pressure_max": (0, np.inf)}
    }
    for section, fields in numeric_fields.items():
        for key, bounds in fields.items():
            value = get_material_value(data, section, key)
            if value == "undefined":
                continue
            data[section][key] = validate_numeric_value(value, *bounds)
    bounds_fields = [("temperature_min", "temperature_max"), ("pressure_min", "pressure_max")]
    for lower_key, upper_key in bounds_fields:
        lower = get_material_value(data, "validity", lower_key)
        upper = get_material_value(data, "validity", upper_key)
        status = validate_bounds(lower, upper)
        if status == "invalid":
            data["validity"][lower_key] = "invalid"
            data["validity"][upper_key] = "invalid"
    return data

def validate_numeric_value(value, lower = -np.inf, upper = np.inf):
    if value == "undefined":
        return "undefined"
    if isinstance(value, (bool, np.bool_)):
        return "invalid"
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return "invalid"
    if not np.isfinite(value):
        return "invalid"
    if not lower <= value <= upper:
        return "invalid"
    return value

def validate_bounds(lower, upper):
    if "invalid" in (lower, upper):
        return "invalid"
    if "undefined" in (lower, upper):
        return "undefined"
    if lower >= upper:
        return "invalid"
    return "valid"

########## /////----------Material information----------///// ##########
def create_material_state(data):
    database = get_material_value(data, "data_source", "database")
    backend = get_material_value(data, "data_source", "backend")
    fluid = get_material_value(data, "data_source", "fluid")
    if "invalid" in (database, backend, fluid):
        return "invalid"
    if "undefined" in (database, backend, fluid):
        return "undefined"
    if not all(isinstance(value, str) for value in (database, backend, fluid)):
        return "invalid"
    if database.lower() != "coolprop":
        return "invalid"
    try:
        return CP.AbstractState(backend, fluid)
    except (ValueError, TypeError):
        return "invalid"


def update_material_state(state, data, temperature, pressure):
    if isinstance(state, str):
        return state
    temperature = validate_numeric_value(temperature, 0)
    pressure = validate_numeric_value(pressure, 0)
    if "invalid" in (temperature, pressure):
        return "invalid"
    if "undefined" in (temperature, pressure):
        return "undefined"
    if temperature == 0 or pressure == 0:
        return "invalid"
    for key, value in (("temperature", temperature), ("pressure", pressure)):
        lower = get_material_value(data, "validity", key + "_min")
        upper = get_material_value(data, "validity", key + "_max")
        if "invalid" in (lower, upper):
            return "invalid"
        if lower != "undefined" and value < lower:
            return "out_of_range"
        if upper != "undefined" and value > upper:
            return "out_of_range"
    try:
        state.update(CP.PT_INPUTS, pressure, temperature)
    except ValueError:
        return "invalid"
    return validate_material_phase(state, data)

# Only used for CoolProp
coolprop_phases = {
    "liquid": CP.iphase_liquid,
    "gas": CP.iphase_gas,
    "two_phase": CP.iphase_twophase,
    "supercritical": CP.iphase_supercritical,
    "supercritical_liquid": CP.iphase_supercritical_liquid,
    "supercritical_gas": CP.iphase_supercritical_gas
}

def validate_material_phase(state, data):
    required_phase = get_material_value(data, "validity", "required_phase")
    if required_phase == "undefined":
        return "undefined"
    if required_phase not in coolprop_phases:
        return "invalid"
    if state.phase() != coolprop_phases[required_phase]:
        return "out_of_range"
    return "valid"

########## /////----------Property Evaluation----------///// ##########
# Only used for CoolProp
coolprop_properties = {
    "density": "rhomass",
    "isothermal_compressibility": "isothermal_compressibility",
    "speed_of_sound": "speed_sound",
    "dynamic_viscosity": "viscosity",
    "specific_heat_capacity_p": "cpmass",
    "specific_heat_capacity_v": "cvmass",
    "thermal_conductivity": "conductivity",
    "thermal_expansion_coefficient": "isobaric_expansion_coefficient",
    "specific_internal_energy": "umass",
    "specific_enthalpy": "hmass",
    "specific_helmholtz_free_energy": "helmholtzmass",
    "specific_gibbs_free_energy": "gibbsmass",
    "specific_entropy": "smass",
    "molar_mass": "molar_mass",
    "compressibility_factor": "compressibility_factor"
}

def evaluate_direct_property(state, property_name, status):
    if status != "valid":
        return status
    if property_name not in coolprop_properties:
        return "undefined"
    method = getattr(state, coolprop_properties[property_name], None)
    if method is None:
        return "undefined"
    try:
        value = method()
    except (ValueError, NotImplementedError):
        return "invalid"
    return validate_numeric_value(value)

# Need these so far
derived_properties = {
    "specific_volume": (("density",), lambda rho: 1 / rho),
    "isentropic_compressibility": (("density", "speed_of_sound"),lambda rho, c: 1 / (rho * c**2)),
    "isothermal_bulk_modulus": (("isothermal_compressibility",), lambda kappa: 1 / kappa),
    "isentropic_bulk_modulus": (("density", "speed_of_sound"), lambda rho, c: rho * c**2),
    "kinematic_viscosity": (("dynamic_viscosity", "density"), lambda mu, rho: mu / rho),
    "thermal_diffusivity": (("thermal_conductivity", "density", "specific_heat_capacity_p"), lambda k, rho, cp: k / (rho * cp)),
    "specific_heat_capacity_ratio": (("specific_heat_capacity_p", "specific_heat_capacity_v"), lambda cp, cv: cp / cv),
    "thermal_effusivity": (("thermal_conductivity", "density", "specific_heat_capacity_p"), lambda k, rho, cp: np.sqrt(k * rho * cp)),
    "specific_gas_constant": (("molar_mass",),  lambda M: 8.31446261815324 / M)
}

def evaluate_material_property(state, property_name, status):
    if status != "valid":
        return status
    if not material_schema.is_registered_property(property_name):
        return "invalid"
    if property_name in coolprop_properties:
        return evaluate_direct_property(state, property_name, status)
    if property_name not in derived_properties:
        return "undefined"
    dependencies, function = derived_properties[property_name]
    values = [evaluate_direct_property(state, name, status) for name in dependencies]
    for error in ("invalid", "out_of_range", "undefined"):
        if error in values:
            return error
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            return validate_numeric_value(function(*values))
    except (ArithmeticError, ValueError):
        return "invalid"


########## /////----------Phase Transition Properties----------///// ##########