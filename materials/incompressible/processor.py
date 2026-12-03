from pathlib import Path
import configparser
from .. import material_schema
import numpy as np

directory = Path(__file__).resolve().parent
index_file = directory / "incompressible.txt"

def load_material_index():
    materials = {}
    with index_file.open("r", encoding="utf-8") as file:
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
    if type(value) not in (int, float):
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

