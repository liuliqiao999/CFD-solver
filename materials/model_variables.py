"""
Defines and manages independent variables for univariate and multivariable mathematical models.
"""
import numpy as np
import dimensions as dim
from . import property_models

class Variable:
    def __init__(self, name, dimension, bounds):
        self.name = self.validate_name(name)
        self.dimension = self.validate_dimension(dimension)
        self.bounds = self.validate_bounds(bounds)

    def validate_name(self, name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Invalid variable name")
        return name.strip()

    def validate_dimension(self, dimension):
        dimension = np.asarray(dimension, dtype = float)
        if dimension.shape != (7,):
            raise ValueError("Invalid dimension shape")
        if not np.all(np.isfinite(dimension)):
            raise ValueError("Invalid dimension values")
        return dimension.copy()

    def validate_bounds(self, bounds):
        bounds = np.asarray(bounds, dtype=float)
        if bounds.shape != (2,):
            raise ValueError("Invalid bounds shape")
        lower, upper = bounds
        if np.isnan(lower) or np.isnan(upper) or lower >= upper:
            raise ValueError("Invalid variable bounds")
        return (lower, upper)

    def validate_values(self, values):
        values = np.asarray(values, dtype = float)
        if not np.all(np.isfinite(values)):
            raise ValueError("Invalid variable values")
        return values

    def normalise(self, values, target_min = -1.0, target_max = 1.0, allow_extrapolation = False):
        values = self.validate_values(values)
        lower, upper = self.bounds
        return property_models.normalise_interval(values, lower, upper, target_min, target_max, allow_extrapolation)

    def normalise_derivative(self, target_min = -1.0, target_max = 1.0):
        lower, upper = self.bounds
        return property_models.normalise_interval_derivative(lower, upper, target_min, target_max)

    def check_bounds(self, values):
        values = self.validate_values(values)
        lower, upper = self.bounds
        return (values >= lower) & (values <= upper)

    def check_dimension(self, dimension):
        dimension = self.validate_dimension(dimension)
        return dim.dimension_equal(self.dimension, dimension)

def validate_variables(variables):
    if isinstance(variables, Variable):
        variables = (variables,)
    variables = tuple(variables)
    if not all(isinstance(v, Variable) for v in variables):
        raise TypeError("Invalid variable type")
    names = [v.name for v in variables]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate variable names")
    return variables

def variable_indices(variables):
    variables = validate_variables(variables)
    return {v.name: i for i, v in enumerate(variables)}

def pack_variables(variables, values):
    variables = validate_variables(variables)
    if set(values) != {v.name for v in variables}:
        raise ValueError("Variable names do not match")
    if not variables:
        return np.empty(0)
    arrays = [v.validate_values(values[v.name]) for v in variables]
    arrays = np.broadcast_arrays(*arrays)
    return np.stack(arrays, axis = -1)

def unpack_variables(variables, values):
    variables = validate_variables(variables)
    values = np.asarray(values, dtype = float)
    if values.ndim == 0 or values.shape[-1] != len(variables):
        raise ValueError("Invalid variable array shape")
    return {v.name: v.validate_values(values[..., i]) for i, v in enumerate(variables)}

def check_variable_bounds(variables, values):
    variables = validate_variables(variables)
    unpacked = unpack_variables(variables, values)
    if not variables:
        return np.ones_like(values, dtype = bool)
    return np.stack([v.check_bounds(unpacked[v.name]) for v in variables], axis = -1)

def normalise_variables(variables, values, target_min = -1.0, target_max = 1.0, allow_extrapolation = False):
    variables = validate_variables(variables)
    unpacked = unpack_variables(variables, values)
    if not variables:
        return np.asarray(values, dtype = float).copy()
    return np.stack([v.normalise(unpacked[v.name], target_min, target_max, allow_extrapolation) for v in variables], axis = -1)

def normalise_variables_derivative(variables, target_min = -1.0, target_max = 1.0):
    variables = validate_variables(variables)
    return np.array([v.normalise_derivative(target_min, target_max) for v in variables], dtype = float)

def check_variable_dimensions(variables, dimensions):
        variables = validate_variables(variables)
        if set(dimensions) != {v.name for v in variables}:
            raise ValueError("Variable names do not match")
        return {v.name: v.check_dimension(dimensions[v.name]) for v in variables}
