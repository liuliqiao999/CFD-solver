import sympy as sp
import dimensions as dim
from . import model_variables
from . import material_schema

# Define a variable with symbol
def create_symbols(variables):
    variables = model_variables.validate_variables(variables)
    return {variable.name: sp.Symbol(variable.name, real = True) for variable in variables}

def create_expression(expression, symbols):
    expression = sp.sympify(expression, locals = symbols, evaluate = False)
    if not expression.free_symbols.issubset(set(symbols.values())):
        raise ValueError("Undefined symbols in expression.")
    return expression

def symbol_dimensions(variables, symbols):
    variables = model_variables.validate_variables(variables)
    return {symbols[variable.name]: variable.dimension for variable in variables}

def expression_dimension(expression, dimensions):
    if expression.is_Number:
        return dim.dimensionless.copy()
    if expression.is_Symbol:
        if expression not in dimensions:
            raise ValueError("Undefined symbol dimension.")
        return dimensions[expression].copy()
    if expression.is_Add:
        result = expression_dimension(expression.args[0], dimensions)
        for term in expression.args[1:]:
            term_dimension = expression_dimension(term, dimensions)
            if not dim.dimension_equal(result, term_dimension):
                raise ValueError("Incompatible dimensions in addition.")
        return result
    if expression.is_Mul:
        result = dim.dimensionless.copy()
        for factor in expression.args:
            result = dim.dimension_multiply(result, expression_dimension(factor, dimensions))
        return result
    if expression.is_Pow:
        base, exponent = expression.args
        base_dimension = expression_dimension(base, dimensions)
        exponent_dimension = expression_dimension(exponent, dimensions)
        if not dim.dimension_equal(exponent_dimension, dim.dimensionless):
            raise ValueError("Exponent must be dimensionless.")
        if dim.dimension_equal(base_dimension, dim.dimensionless):
            return dim.dimensionless.copy()
        if not exponent.is_number or exponent.is_real is not True:
            raise ValueError("Dimensional base requires a real numerical exponent.")
        return dim.dimension_power(base_dimension, float(exponent))
    if expression.func in (sp.exp, sp.log, sp.sin, sp.cos, sp.tan, sp.asin, sp.acos, sp.atan, sp.sinh, sp.cosh, sp.tanh):
        for argument in expression.args:
            argument_dimension = expression_dimension(argument, dimensions)
            if not dim.dimension_equal(argument_dimension, dim.dimensionless):
                raise ValueError("Function requires dimensionless arguments.")
        return dim.dimensionless.copy()
    if expression.func == sp.Abs:
        return expression_dimension(expression.args[0], dimensions)
    if expression.is_number and expression.is_Atom:
        return dim.dimensionless.copy()
    raise ValueError(f"Unsupported expression: {expression}")

def validate_expression_dimension(expression, dimensions, property_name, **parameters):
    result_dimension = expression_dimension(expression, dimensions)
    return material_schema.validate_property_dimension(property_name, result_dimension, **parameters)

