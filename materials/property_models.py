"""
Property Models
===============
Defines mathematical models for evaluating material properties throughout the CFD solver.

This module is shared by both compressible and incompressible fluid models.
"""

import numpy as np
from scipy.interpolate import PPoly
from scipy.special import poch, factorial

#Utility functions
def normalise_interval(x, x_min, x_max, target_min = -1.0, target_max = 1.0, allow_extrapolation = False):
   x = np.asarray(x, dtype = float)
   if not np.isfinite(x_min) or not np.isfinite(x_max) or x_min >= x_max:
         raise ValueError("Invalid source interval.")
   if not np.isfinite(target_min) or not np.isfinite(target_max) or target_min >= target_max:
         raise ValueError("Invalid target interval.")
   if not np.all(np.isfinite(x)):
         raise ValueError("Non-finite input.")
   if not allow_extrapolation:
      if np.any((x < x_min) | (x > x_max)):
         raise ValueError("Input outside the source interval.")
   return target_min + ((x - x_min) / (x_max - x_min)) * (target_max - target_min)

def normalise_interval_derivative(x_min, x_max, target_min = -1.0, target_max = 1.0):
   if not np.isfinite(x_min) or not np.isfinite(x_max) or x_min >= x_max:
         raise ValueError("Invalid source interval.")
   if not np.isfinite(target_min) or not np.isfinite(target_max) or target_min >= target_max:
         raise ValueError("Invalid target interval.")
   return (target_max - target_min) / (x_max - x_min)

def validate_derivative_order(order):
    if isinstance(order, (bool, np.bool_)):
        raise ValueError("Invalid derivative order.")
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("Invalid derivative order.")
    return int(order)

########## /////----------Constant model----------///// ##########
def constant_model(value, x = None):
   if x is None:
      return float(value)
   return np.full_like(x, value, dtype = float)

def constant_model_derivative(x = None, order = 1):
    order = validate_derivative_order(order)
    return constant_model(0.0, x)


########## /////----------Linear model----------///// ##########
# f(x) = value_ref + coefficient * (x - x_0) 
def linear_model(x, value_ref, coefficient, x_0 = 0.0):
   x = np.asarray(x, dtype = float)
   return value_ref + coefficient * (x - x_0)

def linear_model_derivative(x, coefficient, order = 1):
    order = validate_derivative_order(order)
    if order == 1:
        return constant_model(coefficient, x)
    return constant_model_derivative(x)


########## /////----------Polynomial model----------///// ##########
def polynomial_model(x, coefficients, x_0 = 0.0):
   coefficients = np.asarray(coefficients, dtype = float)
   if coefficients.ndim != 1 or coefficients.size == 0:
         raise ValueError("Invalid polynomial coefficients.")
   if coefficients.size == 1:
         return constant_model(coefficients[0], x)
   if coefficients.size == 2:
         return linear_model(x, coefficients[0], coefficients[1], x_0)
   x = np.asarray(x, dtype = float)
   return np.polynomial.polynomial.polyval(x - x_0, coefficients)

def polynomial_model_derivative(x, coefficients, x_0 = 0.0, order = 1):
    order = validate_derivative_order(order)
    coefficients = np.asarray(coefficients, dtype = float)
    if coefficients.ndim != 1 or coefficients.size == 0:
        raise ValueError("Invalid polynomial coefficients.")
    derivative_coefficients = np.polynomial.polynomial.polyder(coefficients, m = order)
    return polynomial_model(x, derivative_coefficients, x_0)

########## /////----------Power-law model----------///// ##########
# f(x) = coefficient * (x - x_0) ** exponent
def power_law_model(x, coefficient, exponent, x_0 = 0.0):
   x = np.asarray(x, dtype = float)
   if not np.isfinite(exponent):
         raise ValueError("Invalid power-law exponent.")
   if exponent == 0:
         return constant_model(coefficient, x)
   if exponent == 1:
         return linear_model(x, 0.0, coefficient, x_0)
   delta_x = x - x_0
   if exponent < 0 and np.any(delta_x == 0):
         raise ValueError("Power-law singularity at x = x_0.")
   if exponent % 1 != 0 and np.any(delta_x < 0):
         raise ValueError("Negative base with non-integer exponent.")
   return coefficient * np.power(delta_x, exponent)

def power_law_model_derivative(x, coefficient, exponent, x_0=0.0, order=1):
    order = validate_derivative_order(order)
    if not np.isfinite(exponent):
        raise ValueError("Invalid power-law exponent.")
    if exponent >= 0 and exponent % 1 == 0 and order > exponent:
        return constant_model_derivative(x)
    factor = poch(exponent - order + 1, order)
    return power_law_model(x, coefficient * factor, exponent - order, x_0)

########## /////----------Exponential model----------///// ##########
# f(x) = value_ref * exp(coefficient * (x - x_0))
def exponential_model(x, value_ref, coefficient, x_0 = 0.0):
   x = np.asarray(x, dtype = float)
   if coefficient == 0:
         return constant_model(value_ref, x)
   return value_ref * np.exp(coefficient * (x - x_0))

def exponential_model_derivative(x, value_ref, coefficient, x_0 = 0.0, order = 1):
    order = validate_derivative_order(order)
    return exponential_model(x, value_ref * coefficient ** order, coefficient, x_0)

########## /////----------Logarithmic model----------///// ##########
# f(x) = value_ref + coefficient * log_base(x / x_0)
def logarithmic_model(x, value_ref, coefficient, x_0=1.0, base=np.e):
   x = np.asarray(x, dtype = float)
   if not np.isfinite(base) or base <= 0 or base == 1:
         raise ValueError("Invalid logarithmic base.")
   if not np.isfinite(x_0) or x_0 <= 0:
         raise ValueError("Invalid logarithmic reference state.")
   if np.any(x <= 0):
         raise ValueError("Logarithmic input must be positive.")
   if coefficient == 0:
         return constant_model(value_ref, x)
   return value_ref + coefficient * np.log(x / x_0) / np.log(base)

def logarithmic_model_derivative(x, coefficient, base=np.e, order=1):
    x = np.asarray(x, dtype = float)
    order = validate_derivative_order(order)
    if not np.isfinite(base) or base <= 0 or base == 1:
        raise ValueError("Invalid logarithmic base.")
    if np.any(x <= 0):
        raise ValueError("Logarithmic input must be positive.")
    factor = (-1) ** (order - 1) * factorial(order - 1)
    return power_law_model(x, coefficient * factor / np.log(base), -order)

########## /////----------Chebyshev polynomial model----------///// ##########
def chebyshev_model(x, coefficients, x_min, x_max):
   coefficients = np.asarray(coefficients, dtype = float)
   if coefficients.ndim != 1 or coefficients.size == 0:
         raise ValueError("Invalid Chebyshev coefficients.")
   x_normalised = normalise_interval(x, x_min, x_max)
   if coefficients.size == 1:
         return constant_model(coefficients[0], x_normalised)
   if coefficients.size == 2:
         return linear_model(x_normalised, coefficients[0], coefficients[1])
   return np.polynomial.chebyshev.chebval(x_normalised, coefficients)

def chebyshev_model_derivative(x, coefficients, x_min, x_max, order = 1):
    order = validate_derivative_order(order)
    coefficients = np.asarray(coefficients, dtype = float)
    if coefficients.ndim != 1 or coefficients.size == 0:
        raise ValueError("Invalid Chebyshev coefficients.")
    derivative_coefficients = np.polynomial.chebyshev.chebder(coefficients, m=order)
    scale = normalise_interval_derivative(x_min, x_max)
    return chebyshev_model(x, derivative_coefficients, x_min, x_max) * scale ** order



########## /////----------Fourier series model----------///// ##########
def fourier_model(x, value_ref, cosine_coefficients, sine_coefficients, omega, x_0 = 0.0):
   x = np.asarray(x, dtype = float)
   a = np.asarray(cosine_coefficients, dtype = float)
   b = np.asarray(sine_coefficients, dtype = float)
   if a.ndim != 1 or b.ndim != 1 or a.size != b.size:
        raise ValueError("Invalid Fourier coefficients.")
   if not np.isfinite(omega) or omega <= 0:
        raise ValueError("Invalid fundamental frequency.")
   result = constant_model(value_ref, x)
   for n in range(1, a.size + 1):
        theta = n * omega * (x - x_0)
        result += (a[n - 1] * np.cos(theta) + b[n - 1] * np.sin(theta))
   return result

def fourier_model_derivative(x, cosine_coefficients, sine_coefficients, omega, x_0 = 0.0, order = 1):
    a = np.asarray(cosine_coefficients, dtype = float)
    b = np.asarray(sine_coefficients, dtype = float)
    order = validate_derivative_order(order)
    if a.ndim != 1 or b.ndim != 1 or a.size != b.size:
        raise ValueError("Invalid Fourier coefficients.")
    n = np.arange(1, a.size + 1)
    coefficients = (a - 1j * b) * (1j * n * omega) ** order
    return fourier_model(x, 0.0, coefficients.real, -coefficients.imag, omega, x_0)

########## /////----------Legendre polynomial model----------///// ##########
def legendre_model(x, coefficients, x_min, x_max):
   coefficients = np.asarray(coefficients, dtype = float)
   if coefficients.ndim != 1 or coefficients.size == 0:
         raise ValueError("Invalid Legendre coefficients.")
   x_normalised = normalise_interval(x, x_min, x_max)
   if coefficients.size == 1:
         return constant_model(coefficients[0], x_normalised)
   if coefficients.size == 2:
         return linear_model(x_normalised, coefficients[0], coefficients[1])
   return np.polynomial.legendre.legval(x_normalised, coefficients)

def legendre_model_derivative(x, coefficients, x_min, x_max, order = 1):
    order = validate_derivative_order(order)
    coefficients = np.asarray(coefficients, dtype = float)
    if coefficients.ndim != 1 or coefficients.size == 0:
        raise ValueError("Invalid Legendre coefficients.")
    derivative_coefficients = np.polynomial.legendre.legder(coefficients, m=order)
    scale = normalise_interval_derivative(x_min, x_max)
    return legendre_model(x, derivative_coefficients, x_min, x_max) * scale ** order


########## /////----------Piecewise polynomial model----------///// ##########
def validate_piecewise_polynomial(breakpoints, coefficients):
   breakpoints = np.asarray(breakpoints, dtype = float)
   coefficients = np.asarray(coefficients, dtype = float)
   if breakpoints.ndim != 1 or breakpoints.size < 2:
         raise ValueError("Invalid breakpoints.")
   if not np.all(np.isfinite(breakpoints)):
         raise ValueError("Non-finite breakpoints.")
   if np.any(np.diff(breakpoints) <= 0):
         raise ValueError("Breakpoints must be strictly increasing.")
   if coefficients.ndim != 2 or coefficients.shape[1] == 0:
         raise ValueError("Invalid polynomial coefficients.")
   if coefficients.shape[0] != breakpoints.size - 1:
         raise ValueError("Incorrect number of polynomial segments.")
   if not np.all(np.isfinite(coefficients)):
         raise ValueError("Non-finite polynomial coefficients.")
   return breakpoints, coefficients

def piecewise_polynomial(x, breakpoints, coefficients):
    x = np.asarray(x, dtype = float)
    breakpoints, coefficients = validate_piecewise_polynomial(breakpoints, coefficients)
    if not np.all(np.isfinite(x)):
        raise ValueError("Non-finite input.")
    if np.any((x < breakpoints[0]) | (x > breakpoints[-1])):
        raise ValueError("Input outside the piecewise interval.")
    model = PPoly(coefficients[:, ::-1].T, breakpoints, extrapolate = False)
    return x, model

def piecewise_polynomial_model(x, breakpoints, coefficients):
    x, model = piecewise_polynomial(x, breakpoints, coefficients)
    result = model(x)
    return result.item() if x.ndim == 0 else result

def piecewise_polynomial_model_derivative(x, breakpoints, coefficients, order = 1):
    order = validate_derivative_order(order)
    x, model = piecewise_polynomial(x, breakpoints, coefficients)
    result = model(x, nu = order)
    return result.item() if x.ndim == 0 else result
