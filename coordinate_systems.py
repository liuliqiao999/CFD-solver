"""
Defines coordinate systems and transformations
"""
import numpy as np

########## /////----------Coordinate system definition----------///// ##########
cartesian = 0
polar = 1
cylindrical = 2
spherical = 3

coordinate_systems_2d = [cartesian, polar]
coordinate_systems_3d = [cartesian, cylindrical, spherical]

########## /////----------Spatial axis definition----------///// ##########
xy_plane = [True, True, False]
xz_plane = [True, False, True]
yz_plane = [False, True, True]
xyz_space = [True, True, True]

spatial_planes = [xy_plane, xz_plane, yz_plane]

########## /////----------Coordinate representation----------///// ##########
cartesian_coordinates_2d = np.zeros(3) #[t,x,y]
polar_coordinates_2d = np.zeros(3)     #[t,r,theta]

cartesian_coordinates_3d = np.zeros(4)   #[t,x,y,z]
cylindrical_coordinates_3d = np.zeros(4) #[t,r,theta,z]
spherical_coordinates_3d = np.zeros(4)   #[t,r,theta,phi]


########## /////----------Transformation Calculations----------///// ##########
"""
[cos -sin 0]
[sin  cos 0]
[ 0    0  1]
"""
def rotation_matrix(theta, active_axes = None):
    if active_axes is None:
        active_axes = xy_plane
    if list(active_axes) not in spatial_planes:
        raise ValueError("Invalid rotation plane")
    theta_rad = np.deg2rad(theta)
    c, s = np.cos(theta_rad), np.sin(theta_rad)
    matrix = np.eye(3)
    indices = np.flatnonzero(active_axes)
    matrix[np.ix_(indices, indices)] = np.array([[c, -s],[s,  c]])
    return matrix

def transformation_matrix(source_basis, target_basis):
    return target_basis.T @ source_basis

def transform_vector(vector, source_basis, target_basis):
    vector = np.asarray(vector, dtype = float)
    if vector.shape != (3,):
        raise ValueError("Invalid vector shape")
    matrix = transformation_matrix(source_basis, target_basis)
    return matrix @ vector


def transform_tensor(tensor, source_basis, target_basis):
    tensor = np.asarray(tensor, dtype = float)
    if tensor.shape != (3, 3):
        raise ValueError("Invalid tensor shape")
    matrix = transformation_matrix(source_basis, target_basis)
    return matrix @ tensor @ matrix.T

########## /////----------2D coordinate system----------///// ##########
class Coordinate2D:
    def __init__(self, coordinates, active_axes = None, source_system = cartesian):
        if active_axes is None:
            active_axes = xy_plane
        if len(active_axes) != 3:
            raise ValueError("Invalid number of spatial axes")
        if not all(isinstance(axis, (bool, np.bool_)) for axis in active_axes):
            raise TypeError("Active axes must be Boolean values")
        if sum(active_axes) != 2:
            raise ValueError("2D requires exactly two active axes")
        self.active_axes = list(active_axes)
        if source_system not in coordinate_systems_2d:
            raise ValueError("Invalid 2D coordinate system")
        if source_system == polar:
            coordinates = self.from_polar(coordinates)
        coordinates = np.asarray(coordinates, dtype = float)
        if coordinates.shape == (3,):
            self.t = coordinates[0]
            spatial = iter(coordinates[1:])
            self.x, self.y, self.z = [next(spatial) if active else 0.0 for active in self.active_axes]
        elif coordinates.shape == (4,):
            spatial = coordinates[1:]
            if np.any(spatial[np.logical_not(self.active_axes)] != 0):
                raise ValueError("Inactive coordinates must be zero")
            self.t, self.x, self.y, self.z = coordinates
        else:
            raise ValueError("Invalid coordinate length")

    def to_list(self):
        return [self.t, self.x, self.y, self.z]

    def spatial_vector(self):
        return np.array(self.to_list()[1:], dtype = float)

    def spatial_dimension(self):
        return sum(self.active_axes)

    def active_coordinates(self):
        return self.spatial_vector()[self.active_axes]

    def to_polar(self):
        a, b = self.active_coordinates()
        r = np.hypot(a, b)
        theta = 0.0 if r == 0 else np.rad2deg(np.arctan2(b, a))
        return [self.t, r, theta]

    def from_polar(self, polar_coordinates):
        if len(polar_coordinates) != 3:
            raise ValueError("Invalid polar coordinate length")
        t, r, theta = polar_coordinates
        theta_rad = np.deg2rad(theta)
        a = r * np.cos(theta_rad)
        b = r * np.sin(theta_rad)
        spatial = iter([a, b])
        spatial_coords = [next(spatial) if active else 0 for active in self.active_axes]
        return [t] + spatial_coords

    def transform(self, target_system = cartesian):
        if target_system == cartesian:
            return self.to_list()
        elif target_system == polar:
            return self.to_polar()
        else:
            raise ValueError("Invalid 2D coordinate system")

    def basis_matrix(self, coordinate_system = cartesian):
        if coordinate_system == cartesian:
            return np.eye(3)
        elif coordinate_system == polar:
            theta = self.to_polar()[2]
            return rotation_matrix(theta, self.active_axes)
        else:
            raise ValueError("Invalid 2D coordinate system")

    def scale_factors(self, coordinate_system = cartesian):
        if coordinate_system == cartesian:
            return np.ones(3)
        elif coordinate_system == polar:
            r = self.to_polar()[1]
            factors = np.ones(3)
            factors[self.active_axes] = [1.0, r]
            return factors
        else:
            raise ValueError("Invalid 2D coordinate system")

########## /////----------3D coordinate system----------///// ##########
class Coordinate3D:
    def __init__(self, coordinates, source_system = cartesian):
        if source_system not in coordinate_systems_3d:
            raise ValueError("Invalid 3D coordinate system")
        self.active_axes = xyz_space.copy()
        if source_system == cylindrical:
            coordinates = self.from_cylindrical(coordinates)
        elif source_system == spherical:
            coordinates = self.from_spherical(coordinates)
        coordinates = np.asarray(coordinates, dtype = float)
        if coordinates.shape != (4,):
            raise ValueError("Invalid coordinate length")
        self.t, self.x, self.y, self.z = coordinates

    def to_list(self):
        return [self.t, self.x, self.y, self.z]

    def spatial_vector(self):
        return np.array(self.to_list()[1:], dtype = float)

    def spatial_dimension(self):
        return sum(self.active_axes)

    def active_coordinates(self):
        return self.spatial_vector()[self.active_axes]

    def to_cylindrical(self):
        r = np.hypot(self.x, self.y)
        theta = 0.0 if r == 0 else np.rad2deg(np.arctan2(self.y, self.x))
        return [self.t, r, theta, self.z]

    def from_cylindrical(self, cylindrical_coordinates):
        if len(cylindrical_coordinates) != 4:
            raise ValueError("Invalid cylindrical coordinate length")
        t, r, theta, z = cylindrical_coordinates
        theta_rad = np.deg2rad(theta)
        x = r * np.cos(theta_rad)
        y = r * np.sin(theta_rad)
        return [t, x, y, z]

    def to_spherical(self):
        radial_distance = np.hypot(self.x, self.y)
        r = np.hypot(radial_distance, self.z)
        theta = np.rad2deg(np.arctan2(radial_distance, self.z))
        phi = (0.0 if radial_distance == 0 else np.rad2deg(np.arctan2(self.y, self.x)))
        if r == 0:
            theta = 0.0
        return [self.t, r, theta, phi]

    def from_spherical(self, spherical_coordinates):
        if len(spherical_coordinates) != 4:
            raise ValueError("Invalid spherical coordinate length")
        t, r, theta, phi = spherical_coordinates
        theta_rad = np.deg2rad(theta)
        phi_rad = np.deg2rad(phi)
        x = r * np.sin(theta_rad) * np.cos(phi_rad)
        y = r * np.sin(theta_rad) * np.sin(phi_rad)
        z = r * np.cos(theta_rad)
        if theta == 0 or theta == 180:
            x = y = 0.0
        return [t, x, y, z]

    def transform(self, target_system=cartesian):
        if target_system == cartesian:
            return self.to_list()
        elif target_system == cylindrical:
            return self.to_cylindrical()
        elif target_system == spherical:
            return self.to_spherical()
        else:
            raise ValueError("Invalid 3D coordinate system")

    def basis_matrix(self, coordinate_system = cartesian):
        if coordinate_system == cartesian:
            return np.eye(3)
        elif coordinate_system == cylindrical:
            theta = self.to_cylindrical()[2]
            return rotation_matrix(theta, xy_plane)
        elif coordinate_system == spherical:
            _, _, theta, phi = self.to_spherical()
            permutation = np.array([[1, 0, 0],[0, 0, 1],[0, -1, 0]])
            return (rotation_matrix(phi, xy_plane) @ rotation_matrix(90 - theta, xz_plane) @ permutation)
        else:
            raise ValueError("Invalid 3D coordinate system")

    def scale_factors(self, coordinate_system = cartesian):
        if coordinate_system == cartesian:
            return np.ones(3)
        elif coordinate_system == cylindrical:
            r = self.to_cylindrical()[1]
            return np.array([1.0, r, 1.0])
        elif coordinate_system == spherical:
            radial_distance = np.hypot(self.x, self.y)
            r = np.hypot(radial_distance, self.z)
            return np.array([1.0, r, radial_distance])
        else:
            raise ValueError("Invalid 3D coordinate system")

########## /////----------Calculations----------///// ##########
def jacobian_matrix(basis, scale_factors): 
    return basis @ np.diag(scale_factors) # Only works for orthogonal coordinate systems

def metric_tensor(jacobian):
    return jacobian.T @ jacobian

def volume_factor(jacobian):
    return np.abs(np.linalg.det(jacobian))

def double_contraction(tensor_a, tensor_b):
    tensor_a = np.asarray(tensor_a, dtype = float)
    tensor_b = np.asarray(tensor_b, dtype = float)
    if tensor_a.shape != (3, 3) or tensor_b.shape != (3, 3):
        raise ValueError("Invalid tensor shape")
    return np.sum(tensor_a * tensor_b)

kronecker_delta = np.eye(3)

levi_civita = np.zeros((3, 3, 3))
levi_civita[[0, 1, 2], [1, 2, 0], [2, 0, 1]] = 1
levi_civita[[0, 1, 2], [2, 0, 1], [1, 2, 0]] = -1


########## /////----------Calculus & Operators----------///// ##########
# Only handles differential operators, not numerical differentiation.
# Angular derivatives are evaluated in radians.
# Vector and tensor outputs use local orthonormal bases.
# Derivatives along inactive spatial axes are zero.
def gradient(partial_derivatives, scale_factors):
    partial_derivatives = np.asarray(partial_derivatives, dtype = float)
    scale_factors = np.asarray(scale_factors, dtype = float)
    if partial_derivatives.shape != (3,):
        raise ValueError("Invalid partial derivative shape")
    if scale_factors.shape != (3,):
        raise ValueError("Invalid scale factor shape")
    if np.any(scale_factors == 0):
        raise ValueError("Coordinate singularity")
    return partial_derivatives / scale_factors

def area_factors(scale_factors):
    scale_factors = np.asarray(scale_factors, dtype = float)
    if scale_factors.shape != (3,):
        raise ValueError("Invalid scale factor shape")
    h1, h2, h3 = scale_factors
    return np.array([h2 * h3, h1 * h3, h1 * h2])

def divergence(partial_derivatives, scale_factors):
    partial_derivatives = np.asarray(partial_derivatives, dtype = float)
    scale_factors = np.asarray(scale_factors, dtype = float)
    if partial_derivatives.shape != (3,):
        raise ValueError("Invalid partial derivative shape")
    if scale_factors.shape != (3,):
        raise ValueError("Invalid scale factor shape")
    if np.any(scale_factors == 0):
        raise ValueError("Coordinate singularity")
    return np.sum(partial_derivatives) / np.prod(scale_factors)

def vector_gradient(partial_derivatives, basis, scale_factors):
    partial_derivatives = np.asarray(partial_derivatives, dtype = float)
    scale_factors = np.asarray(scale_factors, dtype = float)
    if partial_derivatives.shape != (3, 3):
        raise ValueError("Invalid partial derivative shape")
    if scale_factors.shape != (3,):
        raise ValueError("Invalid scale factor shape")
    if np.any(scale_factors == 0):
        raise ValueError("Coordinate singularity")
    return (basis.T @ partial_derivatives) / scale_factors

def tensor_divergence(partial_derivatives, basis, scale_factors):
    partial_derivatives = np.asarray(partial_derivatives, dtype = float)
    scale_factors = np.asarray(scale_factors, dtype = float)
    if partial_derivatives.shape != (3, 3, 3):
        raise ValueError("Invalid partial derivative shape")
    if scale_factors.shape != (3,):
        raise ValueError("Invalid scale factor shape")
    if np.any(scale_factors == 0):
        raise ValueError("Coordinate singularity")
    scaled_basis = basis / scale_factors
    return basis.T @ np.einsum("ijk,jk->i", partial_derivatives, scaled_basis)

def tensor_gradient(partial_derivatives, basis, scale_factors):
    partial_derivatives = np.asarray(partial_derivatives, dtype = float)
    scale_factors = np.asarray(scale_factors, dtype = float)
    if partial_derivatives.shape != (3, 3, 3):
        raise ValueError("Invalid partial derivative shape")
    if scale_factors.shape != (3,):
        raise ValueError("Invalid scale factor shape")
    if np.any(scale_factors == 0):
        raise ValueError("Coordinate singularity")
    return np.einsum("ia,jb,ijc->abc", basis, basis, partial_derivatives) / scale_factors

def strain_rate_tensor(velocity_gradient):
    return 0.5 * (velocity_gradient + velocity_gradient.T)

def rotation_rate_tensor(velocity_gradient):
    return 0.5 * (velocity_gradient - velocity_gradient.T)

def shear_rate(strain_rate):
    return np.sqrt(2.0 * double_contraction(strain_rate, strain_rate))

def curl(partial_derivatives, scale_factors):
    partial_derivatives = np.asarray(partial_derivatives, dtype = float)
    scale_factors = np.asarray(scale_factors, dtype = float)
    if partial_derivatives.shape != (3, 3):
        raise ValueError("Invalid partial derivative shape")
    if scale_factors.shape != (3,):
        raise ValueError("Invalid scale factor shape")
    if np.any(scale_factors == 0):
        raise ValueError("Coordinate singularity")
    return np.einsum("ijk,jk->i", levi_civita, partial_derivatives) / area_factors(scale_factors)

def angular_velocity(partial_derivatives, scale_factors):
    return 0.5 * curl(partial_derivatives, scale_factors)

def deviatoric_tensor(tensor):
    return tensor - np.trace(tensor) / 3.0 * kronecker_delta

def tensor_invariants(tensor):
    I1 = np.trace(tensor)
    I2 = 0.5 * (I1 ** 2 - double_contraction(tensor, tensor.T))
    I3 = np.linalg.det(tensor)
    return np.array([I1, I2, I3])

def material_derivative(time_derivative, spatial_gradient, velocity):
    time_derivative = np.asarray(time_derivative, dtype = float)
    spatial_gradient = np.asarray(spatial_gradient, dtype = float)
    velocity = np.asarray(velocity, dtype = float)
    if velocity.shape != (3,):
        raise ValueError("Invalid velocity shape")
    if spatial_gradient.shape != time_derivative.shape + (3,):
        raise ValueError("Invalid spatial gradient shape")
    return time_derivative + spatial_gradient @ velocity

