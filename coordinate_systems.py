"""
Defines coordinate systems and transformations
"""
import numpy as np
import dimensions as dim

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

########## /////----------2D coordinate system----------///// ##########
class Coordinate2D:
    def __init__(self, coordinates, active_axes=None, source_system=cartesian):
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
        coordinates = np.asarray(coordinates, dtype=float)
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
        return np.array(self.to_list()[1:], dtype=float)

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

########## /////----------3D coordinate system----------///// ##########
class Coordinate3D:
    def __init__(self, coordinates, source_system=cartesian):
        if source_system not in coordinate_systems_3d:
            raise ValueError("Invalid 3D coordinate system")
        self.active_axes = xyz_space.copy()
        if source_system == cylindrical:
            coordinates = self.from_cylindrical(coordinates)
        elif source_system == spherical:
            coordinates = self.from_spherical(coordinates)
        coordinates = np.asarray(coordinates, dtype=float)
        if coordinates.shape != (4,):
            raise ValueError("Invalid coordinate length")
        self.t, self.x, self.y, self.z = coordinates

    def to_list(self):
        return [self.t, self.x, self.y, self.z]

    def spatial_vector(self):
        return np.array(self.to_list()[1:], dtype=float)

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

