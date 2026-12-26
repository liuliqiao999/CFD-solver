import math
import numpy as np
from dataclasses import dataclass
from fractions import Fraction
from mesh import _mesh_backend

########## /////----------Domain Validation----------///// ##########
# (all helper functions)
def _validate_coordinate_vector(coordinates):
    # Reject complex-valued coordinates.
    if np.iscomplexobj(coordinates):
        raise ValueError("Domain coordinates must be real.")
    coordinates = np.asarray(coordinates, dtype = np.float64)
    # Validate spatial dimension.
    if coordinates.ndim != 1:
        raise ValueError("Domain coordinates must be one-dimensional.")
    if coordinates.size not in (2, 3):
        raise ValueError("Only 2D and 3D domains are supported.")
    # Validate coordinate values.
    if not np.all(np.isfinite(coordinates)):
        raise ValueError("Domain coordinates must be finite.")
    return coordinates

def _validate_radius(radius):
    if np.iscomplexobj(radius):
        raise ValueError("Domain radius must be real.")
    radius = np.asarray(radius, dtype = np.float64)
    if radius.ndim != 0:
        raise ValueError("Domain radius must be a scalar.")
    if not np.isfinite(radius) or radius <= 0.0:
        raise ValueError("Domain radius must be finite and positive.")
    return float(radius)

def _midpoint(start, end):
    start = np.asarray(start)
    end = np.asarray(end)
    with np.errstate(over = "ignore"):
        coordinate_sum = start + end
    overflow = ~np.isfinite(coordinate_sum)
    midpoint = coordinate_sum * 0.5
    midpoint[overflow] = (start[overflow] * 0.5 + end[overflow] * 0.5)
    return tuple(midpoint)

def _polygon_edge_terms(vertices):
    # Convert stored floating-point coordinates into exact fractions.
    points = tuple((Fraction(float(x)), Fraction(float(y))) for x, y in vertices)
    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1]):
        cross = x1 * y2 - x2 * y1
        yield x1, y1, x2, y2, cross

def _polygon_signed_area(vertices):
    area_twice = sum(cross for _, _, _, _, cross in _polygon_edge_terms(vertices))
    return area_twice / 2

def _validate_containment_point(point, dimension):
    point = _validate_coordinate_vector(point)
    if point.size != dimension:
        raise ValueError("Point and domain dimensions must match.")
    return point

def _exact_coordinates(coordinates):
    return tuple(Fraction(float(value)) for value in coordinates)

########## /////----------Geometric Primitives----------///// ##########
@dataclass(frozen = True)
class BoxDomain:
    lower: tuple
    upper: tuple
    def __post_init__(self):
        # Validate domain coordinates.
        lower = _validate_coordinate_vector(self.lower)
        upper = _validate_coordinate_vector(self.upper)
        # Validate dimension consistency.
        if lower.shape != upper.shape:
            raise ValueError("Domain bound dimensions do not match.")
        # Validate geometric extent.
        if np.any(upper <= lower):
            raise ValueError("Upper bounds must exceed lower bounds.")
        # Store immutable coordinates.
        object.__setattr__(self, "lower", tuple(lower))
        object.__setattr__(self, "upper", tuple(upper))

    @property
    def dimension(self):
        return len(self.lower)

    @property
    def lengths(self):
        lower = np.asarray(self.lower)
        upper = np.asarray(self.upper)
        with np.errstate(over = "ignore"):
            lengths = upper - lower
        if not np.all(np.isfinite(lengths)):
            raise OverflowError("Domain lengths exceed floating-point range.")
        return tuple(lengths)

    @property
    def centre(self):
        return _midpoint(self.lower, self.upper)

    @property
    def measure(self):
        # Decompose lengths into mantissas and exponents.
        components = [math.frexp(length) for length in self.lengths]
        mantissa = math.prod(m for m, _ in components)
        exponent = sum(e for _, e in components)
        # Reconstruct the physical measure.
        measure = math.ldexp(mantissa, exponent)
        if measure == 0.0:
            raise FloatingPointError("Domain measure underflows floating-point range.")
        return measure

    @property
    def bounding_box(self):
        return self

    def classify(self, point):
        point = _validate_containment_point(point, self.dimension)
        lower = np.asarray(self.lower)
        upper = np.asarray(self.upper)
        # Exterior.
        if np.any(point < lower) or np.any(point > upper):
            return -1
        # Boundary.
        if np.any(point == lower) or np.any(point == upper):
            return 0
        # Interior.
        return 1
    
    def contains(self, point):
        return self.classify(point) >= 0

@dataclass(frozen = True)
class BallDomain:
    centre: tuple
    radius: float
    def __post_init__(self):
        # Validate geometric parameters.
        centre = _validate_coordinate_vector(self.centre)
        radius = _validate_radius(self.radius)
        # Store immutable geometric parameters.
        object.__setattr__(self, "centre", tuple(centre))
        object.__setattr__(self, "radius", radius)

    @property
    def dimension(self):
        return len(self.centre)

    @property
    def measure(self):
        dimension = self.dimension
        coefficient = {2: math.pi, 3: 4.0 * math.pi / 3.0}[dimension]
        # Decompose radius into mantissa and exponent.
        mantissa, exponent = math.frexp(self.radius)
        # Reconstruct the physical measure.
        measure = math.ldexp(coefficient * mantissa ** dimension, exponent * dimension)
        if measure == 0.0:
            raise FloatingPointError("Domain measure underflows floating-point range.")
        return measure

    @property
    def bounding_box(self):
        centre = np.asarray(self.centre)
        with np.errstate(over = "ignore"):
            lower = centre - self.radius
            upper = centre + self.radius
        if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
            raise OverflowError("Domain bounding box exceeds floating-point range.")
        return BoxDomain(lower = tuple(lower), upper = tuple(upper))

    def classify(self, point):
        point = _validate_containment_point(point, self.dimension)
        point = _exact_coordinates(point)
        centre = _exact_coordinates(self.centre)
        radius = Fraction(self.radius)
        distance_squared = sum((x - c) ** 2 for x, c in zip(point, centre))
        radius_squared = radius ** 2
        if distance_squared > radius_squared:
            return -1
        if distance_squared == radius_squared:
            return 0
        return 1
    
    def contains(self, point):
        return self.classify(point) >= 0

@dataclass(frozen = True)
class CylinderDomain:
    start: tuple
    end: tuple
    radius: float
    def __post_init__(self):
        # Validate geometric parameters.
        start = _validate_coordinate_vector(self.start)
        end = _validate_coordinate_vector(self.end)
        radius = _validate_radius(self.radius)
        if start.size != 3 or end.size != 3: # Cylinder domains require three dimensions.
            raise ValueError("Cylinder domains must be three-dimensional.")
        # Reject geometrically degenerate cylinders.
        if np.array_equal(start, end):
            raise ValueError("Cylinder endpoints must be distinct.")
        # Store immutable geometric parameters.
        object.__setattr__(self, "start", tuple(start))
        object.__setattr__(self, "end", tuple(end))
        object.__setattr__(self, "radius", radius)

    @property
    def dimension(self):
        return 3

    @property
    def height(self):
        height = math.dist(self.start, self.end)
        if not math.isfinite(height):
            raise OverflowError("Cylinder height exceeds floating-point range.")
        return height

    @property
    def measure(self):
        # Decompose geometric parameters.
        radius_m, radius_e = math.frexp(self.radius)
        height_m, height_e = math.frexp(self.height)
        # Reconstruct the physical measure.
        measure = math.ldexp(math.pi * radius_m ** 2 * height_m, 2 * radius_e + height_e)
        if measure == 0.0:
            raise FloatingPointError("Domain measure underflows floating-point range.")
        return measure

    @property
    def axis(self):
        start = np.asarray(self.start)
        end = np.asarray(self.end)
        with np.errstate(over = "ignore"):
            displacement = end - start
        # Prevent displacement overflow.
        if not np.all(np.isfinite(displacement)):
            displacement = end * 0.5 - start * 0.5
        # Normalise the displacement before computing its norm.
        scale = np.max(np.abs(displacement))
        scaled = displacement / scale
        axis = scaled / math.hypot(*scaled)
        return tuple(axis)

    @property
    def centre(self):
        return _midpoint(self.start, self.end)

    @property
    def bounding_box(self):
        start = np.asarray(self.start)
        end = np.asarray(self.end)
        nx, ny, nz = self.axis
        radial_extent = self.radius * np.asarray([math.hypot(ny, nz), math.hypot(nx, nz), math.hypot(nx, ny)]) # Radial extent along each coordinate direction.
        # Construct the axis-aligned bounding box.
        with np.errstate(over = "ignore"):
            lower = np.minimum(start, end) - radial_extent
            upper = np.maximum(start, end) + radial_extent
        if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
            raise OverflowError("Domain bounding box exceeds floating-point range.")
        return BoxDomain(lower = tuple(lower), upper = tuple(upper))

    def classify(self, point):
        point = _validate_containment_point(point, self.dimension)
        point = _exact_coordinates(point)
        start = _exact_coordinates(self.start)
        end = _exact_coordinates(self.end)
        radius = Fraction(self.radius)
        # Axial and relative displacement vectors.
        v = tuple(b - a for a, b in zip(start, end))
        w = tuple(x - a for x, a in zip(point, start))
        vv = sum(value ** 2 for value in v)
        wv = sum(wi * vi for wi, vi in zip(w, v))
        # Axial exterior.
        if wv < 0 or wv > vv:
            return -1
        # Radial condition.
        ww = sum(value ** 2 for value in w)
        radial = ww * vv - wv ** 2
        radial_limit = radius ** 2 * vv
        # Radial exterior.
        if radial > radial_limit:
            return -1
        # End caps and lateral surface.
        if (wv == 0 or wv == vv or radial == radial_limit):
            return 0
        return 1
    
    def contains(self, point):
        return self.classify(point) >= 0

@dataclass(frozen = True)
class PolygonDomain:
    vertices: tuple
    def __post_init__(self):
        # Reject complex-valued coordinates.
        if np.iscomplexobj(self.vertices):
            raise ValueError("Polygon coordinates must be real.")
        vertices = np.ascontiguousarray(self.vertices, dtype = np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 2: # Validate coordinate dimensions.
            raise ValueError("Polygon vertices must have shape (N, 2).")
        if vertices.shape[0] < 3: # Validate vertex count.
            raise ValueError("A polygon requires at least three vertices.")
        if not np.all(np.isfinite(vertices)): # Validate coordinate values.
            raise ValueError("Polygon coordinates must be finite.")
        if np.unique(vertices, axis = 0).shape[0] != vertices.shape[0]: # Reject duplicate vertices.
            raise ValueError("Polygon contains duplicate vertices.")
        if _polygon_signed_area(vertices) == 0: # Reject polygons with zero signed area.
            raise ValueError("Polygon signed area must be non-zero.")
        _mesh_backend.validate_simple_polygon(vertices) # Validate polygon boundary geometry using C++ backend.
        # Store immutable vertices.
        object.__setattr__(self, "vertices", tuple(tuple(vertex) for vertex in vertices))

    @property
    def dimension(self):
        return 2

    @property
    def n_vertices(self):
        return len(self.vertices)

    @property
    def edges(self):
        n_vertices = self.n_vertices
        return tuple((self.vertices[i], self.vertices[(i + 1) % n_vertices]) for i in range(n_vertices))

    @property
    def bounding_box(self):
        vertices = np.asarray(self.vertices)
        lower = np.min(vertices, axis = 0)
        upper = np.max(vertices, axis = 0)
        return BoxDomain(lower = tuple(lower), upper = tuple(upper))

    @property
    def signed_area(self):
        area = float(_polygon_signed_area(self.vertices))
        if area == 0.0:
            raise FloatingPointError("Polygon area underflows floating-point range.")
        return area

    @property
    def measure(self):
        return abs(self.signed_area)

    @property
    def orientation(self):
        # +1: anticlockwise (positive orientation); -1: clockwise (negative orientation)
        area = _polygon_signed_area(self.vertices)
        return 1 if area > 0 else -1

    @property
    def centre(self):
        area_twice = Fraction(0)
        moment_x = Fraction(0)
        moment_y = Fraction(0)
        # Accumulate signed area and first-moment terms.
        for x1, y1, x2, y2, cross in _polygon_edge_terms(self.vertices):
            area_twice += cross
            moment_x += (x1 + x2) * cross
            moment_y += (y1 + y2) * cross
        # Compute the geometric centroid.
        denominator = 3 * area_twice
        return (float(moment_x / denominator), float(moment_y / denominator))

    def classify(self, point):
        point = _validate_containment_point(point, self.dimension)
        x, y = _exact_coordinates(point)
        inside = False
        for x1, y1, x2, y2, _ in _polygon_edge_terms(self.vertices):
            cross = ((x2 - x1) * (y - y1) - (y2 - y1) * (x - x1))
            # Boundary classification.
            if cross == 0:
                if (min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2)):
                    return 0
            # Ray casting.
            if (y1 > y) != (y2 > y):
                if (cross > 0) == (y2 > y1):
                    inside = not inside
        return 1 if inside else -1

    def contains(self, point):
        return self.classify(point) >= 0

########## /////----------Boolean Domains----------///// ##########
@dataclass(frozen = True)
class BooleanDomain:
    operation: str
    left: object
    right: object
    def __post_init__(self):
        # Validate Boolean operation.
        if self.operation not in ("union", "intersection", "difference"):
            raise ValueError("Unsupported Boolean domain operation.")
        # Validate domain operands.
        domain_types = (BoxDomain, BallDomain, CylinderDomain, PolygonDomain, BooleanDomain)
        if not isinstance(self.left, domain_types):
            raise TypeError("Invalid left domain operand.")
        if not isinstance(self.right, domain_types):
            raise TypeError("Invalid right domain operand.")
        # Validate spatial dimension consistency.
        if self.left.dimension != self.right.dimension:
            raise ValueError("Boolean domain dimensions must match.")

    @property
    def dimension(self):
        return self.left.dimension

    @property
    def bounding_box(self):
        # Return conservative bounds of the full-dimensional computational region.
        # None indicates that no full-dimensional region can exist within the operand bounds.
        left_bounds = self.left.bounding_box
        # Difference cannot extend beyond the left domain.
        if self.operation == "difference":
            return left_bounds
        right_bounds = self.right.bounding_box
        # Handle empty or lower-dimensional operand bounds.
        if self.operation == "union":
            if left_bounds is None:
                return right_bounds
            if right_bounds is None:
                return left_bounds
            lower = np.minimum(left_bounds.lower, right_bounds.lower)
            upper = np.maximum(left_bounds.upper, right_bounds.upper)
        else:
            # Intersection.
            if left_bounds is None or right_bounds is None:
                return None
            lower = np.maximum(left_bounds.lower, right_bounds.lower)
            upper = np.minimum(left_bounds.upper, right_bounds.upper)
            # Reject bounds without full-dimensional extent.
            if np.any(upper <= lower):
                return None
        return BoxDomain(lower = tuple(lower), upper = tuple(upper))

    def contains(self, point):
        #  Evaluate ordinary Boolean set membership.
        # Lower-dimensional intersections may be included. This is not regularised CAD containment.
        point = _validate_containment_point(point, self.dimension)
        if self.operation == "union":
            return (self.left.contains(point) or self.right.contains(point))
        if self.operation == "intersection":
            return (self.left.contains(point) and self.right.contains(point))
        return (self.left.contains(point) and not self.right.contains(point))
    