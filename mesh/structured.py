import numpy as np
from .mesh import Mesh

########## /////----------Coordinate Generation----------///// ##########
def generate_uniform_axis(lower, upper, n_cells):
    # Validate coordinate bounds.
    if not np.isfinite(lower) or not np.isfinite(upper):
        raise ValueError("Coordinate bounds must be finite.")
    if upper <= lower:
        raise ValueError("Upper bound must exceed lower bound.")
    # Validate the number of cells.
    if (isinstance(n_cells, (bool, np.bool_)) or not isinstance(n_cells, (int, np.integer)) or n_cells <= 0):
        raise ValueError("Cell count must be a positive integer.")
    coordinates = np.linspace(lower, upper, n_cells + 1, dtype = np.float64)
    return validate_axis_coordinates(coordinates)

def validate_axis_coordinates(coordinates):
    # Reject complex-valued coordinates.
    if np.iscomplexobj(coordinates):
        raise ValueError("Axis coordinates must be real.")
    coordinates = np.array(coordinates, dtype = np.float64, order = "C", copy = True)
    if coordinates.ndim != 1:
        raise ValueError("Axis coordinates must be one-dimensional.")
    if coordinates.size < 2:
        raise ValueError("An axis must contain at least two points.")
    if not np.all(np.isfinite(coordinates)):
        raise ValueError("Axis coordinates must be finite.")
    # Require strictly increasing coordinates.
    if np.any(coordinates[1:] <= coordinates[:-1]):
        raise ValueError("Axis coordinates must be strictly increasing.")
    return coordinates

def validate_radial_coordinates(r):
    r = validate_axis_coordinates(r)
    if r[0] <= 0.0:
        raise ValueError("Radial coordinates must be positive.")
    return r

def validate_angular_coordinates(angles, *, polar = False):
    angles = validate_axis_coordinates(angles)
    if polar:
        if angles[0] <= 0.0 or angles[-1] >= np.pi: # Exclude spherical coordinate singularities.
            raise ValueError("Polar angles must lie strictly between 0 and pi.")
    else:
        if angles[-1] - angles[0] >= 2.0 * np.pi: # Periodic connectivity is not yet supported.
            raise ValueError("Periodic angular domains are not supported.")
    # Prevent degenerate or inverted angular cells.
    if np.any(np.diff(angles) >= np.pi):
        raise ValueError("Angular cell widths must be smaller than pi.")
    return angles

def validate_point_shape(point_shape):
    point_shape = tuple(point_shape)
    dimension = len(point_shape)
    if dimension not in (2, 3):
        raise ValueError("Only 2D and 3D meshes are supported.")
    for size in point_shape:
        if (isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)) or size < 2):
            raise ValueError("Each axis must contain at least two points.")
    return tuple(int(size) for size in point_shape)

def classify_structured_spacing(*axes):
    for axis in axes:
        axis = validate_axis_coordinates(axis)
        widths = np.diff(axis)
        if not np.allclose(widths, widths[0], rtol = 1e-12, atol = 0.0):
            return "non_uniform"
    return "uniform"

########## /////----------Point Generation----------///// ##########
def generate_curvilinear_points(*axes, mapping):
    dimension = len(axes)
    if dimension not in (2, 3):
        raise ValueError("Only 2D and 3D meshes are supported.")
    if not callable(mapping):
        raise TypeError("Coordinate mapping must be callable.")
    axes = tuple(validate_axis_coordinates(axis) for axis in axes)
    point_shape = tuple(axis.size for axis in axes)
    # Generate logical coordinates.
    grids = np.meshgrid(*axes, indexing = "ij")
    # Transform logical coordinates into physical coordinates.
    physical_coordinates = mapping(*grids)
    if not isinstance(physical_coordinates, (tuple, list)):
        raise TypeError("Mapping must return coordinate components.")
    if len(physical_coordinates) != dimension:
        raise ValueError("Mapping output dimension is inconsistent.")
    components = []
    for coordinate in physical_coordinates:
        if np.iscomplexobj(coordinate):
            raise ValueError("Physical coordinates must be real.")
        coordinate = np.asarray(coordinate, dtype = np.float64)
        if coordinate.shape != point_shape:
            raise ValueError("Mapped coordinate shape is inconsistent.")
        if not np.all(np.isfinite(coordinate)):
            raise ValueError("Physical coordinates must be finite.")
        components.append(coordinate.ravel(order = "F"))
    points = np.column_stack(components)
    return np.ascontiguousarray(points, dtype = np.float64)

def generate_cartesian_points(*axes):
    return generate_curvilinear_points(*axes, mapping = lambda *coordinates: coordinates)

def generate_polar_points(r, theta):
    r = validate_radial_coordinates(r)
    theta = validate_angular_coordinates(theta)
    return generate_curvilinear_points(r, theta, mapping = lambda r, theta: (r * np.cos(theta), r * np.sin(theta)))

def generate_cylindrical_points(r, theta, z):
    r = validate_radial_coordinates(r)
    theta = validate_angular_coordinates(theta)
    return generate_curvilinear_points(r, theta, z, mapping = lambda r, theta, z: (r * np.cos(theta), r * np.sin(theta), z))

def generate_spherical_points(r, theta, phi):
    r = validate_radial_coordinates(r)
    theta = validate_angular_coordinates(theta, polar = True)
    phi = validate_angular_coordinates(phi)
    return generate_curvilinear_points(r, theta, phi, mapping = lambda r, theta, phi: (r * np.sin(theta) * np.cos(phi), r * np.sin(theta) * np.sin(phi), r * np.cos(theta)))

########## /////----------Cell Connectivity Generation----------///// ##########
def generate_structured_cells(point_shape):
    point_shape = validate_point_shape(point_shape)
    dimension = len(point_shape)
    cell_shape = tuple(size - 1 for size in point_shape)
    # Point numbering: the first logical axis varies fastest.
    point_ids = np.arange(np.prod(point_shape), dtype = np.intp).reshape(point_shape, order = "F")
    # Obtain the first vertex of each cell.
    base = point_ids[tuple(slice(0, size) for size in cell_shape)].ravel(order = "F")
    # Logical point-index strides.
    s0 = 1
    s1 = point_shape[0]
    offsets = np.array([0, s0, s0 + s1, s1], dtype = np.intp)
    if dimension == 2:
        cell_type = "quadrilateral"
    else:
        s2 = point_shape[0] * point_shape[1]
        offsets = np.concatenate([offsets, offsets + s2])
        cell_type = "hexahedron"
    # Vectorised cell connectivity generation.
    cells = base[:, None] + offsets[None, :]
    return np.ascontiguousarray(cells), cell_type

########## /////----------Boundary Patch Generation----------///// ##########
def get_structured_axis_names(coordinate_system, dimension):
    axis_names = {"cartesian": ("x", "y", "z"), "polar": ("r", "theta"), "cylindrical": ("r", "theta", "z"), "spherical": ("r", "theta", "phi"), "curvilinear": ("xi", "eta", "zeta")}
    if coordinate_system not in axis_names:
        raise ValueError("Unsupported coordinate system.")
    names = axis_names[coordinate_system][:dimension]
    if len(names) != dimension:
        raise ValueError("Coordinate system dimension mismatch.")
    return names

def get_logical_point_indices(point_indices, point_shape):
    point_shape = validate_point_shape(point_shape)
    point_indices = np.asarray(point_indices)
    if not np.issubdtype(point_indices.dtype, np.integer):
        raise ValueError("Point indices must be integers.")
    n_points = np.prod(point_shape)
    if np.any(point_indices < 0) or np.any(point_indices >= n_points):
        raise ValueError("Point index out of range.")
    logical_indices = []
    stride = 1
    for size in point_shape:
        indices = (point_indices // stride) % size
        logical_indices.append(indices)
        stride *= size
    return np.stack(logical_indices, axis = -1)

def generate_structured_boundary_patches(mesh, point_shape, coordinate_system):
    point_shape = validate_point_shape(point_shape)
    dimension = len(point_shape)
    if mesh.dimension != dimension:
        raise ValueError("Mesh dimension mismatch.")
    if mesh.topology != "structured":
        raise ValueError("Mesh must be structured.")
    if mesh.n_points != np.prod(point_shape):
        raise ValueError("Structured point count mismatch.")
    if mesh.n_cells != np.prod([size - 1 for size in point_shape]):
        raise ValueError("Structured cell count mismatch.")
    if mesh.boundary_patches:
        raise ValueError("Mesh already contains boundary patches.")
    axis_names = get_structured_axis_names(coordinate_system, dimension)
    # Retrieve boundary face connectivity.
    boundary_faces = mesh.boundary_faces
    starts = mesh.face_offsets[boundary_faces]
    ends = mesh.face_offsets[boundary_faces + 1]
    # Structured quadrilateral and hexahedral meshes contain line and quadrilateral faces, respectively.
    n_face_vertices = 2 if dimension == 2 else 4
    if np.any(ends - starts != n_face_vertices):
        raise ValueError("Invalid structured face connectivity.")
    face_positions = (starts[:, None] + np.arange(n_face_vertices, dtype = np.intp))
    face_vertices = mesh.face_connectivity[face_positions]
    # Convert global point IDs into logical point indices.
    logical_indices = get_logical_point_indices(face_vertices, point_shape)
    patches = {}
    assignment_counts = np.zeros(boundary_faces.size, dtype = np.intp)
    for axis, name in enumerate(axis_names):
        indices = logical_indices[:, :, axis]
        minimum_mask = np.all(indices == 0, axis = 1)
        maximum_mask = np.all(indices == point_shape[axis] - 1, axis = 1)
        patches[f"{name}_min"] = boundary_faces[minimum_mask]
        patches[f"{name}_max"] = boundary_faces[maximum_mask]
        assignment_counts += minimum_mask
        assignment_counts += maximum_mask
    # Every boundary face must belong to exactly one patch.
    if np.any(assignment_counts != 1):
        raise ValueError("Invalid structured boundary assignment.")
    # Validate the expected number of faces on each side.
    for axis, name in enumerate(axis_names):
        expected_count = np.prod([size - 1 for i, size in enumerate(point_shape) if i != axis])
        if (patches[f"{name}_min"].size != expected_count or patches[f"{name}_max"].size != expected_count):
            raise ValueError("Structured boundary face count mismatch.")
    # Register validated patches.
    for name, face_indices in patches.items():
        mesh.add_boundary_patch(face_indices, name = name)
    mesh.validate_boundary_patches()

########## /////----------Mesh Construction----------///// ##########
def generate_structured_mesh(*axes, coordinate_system = "cartesian", mapping = None, strict_geometry = False):
    dimension = len(axes)
    if dimension not in (2, 3):
        raise ValueError("Only 2D and 3D meshes are supported.")
    axes = tuple(validate_axis_coordinates(axis) for axis in axes)
    point_shape = tuple(axis.size for axis in axes)
    # Supported coordinate systems.
    generators = {
        "cartesian": (generate_cartesian_points, (2, 3)),
        "polar": (generate_polar_points, (2,)),
        "cylindrical": (generate_cylindrical_points, (3,)),
        "spherical": (generate_spherical_points, (3,)),
        "curvilinear": (generate_curvilinear_points, (2, 3))
    }
    if coordinate_system not in generators:
        raise ValueError("Unsupported coordinate system.")
    generator, supported_dimensions = generators[coordinate_system]
    if dimension not in supported_dimensions:
        raise ValueError("Coordinate system is incompatible with mesh dimension.")
    # Generate physical coordinates.
    if coordinate_system == "curvilinear":
        points = generator(*axes, mapping = mapping)
    else:
        if mapping is not None:
            raise ValueError("Custom mapping requires a curvilinear coordinate system.")
        points = generator(*axes)
    # Generate structured cell connectivity.
    cells, cell_type = generate_structured_cells(point_shape)
    cell_types = (cell_type,) * cells.shape[0]
    # Classify mesh configuration.
    spacing = classify_structured_spacing(*axes)
    geometry = ("cartesian" if coordinate_system == "cartesian" else "curvilinear")
    # Construct and process the mesh.
    mesh = Mesh(
        dimension = dimension,
        points = points,
        cells = cells,
        cell_types = cell_types,
        topology = "structured",
        spacing = spacing,
        geometry = geometry,
        source = "generated",
        motion = "static",
        refinement = "fixed",
        strict_geometry = strict_geometry
    )
    # Generate and validate structured boundary patches.
    generate_structured_boundary_patches(mesh, point_shape, coordinate_system)
    return mesh
