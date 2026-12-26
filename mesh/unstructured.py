import numpy as np
from .mesh import Mesh
from scipy.spatial import Delaunay, QhullError

########## /////----------Coordinate Normalisation----------///// ##########
def _normalise_coordinates(points): # internal helper
    # Translate coordinates while allowing overflow detection.
    with np.errstate(over = "ignore"):
        displacements = points - points[0]
    # Prevent overflow for extreme coordinate magnitudes.
    if not np.all(np.isfinite(displacements)):
        half_points = points * 0.5
        displacements = half_points - half_points[0]
    # Apply uniform coordinate scaling.
    coordinate_scale = np.max(np.abs(displacements))
    if coordinate_scale == 0.0:
        raise ValueError("Point cloud has zero geometric extent.")
    return displacements / coordinate_scale

########## /////----------Point Cloud Validation----------///// ##########
def validate_point_cloud(points):
    # Reject complex-valued coordinates.
    if np.iscomplexobj(points):
        raise ValueError("Point coordinates must be real.")
    points = np.array(points, dtype = np.float64, order = "C", copy = True)
    # Validate point array dimensions.
    if points.ndim != 2:
        raise ValueError("Points must be a two-dimensional array.")
    dimension = points.shape[1]
    if dimension not in (2, 3):
        raise ValueError("Only 2D and 3D point clouds are supported.")
    # Validate the minimum number of points.
    if points.shape[0] < dimension + 1:
        raise ValueError("Insufficient points for mesh generation.")
    # Validate coordinate values.
    if not np.all(np.isfinite(points)):
        raise ValueError("Point coordinates must be finite.")
    # Reject duplicate points.
    if np.unique(points, axis = 0).shape[0] != points.shape[0]:
        raise ValueError("Duplicate points are not allowed.")
    normalised_points = _normalise_coordinates(points) # Normalise coordinates for numerical validation.
    # Check numerical affine dimension without imposing additional mesh quality or aspect ratio restrictions.
    if np.linalg.matrix_rank(normalised_points[1:]) < dimension:
        raise ValueError("Point cloud is numerically geometrically degenerate.")
    return points

########## /////----------Connectivity Validation----------///// ##########
def _validate_point_coverage(cells, n_points):
    # Ensure all input points are referenced by cells.
    used_points = np.zeros(n_points, dtype = bool)
    used_points[cells] = True
    if not np.all(used_points):
        raise RuntimeError("Mesh generation produced unused points.")

########## /////----------Delaunay Triangulation----------///// ##########
def triangulate(points):
    points = validate_point_cloud(points) # Validate input point cloud.
    dimension = points.shape[1]
    normalised_points = _normalise_coordinates(points) # Normalise coordinates for numerical stability.
    # Generate Delaunay triangulation.
    try:
        triangulation = Delaunay(normalised_points)
    except QhullError as error:
        raise RuntimeError(f"{dimension}D Delaunay triangulation failed.") from error
    # Extract independent simplex connectivity.
    cells = np.array(triangulation.simplices, dtype = np.intp, order = "C", copy = True)
    # Validate point coverage.
    _validate_point_coverage(cells, points.shape[0])
    # Enforce positive tetrahedral orientation.
    if dimension == 3:
        vertices = normalised_points[cells]
        jacobians = vertices[:, 1:] - vertices[:, :1]
        signs, _ = np.linalg.slogdet(jacobians)
        if np.any(signs == 0):
            raise RuntimeError("Triangulation produced numerically singular tetrahedra.")
        negative = signs < 0
        cells[negative] = cells[negative][:, [0, 2, 1, 3]]
    return points, cells

########## /////----------Unstructured Mesh Generation----------///// ##########
def generate_simplex_mesh(points, *, spacing, geometry, strict_geometry = False):
    # Generate simplex connectivity.
    points, cells = triangulate(points)
    # Determine spatial dimension.
    dimension = points.shape[1]
    # Determine simplex cell type.
    cell_type = {2: "triangle", 3: "tetrahedron"}[dimension]
    cell_types = [cell_type] * cells.shape[0]
    # Construct the common mesh object.
    return Mesh(
        dimension = dimension,
        points = points,
        cells = cells,
        cell_types = cell_types,
        topology = "unstructured",
        spacing = spacing,
        geometry = geometry,
        source = "generated",
        motion = "static",
        refinement = "fixed",
        strict_geometry = strict_geometry
    )
