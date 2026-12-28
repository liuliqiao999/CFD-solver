import math
import numpy as np
from .domain import BallDomain


########## /////----------Radial Boundary Accuracy----------///// ##########
def _minimum_segment_radius(a, b):
    # Find the closest point on a line segment to the origin.
    edge = b - a
    length_squared = np.dot(edge, edge)
    if not np.isfinite(length_squared) or length_squared <= 0:
        raise ValueError("Invalid boundary edge.")
    parameter = np.clip(-np.dot(a, edge) / length_squared, 0.0, 1.0)
    closest = a + parameter * edge
    return math.hypot(*closest)


def _face_radial_bounds(vertices, normal):
    maximum = max(math.hypot(*vertex) for vertex in vertices)
    count = len(vertices)
    if count == 2:
        minimum = _minimum_segment_radius(vertices[0], vertices[1])
    elif count == 3 and vertices.shape[1] == 3:
        # Find the minimum radius along triangle edges.
        minimum = min(_minimum_segment_radius(vertices[i], vertices[(i + 1) % 3]) for i in range(3))
        # Project the origin onto the triangle plane.
        projection = np.dot(vertices[0], normal) * normal
        # Determine whether the projection lies inside the triangle.
        orientations = []
        for i in range(3):
            a = vertices[i]
            b = vertices[(i + 1) % 3]
            orientation = np.dot(np.cross(b - a, projection - a), normal)
            orientations.append(orientation)
        if (all(value >= 0 for value in orientations) or all(value <= 0 for value in orientations)):
            minimum = min(minimum, math.hypot(*projection))
    else:
        raise ValueError("Unsupported radial boundary face type.")
    return minimum, maximum

def assess_radial_boundary(mesh, domain, face_indices):
    # Validate the analytical reference geometry.
    if not isinstance(domain, BallDomain):
        raise TypeError("Expected a BallDomain.")
    if mesh.dimension != domain.dimension:
        raise ValueError("Inconsistent spatial dimensions.")
    # Validate selected boundary faces.
    indices = np.asarray(face_indices)
    if indices.ndim != 1 or indices.size == 0:
        raise ValueError("Invalid boundary face selection.")
    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError("Face indices must be integers.")
    if np.any(indices < 0) or np.any(indices >= mesh.n_faces):
        raise ValueError("Face index out of range.")
    if np.unique(indices).size != indices.size:
        raise ValueError("Duplicate boundary face indices.")
    if np.any(mesh.neighbour[indices] != -1):
        raise ValueError("Selection contains internal faces.")
    centre = np.asarray(domain.centre, dtype = np.float64)
    radius = domain.radius
    relative_errors = np.empty(indices.size, dtype = np.float64)
    for i, face_index in enumerate(indices):
        vertices = mesh.points[mesh.get_face_vertices(face_index)]
        # Translate and normalise by the analytical radius.
        with np.errstate(over = "ignore", invalid = "ignore"):
            vertices = (vertices - centre) / radius
        if not np.all(np.isfinite(vertices)):
            raise ValueError("Invalid normalised coordinates.")
        minimum, maximum = _face_radial_bounds(vertices, mesh.face_normals[face_index])
        relative_errors[i] = max(abs(minimum - 1.0), abs(maximum - 1.0))
    if not np.all(np.isfinite(relative_errors)):
        raise ValueError("Invalid radial boundary errors.")
    worst = int(np.argmax(relative_errors))
    maximum_error = float(relative_errors[worst])
    return {
        "reference_radius": radius,
        "n_faces": indices.size,
        "face_indices": indices.copy(),
        "face_relative_errors": relative_errors,
        "maximum_relative_error": maximum_error,
        "maximum_absolute_error": radius * maximum_error,
        "mean_relative_error": float(np.mean(relative_errors)),
        "worst_face_index": int(indices[worst])
    }
