from contextlib import contextmanager
from numbers import Integral, Real
import math
from mesh.domain import (BoxDomain, BallDomain, CylinderDomain, PolygonDomain, BooleanDomain)
from mesh.mesh import Mesh
import numpy as np


########## /////----------Gmsh Session----------///// ##########
@contextmanager
def gmsh_session(model_name = "CFD-solver"):
    try: # Load the optional Gmsh dependency.
        import gmsh
    except ImportError as error:
        raise ImportError("Gmsh is required for constrained mesh generation.") from error
    if gmsh.isInitialized(): # Prevent interference with an existing Gmsh session.
        raise RuntimeError("A Gmsh session is already active.")
    try:
        # Initialise without loading external configuration files.
        gmsh.initialize(readConfigFiles = False)
        # Create the computational geometry model.
        gmsh.model.add(model_name)
        yield gmsh
    finally:
        # Release resources even if geometry or meshing fails.
        if gmsh.isInitialized():
            gmsh.finalize()

########## /////----------Geometric Entities----------///// ##########
def _validate_dim_tags(dim_tags, dimension):
    if dimension not in (2, 3): # Validate computational domain dimension.
        raise ValueError("Computational domain dimension must be 2 or 3.")
    entities = []
    for dim, tag in dim_tags:
        # Validate entity dimension and tag types.
        if (not isinstance(dim, Integral) or isinstance(dim, bool) or not isinstance(tag, Integral) or isinstance(tag, bool)):
            raise TypeError("Entity dimensions and tags must be integers.")
        if dim != dimension: # Validate computational entity dimension.
            raise ValueError("Entity dimension does not match domain dimension.")
        if tag <= 0: # Validate entity identification number.
            raise ValueError("Entity tags must be positive.")
        entities.append((int(dim), int(tag)))
    # Reject duplicate geometric entities.
    if len(set(entities)) != len(entities):
        raise ValueError("Duplicate geometric entities.")
    return entities

########## /////----------Geometry Construction----------///// ##########
def _add_box_geometry(gmsh, domain):
    dimension = domain.dimension
    occ = gmsh.model.occ
    if dimension == 2:
        x, y = domain.lower
        dx, dy = domain.lengths
        tag = occ.addRectangle(x, y, 0.0, dx, dy)
    else:
        x, y, z = domain.lower
        dx, dy, dz = domain.lengths
        tag = occ.addBox(x, y, z, dx, dy, dz)
    return _validate_dim_tags([(dimension, tag)], dimension)

def _add_ball_geometry(gmsh, domain):
    dimension = domain.dimension
    occ = gmsh.model.occ
    radius = domain.radius
    if dimension == 2:
        x, y = domain.centre
        tag = occ.addDisk(x, y, 0.0, radius, radius)
    else:
        x, y, z = domain.centre
        tag = occ.addSphere(x, y, z, radius)
    return _validate_dim_tags([(dimension, tag)], dimension)

def _add_cylinder_geometry(gmsh, domain):
    occ = gmsh.model.occ
    x, y, z = domain.start
    # Compute the complete axial displacement.
    dx, dy, dz = (float(b) - float(a) for a, b in zip(domain.start, domain.end))
    # Validate representable displacement.
    if not all(math.isfinite(value) for value in (dx, dy, dz)):
        raise OverflowError("Cylinder displacement exceeds floating-point range.")
    tag = occ.addCylinder(x, y, z, dx, dy, dz, domain.radius)
    return _validate_dim_tags([(3, tag)], domain.dimension)

def _add_polygon_geometry(gmsh, domain):
    occ = gmsh.model.occ
    vertices = domain.vertices
    # Use anticlockwise boundary ordering.
    if domain.orientation < 0:
        vertices = vertices[::-1]
    # Construct geometric points.
    point_tags = [occ.addPoint(x, y, 0.0) for x, y in vertices]
    # Construct closed polygon edges.
    line_tags = [occ.addLine(point_tags[i], point_tags[(i + 1) % domain.n_vertices]) for i in range(domain.n_vertices)]    
    loop_tag = occ.addCurveLoop(line_tags) # Construct the closed boundary loop.
    surface_tag = occ.addPlaneSurface([loop_tag]) # Construct the computational surface.
    return _validate_dim_tags([(2, surface_tag)], domain.dimension)

def _add_boolean_geometry(gmsh, domain):
    occ = gmsh.model.occ
    dimension = domain.dimension
    operation = domain.operation
    # Recursively construct the operand geometries.
    left = _build_geometry(gmsh, domain.left)
    right = _build_geometry(gmsh, domain.right)
    # Handle empty operand geometries.
    if not left or not right:
        if operation == "union":
            return left or right
        if operation == "difference" and left:
            return left
        # Remove unused geometric entities.
        remaining = left + right
        if remaining:
            occ.remove(remaining, recursive = True)
        return []
    # Select the OCC Boolean operation.
    operations = {"union": occ.fuse, "intersection": occ.intersect, "difference": occ.cut}
    boolean_operation = operations[operation]
    result, _ = boolean_operation(left, right, removeObject = True, removeTool = True) # Execute the Boolean operation.
    entities = [(dim, tag) for dim, tag in result if dim == dimension] # Retain full-dimensional computational entities.
    discarded = [(dim, tag) for dim, tag in result if dim < dimension] # Remove lower-dimensional Boolean remnants.
    if discarded:
        occ.remove(discarded, recursive = True)
    return _validate_dim_tags(entities, dimension)

def _build_geometry(gmsh, domain):
    if isinstance(domain, BoxDomain):
        return _add_box_geometry(gmsh, domain)
    if isinstance(domain, BallDomain):
        return _add_ball_geometry(gmsh, domain)
    if isinstance(domain, CylinderDomain):
        return _add_cylinder_geometry(gmsh, domain)
    if isinstance(domain, PolygonDomain):
        return _add_polygon_geometry(gmsh, domain)
    if isinstance(domain, BooleanDomain):
        return _add_boolean_geometry(gmsh, domain)
    raise TypeError("Unsupported domain type.")

########## /////----------Geometry Validation----------///// ##########
def _collect_connected_entities(gmsh, entities):
    connected = set(entities)
    pending = list(entities)
    while pending:
        dim, tag = pending.pop()
        # Points have no lower-dimensional entities.
        if dim == 0:
            continue
        _, downward = gmsh.model.getAdjacencies(dim, tag)
        for lower_tag in downward:
            entity = (dim - 1, int(lower_tag))
            # Avoid processing shared entities repeatedly.
            if entity not in connected:
                connected.add(entity)
                pending.append(entity)
    return connected

def _validate_geometry(gmsh, entities, dimension):
    entities = _validate_dim_tags(entities, dimension)
    if not entities:
        raise ValueError("Computational domain is empty.")
    existing = set(gmsh.model.getEntities()) # Retrieve all existing geometric entities.
    # Reject unsupported higher-dimensional entities.
    if any(dim > dimension for dim, _ in existing):
        raise ValueError("Unexpected higher-dimensional geometry.")
    computational = {(dim, tag) for dim, tag in existing if dim == dimension}
    # Validate computational entity consistency.
    if set(entities) != computational:
        raise ValueError("Computational entities do not match the Gmsh model.")
    # Validate the measure and boundary of each entity.
    for dim, tag in entities:
        measure = gmsh.model.occ.getMass(dim, tag)
        if not math.isfinite(measure) or measure <= 0.0:
            raise ValueError(f"Invalid geometric measure for entity {(dim, tag)}.")
        _, downward = gmsh.model.getAdjacencies(dim, tag)
        if len(downward) == 0:
            raise ValueError(f"Missing boundary for entity {(dim, tag)}.")
    connected = _collect_connected_entities(gmsh, entities)
    if not connected.issubset(existing):
        raise ValueError("Geometry contains invalid topology references.")
    # Reject orphan geometric entities.
    orphaned = existing - connected
    if orphaned:
        raise ValueError(f"Orphan geometric entities detected: {sorted(orphaned)}.")
    return entities

def _prepare_geometry(gmsh, domain):
    entities = _build_geometry(gmsh, domain)
    # Synchronise the complete geometry.
    gmsh.model.occ.synchronize()
    return _validate_geometry(gmsh, entities, domain.dimension)

########## /////----------Mesh Size Configuration----------///// ##########
def _validate_mesh_size(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive.")
    return value

def _configure_mesh_size(gmsh, mesh_size, *, min_size = None, max_size = None, curvature_elements = 0):
    # Validate global target size.
    mesh_size = _validate_mesh_size(mesh_size, "mesh_size")
    # Validate minimum size.
    if min_size is None:
        min_size = 0.0
    else:
        min_size = _validate_mesh_size(min_size, "min_size")
    # Validate maximum size.
    if max_size is None:
        max_size = mesh_size
    else:
        max_size = _validate_mesh_size(max_size, "max_size")
    # Validate size consistency.
    if not min_size <= mesh_size <= max_size:
        raise ValueError("Mesh size must lie within the specified size bounds.")
    # Validate curvature refinement configuration.
    if (isinstance(curvature_elements, bool) or not isinstance(curvature_elements, Integral)):
        raise TypeError("curvature_elements must be an integer.")
    if curvature_elements < 0:
        raise ValueError("curvature_elements must be non-negative.")
    # Configure global size bounds.
    gmsh.option.setNumber("Mesh.MeshSizeMin", min_size)
    gmsh.option.setNumber("Mesh.MeshSizeMax", max_size)
    gmsh.option.setNumber("Mesh.MeshSizeFactor", 1.0)
    # Disable additional automatic size sources.
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", int(curvature_elements))
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    # Construct the constant background size field.
    field = gmsh.model.mesh.field
    field_tag = field.add("MathEval")
    field.setString(field_tag, "F", repr(mesh_size))
    field.setAsBackgroundMesh(field_tag)
    return field_tag

def _configure_local_refinement(
    gmsh,
    entities,
    boundaries,
    *,
    mesh_size,
    boundary_size,
    gradation = 0.5,
    sampling = 200
):
    # Validate mesh size configuration.
    mesh_size = _validate_mesh_size(mesh_size, "mesh_size")
    boundary_size = _validate_mesh_size(boundary_size, "boundary_size")
    gradation = _validate_mesh_size(gradation, "gradation")
    if boundary_size >= mesh_size:
        raise ValueError("Boundary size must be smaller than global mesh size.")
    # Validate distance field sampling.
    if (isinstance(sampling, bool) or not isinstance(sampling, Integral)):
        raise TypeError("sampling must be an integer.")
    if sampling < 2:
        raise ValueError("sampling must be at least 2.")
    # Validate selected geometric boundaries.
    available = set(gmsh.model.getBoundary(entities, combined = True, oriented = False, recursive = False))
    boundaries = [tuple(entity) for entity in boundaries]
    if not boundaries:
        raise ValueError("No refinement boundaries selected.")
    if len(set(boundaries)) != len(boundaries):
        raise ValueError("Duplicate refinement boundaries.")
    if not set(boundaries).issubset(available):
        raise ValueError("Invalid refinement boundaries.")
    dimensions = {dim for dim, _ in boundaries}
    if len(dimensions) != 1:
        raise ValueError("Inconsistent boundary dimensions.")
    dimension = dimensions.pop()
    if dimension not in (1, 2):
        raise ValueError("Unsupported refinement dimension.")
    # Validate configured mesh size limits.
    minimum = gmsh.option.getNumber("Mesh.MeshSizeMin")
    maximum = gmsh.option.getNumber("Mesh.MeshSizeMax")
    if not minimum <= boundary_size < mesh_size <= maximum:
        raise ValueError("Refinement sizes exceed configured mesh size bounds.")
    # Calculate the mesh size transition distances.
    distance_min = boundary_size
    distance_max = (distance_min + (mesh_size - boundary_size) / gradation)
    if (not math.isfinite(distance_max) or distance_max <= distance_min):
        raise ValueError("Invalid refinement distance.")
    # Construct the geometric distance field.
    field = gmsh.model.mesh.field
    distance_tag = field.add("Distance")
    option = {1: "CurvesList", 2: "SurfacesList"}[dimension]
    field.setNumbers(distance_tag, option, [int(tag) for _, tag in boundaries])
    field.setNumber(distance_tag, "Sampling", int(sampling))
    # Construct the controlled size transition field.
    threshold_tag = field.add("Threshold")
    parameters = {"InField": distance_tag, "SizeMin": boundary_size, "SizeMax": mesh_size, "DistMin": distance_min, "DistMax": distance_max, "Sigmoid": 0, "StopAtDistMax": 0}
    for name, value in parameters.items():
        field.setNumber(threshold_tag, name, value)
    # Disable automatic boundary size extension.
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    # Activate the controlled refinement field.
    field.setAsBackgroundMesh(threshold_tag)
    return threshold_tag

########## /////----------Mesh Generation----------///// ##########
def _generate_mesh(gmsh, entities, dimension):
    # Validate computational entities.
    entities = _validate_dim_tags(entities, dimension)
    if not entities:
        raise ValueError("Cannot generate a mesh for an empty domain.")
    mesh = gmsh.model.mesh
    # Configure first-order simplex elements.
    gmsh.option.setNumber("Mesh.ElementOrder", 1)
    gmsh.option.setNumber("Mesh.RecombineAll", 0)
    # Determine the expected element type.
    family = {2: "Triangle", 3: "Tetrahedron"}[dimension]
    expected_type = mesh.getElementType(family, 1)
    nodes_per_element = dimension + 1
    mesh.generate(dimension)    # Generate the computational mesh.
    # Validate generated computational elements.
    total_elements = 0
    for dim, tag in entities:
        element_types, element_tags, node_tags = (mesh.getElements(dim, tag))
        if len(element_types) == 0:
            raise RuntimeError(f"No mesh elements generated for entity {(dim, tag)}.")
        entity_elements = 0
        for element_type, tags, connectivity in zip(element_types, element_tags, node_tags):
            if element_type != expected_type:
                raise RuntimeError(f"Unexpected mesh element type: {element_type}.")
            count = len(tags)
            if len(connectivity) != count * nodes_per_element:
                raise RuntimeError("Invalid element connectivity size.")
            entity_elements += count
        if entity_elements == 0:
            raise RuntimeError(f"Empty mesh for entity {(dim, tag)}.")
        total_elements += entity_elements
    return total_elements

########## /////----------Mesh Data Extraction----------///// ##########
def _map_node_tags(sorted_tags, requested_tags):
    # sorted_tags must be unique and sorted in ascending order.
    indices = np.searchsorted(sorted_tags, requested_tags)
    # Reject references outside the available node range.
    if np.any(indices >= len(sorted_tags)):
        raise ValueError("Mesh connectivity references unknown node tags.")
    # Reject references to missing node tags.
    if np.any(sorted_tags[indices] != requested_tags):
        raise ValueError("Mesh connectivity references unknown node tags.")
    return indices

def _extract_nodes(gmsh, dimension):
    if dimension not in (2, 3):
        raise ValueError("Mesh dimension must be 2 or 3.")
    node_tags, coordinates, _ = (gmsh.model.mesh.getNodes())
    node_tags = np.asarray(node_tags)
    coordinates = np.asarray(coordinates, dtype = np.float64)
    # Validate node identifiers.
    if (node_tags.ndim != 1 or node_tags.size == 0 or node_tags.dtype.kind not in ("i", "u") or np.any(node_tags <= 0)):
        raise ValueError("Invalid Gmsh node tags.")
    # Validate coordinate data.
    if coordinates.size != 3 * node_tags.size:
        raise ValueError("Invalid Gmsh node coordinate size.")
    if not np.all(np.isfinite(coordinates)):
        raise ValueError("Mesh coordinates must be finite.")
    coordinates = coordinates.reshape(-1, 3)
    # Sort nodes by their original identifiers.
    order = np.argsort(node_tags)
    node_tags = node_tags[order]
    coordinates = coordinates[order]
    # Reject duplicate node identifiers.
    if np.any(node_tags[1:] == node_tags[:-1]):
        raise ValueError("Duplicate Gmsh node tags.")
    # Validate planar geometry for 2D meshes.
    if dimension == 2:
        if np.any(coordinates[:, 2] != 0.0):
            raise ValueError("2D mesh nodes must lie on the xy-plane.")
    points = np.ascontiguousarray(coordinates[:, :dimension])
    return points, node_tags

def _extract_cells(gmsh, dimension):
    if dimension not in (2, 3):
        raise ValueError("Mesh dimension must be 2 or 3.")
    mesh = gmsh.model.mesh
    family = {2: "Triangle", 3: "Tetrahedron"}[dimension]
    expected_type = mesh.getElementType(family, 1)
    element_types, element_tags, node_tags = (mesh.getElements(dimension)) # Extract all full-dimensional mesh elements.
    # Only first-order simplex elements are supported.
    if (len(element_types) != 1 or element_types[0] != expected_type):
        raise ValueError("Unsupported computational element types.")
    element_tags = np.asarray(element_tags[0])
    connectivity = np.asarray(node_tags[0])
    # Validate element identifiers.
    if (element_tags.ndim != 1 or element_tags.size == 0 or element_tags.dtype.kind not in ("i", "u") or np.any(element_tags <= 0)):
        raise ValueError("Invalid Gmsh element tags.")
    if np.unique(element_tags).size != element_tags.size:
        raise ValueError("Duplicate Gmsh element tags.")
    # Validate connectivity.
    if (connectivity.dtype.kind not in ("i", "u") or np.any(connectivity <= 0) or connectivity.size != element_tags.size * (dimension + 1)):
        raise ValueError("Invalid mesh connectivity.")
    connectivity = connectivity.reshape(-1, dimension + 1)
    return connectivity, element_tags

def _extract_mesh_data(gmsh, dimension):
    # Extract original mesh data.
    points, node_tags = _extract_nodes(gmsh, dimension)
    connectivity, element_tags = _extract_cells(gmsh, dimension)
    used_tags = np.unique(connectivity) # Identify nodes referenced by computational cells.
    # Locate the corresponding node coordinates.
    used_indices = _map_node_tags(node_tags, used_tags)
    points = np.ascontiguousarray(points[used_indices])
    # Convert Gmsh tags into contiguous point indices.
    cells = _map_node_tags(used_tags, connectivity)
    # Reject repeated nodes within individual cells.
    sorted_cells = np.sort(cells, axis = 1)
    if np.any(sorted_cells[:, 1:] == sorted_cells[:, :-1]):
        raise ValueError("Mesh contains cells with repeated nodes.")
    cells = np.ascontiguousarray(cells, dtype = np.int64)
    return points, cells, used_tags, element_tags

########## /////----------Mesh Integration----------///// ##########
def _construct_mesh(gmsh, dimension, *, spacing, geometry, strict_geometry = False):
    # Extract computational mesh data.
    points, cells, node_tags, element_tags = (_extract_mesh_data(gmsh, dimension))
    cell_type = {2: "triangle", 3: "tetrahedron"}[dimension]
    # Construct the common CFD mesh.
    mesh = Mesh(
        dimension = dimension,
        points = points,
        cells = cells,
        cell_types = [cell_type] * len(cells),
        topology = "unstructured",
        spacing = spacing,
        geometry = geometry,
        source = "generated",
        motion = "static",
        refinement = "fixed",
        strict_geometry = strict_geometry
    )
    return mesh, node_tags, element_tags

########## /////----------Boundary Mapping----------///// ##########
def _map_boundary_faces(gmsh, mesh, entities, node_tags):
    dimension = mesh.dimension
    # Retrieve the combined computational boundary.
    boundaries = gmsh.model.getBoundary(entities, combined = True, oriented = False, recursive = False)
    boundary_dimension = dimension - 1
    family = {2: "Line", 3: "Triangle"}[dimension]
    expected_type = gmsh.model.mesh.getElementType(family, 1)
    # Construct a lookup table for CFD boundary faces.
    face_lookup = {}
    for face_index in mesh.boundary_faces:
        face_index = int(face_index)
        vertices = mesh.get_face_vertices(face_index)
        key = tuple(sorted(vertices))
        if key in face_lookup:
            raise ValueError("Duplicate CFD boundary face.")
        face_lookup[key] = face_index
    # Map geometric entities to CFD boundary faces.
    boundary_mapping = {}
    assigned_faces = set()
    for dim, tag in sorted(set(boundaries)):
        if dim != boundary_dimension:
            raise ValueError("Invalid boundary entity dimension.")
        element_types, element_tags, connectivity = (gmsh.model.mesh.getElements(dim, tag))
        if (len(element_types) != 1 or element_types[0] != expected_type):
            raise ValueError("Unsupported boundary element type.")
        tags = element_tags[0]
        node_connectivity = np.asarray(connectivity[0])
        # Validate boundary connectivity size.
        if node_connectivity.size != len(tags) * dimension:
            raise ValueError("Invalid boundary element connectivity.")
        node_connectivity = node_connectivity.reshape(-1, dimension)
        # Convert Gmsh node tags into CFD point indices.
        face_vertices = _map_node_tags(node_tags, node_connectivity)
        mapped_faces = []
        for vertices in face_vertices:
            key = tuple(sorted(vertices))
            if key not in face_lookup:
                raise ValueError("Gmsh boundary element does not match a CFD boundary face.")
            face_index = face_lookup[key]
            if face_index in assigned_faces:
                raise ValueError("Boundary face assigned more than once.")
            assigned_faces.add(face_index)
            mapped_faces.append(face_index)
        if not mapped_faces:
            raise ValueError(f"Empty boundary entity: {(dim, tag)}.")
        boundary_mapping[(int(dim), int(tag))] = tuple(sorted(mapped_faces))
    # Verify complete boundary coverage.
    expected_faces = set(map(int, mesh.boundary_faces))
    if assigned_faces != expected_faces:
        raise ValueError("Incomplete boundary face mapping.")
    return boundary_mapping

########## /////----------Boundary Patch Registration----------///// ##########
def _register_boundary_patches(mesh, boundary_mapping, *, patch_names = None):
    # Require an unassigned computational boundary.
    if mesh.boundary_patches:
        raise ValueError("Mesh already contains boundary patches.")
    if patch_names is None:
        patch_names = {}
    if not isinstance(patch_names, dict):
        raise TypeError("patch_names must be a dictionary.")
    if not set(patch_names).issubset(boundary_mapping):
        raise ValueError("Patch names reference unknown boundary entities.")
    boundary_dimension = mesh.dimension - 1
    prefix = {1: "curve", 2: "surface"}[boundary_dimension]
    registered = {}
    try:
        for entity, faces in sorted(boundary_mapping.items()):
            dim, tag = entity
            if dim != boundary_dimension:
                raise ValueError("Invalid boundary entity dimension.")
            # Use a geometric name unless explicitly specified.
            name = patch_names.get(entity, f"{prefix}_{tag}")
            registered[entity] = mesh.add_boundary_patch(faces, name = name)
        mesh.validate_boundary_patches() # Require complete boundary coverage.
    except Exception:
        for name in registered.values(): # Roll back partially registered patches.
            mesh.remove_boundary_patch(name)
        raise
    return registered

########## /////----------Geometry Accuracy----------///// ##########
def _measure_error(reference, actual):
    reference = float(reference)
    actual = float(actual)
    if not math.isfinite(reference) or reference <= 0.0:
        raise ValueError("Reference measure must be finite and positive.")
    if not math.isfinite(actual) or actual <= 0.0:
        raise ValueError("Mesh measure must be finite and positive.")
    # Calculate signed and absolute errors.
    signed_error = actual - reference
    absolute_error = abs(signed_error)
    relative_error = absolute_error / reference
    return {
        "reference_measure": reference,
        "mesh_measure": actual,
        "signed_error": signed_error,
        "absolute_error": absolute_error,
        "relative_error": relative_error
    }

def _geometry_error_report(gmsh, mesh, entities, boundary_mapping):
    occ = gmsh.model.occ
    # Calculate the global computational measure.
    reference_measure = math.fsum(occ.getMass(dim, tag) for dim, tag in entities)
    mesh_measure = math.fsum(mesh.cell_volumes)
    global_error = _measure_error(reference_measure, mesh_measure)
    # Calculate individual boundary measure errors.
    boundary_errors = {}
    for entity, faces in boundary_mapping.items():
        dim, tag = entity
        reference_measure = occ.getMass(dim, tag)
        face_indices = np.asarray(faces, dtype = np.intp)
        mesh_measure = math.fsum(mesh.face_areas[face_indices])
        boundary_errors[entity] = _measure_error(reference_measure, mesh_measure)
    return {
        "dimension": mesh.dimension,
        "global": global_error,
        "boundaries": boundary_errors,
        "max_boundary_relative_error": max(error["relative_error"] for error in boundary_errors.values())
    }

########## /////----------Public Mesh Generation----------///// ##########
def generate_gmsh_mesh(
    domain,
    *,
    mesh_size,
    min_size = None,
    max_size = None,
    curvature_elements = 0,
    local_refinement = None,
    patch_names = None,
    strict_geometry = False,
    model_name = "CFD-solver",
    return_report = False
):
    if not isinstance(domain, (BoxDomain, BallDomain, CylinderDomain, PolygonDomain, BooleanDomain)):
        raise TypeError("Unsupported domain type.")
    mesh_size = _validate_mesh_size(mesh_size, "mesh_size")
    # Validate generation options.
    if not isinstance(return_report, (bool, np.bool_)):
        raise TypeError("return_report must be a boolean.")
    if not isinstance(strict_geometry, (bool, np.bool_)):
        raise TypeError("strict_geometry must be a boolean.")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("Invalid Gmsh model name.")
    # Validate optional refinement configuration.
    if local_refinement is not None:
        if not isinstance(local_refinement, dict):
            raise TypeError("local_refinement must be a dictionary.")
        allowed_keys = {"boundaries", "boundary_size", "gradation", "sampling"}
        if not set(local_refinement).issubset(allowed_keys):
            raise ValueError("Unknown local refinement parameter.")
        if "boundary_size" not in local_refinement:
            raise ValueError("Local refinement requires boundary_size.")
    if (patch_names is not None and not isinstance(patch_names, dict) and not callable(patch_names)):
        raise TypeError("patch_names must be a dictionary or callable.")
    with gmsh_session(model_name) as gmsh:
        entities = _prepare_geometry(gmsh, domain)
        # Configure global mesh sizes.
        _configure_mesh_size(gmsh, mesh_size, min_size = min_size, max_size = max_size, curvature_elements = curvature_elements)
        boundaries = gmsh.model.getBoundary(entities, combined = True, oriented = False, recursive = False)
        # Configure optional local refinement.
        if local_refinement is not None:
            configuration = local_refinement.copy()
            selected = configuration.pop("boundaries", boundaries)
            if callable(selected):
                selected = selected(gmsh, boundaries)
            _configure_local_refinement(gmsh, entities, selected, mesh_size = mesh_size, **configuration)
        # Resolve optional geometric patch names.
        resolved_names = (patch_names(gmsh, boundaries) if callable(patch_names) else patch_names)
        _generate_mesh(gmsh, entities, domain.dimension)
        # Construct the common CFD mesh.
        mesh, node_tags, _ = _construct_mesh(gmsh, domain.dimension, spacing = "non_uniform", geometry = "cartesian", strict_geometry = strict_geometry)
        # Map and register boundary faces.
        boundary_mapping = _map_boundary_faces(gmsh, mesh, entities, node_tags)
        registered = _register_boundary_patches(mesh, boundary_mapping, patch_names = resolved_names)
        # Evaluate geometry before releasing Gmsh.
        if return_report:
            geometry_report = _geometry_error_report(gmsh, mesh, entities, boundary_mapping)
    # Evaluate CFD mesh quality independently of Gmsh.
    if return_report:
        report = {"geometry": geometry_report, "quality": mesh.assess_mesh_quality(), "boundary_patches": registered}
        return mesh, report
    return mesh
