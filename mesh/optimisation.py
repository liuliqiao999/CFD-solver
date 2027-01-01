"""
Vertex relocation optimisation.
Improves mesh quality by relocating vertices while preserving cell connectivity, boundary coordinates and domain geometry.
Includes displacement estimation, step limitation, local geometry updates, quality assessment and relocation acceptance.
"""

import math
import numpy as np
from copy import copy
from .mesh import Mesh, mesh_quality_metrics, configure_mesh_quality_thresholds
from . import _mesh_backend


########## /////----------Boundary Node Relocation----------///// ##########
def _boundary_relocation_displacement(position, face_centres, face_normals, regularisation = 0.1):
    position = np.asarray(position, dtype = np.float64)
    centres = np.asarray(face_centres, dtype = np.float64)
    normals = np.asarray(face_normals, dtype = np.float64)
    # Validate spatial dimensions.
    if position.ndim != 1 or position.size not in (2, 3):
        raise ValueError("Invalid vertex position.")
    dimension = position.size
    if (centres.ndim != 2 or centres.shape[1] != dimension or centres.shape[0] == 0 or normals.shape != centres.shape):
        raise ValueError("Invalid boundary constraint arrays.")

    if not all(np.all(np.isfinite(values)) for values in (position, centres, normals)):
        raise ValueError("Non-finite boundary constraints.")
    # Validate unit face normals.
    if not np.allclose(np.linalg.norm(normals, axis = 1), 1.0, rtol = 0.0, atol = 1e-12):
        raise ValueError("Invalid unit face normals.")
    if (not math.isfinite(regularisation) or regularisation <= 0):
        raise ValueError("Invalid regularisation parameter.")
    # Calculate local coordinate displacements.
    offsets = centres - position
    if not np.all(np.isfinite(offsets)):
        raise ValueError("Invalid coordinate displacements.")
    scale = np.max(np.abs(offsets))
    if scale == 0:
        return np.zeros(dimension, dtype = np.float64)
    offsets = offsets / scale
    identity = np.eye(dimension)
    # Construct tangential projection matrices.
    projections = (identity[None, :, :] - normals[:, :, None] * normals[:, None, :])
    # Assemble the regularised linear system.
    matrix = (np.mean(projections, axis = 0) + regularisation * identity)
    rhs = np.mean(np.einsum("ijk,ik->ij", projections, offsets), axis = 0)
    # Solve for the candidate displacement.
    displacement = np.linalg.solve(matrix, rhs) * scale
    if not np.all(np.isfinite(displacement)):
        raise ValueError("Invalid relocation displacement.")
    return displacement

########## /////----------Optimisation Connectivity----------///// ##########
def _build_vertex_cell_adjacency(mesh):
    # Associate every connectivity entry with its cell.
    counts = np.diff(mesh.cell_offsets)
    cell_indices = np.repeat(np.arange(mesh.n_cells, dtype = np.intp), counts)
    vertices = mesh.cell_connectivity
    # Group adjacent cells by vertex index.
    order = np.argsort(vertices, kind = "stable")
    adjacency = cell_indices[order]
    vertex_counts = np.bincount(vertices, minlength = mesh.n_points)
    # Construct CSR offsets.
    offsets = np.empty(mesh.n_points + 1, dtype = np.intp)
    offsets[0] = 0
    np.cumsum(vertex_counts, out = offsets[1:])
    return adjacency, offsets

def _build_boundary_constraints(mesh):
    # Currently support triangular and tetrahedral meshes.
    expected_type = {2: "triangle", 3: "tetrahedron"}[mesh.dimension]
    if set(mesh.cell_types) != {expected_type}:
        raise ValueError("Boundary relocation requires a simplex mesh.")
    # Identify fixed boundary vertices.
    fixed = np.zeros(mesh.n_points, dtype = bool)
    boundary_faces = mesh.boundary_faces
    opposite_vertices = np.empty(boundary_faces.size, dtype = np.intp)
    for i, face_index in enumerate(boundary_faces):
        face_vertices = mesh.get_face_vertices(face_index)
        fixed[face_vertices] = True
        cell_index = mesh.owner[face_index]
        cell_vertices = mesh.get_cell_vertices(cell_index)
        remaining = np.setdiff1d(cell_vertices, face_vertices)
        if remaining.size != 1:
            raise ValueError("Invalid simplex boundary connectivity.")
        opposite_vertices[i] = remaining[0]
    # Group boundary constraints by opposite vertex.
    order = np.argsort(opposite_vertices, kind = "stable")
    constraints = boundary_faces[order]
    counts = np.bincount(opposite_vertices, minlength = mesh.n_points)
    offsets = np.empty(mesh.n_points + 1, dtype = np.intp)
    offsets[0] = 0
    np.cumsum(counts, out = offsets[1:])
    return fixed, constraints, offsets

########## /////----------Cell Inversion Prevention----------///// ##########
def _simplex_relocation_step(vertices, local_vertex, displacement, minimum_measure_ratio = 0.2):
    vertices = np.asarray(vertices, dtype = np.float64)
    displacement = np.asarray(displacement, dtype = np.float64)
    # Validate simplex dimensions.
    if vertices.ndim != 2:
        raise ValueError("Invalid simplex vertices.")
    dimension = vertices.shape[1]
    if dimension not in (2, 3):
        raise ValueError("Invalid simplex dimension.")
    if vertices.shape[0] != dimension + 1:
        raise ValueError("Invalid simplex connectivity.")
    if displacement.shape != (dimension,):
        raise ValueError("Invalid displacement dimension.")
    if (isinstance(local_vertex, (bool, np.bool_)) or not isinstance(local_vertex, (int, np.integer)) or not 0 <= local_vertex <= dimension):
        raise ValueError("Invalid local vertex index.")
    if (not np.all(np.isfinite(vertices)) or not np.all(np.isfinite(displacement))):
        raise ValueError("Non-finite simplex coordinates.")
    if (not math.isfinite(minimum_measure_ratio) or not 0 < minimum_measure_ratio < 1):
        raise ValueError("Invalid minimum measure ratio.")
    # Construct the local Jacobian matrix.
    jacobian = (vertices[1:] - vertices[0]).T
    scale = np.max(np.abs(jacobian))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid simplex geometry.")
    # Normalise the local coordinate system.
    jacobian = jacobian / scale
    direction = displacement / scale
    if not np.all(np.isfinite(direction)):
        raise ValueError("Invalid normalised displacement.")
    # Calculate changes in barycentric coordinates.
    try:
        coefficients = np.linalg.solve(jacobian, direction)
    except np.linalg.LinAlgError as error:
        raise ValueError("Singular simplex geometry.") from error
    # Determine the relative signed measure change.
    if local_vertex == 0:
        rate = -math.fsum(coefficients)
    else:
        rate = coefficients[local_vertex - 1]
    if not math.isfinite(rate):
        raise ValueError("Invalid simplex measure rate.")
    # Expansion does not constrain the displacement.
    if rate >= 0:
        return 1.0
    # Limit contraction.
    return min(1.0, (1.0 - minimum_measure_ratio) / (-rate))

def _limit_vertex_step(
    mesh,
    points,
    vertex,
    displacement,
    adjacency,
    offsets,
    minimum_measure_ratio = 0.2,
    safety = 0.9
):
    if not math.isfinite(safety) or not 0 < safety <= 1:
        raise ValueError("Invalid relocation safety factor.")
    affected_cells = adjacency[offsets[vertex]:offsets[vertex + 1]]
    if affected_cells.size == 0:
        raise ValueError("Vertex has no adjacent cells.")
    maximum_step = 1.0
    for cell_index in affected_cells:
        connectivity = mesh.get_cell_vertices(cell_index)
        local_indices = np.flatnonzero(connectivity == vertex)
        if local_indices.size != 1:
            raise ValueError("Invalid vertex adjacency.")
        step = _simplex_relocation_step(points[connectivity], int(local_indices[0]), displacement, minimum_measure_ratio = minimum_measure_ratio)
        maximum_step = min(maximum_step, step)
    # Retain a safety margin when contraction limits the step
    if maximum_step < 1.0:
        maximum_step *= safety
    return maximum_step

########## /////----------Local Quality Evaluation----------///// ##########
def _build_relocation_region(mesh, vertex, adjacency, offsets):
    if not 0 <= vertex < mesh.n_points:
        raise IndexError("Vertex index out of range.")
    affected_cells = adjacency[offsets[vertex]:offsets[vertex + 1]]
    if affected_cells.size == 0:
        raise ValueError("Vertex has no adjacent cells.")
    affected_faces = np.unique(np.concatenate([mesh.get_cell_face_indices(cell) for cell in affected_cells]))
    owners = mesh.owner[affected_faces]
    neighbours = mesh.neighbour[affected_faces]
    region_cells = np.unique(np.concatenate((owners, neighbours[neighbours >= 0])))
    halo_cells = np.setdiff1d(region_cells, affected_cells)
    global_cells = [mesh.get_cell_vertices(cell) for cell in region_cells]
    point_indices = np.unique(np.concatenate(global_cells))
    local_cells = [np.searchsorted(point_indices, cell) for cell in global_cells] # Convert global vertex indices into local indices.
    return {
        "vertex": int(vertex),
        "affected_cells": affected_cells,
        "affected_faces": affected_faces,
        "halo_cells": halo_cells,
        "region_cells": region_cells,
        "point_indices": point_indices,
        "local_cells": local_cells
    }

def _prepare_affected_geometry(template, region, local_cell_indices):
    dimension = template.dimension
    local_vertex = np.searchsorted(region["point_indices"], region["vertex"])
    cells = template.cell_connectivity.reshape(-1, dimension + 1)[local_cell_indices]
    point_indices = np.unique(cells)
    connectivity = np.searchsorted(point_indices, cells).ravel().astype(np.intp)
    offsets = np.arange(0, connectivity.size + 1, dimension + 1, dtype = np.intp)
    topology = _mesh_backend.build_topology(dimension, point_indices.size, connectivity, offsets, [template.cell_types[i] for i in local_cell_indices])
    faces = template.face_connectivity.reshape(-1, dimension)
    changed_faces = np.flatnonzero(np.any(faces == local_vertex, axis = 1))
    face_connectivity = np.searchsorted(point_indices, faces[changed_faces]).ravel().astype(np.intp)
    face_offsets = np.arange(0, face_connectivity.size + 1, dimension, dtype = np.intp)
    return {
        "vertex": local_vertex,
        "point_indices": point_indices,
        "cell_indices": local_cell_indices,
        "cell_connectivity": connectivity,
        "cell_offsets": offsets,
        "topology": topology,
        "face_indices": changed_faces,
        "face_connectivity": face_connectivity,
        "face_offsets": face_offsets
    }

def _update_affected_geometry(result, cache):
    points = result.points[cache["point_indices"]]
    if result.strict_geometry:
        volumes, centres = _mesh_backend.compute_cell_geometry(points, cache["cell_connectivity"], cache["cell_offsets"], *cache["topology"], strict_geometry = True)
    else:
        volumes, centres = (_mesh_backend.compute_simplex_cell_geometry(points, cache["cell_connectivity"]))
    areas, face_centres, area_vectors, normals = (_mesh_backend.compute_face_geometry(points, cache["face_connectivity"], cache["face_offsets"]))
    for attribute, indices, values in (
        ("cell_volumes", cache["cell_indices"], volumes),
        ("cell_centres", cache["cell_indices"], centres),
        ("face_areas", cache["face_indices"], areas),
        ("face_centres", cache["face_indices"], face_centres),
        ("face_area_vectors", cache["face_indices"], area_vectors),
        ("face_normals", cache["face_indices"], normals)
    ):
        array = getattr(result, attribute).copy()
        array[indices] = values
        setattr(result, attribute, array)

def _refresh_local_geometry(template, points, geometry_cache = None):
    if np.array_equal(points, template.points):
        return template
    result = copy(template)
    result.initialised = False
    result.points = np.array(points, dtype = np.float64, order = "C", copy = True)
    result.invalidate_quality_cache()
    result.validate_points()
    changed = np.flatnonzero(np.any(result.points != template.points, axis = 1))
    partial_update = (geometry_cache is not None and np.all(changed == geometry_cache["vertex"]))
    if partial_update:
        _update_affected_geometry(result, geometry_cache)
    else:
        result.compute_cell_geometry()
        result.compute_face_geometry()
    result._finalise_geometry()
    return result

def _prepare_local_quality_cache(mesh, points, region):
    point_indices = region["point_indices"]
    region_cells = region["region_cells"]
    template = Mesh(
        dimension = mesh.dimension,
        points = points[point_indices],
        cells = region["local_cells"],
        cell_types = [mesh.cell_types[cell] for cell in region_cells],
        topology = "unstructured",
        spacing = "non_uniform",
        geometry = mesh.geometry,
        strict_geometry = mesh.strict_geometry
    )
    local_cell_indices = np.searchsorted(region_cells, region["affected_cells"])
    face_lookup = {tuple(sorted(point_indices[template.get_face_vertices(face)])): face for face in range(template.n_faces)}
    local_face_indices = np.asarray([face_lookup[tuple(sorted(mesh.get_face_vertices(face)))] for face in region["affected_faces"]], dtype = np.intp)
    original_internal = (mesh.neighbour[region["affected_faces"]] >= 0)
    local_internal = (template.neighbour[local_face_indices] >= 0)
    if not np.array_equal(original_internal, local_internal):
        raise ValueError("Local face classification mismatch.")
    return template, local_cell_indices, local_face_indices

def _evaluate_local_quality(mesh, points, region):
    cache = region.get("_local_quality_cache")
    if cache is None:
        cache = _prepare_local_quality_cache(mesh, points, region)
        region["_affected_geometry_cache"] = (_prepare_affected_geometry(cache[0], region, cache[1]))
        region["_local_quality_cache"] = cache
        local_mesh = cache[0]
    else:
        local_mesh = _refresh_local_geometry(cache[0], points[region["point_indices"]], region["_affected_geometry_cache"])
    _, local_cell_indices, local_face_indices = cache
    local_mesh.compute_mesh_quality()
    result = {
        "cell_indices": region["affected_cells"].copy(),
        "face_indices": region["affected_faces"].copy(),
        "cell_volumes": (local_mesh.cell_volumes[local_cell_indices]),
        "cell": {},
        "face": {}
    }
    for metric, configuration in mesh_quality_metrics.items():
        entity = configuration["entity"]
        attribute = configuration["attribute"]
        indices = (local_cell_indices if entity == "cell" else local_face_indices)
        result[entity][metric] = getattr(local_mesh, attribute)[indices]
    return result

########## /////----------Relocation Acceptance----------///// ##########
def _quality_violation(values, criterion, threshold):
    values = np.asarray(values, dtype = np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("Non-finite quality values.")
    if threshold is None:
        return np.zeros_like(values)
    if not math.isfinite(threshold) or threshold < 0:
        raise ValueError("Invalid quality threshold.")
    if criterion == "maximum":
        violation = np.maximum(values - threshold, 0.0)
    elif criterion in ("minimum", "strict_minimum"):
        violation = np.maximum(threshold - values, 0.0)
    else:
        raise ValueError("Invalid quality criterion.")
    if threshold > 0:
        violation = violation / threshold
    return violation

def _quality_failure_mask(values, criterion, threshold):
    values = np.asarray(values, dtype = np.float64)
    invalid = ~np.isfinite(values)
    if threshold is None:
        return invalid
    if criterion == "maximum":
        return invalid | (values > threshold)
    if criterion == "minimum":
        return invalid | (values < threshold)
    if criterion == "strict_minimum":
        return invalid | (values <= threshold)
    raise ValueError("Invalid quality criterion.")

def _accept_relocation(before, after, thresholds = None, minimum_measure_ratio = 0.2, improvement_tolerance = 1e-12):
    configured = configure_mesh_quality_thresholds(thresholds)
    if (not math.isfinite(minimum_measure_ratio) or not 0 < minimum_measure_ratio < 1):
        raise ValueError("Invalid minimum measure ratio.")
    if (not math.isfinite(improvement_tolerance) or improvement_tolerance < 0):
        raise ValueError("Invalid improvement tolerance.")
    # Ensure both reports describe the same local region
    for entity in ("cell", "face"):
        key = f"{entity}_indices"
        if not np.array_equal(before[key], after[key]):
            raise ValueError("Inconsistent local regions.")
    # Protect cell measures.
    old_measures = before["cell_volumes"]
    new_measures = after["cell_volumes"]
    if (not np.all(np.isfinite(old_measures))) or (not np.all(np.isfinite(new_measures))) or (np.any(old_measures <= 0)) or (np.any(new_measures <= 0)):
        return False
    if np.any(new_measures / old_measures < minimum_measure_ratio):
        return False
    old_penalty = 0.0
    new_penalty = 0.0
    for metric, configuration in mesh_quality_metrics.items():
        entity = configuration["entity"]
        criterion = configuration["criterion"]
        old_values = before[entity][metric]
        new_values = after[entity][metric]
        if old_values.shape != new_values.shape:
            raise ValueError("Inconsistent quality arrays.")
        if (not np.all(np.isfinite(old_values)) or not np.all(np.isfinite(new_values))):
            return False
        # Apply regional skewness thresholds when configured.
        if metric == "face_skewness":
            if ("internal_face_skewness" in configured or "boundary_face_skewness" in configured):
                raise ValueError("Regional skewness thresholds require local face classification.")
        threshold = configured[metric]
        old_failed = _quality_failure_mask(old_values, criterion, threshold)
        new_failed = _quality_failure_mask(new_values, criterion, threshold)
        # Never introduce a new quality failure.
        if np.any(new_failed & ~old_failed):
            return False
        old_violation = _quality_violation(old_values, criterion, threshold)
        new_violation = _quality_violation(new_values, criterion, threshold)
        old_penalty += np.dot(old_violation, old_violation)
        new_penalty += np.dot(new_violation, new_violation)
    if (not math.isfinite(old_penalty) or not math.isfinite(new_penalty)):
        return False
    # Accept only a measurable improvement.
    improvement = old_penalty - new_penalty
    return improvement > improvement_tolerance

########## /////----------Vertex Relocation----------///// ##########
def _validate_relocation_measures(mesh, points, vertex, candidate, affected_cells, minimum_measure_ratio = 0.2):
    dimension = mesh.dimension
    connectivity = mesh.cell_connectivity.reshape(-1, dimension + 1)[affected_cells]
    matches = connectivity == vertex
    if not np.all(np.sum(matches, axis = 1) == 1):
        raise ValueError("Invalid vertex adjacency.")
    before = points[connectivity]
    after = before.copy()
    after[matches] = candidate
    old_jacobian = np.swapaxes(before[:, 1:] - before[:, :1], 1, 2)
    new_jacobian = np.swapaxes(after[:, 1:] - after[:, :1], 1, 2)
    scales = np.max(np.abs(old_jacobian), axis = (1, 2))
    if np.any(~np.isfinite(scales)) or np.any(scales <= 0):
        return False
    old_jacobian = old_jacobian / scales[:, None, None]
    new_jacobian = new_jacobian / scales[:, None, None]
    if not np.all(np.isfinite(new_jacobian)):
        return False
    old_sign, old_log = np.linalg.slogdet(old_jacobian)
    new_sign, new_log = np.linalg.slogdet(new_jacobian)
    if np.any(old_sign == 0) or np.any(new_sign != old_sign):
        return False
    if not np.all(np.isfinite(old_log)):
        return False
    if not np.all(np.isfinite(new_log)):
        return False
    return bool(np.all(new_log - old_log >= math.log(minimum_measure_ratio)))

def _try_relocate_vertex(
    mesh,
    points,
    vertex,
    adjacency_data,
    boundary_data,
    thresholds = None,
    regularisation = 0.1,
    minimum_measure_ratio = 0.2,
    safety = 0.9,
    max_attempts = 8
):
    adjacency, cell_offsets = adjacency_data
    fixed, constraints, constraint_offsets = boundary_data
    if (not isinstance(points, np.ndarray)) or (points.shape != mesh.points.shape) or (points.dtype != np.float64) or (not points.flags.writeable or np.shares_memory(points, mesh.points)):
        raise ValueError("Invalid working coordinates.")
    if not 0 <= vertex < mesh.n_points:
        raise IndexError("Vertex index out of range.")
    if (isinstance(max_attempts, (bool, np.bool_)) or not isinstance(max_attempts, (int, np.integer)) or max_attempts <= 0):
        raise ValueError("Invalid maximum relocation attempts.")
    # Never move boundary vertices
    if fixed[vertex]:
        return 0.0
    faces = constraints[constraint_offsets[vertex]: constraint_offsets[vertex + 1]]
    if faces.size == 0:
        return 0.0
    original = points[vertex].copy()
    # Calculate the candidate displacement
    displacement = _boundary_relocation_displacement(original, mesh.face_centres[faces], mesh.face_normals[faces], regularisation = regularisation)
    if not np.any(displacement):
        return 0.0
    step = _limit_vertex_step(mesh, points, vertex, displacement, adjacency, cell_offsets, minimum_measure_ratio = minimum_measure_ratio, safety = safety) # Determine the maximum safe step
    # Construct the affected local region.
    region = _build_relocation_region(mesh, vertex, adjacency, cell_offsets)
    before = _evaluate_local_quality(mesh, points, region)
    for _ in range(max_attempts): # Backtracking line search
        candidate = original + step * displacement
        if not np.all(np.isfinite(candidate)):
            step *= 0.5
            continue
        if np.array_equal(candidate, original):
            break
        valid = _validate_relocation_measures(mesh, points, vertex, candidate, region["affected_cells"], minimum_measure_ratio)
        if not valid:
            step *= 0.5
            continue
        accepted = False
        points[vertex] = candidate
        try:
            try:
                after = _evaluate_local_quality(mesh, points, region)
            except ValueError:
                step *= 0.5
                continue
            accepted = _accept_relocation(before, after, thresholds = thresholds, minimum_measure_ratio = minimum_measure_ratio)
            if accepted:
                return float(step)
        finally:
            if not accepted: # Roll back rejected or interrupted relocations
                points[vertex] = original
        step *= 0.5
    return 0.0

########## /////----------Iterative Mesh Optimisation----------///// ##########
def _reconstruct_optimised_mesh(mesh, points):
    cells = [mesh.get_cell_vertices(cell) for cell in range(mesh.n_cells)]
    result = Mesh(
        dimension = mesh.dimension,
        points = points,
        cells = cells,
        cell_types = mesh.cell_types,
        topology = mesh.topology,
        spacing = "non_uniform",
        geometry = mesh.geometry,
        source = mesh.source,
        motion = mesh.motion,
        refinement = mesh.refinement,
        strict_geometry = mesh.strict_geometry
    )
    # Preserve topology and boundary patch numbering
    for attribute in ("face_connectivity", "face_offsets", "cell_face_connectivity", "cell_face_offsets", "owner", "neighbour"):
        if not np.array_equal(getattr(mesh, attribute), getattr(result, attribute)):
            raise RuntimeError("Mesh topology changed during relocation.")
    for name, faces in mesh.boundary_patches.items():
        result.add_boundary_patch(faces, name = name)
    return result

def _select_relocation_vertices(quality, boundary_data):
    fixed, constraints, offsets = boundary_data
    vertices = np.repeat(np.arange(fixed.size, dtype = np.intp), np.diff(offsets))
    problematic = quality["summary"]["problematic_face_indices"]
    selected = (np.isin(constraints, problematic) & ~fixed[vertices])
    return np.unique(vertices[selected])

def optimise_mesh(
    mesh,
    max_iterations = 5,
    thresholds = None,
    regularisation = 0.1,
    minimum_measure_ratio = 0.2,
    safety = 0.9,
    max_attempts = 8,
    return_report = False
):
    if not isinstance(mesh, Mesh):
        raise TypeError("Expected a Mesh object.")
    if not mesh.initialised:
        raise ValueError("Mesh is not initialised.")
    for value in (max_iterations, max_attempts):
        if (isinstance(value, (bool, np.bool_))) or (not isinstance(value, (int, np.integer))) or (value <= 0):
            raise ValueError("Invalid optimisation iteration limit.")
    if (not math.isfinite(regularisation) or regularisation <= 0):
        raise ValueError("Invalid regularisation parameter.")
    if (not math.isfinite(minimum_measure_ratio) or not 0 < minimum_measure_ratio < 1):
        raise ValueError("Invalid minimum measure ratio.")
    if not math.isfinite(safety) or not 0 < safety <= 1:
        raise ValueError("Invalid safety factor.")
    if not isinstance(return_report, (bool, np.bool_)):
        raise TypeError("return_report must be a boolean.")
    configured = configure_mesh_quality_thresholds(thresholds)
    if ("internal_face_skewness" in configured) or ("boundary_face_skewness" in configured):
        raise ValueError("Regional skewness optimisation is not supported yet.")
    adjacency_data = _build_vertex_cell_adjacency(mesh)
    boundary_data = _build_boundary_constraints(mesh)
    points = mesh.points.copy()
    initial_quality = mesh.assess_mesh_quality(configured)
    quality = initial_quality
    result = mesh
    history = []
    total_accepted = 0
    stop_reason = "max_iterations"
    for iteration in range(max_iterations):
        if quality["summary"]["passed"]:
            stop_reason = "quality_passed"
            break
        candidates = _select_relocation_vertices(quality, boundary_data)
        if candidates.size == 0:
            stop_reason = "no_movable_boundary_candidates"
            break
        accepted = 0
        for vertex in candidates:
            step = _try_relocate_vertex(
                mesh,
                points,
                vertex,
                adjacency_data,
                boundary_data,
                thresholds = configured,
                regularisation = regularisation,
                minimum_measure_ratio = minimum_measure_ratio,
                safety = safety,
                max_attempts = max_attempts
            )
            if step > 0:
                accepted += 1
        total_accepted += accepted
        if accepted > 0:
            result = _reconstruct_optimised_mesh(mesh, points)
            quality = result.assess_mesh_quality(configured)
        summary = quality["summary"]
        history.append({
            "iteration": iteration + 1,
            "candidate_vertices": int(candidates.size),
            "accepted_moves": accepted,
            "problematic_cells": summary["n_problematic_cells"],
            "problematic_faces": summary["n_problematic_faces"],
            "face_failure_ratio": summary["face_failure_ratio"],
            "passed": summary["passed"]
        })
        if summary["passed"]:
            stop_reason = "quality_passed"
            break
        if accepted == 0:
            stop_reason = "no_accepted_moves"
            break
    fixed = boundary_data[0]
    if not np.array_equal(result.points[fixed], mesh.points[fixed]):
        raise RuntimeError("Boundary coordinates changed.")
    # Independently verify global quality protection.
    for metric, configuration in mesh_quality_metrics.items():
        attribute = configuration["attribute"]
        criterion = configuration["criterion"]
        threshold = configured[metric]
        old_failed = _quality_failure_mask(getattr(mesh, attribute), criterion, threshold)
        new_failed = _quality_failure_mask(getattr(result, attribute), criterion, threshold)
        if np.any(new_failed & ~old_failed):
            raise RuntimeError(f"Optimisation introduced new failures: {metric}.")
    if return_report:
        return result, {
            "initial": initial_quality["summary"],
            "final": quality["summary"],
            "iterations": len(history),
            "accepted_moves": total_accepted,
            "stop_reason": stop_reason,
            "history": history
        }
    return result