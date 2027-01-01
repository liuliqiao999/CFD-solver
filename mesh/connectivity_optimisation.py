"""
Mesh connectivity optimisation.
Improves mesh quality by modifying local cell connectivity while preserving vertex coordinates and domain boundaries.
Supports two-dimensional edge flipping and three-dimensional bistellar transformations.
Connectivity changes are subject to geometric validity, topological consistency and mesh quality acceptance.
"""

import math
import operator
import numpy as np
from . import _mesh_backend
from .mesh import (Mesh, mesh_quality_metrics, configure_mesh_quality_thresholds)
from .optimisation import (_build_vertex_cell_adjacency, _quality_violation, _quality_failure_mask)
from itertools import combinations


########## Local Cavity ##########
def _extract_face_flip_cavity(mesh, face_index):
    """
    Extract two adjacent simplex cells and their local cavity boundary for a potential connectivity transformation.

    Returns None for boundary faces or unsupported cell types.
    Does not modify the mesh or establish flip feasibility.
    """
    face_index = operator.index(face_index)
    if not 0 <= face_index < mesh.n_faces:
        raise IndexError("Face index out of range.")
    dimension = mesh.dimension
    owner = int(mesh.owner[face_index])
    neighbour = int(mesh.neighbour[face_index])
    if neighbour < 0:
        return None
    simplex_type = ("triangle" if dimension == 2 else "tetrahedron")
    if (mesh.cell_types[owner] != simplex_type) or (mesh.cell_types[neighbour] != simplex_type):
        return None
    shared = mesh.get_face_vertices(face_index)
    owner_vertices = mesh.get_cell_vertices(owner)
    neighbour_vertices = mesh.get_cell_vertices(neighbour)
    if (shared.size != dimension) or (owner_vertices.size != dimension + 1) or (neighbour_vertices.size != dimension + 1):
        return None
    owner_opposite = np.setdiff1d(owner_vertices, shared)
    neighbour_opposite = np.setdiff1d(neighbour_vertices, shared)
    if (owner_opposite.size != 1 or neighbour_opposite.size != 1):
        raise ValueError("Invalid simplex cavity.")
    opposite = np.array([owner_opposite[0], neighbour_opposite[0]], dtype = np.intp)
    if opposite[0] == opposite[1]:
        raise ValueError("Duplicate opposite vertices.")
    cavity_faces = np.concatenate((mesh.get_cell_face_indices(owner), mesh.get_cell_face_indices(neighbour)))
    boundary_faces = np.unique(cavity_faces[cavity_faces != face_index])
    if boundary_faces.size != 2 * dimension:
        raise ValueError("Invalid cavity boundary.")
    return {
        "dimension": dimension,
        "shared_face": face_index,
        "shared_vertices": shared,
        "opposite_vertices": opposite,
        "cells": np.array([owner, neighbour], dtype = np.intp),
        "boundary_faces": boundary_faces
    }

########## Replacement Simplex Generation ##########
def _generate_replacement_simplices(cavity):
    """
    Generate candidate simplex connectivity for a face flip.

    Supports 2-to-2 flips in 2D and 2-to-3 flips in 3D.
    Does not establish orientation or geometric feasibility.
    """
    dimension = cavity["dimension"]
    shared = cavity["shared_vertices"]
    opposite = cavity["opposite_vertices"]
    if dimension not in (2, 3):
        raise ValueError("Unsupported cavity dimension.")
    if shared.size != dimension or opposite.size != 2:
        raise ValueError("Invalid cavity connectivity.")
    vertices = np.concatenate((shared, opposite))
    if np.unique(vertices).size != dimension + 2:
        raise ValueError("Duplicate cavity vertices.")
    p, q = opposite
    if dimension == 2:
        a, b = shared
        return np.array([[p, q, a], [p, q, b]], dtype = np.intp)
    a, b, c = shared
    return np.array([[p, q, a, b], [p, q, b, c], [p, q, c, a]], dtype = np.intp)

########## Geometric Feasibility ##########
def _orient_flip_simplices(points, cells):
    # Establish a consistent positive orientation for a replacement simplex configuration.
    # Only global orientation reversal is permitted. Individual simplex reversal could conceal overlaps.
    cells = cells.copy()
    point_indices = np.unique(cells)
    if (point_indices[0] < 0) or (point_indices[-1] >= len(points)):
        raise ValueError("Invalid cavity point index.")
    local_points = np.ascontiguousarray(points[point_indices], dtype = np.float64)
    local_cells = np.searchsorted(point_indices, cells).astype(np.intp)
    for attempt in range(2):
        try:
            _mesh_backend.compute_simplex_cell_geometry(local_points, local_cells.ravel())
            return cells
        except (ValueError, OverflowError):
            if attempt == 0:
                cells[:, [0, 1]] = cells[:, [1, 0]]
                local_cells[:, [0, 1]] = (local_cells[:, [1, 0]])
    return None

def _orient_face_flip_simplices(points, cavity):
    # Orient replacement simplices for a face flip.
    cells = _generate_replacement_simplices(cavity)
    if cavity["dimension"] == 2:
        cells[1, [0, 1]] = cells[1, [1, 0]]
    return _orient_flip_simplices(points, cells)


########## Topological Feasibility ##########
def _is_face_flip_topologically_feasible(mesh, cavity, adjacency_data = None):
    # Check whether a face flip introduces a conflicting edge.
    if adjacency_data is None:
        adjacency_data = _build_vertex_cell_adjacency(mesh)
    adjacency, offsets = adjacency_data
    p, q = cavity["opposite_vertices"]
    if not ((0 <= p < mesh.n_points) and (0 <= q < mesh.n_points) and (p != q)):
        raise ValueError("Invalid opposite vertices.")
    p_cells = adjacency[offsets[p]:offsets[p + 1]]
    q_cells = adjacency[offsets[q]:offsets[q + 1]]
    common_cells = np.intersect1d(p_cells, q_cells, assume_unique = True)
    return common_cells.size == 0

def _prepare_face_flip(mesh, face_index, adjacency_data = None):
    # Prepare geometrically and topologically feasible replacement cells without modifying the mesh.
    cavity = _extract_face_flip_cavity(mesh, face_index)
    if cavity is None:
        return None
    if not _is_face_flip_topologically_feasible(mesh, cavity, adjacency_data):
        return None
    cells = _orient_face_flip_simplices(mesh.points, cavity)
    if cells is None:
        return None
    return cavity, cells

########## Local Quality Region ##########
def _map_flip_region_faces(local_mesh, point_indices, n_replaced, boundary_keys):
    # Identify replacement internal faces and match the unchanged cavity boundary using global vertex IDs.
    boundary_lookup = {}
    internal_faces = []
    for face in range(local_mesh.n_faces):
        owner = local_mesh.owner[face]
        neighbour = local_mesh.neighbour[face]
        owner_inside = owner < n_replaced
        neighbour_inside = 0 <= neighbour < n_replaced
        if not (owner_inside or neighbour_inside):
            continue
        if owner_inside and neighbour_inside:
            internal_faces.append(face)
        else:
            key = tuple(sorted(point_indices[local_mesh.get_face_vertices(face)]))
            boundary_lookup[key] = face
    if set(boundary_lookup) != set(boundary_keys):
        raise ValueError("Cavity boundary mismatch.")
    return (np.asarray(internal_faces, dtype = np.intp), np.asarray([boundary_lookup[key] for key in boundary_keys], dtype = np.intp))

def _build_face_flip_quality_region(mesh, cavity, replacement):
    # Construct comparable local meshes before and after a flip.
    # Retains neighbouring halo cells and matches cavity boundary faces independently of local face numbering.
    affected_cells = cavity["cells"]
    boundary_faces = cavity["boundary_faces"]
    adjacent_cells = np.unique(np.concatenate((mesh.owner[boundary_faces], mesh.neighbour[boundary_faces])))
    halo_cells = np.setdiff1d(adjacent_cells[adjacent_cells >= 0], affected_cells)
    original_cells = [mesh.get_cell_vertices(cell) for cell in affected_cells]
    halo_connectivity = [mesh.get_cell_vertices(cell) for cell in halo_cells]
    point_indices = np.unique(np.concatenate(original_cells + halo_connectivity))
    halo_types = [mesh.cell_types[cell] for cell in halo_cells]
    original_types = [mesh.cell_types[cell] for cell in affected_cells]
    simplex_type = ("triangle" if mesh.dimension == 2 else "tetrahedron")
    before = Mesh(
        dimension = mesh.dimension,
        points = mesh.points[point_indices],
        cells = [np.searchsorted(point_indices, cell) for cell in original_cells + halo_connectivity],
        cell_types = original_types + halo_types,
        topology = "unstructured",
        spacing = "non_uniform",
        geometry = mesh.geometry,
        strict_geometry = mesh.strict_geometry
    )
    after = Mesh(
        dimension = mesh.dimension,
        points = mesh.points[point_indices],
        cells = [np.searchsorted(point_indices, cell) for cell in list(replacement) + halo_connectivity],
        cell_types = ([simplex_type] * len(replacement) + halo_types),
        topology = "unstructured",
        spacing = "non_uniform",
        geometry = mesh.geometry,
        strict_geometry = mesh.strict_geometry
    )
    boundary_keys = [tuple(sorted(mesh.get_face_vertices(face))) for face in boundary_faces]
    before_internal, before_boundary = (_map_flip_region_faces(before, point_indices, len(original_cells), boundary_keys))
    after_internal, after_boundary = (_map_flip_region_faces(after, point_indices, len(replacement), boundary_keys))
    original_classification = (mesh.neighbour[boundary_faces] >= 0)
    for local_mesh, local_faces in ((before, before_boundary), (after, after_boundary)):
        if not np.array_equal(local_mesh.neighbour[local_faces] >= 0, original_classification):
            raise ValueError("Cavity face classification mismatch.")
    return {
        "before": before,
        "after": after,
        "point_indices": point_indices,
        "halo_cells": halo_cells,
        "before_cells": np.arange(len(original_cells), dtype = np.intp),
        "after_cells": np.arange(len(replacement), dtype = np.intp),
        "before_internal_faces": before_internal,
        "after_internal_faces": after_internal,
        "before_boundary_faces": before_boundary,
        "after_boundary_faces": after_boundary
    }

########## Local Quality Evaluation ##########
def _evaluate_face_flip_quality(region):
    # Extract comparable quality metrics before and after a flip.
    # Separates replacement cells, internal faces and matched cavity boundary faces. Halo cells provide geometric context but are excluded from quality scoring.
    result = {}
    for stage in ("before", "after"):
        local_mesh = region[stage]
        local_mesh.compute_mesh_quality()
        cell_indices = region[f"{stage}_cells"]
        internal_faces = region[f"{stage}_internal_faces"]
        boundary_faces = region[f"{stage}_boundary_faces"]
        quality = {"cell_volumes": (local_mesh.cell_volumes[cell_indices]), "cell": {}, "internal_face": {}, "boundary_face": {}}
        for metric, configuration in mesh_quality_metrics.items():
            entity = configuration["entity"]
            values = getattr(local_mesh, configuration["attribute"])
            if entity == "cell":
                quality["cell"][metric] = (values[cell_indices])
            else:
                quality["internal_face"][metric] = (values[internal_faces])
                quality["boundary_face"][metric] = (values[boundary_faces])
        result[stage] = quality
    return result


########## Flip Acceptance ##########
def _accept_face_flip(quality, thresholds = None, volume_tolerance = 1e-12, improvement_tolerance = 1e-12):
    # Accept a flip only when cavity measures are conserved and mesh quality violations decrease without introducing additional failures or worsening the worst violation.
    configured = configure_mesh_quality_thresholds(thresholds)
    if (not math.isfinite(volume_tolerance)) or (volume_tolerance < 0):
        raise ValueError("Invalid volume tolerance.")
    if (not math.isfinite(improvement_tolerance) or improvement_tolerance < 0):
        raise ValueError("Invalid improvement tolerance.")
    if ("internal_face_skewness" in configured) or ("boundary_face_skewness" in configured):
        raise ValueError("Regional skewness thresholds require physical face classification.")
    before = quality["before"]
    after = quality["after"]
    old_volumes = before["cell_volumes"]
    new_volumes = after["cell_volumes"]
    for volumes in (old_volumes, new_volumes):
        if (volumes.size == 0) or (not np.all(np.isfinite(volumes))) or (np.any(volumes <= 0)):
            return False
    try:
        old_measure = math.fsum(old_volumes)
        new_measure = math.fsum(new_volumes)
    except OverflowError:
        return False
    relative_error = (abs(new_measure - old_measure) / old_measure)
    if relative_error > volume_tolerance:
        return False
    old_penalty = 0.0
    new_penalty = 0.0
    for metric, configuration in mesh_quality_metrics.items():
        criterion = configuration["criterion"]
        threshold = configured[metric]
        groups = (("cell",) if configuration["entity"] == "cell" else ("internal_face", "boundary_face"))
        for group in groups:
            old_values = before[group][metric]
            new_values = after[group][metric]
            if (not np.all(np.isfinite(old_values))) or (not np.all(np.isfinite(new_values))):
                return False
            old_failed = _quality_failure_mask(old_values, criterion, threshold)
            new_failed = _quality_failure_mask(new_values, criterion, threshold)
            if group == "boundary_face":
                if old_values.shape != new_values.shape:
                    raise ValueError("Inconsistent cavity boundary metrics.")
                if np.any(new_failed & ~old_failed):
                    return False
            if (np.count_nonzero(new_failed)) > (np.count_nonzero(old_failed)):
                return False
            old_violation = _quality_violation(old_values, criterion, threshold)
            new_violation = _quality_violation(new_values, criterion, threshold)
            if (np.max(new_violation, initial = 0.0)) > (np.max(old_violation, initial = 0.0)):
                return False
            old_penalty += np.dot(old_violation, old_violation)
            new_penalty += np.dot(new_violation, new_violation)
    if (not math.isfinite(old_penalty)) or (not math.isfinite(new_penalty)):
        return False
    return (old_penalty - new_penalty) > improvement_tolerance

########## Connectivity Reconstruction ##########
def _boundary_face_lookup(mesh):
    # Map boundary vertex connectivity to current face indices.
    return {tuple(sorted(mesh.get_face_vertices(face))): int(face) for face in mesh.boundary_faces}


def _restore_flip_boundary_patches(mesh, result):
    # Preserve physical boundary faces and patch assignments independently of face numbering
    original_lookup = _boundary_face_lookup(mesh)
    new_lookup = _boundary_face_lookup(result)
    if original_lookup.keys() != new_lookup.keys():
        raise ValueError("Physical mesh boundary changed.")
    for name, faces in mesh.boundary_patches.items():
        new_faces = np.asarray([new_lookup[tuple(sorted(mesh.get_face_vertices(face)))] for face in faces], dtype = np.intp)
        result.add_boundary_patch(new_faces, name = name)

########## Incremental Cell Geometry ##########
def _reuse_flip_cell_geometry(mesh, result, retained):
    result.require_initialisation_stage()
    n_retained = len(retained)
    start = result.cell_offsets[n_retained]
    connectivity = result.cell_connectivity[start:]
    point_indices = np.unique(connectivity)
    local_points = np.ascontiguousarray(result.points[point_indices], dtype = np.float64)
    local_connectivity = np.searchsorted(point_indices, connectivity).astype(np.intp)
    volumes, centres = (_mesh_backend.compute_simplex_cell_geometry(local_points, local_connectivity))
    result.cell_volumes = np.concatenate((mesh.cell_volumes[retained], volumes))
    result.cell_centres = np.concatenate((mesh.cell_centres[retained], centres), axis = 0)

########## Incremental Face Geometry ##########
def _simplex_face_parity(faces):
    # Determine permutation parity for oriented segment or triangular faces.
    dimension = faces.shape[1]
    parity = faces[:, 0] > faces[:, 1]
    if dimension == 3:
        parity ^= faces[:, 0] > faces[:, 2]
        parity ^= faces[:, 1] > faces[:, 2]
    elif dimension != 2:
        raise ValueError("Unsupported simplex face dimension.")
    return parity

def _encode_simplex_face_keys(faces, base):
    # Encode sorted simplex vertex IDs as collision-free unsigned integer keys.
    keys = faces[:, 0].astype(np.uint64)
    base = np.uint64(base)
    for column in range(1, faces.shape[1]):
        keys = keys * base + faces[:, column].astype(np.uint64)
    return keys

def _match_simplex_faces(old_faces, new_faces):
    dimension = old_faces.shape[1]
    old_keys = np.sort(old_faces, axis = 1)
    new_keys = np.sort(new_faces, axis = 1)
    base = 1 + max(int(np.max(old_keys, initial = 0)), int(np.max(new_keys, initial = 0)))
    old_indices = np.full(len(new_faces), -1, dtype = np.intp)
    reversed_orientation = np.zeros(len(new_faces), dtype = bool)
    if len(old_faces) == 0 or len(new_faces) == 0:
        return old_indices, reversed_orientation
    if base ** dimension - 1 <= np.iinfo(np.uint64).max:
        encoded_old = _encode_simplex_face_keys(old_keys, base)
        encoded_new = _encode_simplex_face_keys(new_keys, base)
        order = np.argsort(encoded_old)
        sorted_keys = encoded_old[order]
        positions = np.searchsorted(sorted_keys, encoded_new)
        valid = np.flatnonzero(positions < len(sorted_keys))
        matched = valid[sorted_keys[positions[valid]] == encoded_new[valid]]
        old_indices[matched] = order[positions[matched]]
    else:
        keys, inverse = np.unique(np.concatenate((old_keys, new_keys), axis = 0), axis = 0, return_inverse = True)
        inverse = inverse.ravel()
        lookup = np.full(len(keys), -1, dtype = np.intp)
        n_old = len(old_faces)
        lookup[inverse[:n_old]] = np.arange(n_old, dtype = np.intp)
        old_indices = lookup[inverse[n_old:]]
    matched = old_indices >= 0
    reversed_orientation[matched] = (_simplex_face_parity(old_faces[old_indices[matched]]) != _simplex_face_parity(new_faces[matched]))
    return old_indices, reversed_orientation

def _reuse_flip_face_geometry(mesh, result):
    # Reuse retained simplex face geometry and calculate geometry only for newly introduced faces.
    # Corrects area-vector and normal orientation when face ownership or vertex ordering changes.
    result.require_initialisation_stage()
    dimension = mesh.dimension
    old_faces = mesh.face_connectivity.reshape(-1, dimension)
    new_faces = result.face_connectivity.reshape(-1, dimension)
    old_indices, reversed_orientation = (_match_simplex_faces(old_faces, new_faces))
    matched = np.flatnonzero(old_indices >= 0)
    unmatched = np.flatnonzero(old_indices < 0)
    source = old_indices[matched]
    result.face_areas = np.empty(result.n_faces, dtype = np.float64)
    for attribute in ("face_centres", "face_area_vectors", "face_normals"):
        setattr(result, attribute, np.empty((result.n_faces, dimension), dtype = np.float64))
    result.face_areas[matched] = (mesh.face_areas[source])
    result.face_centres[matched] = (mesh.face_centres[source])
    result.face_area_vectors[matched] = (mesh.face_area_vectors[source])
    result.face_normals[matched] = (mesh.face_normals[source])
    reversed_faces = np.flatnonzero(reversed_orientation)
    result.face_area_vectors[reversed_faces] *= -1.0
    result.face_normals[reversed_faces] *= -1.0
    if unmatched.size == 0:
        return old_indices
    connectivity = new_faces[unmatched].ravel()
    point_indices = np.unique(connectivity)
    local_points = np.ascontiguousarray(result.points[point_indices], dtype = np.float64)
    local_connectivity = np.searchsorted(point_indices, connectivity).astype(np.intp)
    local_offsets = np.arange(unmatched.size + 1, dtype = np.intp) * dimension
    areas, centres, area_vectors, normals = (_mesh_backend.compute_face_geometry(local_points, local_connectivity, local_offsets))
    result.face_areas[unmatched] = areas
    result.face_centres[unmatched] = centres
    result.face_area_vectors[unmatched] = area_vectors
    result.face_normals[unmatched] = normals
    return old_indices

########## Incremental Geometric Quality ##########
def _reuse_flip_geometric_quality(mesh, result, retained, old_face_indices):
    # Reuse geometric degeneracy and aspect ratios for retained entities and evaluate replacement cells locally.
    mesh.compute_geometric_degeneracy()
    mesh.compute_cell_aspect_ratio()
    dimension = result.dimension
    n_retained = len(retained)
    n_replacement = result.n_cells - n_retained
    cell_start = result.cell_offsets[n_retained]
    cell_connectivity = (result.cell_connectivity[cell_start:])
    face_start = (result.cell_face_offsets[n_retained])
    face_indices, local_cell_faces = np.unique(result.cell_face_connectivity[face_start:], return_inverse = True)
    face_connectivity = (result.face_connectivity.reshape(-1, dimension)[face_indices].ravel())
    point_indices = np.unique(np.concatenate((cell_connectivity, face_connectivity)))
    local_points = np.ascontiguousarray(result.points[point_indices], dtype = np.float64)
    local_cells = np.searchsorted(point_indices, cell_connectivity).astype(np.intp)
    local_faces = np.searchsorted(point_indices, face_connectivity).astype(np.intp)
    cell_offsets = np.arange(n_replacement + 1, dtype = np.intp) * (dimension + 1)
    face_offsets = np.arange(len(face_indices) + 1, dtype = np.intp) * dimension
    cell_face_offsets = np.arange(n_replacement + 1, dtype = np.intp) * (dimension + 1)
    cell_degeneracy, face_degeneracy = (_mesh_backend.compute_geometric_degeneracy(local_points, local_cells, cell_offsets, local_faces, face_offsets, result.cell_volumes[n_retained:], result.face_areas[face_indices]))
    aspect_ratios = (_mesh_backend.compute_cell_aspect_ratio(local_points, local_faces, face_offsets, local_cell_faces.astype(np.intp), cell_face_offsets))
    result.cell_degeneracy_ratios = np.concatenate((mesh.cell_degeneracy_ratios[retained], cell_degeneracy))
    result.cell_aspect_ratios = np.concatenate((mesh.cell_aspect_ratios[retained], aspect_ratios))
    matched = old_face_indices >= 0
    unmatched = np.flatnonzero(~matched)
    result.face_degeneracy_ratios = np.empty(result.n_faces, dtype = np.float64)
    result.face_degeneracy_ratios[matched] = (mesh.face_degeneracy_ratios[old_face_indices[matched]])
    local_indices = np.searchsorted(face_indices, unmatched)
    if (np.any(local_indices >= len(face_indices)) or not np.array_equal(face_indices[local_indices], unmatched)):
        raise RuntimeError("Invalid replacement face mapping.")
    result.face_degeneracy_ratios[unmatched] = (face_degeneracy[local_indices])
    result.protect_arrays("cell_degeneracy_ratios", "face_degeneracy_ratios", "cell_aspect_ratios")

########## Incremental Face Quality ##########
def _reuse_flip_face_quality(mesh, result, retained, old_face_indices):
    # Reuse face quality when geometry and ordered adjacent cells remain unchanged.
    # Recalculate non-orthogonality and skewness only for affected faces.
    mesh.compute_face_quality()
    n_retained = len(retained)
    new_to_old = np.full(result.n_cells + 1, -2, dtype = np.intp)
    new_to_old[:n_retained] = retained
    new_to_old[-1] = -1
    matched = np.flatnonzero(old_face_indices >= 0)
    source = old_face_indices[matched]
    unchanged = ((new_to_old[result.owner[matched]] == mesh.owner[source]) & (new_to_old[result.neighbour[matched]] == mesh.neighbour[source]))
    unchanged &= np.all(result.face_normals[matched] == mesh.face_normals[source], axis = 1)
    reusable = matched[unchanged]
    source = old_face_indices[reusable]
    affected_mask = np.ones(result.n_faces, dtype = bool)
    affected_mask[reusable] = False
    affected = np.flatnonzero(affected_mask)
    result.face_non_orthogonality_angles = np.empty(result.n_faces, dtype = np.float64)
    result.face_skewness = np.empty(result.n_faces, dtype = np.float64)
    result.face_non_orthogonality_angles[reusable] = (mesh.face_non_orthogonality_angles[source])
    result.face_skewness[reusable] = (mesh.face_skewness[source])
    if affected.size > 0:
        owners = result.owner[affected]
        neighbours = result.neighbour[affected]
        internal = neighbours >= 0
        cell_indices = np.unique(np.concatenate((owners, neighbours[internal])))
        local_owners = np.searchsorted(cell_indices, owners).astype(np.intp)
        local_neighbours = np.full(affected.size, -1, dtype = np.intp)
        local_neighbours[internal] = np.searchsorted(cell_indices, neighbours[internal])
        angles, skewness = (_mesh_backend.compute_face_quality(result.cell_centres[cell_indices], result.face_centres[affected], result.face_normals[affected], local_owners, local_neighbours))
        result.face_non_orthogonality_angles[affected] = (angles)
        result.face_skewness[affected] = skewness
    result.protect_arrays("face_non_orthogonality_angles", "face_skewness")

def _reconstruct_face_flip_mesh(mesh, cavity, replacement):
    removed_cells = cavity["cells"]
    retained_cells = np.setdiff1d(np.arange(mesh.n_cells, dtype = np.intp), removed_cells)
    cells = [mesh.get_cell_vertices(cell) for cell in retained_cells]
    cells.extend(replacement)
    cell_types = [mesh.cell_types[cell] for cell in retained_cells]
    simplex_type = ("triangle" if mesh.dimension == 2 else "tetrahedron")
    cell_types.extend([simplex_type] * len(replacement))
    configuration = {
        "dimension": mesh.dimension,
        "points": mesh.points,
        "cells": cells,
        "cell_types": cell_types,
        "topology": "unstructured",
        "spacing": "non_uniform",
        "geometry": mesh.geometry,
        "source": mesh.source,
        "motion": mesh.motion,
        "refinement": mesh.refinement,
        "strict_geometry": mesh.strict_geometry
    }
    if (not mesh.strict_geometry and all(cell_type == simplex_type for cell_type in mesh.cell_types)):
        result = Mesh.__new__(Mesh)
        result._initialise_topology(**configuration)
        _reuse_flip_cell_geometry(mesh, result, retained_cells)
        old_face_indices = _reuse_flip_face_geometry(mesh, result)
        result._finalise_geometry()
        _reuse_flip_geometric_quality(mesh, result, retained_cells, old_face_indices)
        _reuse_flip_face_quality(mesh, result, retained_cells, old_face_indices)
    else:
        result = Mesh(**configuration)
    _restore_flip_boundary_patches(mesh, result)
    return result

########## /////----------Connectivity Flip Transaction----------///// ##########
def _try_prepared_flip(mesh, prepared, thresholds = None, volume_tolerance = 1e-12, improvement_tolerance = 1e-12, on_local_rejection = None):
    """
    Execute a prepared connectivity transformation.
    Shared by forward and inverse flips. Returns the original mesh if feasibility, quality or reconstruction checks fail.
    """
    if prepared is None:
        if on_local_rejection is not None:
            on_local_rejection()
        return mesh
    cavity, replacement = prepared
    try:
        region = _build_face_flip_quality_region(mesh, cavity, replacement)
        quality = _evaluate_face_flip_quality(region)
    except (ValueError, OverflowError):
        return mesh
    if not _accept_face_flip(quality, thresholds = thresholds, volume_tolerance = volume_tolerance, improvement_tolerance = improvement_tolerance):
        if on_local_rejection is not None:
            on_local_rejection()
        return mesh
    try:
        result = _reconstruct_face_flip_mesh(mesh, cavity, replacement)
    except (ValueError, OverflowError):
        return mesh
    return result


def _try_face_flip(mesh, face_index, adjacency_data = None, thresholds = None, volume_tolerance = 1e-12, improvement_tolerance = 1e-12, on_local_rejection = None):
    # Attempt a 2-to-2 or 2-to-3 face flip.
    prepared = _prepare_face_flip(mesh, face_index, adjacency_data)
    return _try_prepared_flip(mesh, prepared, thresholds = thresholds, volume_tolerance = volume_tolerance, improvement_tolerance = improvement_tolerance, on_local_rejection = on_local_rejection)

########## /////----------Inverse Connectivity Flip----------///// ##########
def _extract_edge_flip_cavity(mesh, edge, adjacency_data = None):
    """
    Extract a three-tetrahedron cavity around an internal edge. Requires a closed triangular ring around the shared edge.
    Does not establish inverse flip feasibility.
    """
    if mesh.dimension != 3:
        return None
    p, q = map(operator.index, edge)
    if not ((0 <= p < mesh.n_points) and (0 <= q < mesh.n_points) and (p != q)):
        raise ValueError("Invalid edge vertices.")
    if adjacency_data is None:
        adjacency_data = _build_vertex_cell_adjacency(mesh)
    adjacency, offsets = adjacency_data
    p_cells = adjacency[offsets[p]:offsets[p + 1]]
    q_cells = adjacency[offsets[q]:offsets[q + 1]]
    cells = np.intersect1d(p_cells, q_cells, assume_unique = True)
    if cells.size != 3:
        return None
    if any(mesh.cell_types[cell] != "tetrahedron" for cell in cells):
        return None
    edge_vertices = np.array(sorted((p, q)), dtype = np.intp)
    ring_edges = []
    for cell in cells:
        remaining = np.setdiff1d(mesh.get_cell_vertices(cell), edge_vertices)
        if remaining.size != 2:
            return None
        ring_edges.append(tuple(remaining))
    ring_vertices = np.unique(np.asarray(ring_edges, dtype = np.intp))
    if ring_vertices.size != 3:
        return None
    a, b, c = ring_vertices
    expected_ring = {(a, b), (a, c), (b, c)}
    if set(ring_edges) != expected_ring:
        return None
    faces, counts = np.unique(np.concatenate([mesh.get_cell_face_indices(cell) for cell in cells]), return_counts = True)
    internal_faces = faces[counts == 2]
    boundary_faces = faces[counts == 1]
    if (internal_faces.size != 3) or (boundary_faces.size != 6) or (np.any(counts > 2)):
        return None
    for face in internal_faces:
        if not np.all(np.isin(edge_vertices, mesh.get_face_vertices(face))):
            return None
    return {
        "dimension": 3,
        "edge_vertices": edge_vertices,
        "ring_vertices": ring_vertices,
        "cells": cells,
        "internal_faces": internal_faces,
        "boundary_faces": boundary_faces
    }

########## Inverse Simplex Generation ##########
def _generate_inverse_replacement_simplices(cavity):
    # Generate two tetrahedra from a three-tetrahedron edge cavity with consistent relative orientation.
    if cavity["dimension"] != 3:
        raise ValueError("Unsupported inverse flip dimension.")
    edge = cavity["edge_vertices"]
    ring = cavity["ring_vertices"]
    if edge.size != 2 or ring.size != 3:
        raise ValueError("Invalid inverse cavity connectivity.")
    vertices = np.concatenate((edge, ring))
    if np.unique(vertices).size != 5:
        raise ValueError("Duplicate inverse cavity vertices.")
    p, q = edge
    a, b, c = ring
    return np.array([[a, b, c, p], [b, a, c, q]], dtype = np.intp)

########## Inverse Flip Feasibility ##########
def _is_edge_flip_topologically_feasible(mesh, cavity, adjacency_data = None):
    # Reject inverse flips that introduce an existing triangular face into the mesh.
    if adjacency_data is None:
        adjacency_data = _build_vertex_cell_adjacency(mesh)
    adjacency, offsets = adjacency_data
    a, b, c = cavity["ring_vertices"]
    a_cells = adjacency[offsets[a]:offsets[a + 1]]
    b_cells = adjacency[offsets[b]:offsets[b + 1]]
    c_cells = adjacency[offsets[c]:offsets[c + 1]]
    common_cells = np.intersect1d(a_cells, b_cells, assume_unique = True)
    common_cells = np.intersect1d(common_cells, c_cells, assume_unique = True)
    return common_cells.size == 0

def _prepare_edge_flip(mesh, edge, adjacency_data = None):
    # Prepare geometrically and topologically feasible replacement tetrahedra for a 3-to-2 flip.
    if mesh.dimension != 3:
        return None
    if adjacency_data is None:
        adjacency_data = _build_vertex_cell_adjacency(mesh)
    cavity = _extract_edge_flip_cavity(mesh, edge, adjacency_data)
    if cavity is None:
        return None
    if not _is_edge_flip_topologically_feasible(mesh, cavity, adjacency_data):
        return None
    cells = _generate_inverse_replacement_simplices(cavity)
    cells = _orient_flip_simplices(mesh.points, cells)
    if cells is None:
        return None
    return cavity, cells

def _try_edge_flip(mesh, edge, adjacency_data = None, thresholds = None, volume_tolerance = 1e-12, improvement_tolerance = 1e-12, on_local_rejection = None):
    # Attempt a 3-to-2 inverse edge flip.
    prepared = _prepare_edge_flip(mesh, edge, adjacency_data)
    return _try_prepared_flip(mesh, prepared, thresholds = thresholds, volume_tolerance = volume_tolerance, improvement_tolerance = improvement_tolerance, on_local_rejection = on_local_rejection)

########## Candidate Pre-filtering ##########
def _count_local_edge_incidence(cells, edges, adjacency_data):
    # Count incident tetrahedra using the existing vertex-cell adjacency.
    adjacency, offsets = adjacency_data
    p = edges[:, 0]
    q = edges[:, 1]
    p_counts = offsets[p + 1] - offsets[p]
    q_counts = offsets[q + 1] - offsets[q]
    use_p = p_counts <= q_counts
    vertices = np.where(use_p, p, q)
    opposite = np.where(use_p, q, p)
    counts = np.minimum(p_counts, q_counts)
    starts = offsets[vertices]
    positions = (np.repeat(starts - (np.cumsum(counts) - counts), counts) + np.arange(int(np.sum(counts)), dtype = np.intp))
    edge_indices = np.repeat(np.arange(len(edges), dtype = np.intp), counts)
    incident_cells = cells[adjacency[positions]]
    matches = np.any(incident_cells == opposite[edge_indices, None], axis = 1)
    return np.bincount(edge_indices[matches], minlength = len(edges))

def _iter_inverse_edge_candidates(mesh, edges, adjacency_data, batch_size = 256):
    # Filter inverse edge candidates in batches, preserving the original candidate ordering.
    if (mesh.dimension != 3 or not all(cell_type == "tetrahedron" for cell_type in mesh.cell_types)):
        yield from edges
        return
    cells = mesh.cell_connectivity.reshape(-1, 4)
    for start in range(0, len(edges), batch_size):
        batch = edges[start:start + batch_size]
        incidence = _count_local_edge_incidence(cells, batch, adjacency_data)
        yield from batch[incidence == 3]

########## Rejected Candidate Caching ##########
def _flip_candidate_key(mesh, transformation, candidate):
    if transformation == "3_to_2":
        vertices = candidate
    else:
        vertices = mesh.get_face_vertices(candidate)
    return transformation, tuple(sorted(map(int, vertices)))

def _invalidate_rejected_candidates(mesh, rejected, transformation, candidate, adjacency_data):
    # Invalidate rejected candidates within the neighbourhood affected by an accepted flip.
    if not rejected:
        return
    adjacency, offsets = adjacency_data
    if transformation == "3_to_2":
        p, q = candidate
        changed_cells = np.intersect1d(adjacency[offsets[p]:offsets[p + 1]], adjacency[offsets[q]:offsets[q + 1]], assume_unique = True)
    else:
        changed_cells = np.array([mesh.owner[candidate], mesh.neighbour[candidate]], dtype = np.intp)
    cells = mesh.cell_connectivity.reshape(-1, mesh.dimension + 1)
    changed_vertices = np.unique(cells[changed_cells].ravel())
    incident_cells = np.unique(np.concatenate([adjacency[offsets[v]:offsets[v + 1]] for v in changed_vertices]))
    dirty_vertices = set(map(int, cells[incident_cells].ravel()))
    rejected.difference_update({key for key in rejected if not dirty_vertices.isdisjoint(key[1])})

########## /////----------Connectivity Candidate Selection----------///// ##########
def _select_connectivity_cells(mesh, quality):
    # Identify cells associated with problematic mesh entities.
    # Includes problematic cells and the owner and neighbour cells of problematic faces.
    summary = quality["summary"]
    cells = summary["problematic_cell_indices"]
    faces = summary["problematic_face_indices"]
    adjacent_cells = np.concatenate((mesh.owner[faces], mesh.neighbour[faces]))
    adjacent_cells = adjacent_cells[adjacent_cells >= 0]
    return np.unique(np.concatenate((cells, adjacent_cells))).astype(np.intp)

def _select_connectivity_candidates(mesh, quality):
    """
    Select local face and edge flip candidates. Candidates are unique and deterministically ordered.
    Feasibility is checked separately before transformation.
    """
    affected_cells = _select_connectivity_cells(mesh, quality)
    face_candidates = set()
    edge_candidates = set()
    simplex_type = ("triangle" if mesh.dimension == 2 else "tetrahedron")
    for cell in affected_cells:
        if mesh.cell_types[cell] != simplex_type:
            continue
        faces = mesh.get_cell_face_indices(cell)
        face_candidates.update(faces[mesh.neighbour[faces] >= 0])
        if mesh.dimension == 3:
            vertices = sorted(mesh.get_cell_vertices(cell))
            edge_candidates.update(combinations(vertices, 2))
    faces = np.asarray(sorted(face_candidates), dtype = np.intp)
    edges = np.asarray(sorted(edge_candidates), dtype = np.intp).reshape(-1, 2)
    return faces, edges

########## /////----------Global Consistency Validation----------///// ##########
def _validate_connectivity_result(mesh, result, thresholds = None, volume_tolerance = 1e-12):
    """
    Independently validate global mesh invariants after connectivity optimisation.
    Compares quality metrics without relying on unchanged cell or face numbering.
    """
    if result is mesh:
        return
    configured = configure_mesh_quality_thresholds(thresholds)
    if not np.array_equal(mesh.points, result.points):
        raise RuntimeError("Vertex coordinates changed.")
    old_boundary = _boundary_face_lookup(mesh)
    new_boundary = _boundary_face_lookup(result)
    if old_boundary.keys() != new_boundary.keys():
        raise RuntimeError("Physical mesh boundary changed.")
    if mesh.boundary_patches.keys() != result.boundary_patches.keys():
        raise RuntimeError("Boundary patch names changed.")
    for name in mesh.boundary_patches:
        old_keys = {tuple(sorted(mesh.get_face_vertices(face))) for face in mesh.boundary_patches[name]}
        new_keys = {tuple(sorted(result.get_face_vertices(face))) for face in result.boundary_patches[name]}
        if old_keys != new_keys:
            raise RuntimeError("Boundary patch connectivity changed.")
    for volumes in (mesh.cell_volumes, result.cell_volumes):
        if (not np.all(np.isfinite(volumes))) or (np.any(volumes <= 0)):
            raise RuntimeError("Invalid cell volumes.")
    try:
        old_volume = math.fsum(mesh.cell_volumes)
        new_volume = math.fsum(result.cell_volumes)
    except OverflowError as error:
        raise RuntimeError("Global mesh measure overflow.") from error
    relative_error = (abs(new_volume - old_volume) / old_volume)
    if relative_error > volume_tolerance:
        raise RuntimeError("Global mesh measure changed.")
    mesh.compute_mesh_quality()
    result.compute_mesh_quality()
    old_faces = np.asarray(list(old_boundary.values()), dtype = np.intp)
    new_faces = np.asarray([new_boundary[key] for key in old_boundary], dtype = np.intp)
    old_penalty = 0.0
    new_penalty = 0.0
    for metric, configuration in mesh_quality_metrics.items():
        attribute = configuration["attribute"]
        criterion = configuration["criterion"]
        threshold = configured[metric]
        old_values = getattr(mesh, attribute)
        new_values = getattr(result, attribute)
        old_failed = _quality_failure_mask(old_values, criterion, threshold)
        new_failed = _quality_failure_mask(new_values, criterion, threshold)
        if np.count_nonzero(new_failed) > np.count_nonzero(old_failed):
            raise RuntimeError(f"Global quality failures increased: {metric}.")
        if configuration["entity"] == "face":
            if np.any(new_failed[new_faces] & ~old_failed[old_faces]):
                raise RuntimeError(f"New physical boundary failure: {metric}.")
        old_finite = np.isfinite(old_values)
        new_finite = np.isfinite(new_values)
        if (np.count_nonzero(~new_finite) > np.count_nonzero(~old_finite)):
            raise RuntimeError(f"Global non-finite values increased: {metric}.")
        old_violation = _quality_violation(old_values[old_finite], criterion, threshold)
        new_violation = _quality_violation(new_values[new_finite], criterion, threshold)
        old_max = np.max(old_violation, initial = 0.0)
        new_max = np.max(new_violation, initial = 0.0)
        if new_max > old_max and not math.isclose(new_max, old_max, rel_tol = 1e-12, abs_tol = 1e-12):
            raise RuntimeError(f"Global quality violation increased: {metric}.")
        old_penalty += np.dot(old_violation, old_violation)
        new_penalty += np.dot(new_violation, new_violation)
    if (not math.isfinite(old_penalty)) or (not math.isfinite(new_penalty)):
        raise RuntimeError("Invalid global quality penalty.")
    if new_penalty > old_penalty and not math.isclose(new_penalty, old_penalty, rel_tol = 1e-12, abs_tol = 1e-12):
        raise RuntimeError("Global quality penalty increased.")

########## /////----------Iterative Connectivity Optimisation----------///// ##########
def optimise_connectivity(mesh, max_iterations = 5, thresholds = None, volume_tolerance = 1e-12, improvement_tolerance = 1e-12, return_report = False):
    """
    Improve mesh quality through iterative connectivity flips.
    Supports 2-to-2, 2-to-3 and 3-to-2 transformations.
    Each iteration accepts at most one flip and rebuilds candidate information from the updated mesh.
    Preserves vertex coordinates and physical boundary patches.
    """
    if not isinstance(mesh, Mesh):
        raise TypeError("Expected a Mesh object.")
    if not mesh.initialised:
        raise ValueError("Mesh is not initialised.")
    if (isinstance(max_iterations, (bool, np.bool_))) or (not isinstance(max_iterations, (int, np.integer))) or (max_iterations <= 0):
        raise ValueError("Invalid optimisation iteration limit.")
    if (not math.isfinite(volume_tolerance)) or (volume_tolerance < 0):
        raise ValueError("Invalid volume tolerance.")
    if (not math.isfinite(improvement_tolerance))or (improvement_tolerance < 0):
        raise ValueError("Invalid improvement tolerance.")
    if not isinstance(return_report, (bool, np.bool_)):
        raise TypeError("return_report must be a boolean.")
    configured = configure_mesh_quality_thresholds(thresholds)
    if ("internal_face_skewness" in configured) or ("boundary_face_skewness" in configured):
        raise ValueError("Regional skewness optimisation is not supported yet.")
    result = mesh
    initial_quality = mesh.assess_mesh_quality(configured)
    quality = initial_quality
    history = []
    accepted_flips = {"2_to_2": 0, "2_to_3": 0, "3_to_2": 0}
    total_attempts = 0
    stop_reason = "max_iterations"
    simplex_type = ("triangle" if mesh.dimension == 2 else "tetrahedron")
    cache_enabled = (not mesh.strict_geometry and all(t == simplex_type for t in mesh.cell_types))
    rejected_candidates = set()
    cache_hits = 0
    for iteration in range(max_iterations):
        if quality["summary"]["passed"]:
            stop_reason = "quality_passed"
            break
        faces, edges = _select_connectivity_candidates(result, quality)
        if faces.size == 0 and edges.size == 0:
            stop_reason = "no_candidates"
            break
        adjacency_data = _build_vertex_cell_adjacency(result)
        transformation = None
        attempts = 0
        candidate_mesh = result
        forward_type = ("2_to_2" if result.dimension == 2 else "2_to_3")
        # Prefer cell-reducing transformations in 3D.
        if result.dimension == 3:
            inverse_edges = _iter_inverse_edge_candidates(result, edges, adjacency_data)
            candidate_groups = (("3_to_2", inverse_edges, _try_edge_flip), (forward_type, faces, _try_face_flip))
        else:
            candidate_groups = ((forward_type, faces, _try_face_flip),)
        for transformation_type, candidates, try_flip in candidate_groups:
            for candidate in candidates:
                key = (_flip_candidate_key(result, transformation_type, candidate) if cache_enabled else None)
                if key in rejected_candidates:
                    cache_hits += 1
                    continue
                attempts += 1
                on_local_rejection = (lambda key = key: rejected_candidates.add(key)) if cache_enabled else None
                candidate_mesh = try_flip(
                    result,
                    candidate,
                    adjacency_data = adjacency_data,
                    thresholds = configured,
                    volume_tolerance = volume_tolerance,
                    improvement_tolerance = improvement_tolerance,
                    on_local_rejection = on_local_rejection
                )
                if candidate_mesh is not result:
                    if cache_enabled:
                        _invalidate_rejected_candidates(result, rejected_candidates, transformation_type, candidate, adjacency_data)
                    transformation = transformation_type
                    break
            if transformation is not None:
                break
        total_attempts += attempts
        # Connectivity has changed; discard the old candidate data.
        if transformation is not None:
            result = candidate_mesh
            accepted_flips[transformation] += 1
            quality = result.assess_mesh_quality(configured)
        summary = quality["summary"]
        history.append({
            "iteration": iteration + 1,
            "candidate_faces": int(faces.size),
            "candidate_edges": int(len(edges)),
            "attempted_flips": attempts,
            "accepted_transformation": transformation,
            "n_cells": result.n_cells,
            "n_faces": result.n_faces,
            "problematic_cells": summary["n_problematic_cells"],
            "problematic_faces": summary["n_problematic_faces"],
            "face_failure_ratio": summary["face_failure_ratio"],
            "passed": summary["passed"]
        })
        if summary["passed"]:
            stop_reason = "quality_passed"
            break
        if transformation is None:
            stop_reason = "no_accepted_flips"
            break
    _validate_connectivity_result(mesh, result, thresholds = configured, volume_tolerance = volume_tolerance)
    if return_report:
        return result, {
            "initial": initial_quality["summary"],
            "final": quality["summary"],
            "iterations": len(history),
            "accepted_flips": sum(accepted_flips.values()),
            "transformations": accepted_flips,
            "attempted_flips": total_attempts,
            "stop_reason": stop_reason,
            "history": history,
            "cached_rejections": cache_hits,
        }
    return result
