import numpy as np
from types import MappingProxyType
from . import _mesh_backend

mesh_quality_metrics = {
    "cell_closure": {"attribute": "cell_closure_errors", "entity": "cell", "criterion": "maximum"},
    "face_planarity": {"attribute": "face_planarity_errors", "entity": "face", "criterion": "maximum"},
    "face_convexity": {"attribute": "face_convexity_errors", "entity": "face", "criterion": "maximum" },
    "cell_degeneracy": {"attribute": "cell_degeneracy_ratios","entity": "cell", "criterion": "strict_minimum"},
    "face_degeneracy": {"attribute": "face_degeneracy_ratios", "entity": "face", "criterion": "strict_minimum"},
    "cell_aspect_ratio": {"attribute": "cell_aspect_ratios", "entity": "cell", "criterion": "maximum"},
    "face_non_orthogonality": {"attribute": "face_non_orthogonality_angles", "entity": "face", "criterion": "maximum"},
    "face_skewness": {"attribute": "face_skewness", "entity": "face", "criterion": "maximum"},
    "cell_compactness": {"attribute": "cell_compactness", "entity": "cell", "criterion": "minimum"}
}
mesh_quality_thresholds = {
    "cell_closure": 1e-10,
    "face_planarity": 1e-10,
    "face_convexity": 1e-10,
    "cell_degeneracy": 1e-12,
    "face_degeneracy": 1e-12,
    "cell_aspect_ratio": 20.0,
    "face_non_orthogonality": 65.0,
    "face_skewness": 0.5,
    "cell_compactness": None
}

########## /////----------Mesh Configuration----------///// ##########
mesh_dimensions = (2, 3)                       # 2D or 3D
mesh_topologies = ("structured", "unstructured")
mesh_spacings = ("uniform", "non_uniform")
mesh_geometries = ("cartesian", "curvilinear")
cell_types = {
    2: ("triangle", "quadrilateral", "polygon"),
    3: ("tetrahedron", "hexahedron", "prism", "pyramid", "polyhedron")
}
mesh_sources = ("generated", "imported")
mesh_motions = ("static", "dynamic")
mesh_refinements = ("fixed", "adaptive")

########## Backend Capabilities ##########
supported_cell_types = {
    2: ("triangle", "quadrilateral", "polygon"),
    3: ("tetrahedron", "hexahedron", "prism", "pyramid")
}
supported_mesh_motions = ("static",)
supported_mesh_refinements = ("fixed",)


########## /////----------Configuration Validation----------///// ##########
def validate_mesh_configuration(dimension, topology, spacing, geometry, source = "generated", motion = "static", refinement = "fixed"):
    # Validate mesh configuration.
    if (not isinstance(dimension, (int, np.integer)) or dimension not in mesh_dimensions):
        raise ValueError("Invalid mesh dimension.")
    if topology not in mesh_topologies:
        raise ValueError("Invalid mesh topology.")
    if spacing not in mesh_spacings:
        raise ValueError("Invalid mesh spacing.")
    if geometry not in mesh_geometries:
        raise ValueError("Invalid mesh geometry.")
    if source not in mesh_sources:
        raise ValueError("Invalid mesh source.")
    if motion not in mesh_motions:
        raise ValueError("Invalid mesh motion.")
    if refinement not in mesh_refinements:
        raise ValueError("Invalid mesh refinement.")
    # Validate current backend capabilities.
    if motion not in supported_mesh_motions:
        raise NotImplementedError(f"Mesh motion '{motion}' is not supported yet.")
    if refinement not in supported_mesh_refinements:
        raise NotImplementedError(f"Mesh refinement '{refinement}' is not supported yet.")

def validate_cell_types(dimension, types, n_cells):
    if dimension not in mesh_dimensions:
        raise ValueError("Invalid mesh dimension.")
    if len(types) != n_cells:
        raise ValueError("Cell type count mismatch.")
    for cell_type in types:
        if not isinstance(cell_type, str):
            raise TypeError("Cell type must be a string.")
    for cell_type in set(types):
        if cell_type not in cell_types[dimension]:
            raise ValueError(f"Invalid cell type '{cell_type}' " f"for dimension {dimension}.")
        if cell_type not in supported_cell_types[dimension]:
            raise NotImplementedError(f"Cell type '{cell_type}' is not supported yet.")


########## /////----------Mesh Data Structure----------///// ##########
class Mesh:
    def __init__(self, dimension, points, cells, cell_types, topology, spacing, geometry, source = "generated", motion = "static", refinement = "fixed", strict_geometry = False):
        self._initialise_topology(dimension, points, cells, cell_types, topology, spacing, geometry, source, motion, refinement, strict_geometry)
        self.compute_cell_geometry()
        self.compute_face_geometry()
        self._finalise_geometry()

    def _initialise_topology(self, dimension, points, cells, cell_types, topology, spacing, geometry, source = "generated", motion = "static", refinement = "fixed", strict_geometry = False):
        self.initialised = False
        # Validate geometry validation mode.
        if not isinstance(strict_geometry, (bool, np.bool_)):
            raise TypeError("strict_geometry must be a boolean.")
        # Mesh configuration.
        self.dimension = dimension
        self.topology = topology
        self.spacing = spacing
        self.geometry = geometry
        self.source = source
        self.motion = motion
        self.refinement = refinement
        self.strict_geometry = bool(strict_geometry)

        # Store independent mesh input data.
        self.points = np.array(points, dtype = np.float64, order = "C", copy = True)
        cells = [np.asarray(cell) for cell in cells]
        self.cell_types = tuple(cell_types)

        # Mesh entity counts.
        self.n_points = (self.points.shape[0]if self.points.ndim > 0 else 0)
        self.n_cells = len(cells)

        # Initialise boundary patch storage.
        self._boundary_patches = {}

        # Validate mesh-level configuration.
        validate_mesh_configuration(self.dimension, self.topology, self.spacing, self.geometry, self.source, self.motion, self.refinement)
        # Validate cell-level configuration.
        validate_cell_types(self.dimension, self.cell_types, self.n_cells)

        # Validate mesh input data.
        self.validate_points()
        self.validate_cells(cells)

        # Construct mesh topology.
        # Store cell connectivity in CSR format.
        (self.cell_connectivity, self.cell_offsets) = flatten_connectivity(cells)
        self.build_face_connectivity()
        self.identify_boundary_faces()

    def _finalise_geometry(self):
        self.require_initialisation_stage()
        self.compute_cell_quality()
        self.compute_face_shape_quality()
        self.validate_cell_closure()
        self.validate_face_planarity()
        self.validate_face_convexity()
        self.protect_mesh_data()
        self.initialised = True

    @property
    def boundary_patches(self):
        return MappingProxyType(self._boundary_patches)

    def require_initialisation_stage(self):
        if self.initialised:
            raise RuntimeError("Mesh construction data cannot be rebuilt after initialisation.")

    def protect_arrays(self, *attributes):
        # Prevent accidental in-place modification of validated mesh data.
        for attribute in attributes:
            array = getattr(self, attribute)
            array.setflags(write = False)

    def has_cached_arrays(self, *attributes):
        return all(hasattr(self, attribute) for attribute in attributes)

    def invalidate_quality_cache(self):
        attributes = ("cell_degeneracy_ratios", "face_degeneracy_ratios", "cell_aspect_ratios", "face_non_orthogonality_angles", "face_skewness")
        for attribute in attributes:
            if hasattr(self, attribute):
                delattr(self, attribute)

    def protect_mesh_data(self):
        # Protect primary mesh data.
        self.protect_arrays("points", "cell_connectivity", "cell_offsets")
        # Protect mesh topology.
        self.protect_arrays("face_connectivity", "face_offsets", "cell_face_connectivity", "cell_face_offsets", "owner", "neighbour", "internal_faces", "boundary_faces")
        # Protect mesh geometry.
        self.protect_arrays("cell_volumes", "cell_centres", "face_areas", "face_centres", "face_area_vectors", "face_normals")
        # Protect fundamental mesh quality metrics.
        self.protect_arrays("cell_closure_errors", "cell_compactness", "face_planarity_errors", "face_convexity_errors")

    def validate_points(self):
        if self.points.ndim != 2:
            raise ValueError("Points must be a two-dimensional array.")
        if self.points.shape[1] != self.dimension:
            raise ValueError("Point dimension mismatch.")
        if self.n_points == 0:
            raise ValueError("Mesh contains no points.")
        if not np.all(np.isfinite(self.points)):
            raise ValueError("Point coordinates must be finite.")

    def validate_cells(self, cells):
        if len(cells) == 0:
            raise ValueError("Mesh contains no cells.")
        groups = {}
        for cell in cells:
            if cell.ndim != 1:
                raise ValueError("Invalid cell connectivity.")
            if cell.dtype.kind not in ("i", "u"):
                raise ValueError("Point indices must be integers.")
            groups.setdefault(cell.dtype, []).append(cell)
        for group in groups.values():
            connectivity = np.concatenate(group)
            if (np.any(connectivity < 0)) or (np.any(connectivity >= self.n_points)):
                raise ValueError("Point index out of range.")

    def get_cell_faces(self, cell_index):
        face_indices = self.get_cell_face_indices(cell_index)
        faces = []
        for face_index in face_indices:
            face = self.get_face_vertices(face_index)
            # Restore the cell-relative face orientation.
            orientation = self.get_cell_face_orientation(cell_index, face_index)
            if orientation == -1:
                face = face[::-1]
            faces.append(tuple(face))
        return faces

    def build_face_connectivity(self):
        self.require_initialisation_stage()
        # Construct mesh topology using the C++ backend.
        (self.face_connectivity, self.face_offsets, self.cell_face_connectivity, self.cell_face_offsets, self.owner, self.neighbour) = _mesh_backend.build_topology(int(self.dimension), int(self.n_points), self.cell_connectivity, self.cell_offsets, self.cell_types)
        self.n_faces = self.face_offsets.size - 1

    def get_cell_vertices(self, cell_index):
        if not 0 <= cell_index < self.n_cells:
            raise IndexError("Cell index out of range.")
        start = self.cell_offsets[cell_index]
        end = self.cell_offsets[cell_index + 1]
        return self.cell_connectivity[start:end].copy()

    def get_face_vertices(self, face_index):
        if not 0 <= face_index < self.n_faces:
            raise IndexError("Face index out of range.")
        start = self.face_offsets[face_index]
        end = self.face_offsets[face_index + 1]
        return self.face_connectivity[start:end].copy()

    def get_cell_face_indices(self, cell_index):
        if not 0 <= cell_index < self.n_cells:
            raise IndexError("Cell index out of range.")
        start = self.cell_face_offsets[cell_index]
        end = self.cell_face_offsets[cell_index + 1]
        return self.cell_face_connectivity[start:end].copy()

    def decompose_cell(self, cell_index):
        faces = self.get_cell_faces(cell_index)
        vertices = self.points[self.get_cell_vertices(cell_index)]
        reference = np.mean(vertices, axis = 0)
        simplices = []
        for face in faces:
            face_vertices = self.points[list(face)]
            if self.dimension == 2:
                simplices.append(np.vstack((reference, face_vertices)))
            elif self.dimension == 3:
                for i in range(1, len(face_vertices) - 1):
                    simplices.append(np.vstack((reference, face_vertices[0], face_vertices[i], face_vertices[i + 1])))
        return simplices

    def compute_cell_geometry(self):
        self.require_initialisation_stage()
        simplex_type = ("triangle" if self.dimension == 2 else "tetrahedron")
        if (not self.strict_geometry) and (all(cell_type == simplex_type for cell_type in self.cell_types)):
            (self.cell_volumes, self.cell_centres) = _mesh_backend.compute_simplex_cell_geometry(self.points, self.cell_connectivity)
            return
        (self.cell_volumes, self.cell_centres) = _mesh_backend.compute_cell_geometry(self.points, self.cell_connectivity, self.cell_offsets, self.face_connectivity, self.face_offsets, self.cell_face_connectivity, self.cell_face_offsets, self.owner, self.neighbour, strict_geometry = self.strict_geometry)

    def decompose_face(self, face_index):
        # Retrieve vertices in global face orientation.
        vertices = self.points[self.get_face_vertices(face_index)]
        if self.dimension == 2: # A 2D face is already a line simplex.
            return [vertices]
        # Construct oriented fan triangles.
        simplices = []
        for i in range(1, len(vertices) - 1):
            simplices.append(vertices[[0, i, i + 1]])
        return simplices

    def compute_face_geometry(self):
        self.require_initialisation_stage()
        (self.face_areas, self.face_centres, self.face_area_vectors, self.face_normals) = _mesh_backend.compute_face_geometry(self.points, self.face_connectivity, self.face_offsets)

    def get_cell_face_orientation(self, cell_index, face_index):
        if not 0 <= cell_index < self.n_cells:
            raise IndexError("Cell index out of range.")
        if not 0 <= face_index < self.n_faces:
            raise IndexError("Face index out of range.")
        # Owner orientation
        if self.owner[face_index] == cell_index:
            return 1
        # Neighbour orientation
        if self.neighbour[face_index] == cell_index:
            return -1
        raise ValueError("Face does not belong to the specified cell.")

    def get_cell_face_area_vector(self, cell_index, face_index):
        orientation = self.get_cell_face_orientation(cell_index, face_index)
        return orientation * self.face_area_vectors[face_index]

    def get_cell_face_normal(self, cell_index, face_index):
        orientation = self.get_cell_face_orientation(cell_index, face_index)
        return orientation * self.face_normals[face_index]

    def identify_boundary_faces(self):
        self.require_initialisation_stage()
        self.internal_faces = np.flatnonzero(self.neighbour >= 0) # Internal faces are shared by two cells
        self.boundary_faces = np.flatnonzero(self.neighbour == -1) # Boundary faces belong to only one cell
        self.n_internal_faces = len(self.internal_faces)
        self.n_boundary_faces = len(self.boundary_faces)

    def add_boundary_patch(self, face_indices, name = None):
        # Generate a unique default patch name.
        if name is None:
            index = 0
            while f"patch_{index}" in self._boundary_patches:
                index += 1
            name = f"patch_{index}"
        # Validate patch name.
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Invalid boundary patch name.")
        name = name.strip()
        if name in self._boundary_patches:
            raise ValueError(f"Boundary patch '{name}' already exists.")
        # Validate original face indices.
        face_indices = np.asarray(face_indices)
        if face_indices.ndim != 1 or face_indices.size == 0:
            raise ValueError("Invalid boundary patch face array.")
        if not np.issubdtype(face_indices.dtype, np.integer):
            raise ValueError("Face indices must be integers.")
        if np.any(face_indices < 0) or np.any(face_indices >= self.n_faces):
            raise ValueError("Face index out of range.")
        # Store independent, contiguous indices.
        face_indices = np.array(face_indices, dtype = np.intp, order = "C", copy = True)
        if np.unique(face_indices).size != face_indices.size:
            raise ValueError("Duplicate faces within boundary patch.")
        # Ensure all selected faces are boundary faces.
        if np.any(self.neighbour[face_indices] != -1):
            raise ValueError("Boundary patch contains internal faces.")
        # Prevent overlapping boundary patches.
        for patch_name, patch_faces in self._boundary_patches.items():
            if np.intersect1d(face_indices, patch_faces).size > 0:
                raise ValueError(f"Faces already assigned to boundary patch "f"'{patch_name}'.")
        # Protect validated patch connectivity.
        face_indices.setflags(write = False)
        self._boundary_patches[name] = face_indices
        return name

    def get_unassigned_boundary_faces(self):
        if not self._boundary_patches:
            return self.boundary_faces.copy()
        assigned_faces = np.concatenate(list(self._boundary_patches.values()))
        return np.setdiff1d(self.boundary_faces, assigned_faces, assume_unique = True)

    def remove_boundary_patch(self, name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Invalid boundary patch name.")
        name = name.strip()
        if name not in self._boundary_patches:
            raise ValueError(f"Boundary patch '{name}' does not exist.")
        del self._boundary_patches[name]

    def rename_boundary_patch(self, old_name, new_name):
        # Validate both patch names.
        if not isinstance(old_name, str) or not old_name.strip():
            raise ValueError("Invalid existing boundary patch name.")
        if not isinstance(new_name, str) or not new_name.strip():
            raise ValueError("Invalid new boundary patch name.")
        old_name = old_name.strip()
        new_name = new_name.strip()
        if old_name not in self._boundary_patches:
            raise ValueError(f"Boundary patch '{old_name}' does not exist.")
        if old_name == new_name:
            return new_name
        if new_name in self._boundary_patches:
            raise ValueError(f"Boundary patch '{new_name}' already exists.")
        # Rename without modifying face connectivity.
        self._boundary_patches[new_name] = (self._boundary_patches.pop(old_name))
        return new_name

    def validate_boundary_patches(self):
        unassigned_faces = self.get_unassigned_boundary_faces()
        if unassigned_faces.size > 0:
            raise ValueError(f"{unassigned_faces.size} boundary faces remain unassigned.")

    def get_invalid_quality_indices(self, metric, tolerance):
        validate_quality_threshold(tolerance)
        # Mandatory validation cannot be disabled.
        if tolerance is None or tolerance <= 0:
            raise ValueError(f"Invalid validation tolerance for {metric}.")
        configuration = mesh_quality_metrics[metric]
        values = getattr(self, configuration["attribute"])
        criterion = configuration["criterion"]
        failed_mask = get_quality_failure_mask(values, criterion, tolerance)
        return np.flatnonzero(failed_mask | ~np.isfinite(values))

    def compute_cell_quality(self):
        self.require_initialisation_stage()
        (self.cell_closure_errors, self.cell_compactness) = _mesh_backend.compute_cell_quality(self.cell_volumes, self.face_areas, self.face_area_vectors, self.owner, self.neighbour)

    def validate_cell_closure(self, tolerance = mesh_quality_thresholds["cell_closure"]):
        invalid_cells = self.get_invalid_quality_indices("cell_closure", tolerance)
        if invalid_cells.size > 0:
            raise ValueError(f"Cell closure validation failed for " f"{invalid_cells.size} cells.")

    def validate_face_planarity(self, tolerance = mesh_quality_thresholds["face_planarity"]):
        invalid_faces = self.get_invalid_quality_indices("face_planarity", tolerance)
        if invalid_faces.size > 0:
            raise ValueError(f"Face planarity validation failed for " f"{invalid_faces.size} faces.")

    def compute_face_shape_quality(self):
        self.require_initialisation_stage()
        (self.face_planarity_errors, self.face_convexity_errors) = _mesh_backend.compute_face_shape_quality(self.points, self.face_connectivity, self.face_offsets, self.face_areas, self.face_centres, self.face_normals)

    def validate_face_convexity(self, tolerance = mesh_quality_thresholds["face_convexity"]):
        invalid_faces = self.get_invalid_quality_indices("face_convexity", tolerance)
        if invalid_faces.size > 0:
            raise ValueError(f"Face convexity validation failed for " f"{invalid_faces.size} faces.")

    def compute_geometric_degeneracy(self, force = False):
        validate_force_flag(force)
        attributes = ("cell_degeneracy_ratios", "face_degeneracy_ratios")
        if not force and self.has_cached_arrays(*attributes):
            return
        (self.cell_degeneracy_ratios, self.face_degeneracy_ratios) = _mesh_backend.compute_geometric_degeneracy(self.points, self.cell_connectivity, self.cell_offsets, self.face_connectivity, self.face_offsets, self.cell_volumes, self.face_areas)
        self.protect_arrays(*attributes)

    def validate_geometric_degeneracy(self, tolerance = mesh_quality_thresholds["cell_degeneracy"]):
        self.compute_geometric_degeneracy()
        invalid_cells = self.get_invalid_quality_indices("cell_degeneracy", tolerance)
        invalid_faces = self.get_invalid_quality_indices("face_degeneracy", tolerance)
        if invalid_cells.size > 0 or invalid_faces.size > 0:
            raise ValueError(f"Geometric degeneracy detected in " f"{invalid_cells.size} cells and " f"{invalid_faces.size} faces.")

    def get_cell_edges(self, cell_index):
        faces = self.get_cell_faces(cell_index)
        if self.dimension == 2: # In 2D, cell faces are already edges
            return faces
        edges = set()
        for face in faces:
            for i in range(len(face)):
                edge = (face[i], face[(i + 1) % len(face)])
                edges.add(tuple(sorted(edge))) # Remove duplicate edges regardless of orientation
        return sorted(edges)

    def compute_cell_aspect_ratio(self, force = False):
        validate_force_flag(force)
        attributes = ("cell_aspect_ratios",)
        if not force and self.has_cached_arrays(*attributes):
            return
        self.cell_aspect_ratios = (_mesh_backend.compute_cell_aspect_ratio(self.points, self.face_connectivity, self.face_offsets, self.cell_face_connectivity, self.cell_face_offsets))
        self.protect_arrays(*attributes)

    def compute_face_quality(self, force = False):
        validate_force_flag(force)
        attributes = ("face_non_orthogonality_angles", "face_skewness")
        if not force and self.has_cached_arrays(*attributes):
            return
        (self.face_non_orthogonality_angles, self.face_skewness) = _mesh_backend.compute_face_quality(self.cell_centres, self.face_centres, self.face_normals, self.owner, self.neighbour)
        self.protect_arrays(*attributes)

    def compute_mesh_quality(self, force = False):
        validate_force_flag(force)
        # Compute or reuse cached quality metrics.
        self.compute_geometric_degeneracy(force = force)
        self.compute_cell_aspect_ratio(force = force)
        self.compute_face_quality(force = force)

    def assess_mesh_quality(self, thresholds = None):
        configured_thresholds = configure_mesh_quality_thresholds(thresholds)
        # Compute the remaining mesh quality metrics
        self.compute_mesh_quality()
        assessment = {"cell": {},"face": {}}
        # Store unique problematic entities across all quality metrics
        problematic_cells = np.zeros(self.n_cells, dtype = bool)
        problematic_faces = np.zeros(self.n_faces, dtype = bool)
        for metric, configuration in mesh_quality_metrics.items():
            attribute = configuration["attribute"]
            entity = configuration["entity"]
            criterion = configuration["criterion"]
            values = getattr(self, attribute)
            threshold = configured_thresholds[metric]
            # Validate metric array dimensions and entity count
            expected_count = self.n_cells if entity == "cell" else self.n_faces
            if values.shape != (expected_count,):
                raise ValueError(f"Invalid quality metric array: {metric}.")
            # Evaluate individual quality metrics
            if (metric == "face_skewness" and ("internal_face_skewness" in configured_thresholds or "boundary_face_skewness" in configured_thresholds)):
                result = evaluate_face_skewness(values, self.internal_faces, self.boundary_faces, configured_thresholds)
            else:
                result = evaluate_quality_metric(values, criterion, threshold)
            assessment[entity][metric] = result
            # Combine problematic indices without double counting
            indices = result["problematic_indices"]
            if entity == "cell":
                problematic_cells[indices] = True
            else:
                problematic_faces[indices] = True
        cell_indices = np.flatnonzero(problematic_cells)
        face_indices = np.flatnonzero(problematic_faces)
        # Generate the overall assessment summary
        assessment["summary"] = {
            "n_cells": self.n_cells,
            "n_faces": self.n_faces,
            "n_problematic_cells": cell_indices.size,
            "n_problematic_faces": face_indices.size,
            "problematic_cell_indices": cell_indices,
            "problematic_face_indices": face_indices,
            "cell_failure_ratio": cell_indices.size / self.n_cells,
            "face_failure_ratio": face_indices.size / self.n_faces,
            "passed": cell_indices.size == 0 and face_indices.size == 0
        }
        return assessment

def validate_force_flag(force):
    if not isinstance(force, (bool, np.bool_)):
        raise TypeError("force must be a boolean.")

def validate_quality_threshold(threshold):
    # None disables threshold comparison.
    if threshold is None:
        return
    if (isinstance(threshold, (bool, np.bool_)) or not isinstance(threshold, (int, float, np.integer, np.floating)) or not np.isfinite(threshold) or threshold < 0):
        raise ValueError("Invalid quality threshold.")

def get_quality_failure_mask(values, criterion, threshold = None):
    values = np.asarray(values, dtype = np.float64)
    if values.ndim != 1:
        raise ValueError("Quality metric values must be one-dimensional.")
    if criterion not in ("maximum", "minimum", "strict_minimum"):
        raise ValueError("Invalid quality evaluation criterion.")
    validate_quality_threshold(threshold)
    finite_mask = np.isfinite(values)
    failed_mask = np.zeros(values.size, dtype=bool)
    if threshold is not None:
        if criterion == "maximum":
            failed_mask = finite_mask & (values > threshold)
        elif criterion == "minimum":
            failed_mask = finite_mask & (values < threshold)
        elif criterion == "strict_minimum":
            failed_mask = finite_mask & (values <= threshold)
    return failed_mask

def configure_mesh_quality_thresholds(thresholds = None):
    configured_thresholds = mesh_quality_thresholds.copy()
    if thresholds is None:
        return configured_thresholds
    if not isinstance(thresholds, dict):
        raise TypeError("Mesh quality thresholds must be a dictionary.")
    regional_metrics = ("internal_face_skewness", "boundary_face_skewness")
    for metric, threshold in thresholds.items():
        if (metric not in mesh_quality_metrics and metric not in regional_metrics):
            raise ValueError(f"Unknown mesh quality metric: {metric}.")
        validate_quality_threshold(threshold)
        configured_thresholds[metric] = threshold
    return configured_thresholds

def evaluate_quality_metric(values, criterion, threshold = None):
    values = np.asarray(values, dtype = np.float64)
    # Evaluate threshold failures.
    failed_mask = get_quality_failure_mask(values, criterion, threshold)
    # Separate finite and non-finite values.
    finite_mask = np.isfinite(values)
    finite_values = values[finite_mask]
    non_finite_indices = np.flatnonzero(~finite_mask)
    # Calculate statistics using finite values only.
    statistics = {
        "count": values.size,
        "finite_count": finite_values.size,
        "minimum": None,
        "maximum": None,
        "mean": None,
        "standard_deviation": None,
        "percentile_5": None,
        "median": None,
        "percentile_95": None
    }
    if finite_values.size > 0:
        percentiles = np.percentile(finite_values, [5, 50, 95])
        statistics.update({
            "minimum": float(np.min(finite_values)),
            "maximum": float(np.max(finite_values)),
            "mean": float(np.mean(finite_values)),
            "standard_deviation": float(np.std(finite_values)),
            "percentile_5": float(percentiles[0]),
            "median": float(percentiles[1]),
            "percentile_95": float(percentiles[2])
        })
    failed_indices = np.flatnonzero(failed_mask)
    problematic_indices = np.flatnonzero(failed_mask | ~finite_mask)
    failure_ratio = (problematic_indices.size / values.size if values.size > 0 else None)
    return {
        "statistics": statistics,
        "criterion": criterion,
        "threshold": threshold,
        "failed_indices": failed_indices,
        "non_finite_indices": non_finite_indices,
        "problematic_indices": problematic_indices,
        "failure_ratio": failure_ratio
    }

def evaluate_face_skewness(values, internal_faces, boundary_faces, thresholds):
    # Preserve global skewness statistics.
    result = evaluate_quality_metric(values, "maximum", None)
    default_threshold = thresholds["face_skewness"]
    regions = {"internal": internal_faces, "boundary": boundary_faces}
    regional_results = {}
    regional_thresholds = {}
    index_fields = ("failed_indices", "non_finite_indices", "problematic_indices")
    for region, face_indices in regions.items():
        threshold = thresholds.get(f"{region}_face_skewness", default_threshold)
        regional_thresholds[region] = threshold
        assessment = evaluate_quality_metric(values[face_indices], "maximum", threshold)
        for key in index_fields: # Convert local indices to global face indices.
            assessment[key] = face_indices[assessment[key]]
        regional_results[region] = assessment
    for key in index_fields: # Combine global face indices.
        result[key] = np.union1d(regional_results["internal"][key], regional_results["boundary"][key])
    result["failure_ratio"] = (result["problematic_indices"].size / values.size if values.size > 0 else None)
    # A common threshold exists only when both are equal.
    internal_threshold = regional_thresholds["internal"]
    boundary_threshold = regional_thresholds["boundary"]
    result["threshold"] = (internal_threshold if internal_threshold == boundary_threshold else None)
    result["thresholds_by_region"] = regional_thresholds
    result["regions"] = regional_results
    return result

# CSR-style Connectivity ; CSR: Compressed Sparse Row
# for different length of connectivity combine into two arrays
def flatten_connectivity(entities):
    counts = np.fromiter((len(entity) for entity in entities), dtype = np.intp, count = len(entities)) # create 1D array
    offsets = np.empty(len(entities) + 1, dtype = np.intp) # index to determine the cell
    offsets[0] = 0
    np.cumsum(counts, out = offsets[1:])
    connectivity = np.empty(offsets[-1], dtype = np.intp)
    for index, entity in enumerate(entities):
        connectivity[offsets[index] : offsets[index + 1]] = entity
    return connectivity, offsets
