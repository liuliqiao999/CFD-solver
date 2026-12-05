import numpy as np
import math #No factorial calculations in numpy
from . import _mesh_backend

mesh_quality_metrics = {
    "cell_closure": {"attribute": "cell_closure_errors", "entity": "cell", "criterion": "maximum"},
    "face_planarity": {"attribute": "face_planarity_errors", "entity": "face", "criterion": "maximum"},
    "face_convexity": {"attribute": "face_convexity_errors", "entity": "face", "criterion": "maximum" },
    "cell_degeneracy": {"attribute": "cell_degeneracy_ratios", "entity": "cell", "criterion": "minimum"},
    "face_degeneracy": {"attribute": "face_degeneracy_ratios", "entity": "face", "criterion": "minimum"},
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
cell_vertex_counts = {
    "triangle": 3,
    "quadrilateral": 4,
    "polygon": None,
    "tetrahedron": 4,
    "hexahedron": 8,
    "prism": 6,
    "pyramid": 5,
    "polyhedron": None
} # None means varying, it can be any int
mesh_sources = ("generated", "imported")
mesh_motions = ("static", "dynamic")
mesh_refinements = ("fixed", "adaptive")
cell_face_connectivity = {
    "tetrahedron": ((0, 2, 1), (0, 1, 3),(1, 2, 3), (2, 0, 3)),
    "hexahedron": ((0, 3, 2, 1),(4, 5, 6, 7),(0, 1, 5, 4),(1, 2, 6, 5), (2, 3, 7, 6),(3, 0, 4, 7)),
    "prism": ((0, 2, 1),(3, 4, 5), (0, 1, 4, 3),(1, 2, 5, 4), (2, 0, 3, 5)),
    "pyramid": ((0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4))
}# Local Point Index


########## /////----------Configuration Validation----------///// ##########
def validate_mesh_configuration(dimension, topology, spacing, geometry, cell_type, source = "generated", motion = "static", refinement = "fixed" ):
    if (not isinstance(dimension, (int, np.integer)) or dimension not in mesh_dimensions):
        raise ValueError("Invalid mesh dimension.")
    if topology not in mesh_topologies:
        raise ValueError("Invalid mesh topology.")
    if spacing not in mesh_spacings:
        raise ValueError("Invalid mesh spacing.")
    if geometry not in mesh_geometries:
        raise ValueError("Invalid mesh geometry.")
    if cell_type not in cell_types[dimension]:
        raise ValueError("Invalid cell type for the selected dimension.")
    if source not in mesh_sources:
        raise ValueError("Invalid mesh source.")
    if motion not in mesh_motions:
        raise ValueError("Invalid mesh motion.")
    if refinement not in mesh_refinements:
        raise ValueError("Invalid mesh refinement.")


########## /////----------Mesh Data Structure----------///// ##########
class Mesh:
    def __init__(self, dimension, points, cells, cell_types, topology, spacing, geometry, source = "generated", motion = "static", refinement = "fixed"):
        self.dimension = dimension
        self.points = np.asarray(points, dtype = float)
        self.cells = [np.asarray(cell) for cell in cells]
        self.cell_types = list(cell_types)
        self.topology = topology
        self.spacing = spacing
        self.geometry = geometry
        self.source = source
        self.motion = motion
        self.refinement = refinement

        self.n_points = self.points.shape[0] if self.points.ndim > 0 else 0
        self.n_cells = len(self.cells)
        self.boundary_patches = {}        # Initialise boundary patch storage

        # Validate mesh configuration for each unique cell type
        for cell_type in set(self.cell_types):
            validate_mesh_configuration(self.dimension, self.topology, self.spacing, self.geometry, cell_type, self.source, self.motion, self.refinement)

        # Validate mesh data
        self.validate_points()
        self.validate_cells()

        self.build_face_connectivity()
        self.compute_cell_geometry()
        self.compute_face_geometry()
        self.identify_boundary_faces()
        self.compute_cell_quality()
        self.validate_cell_closure()
        self.compute_face_shape_quality()
        self.validate_face_planarity()
        self.validate_face_convexity()


    def validate_points(self):
        if self.points.ndim != 2:
            raise ValueError("Points must be a two-dimensional array.")
        if self.points.shape[1] != self.dimension:
            raise ValueError("Point dimension mismatch.")
        if self.n_points == 0:
            raise ValueError("Mesh contains no points.")
        if not np.all(np.isfinite(self.points)):
            raise ValueError("Point coordinates must be finite.")

    def validate_cells(self):    # Cell Connectivity Validation
        if self.n_cells == 0:
            raise ValueError("Mesh contains no cells.")
        if len(self.cell_types) != self.n_cells:
            raise ValueError("Cell type count mismatch.")
        for cell, cell_type in zip(self.cells, self.cell_types):
            if cell_type not in cell_types[self.dimension]:
                raise ValueError("Invalid cell type.")
            if cell.ndim != 1:
                raise ValueError("Invalid cell connectivity.")
            if not np.issubdtype(cell.dtype, np.integer):
                raise ValueError("Point indices must be integers.")
            if np.any(cell < 0) or np.any(cell >= self.n_points):
                raise ValueError("Point index out of range.")
            if len(np.unique(cell)) != len(cell):
                raise ValueError("Duplicate point indices in cell.")
            expected = cell_vertex_counts[cell_type]
            if expected is not None:
                if len(cell) != expected:
                    raise ValueError("Invalid vertex count.")
            elif len(cell) < self.dimension + 1:
                raise ValueError("Insufficient cell vertices.")

    def get_cell_faces(self, cell_index):
        if not 0 <= cell_index < self.n_cells:
            raise IndexError("Cell index out of range.")
        cell = self.cells[cell_index]
        cell_type = self.cell_types[cell_index]
        # Return cell-local face ordering, not global face ordering
        # Local faces must follow the outward orientation convention
        if self.dimension == 2:
            return [(cell[i], cell[(i + 1) % len(cell)]) for i in range(len(cell))]
        if cell_type not in cell_face_connectivity:
            raise NotImplementedError(f"Face connectivity not implemented for {cell_type}.")
        return [tuple(cell[i] for i in face)for face in cell_face_connectivity[cell_type]]

    def build_face_connectivity(self):
        self.faces = []
        self.owner = []
        self.neighbour = []
        self.cell_faces = []
        face_map = {}
        for cell_index in range(self.n_cells):
            local_faces = self.get_cell_faces(cell_index)
            face_indices = []
            for face in local_faces:
                # Identify identical faces regardless of orientation
                key = tuple(sorted(face))# （1,2)(2,1) same face
                if key not in face_map:
                    # Register a new global face
                    face_index = len(self.faces)
                    face_map[key] = face_index
                    # Global face ordering follows the owner's local orientation
                    self.faces.append(face)
                    self.owner.append(cell_index)
                    self.neighbour.append(-1)
                else:
                    face_index = face_map[key]
                    # Prevent a cell from sharing a face with itself
                    if self.owner[face_index] == cell_index:
                        raise ValueError("Duplicate face within the same cell.")
                    # Prevent non-manifold face connectivity
                    if self.neighbour[face_index] != -1:
                        raise ValueError("Face shared by more than two cells.")
                    owner_face = self.faces[face_index]
                    reversed_face = owner_face[::-1]
                    # Validate opposite face orientations
                    if self.dimension == 2:
                        orientation_valid = face == reversed_face
                    else:
                        # Allow cyclic permutations of the reversed face
                        orientation_valid = any(face == reversed_face[i:] + reversed_face[:i]for i in range(len(reversed_face)))
                    if not orientation_valid:
                        raise ValueError(f"Inconsistent orientation in face {face_index}.")
                    # Assign the second cell as the neighbour
                    self.neighbour[face_index] = cell_index
                face_indices.append(face_index)
            self.cell_faces.append(face_indices)
        self.owner = np.asarray(self.owner, dtype = np.intp)
        self.neighbour = np.asarray(self.neighbour, dtype = np.intp)
        self.n_faces = len(self.faces)

    def decompose_cell(self, cell_index):
        faces = self.get_cell_faces(cell_index)
        vertices = self.points[self.cells[cell_index]]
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
        # Preallocate memory for cell volumes and centre coordinates
        self.cell_volumes = np.empty(self.n_cells)
        self.cell_centres = np.empty((self.n_cells, self.dimension))
        for cell_index in range(self.n_cells):
            simplices = self.decompose_cell(cell_index)
            # Initialise accumulators
            volume = 0.0
            weighted_centre = np.zeros(self.dimension)
            for simplex in simplices:
                simplex_volume, simplex_centre = simplex_geometry(simplex)
                # Signed simplex contributions must produce a positive cell measure
                volume += simplex_volume # Accumulate signed volume
                weighted_centre += simplex_volume * simplex_centre # Accumulate the first moment of volume
            if not np.isfinite(volume) or volume <= 0: # Validate total cell volume before division
                raise ValueError(f"Invalid volume in cell {cell_index}.")
            # Store cell volume and volume-weighted centroid
            centre = weighted_centre / volume
            # Validate the geometric centroid before storing it
            if not np.all(np.isfinite(centre)):
                raise ValueError(f"Invalid centre in cell {cell_index}.")
            self.cell_volumes[cell_index] = volume
            self.cell_centres[cell_index] = centre

    def decompose_face(self, face_index):
        if not 0 <= face_index < self.n_faces:
            raise IndexError("Face index out of range.")
        # Preserve global face ordering and owner orientation
        # The neighbour uses the opposite orientation
        vertices = self.points[list(self.faces[face_index])]
        # A 2D face is already a line simplex
        if self.dimension == 2:
            return [vertices]
        # Decompose a 3D polygonal face into oriented triangles
        simplices = []
        for i in range(1, len(vertices) - 1):        # Fan triangulation assumes a planar, convex face
            simplices.append(vertices[[0, i, i + 1]])
        return simplices

    def compute_face_geometry(self):
        # Preallocate memory for face geometry
        self.face_areas = np.empty(self.n_faces)
        self.face_centres = np.empty((self.n_faces, self.dimension))
        self.face_area_vectors = np.empty((self.n_faces, self.dimension))
        self.face_normals = np.empty((self.n_faces, self.dimension))
        for face_index in range(self.n_faces):
            simplices = self.decompose_face(face_index)
            # Initialise accumulators
            area = 0.0
            weighted_centre = np.zeros(self.dimension)
            area_vector = np.zeros(self.dimension)
            for simplex in simplices:
                simplex_area, simplex_centre = simplex_geometry(simplex)
                # Accumulate scalar area and first moment of area
                area += simplex_area
                weighted_centre += simplex_area * simplex_centre
                area_vector += simplex_area_vector(simplex) # Accumulate oriented area vectors
            if not np.isfinite(area) or area <= 0: # Validate scalar area
                raise ValueError(f"Invalid area in face {face_index}.")
            # Validate the resultant area vector
            magnitude = np.linalg.norm(area_vector)
            if not np.isfinite(magnitude) or magnitude <= 0:
                raise ValueError(f"Invalid area vector in face {face_index}.")
            # Store face geometry, Face measure: edge length in 2D and surface area in 3D
            centre = weighted_centre / area
            # Validate the geometric centroid before storing it
            if not np.all(np.isfinite(centre)):
                raise ValueError(f"Invalid centre in face {face_index}.")
            self.face_areas[face_index] = area
            self.face_centres[face_index] = centre
            self.face_area_vectors[face_index] = area_vector
            self.face_normals[face_index] = area_vector / magnitude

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
        self.internal_faces = np.flatnonzero(self.neighbour >= 0) # Internal faces are shared by two cells
        self.boundary_faces = np.flatnonzero(self.neighbour == -1) # Boundary faces belong to only one cell
        self.n_internal_faces = len(self.internal_faces)
        self.n_boundary_faces = len(self.boundary_faces)

    def add_boundary_patch(self, face_indices, name = None):
        # Generate a unique default patch name, if user did not assign a patch name
        if name is None:
            index = 0
            while f"patch_{index}" in self.boundary_patches:
                index += 1
            name = f"patch_{index}"
        if not isinstance(name, str) or not name.strip(): # Validate patch name
            raise ValueError("Invalid boundary patch name.")
        name = name.strip()
        if name in self.boundary_patches:
            raise ValueError(f"Boundary patch '{name}' already exists.")
        # Validate face indices
        face_indices = np.asarray(face_indices)
        if face_indices.ndim != 1 or len(face_indices) == 0:
            raise ValueError("Invalid boundary patch face array.")
        if not np.issubdtype(face_indices.dtype, np.integer):
            raise ValueError("Face indices must be integers.")
        if np.any(face_indices < 0) or np.any(face_indices >= self.n_faces):
            raise ValueError("Face index out of range.")
        if len(np.unique(face_indices)) != len(face_indices):
            raise ValueError("Duplicate faces within boundary patch.")
        if np.any(self.neighbour[face_indices] != -1): # Ensure all selected faces are boundary faces
            raise ValueError("Boundary patch contains internal faces.")
        for patch_name, patch_faces in self.boundary_patches.items(): # Prevent overlapping boundary patches
            if np.intersect1d(face_indices, patch_faces).size > 0:
                raise ValueError(f"Faces already assigned to boundary patch '{patch_name}'.")
        self.boundary_patches[name] = face_indices.copy() # Register the boundary patch
        return name

    def get_unassigned_boundary_faces(self):
        if not self.boundary_patches:
            return self.boundary_faces.copy()
        assigned_faces = np.concatenate(list(self.boundary_patches.values())) # Collect all assigned boundary faces
        return np.setdiff1d(self.boundary_faces, assigned_faces) # Identify boundary faces without patch assignment

    def remove_boundary_patch(self, name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Invalid boundary patch name.")
        name = name.strip()
        if name not in self.boundary_patches:
            raise ValueError(f"Boundary patch '{name}' does not exist.")
        del self.boundary_patches[name]

    def rename_boundary_patch(self, old_name, new_name):
        # Validate both patch names
        if not isinstance(old_name, str) or not old_name.strip():
            raise ValueError("Invalid existing boundary patch name.")
        if not isinstance(new_name, str) or not new_name.strip():
            raise ValueError("Invalid new boundary patch name.")
        old_name = old_name.strip()
        new_name = new_name.strip()
        if old_name not in self.boundary_patches:
            raise ValueError(f"Boundary patch '{old_name}' does not exist.")
        if old_name == new_name:
            return new_name
        if new_name in self.boundary_patches:
            raise ValueError(f"Boundary patch '{new_name}' already exists.")
        self.boundary_patches[new_name] = self.boundary_patches.pop(old_name) # Rename the patch without modifying its face assignment
        return new_name

    def validate_boundary_patches(self):
        unassigned_faces = self.get_unassigned_boundary_faces()
        if unassigned_faces.size > 0:
            raise ValueError(f"{unassigned_faces.size} boundary faces remain unassigned.")

    def compute_cell_quality(self):
        (self.cell_closure_errors, self.cell_compactness) = _mesh_backend.compute_cell_quality(self.cell_volumes, self.face_areas, self.face_area_vectors, self.owner, self.neighbour)

    def validate_cell_closure(self, tolerance = 1e-10):
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Invalid cell closure tolerance.")
        invalid_cells = np.flatnonzero(~np.isfinite(self.cell_closure_errors) | (self.cell_closure_errors > tolerance))
        if invalid_cells.size > 0:
            raise ValueError(f"Cell closure validation failed for {invalid_cells.size} cells.")

    def validate_face_planarity(self, tolerance = 1e-10):
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Invalid face planarity tolerance.")
        invalid_faces = np.flatnonzero(~np.isfinite(self.face_planarity_errors)| (self.face_planarity_errors > tolerance))
        if invalid_faces.size > 0:
            raise ValueError(f"Face planarity validation failed for {invalid_faces.size} faces.")

    def compute_face_shape_quality(self):
        self.face_planarity_errors = np.zeros(self.n_faces)
        self.face_convexity_errors = np.zeros(self.n_faces)
        # Faces in 2D are line segments and are inherently
        # planar and convex
        if self.dimension == 2:
            return
        for face_index in range(self.n_faces):
            vertices = self.points[list(self.faces[face_index])]
            # Non-degenerate triangular faces are inherently
            # planar and convex
            if len(vertices) == 3:
                continue
            centre = self.face_centres[face_index]
            normal = self.face_normals[face_index]
            # Face planarity
            distances = np.abs((vertices - centre) @ normal)
            # Normalise by the characteristic face length to obtain a dimensionless, scale-independent planarity error
            characteristic_length = np.sqrt(self.face_areas[face_index])
            self.face_planarity_errors[face_index] = (np.max(distances) / characteristic_length)
            # Face convexity
            edges = np.roll(vertices, -1, axis = 0) - vertices
            next_edges = np.roll(edges, -1, axis = 0)
            edge_lengths = np.linalg.norm(edges, axis = 1)
            next_edge_lengths = np.roll(edge_lengths, -1)
            if (not np.all(np.isfinite(edge_lengths)) or np.any(edge_lengths <= 0)):
                raise ValueError(f"Invalid edge length in face {face_index}.")
            cross_products = np.cross(edges, next_edges)
            # Normalise by the product of adjacent edge lengths to obtain dimensionless, scale-independent turning measures
            turning_measures = ((cross_products @ normal) / (edge_lengths * next_edge_lengths))
            # Prevent non-finite values from being masked by the convexity error calculation
            if not np.all(np.isfinite(turning_measures)):
                raise ValueError(f"Invalid turning measure in face {face_index}.")    
            # Negative turning measures indicate concavity
            self.face_convexity_errors[face_index] = max(0.0, -np.min(turning_measures))

    def validate_face_convexity(self, tolerance = 1e-10):
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Invalid face convexity tolerance.")
        invalid_faces = np.flatnonzero(~np.isfinite(self.face_convexity_errors) | (self.face_convexity_errors > tolerance))
        if invalid_faces.size > 0:
            raise ValueError(f"Face convexity validation failed for {invalid_faces.size} faces.")

    def compute_geometric_degeneracy(self):
        self.cell_degeneracy_ratios = np.empty(self.n_cells)
        self.face_degeneracy_ratios = np.empty(self.n_faces)
        for cell_index in range(self.n_cells):
            vertices = self.points[self.cells[cell_index]]
            characteristic_length = compute_characteristic_length(vertices)
            # Normalise cell measure by the characteristic length ; raised to the spatial dimension
            self.cell_degeneracy_ratios[cell_index] = (self.cell_volumes[cell_index] / characteristic_length ** self.dimension)
        for face_index in range(self.n_faces):
            vertices = self.points[list(self.faces[face_index])]
            characteristic_length = compute_characteristic_length(vertices)
            # Normalise face measure by its intrinsic dimension to obtain a dimensionless, scale-independent ratio
            self.face_degeneracy_ratios[face_index] = (self.face_areas[face_index] / characteristic_length ** (self.dimension - 1))

    def validate_geometric_degeneracy(self, tolerance = 1e-12):
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError("Invalid geometric degeneracy tolerance.")
        invalid_cells = np.flatnonzero(~np.isfinite(self.cell_degeneracy_ratios) | (self.cell_degeneracy_ratios <= tolerance))
        invalid_faces = np.flatnonzero(~np.isfinite(self.face_degeneracy_ratios) |(self.face_degeneracy_ratios <= tolerance))
        if invalid_cells.size > 0 or invalid_faces.size > 0:
            raise ValueError(f"Geometric degeneracy detected in {invalid_cells.size} cells and {invalid_faces.size} faces.")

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

    def compute_cell_aspect_ratio(self):
        self.cell_aspect_ratios = np.empty(self.n_cells)
        for cell_index in range(self.n_cells):
            edges = np.asarray(self.get_cell_edges(cell_index))
            edge_vectors = (self.points[edges[:, 1]] - self.points[edges[:, 0]]) # Calculate the lengths of all cell edges
            edge_lengths = np.linalg.norm(edge_vectors, axis = 1)
            min_length = np.min(edge_lengths)
            max_length = np.max(edge_lengths)
            if not np.all(np.isfinite(edge_lengths)) or min_length <= 0:  # A zero-length edge represents geometric degeneracy
                raise ValueError(f"Invalid edge length in cell {cell_index}.")
            self.cell_aspect_ratios[cell_index] = max_length / min_length # Calculate the dimensionless edge-based aspect ratio

    def compute_face_quality(self):
        (self.face_non_orthogonality_angles, self.face_skewness) = _mesh_backend.compute_face_quality(self.cell_centres, self.face_centres, self.face_normals, self.owner, self.neighbour)

    def compute_mesh_quality(self):
        # Compute quality metrics not evaluated during mesh initialisation
        self.compute_geometric_degeneracy()
        self.compute_cell_aspect_ratio()
        self.compute_face_quality()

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

def simplex_geometry(vertices):
    vertices = np.asarray(vertices, dtype = float)
    if vertices.ndim != 2:
        raise ValueError("Invalid simplex vertex array.")
    if not np.all(np.isfinite(vertices)):
        raise ValueError("Simplex coordinates must be finite.")
    dimension = vertices.shape[1]
    simplex_dimension = vertices.shape[0] - 1
    # Validate intrinsic and embedding dimensions
    if not 1 <= simplex_dimension <= dimension:
        raise ValueError("Invalid simplex dimension.")
    # Construct the simplex edge matrix
    matrix = (vertices[1:] - vertices[0]).T
    if simplex_dimension == dimension:
        determinant = np.linalg.det(matrix) # Full-dimensional simplex: preserve signed measure
    else:
        # Embedded simplex: calculate unsigned measure using SVD
        singular_values = np.linalg.svd(matrix, compute_uv = False)
        determinant = np.prod(singular_values)
    measure = determinant / math.factorial(simplex_dimension)
    if not np.isfinite(measure):
        raise ValueError("Invalid simplex measure.")
    # Calculate the geometric centroid
    centre = np.mean(vertices, axis = 0)
    return [measure, centre]
    
def simplex_area_vector(vertices):
    vertices = np.asarray(vertices, dtype = float)
    # Face simplices are line segments in 2D and triangles in 3D
    if vertices.ndim != 2:
        raise ValueError("Invalid simplex vertex array.")
    dimension = vertices.shape[1]
    if vertices.shape[0] != dimension:
        raise ValueError("Invalid face simplex vertex count.")
    if dimension == 2:
        # Rotate the edge vector clockwise by 90 degrees
        edge = vertices[1] - vertices[0]
        return np.array([edge[1], -edge[0]])
    elif dimension == 3:
        # Calculate the oriented triangular area vector
        a = vertices[1] - vertices[0]
        b = vertices[2] - vertices[0]
        return 0.5 * np.cross(a, b)
    else:
        raise ValueError("Invalid spatial dimension.")


def compute_characteristic_length(vertices):
    vertices = np.asarray(vertices, dtype = float)
    if not np.all(np.isfinite(vertices)):
        raise ValueError("Vertex coordinates must be finite.")
    # Calculate pairwise displacement vectors between vertices
    displacements = vertices[:, None, :] - vertices[None, :, :]
    # Use the maximum vertex separation as the characteristic length
    distances = np.linalg.norm(displacements, axis = -1)
    characteristic_length = np.max(distances)
    # Prevent division by zero and non-finite normalisation factors
    if (not np.isfinite(characteristic_length) or characteristic_length <= 0):
        raise ValueError("Invalid characteristic length.")
    return characteristic_length

def configure_mesh_quality_thresholds(thresholds = None):
    configured_thresholds = mesh_quality_thresholds.copy() # Preserve the default configuration
    if thresholds is None:
        return configured_thresholds
    if not isinstance(thresholds, dict):
        raise TypeError("Mesh quality thresholds must be a dictionary.")
    for metric, threshold in thresholds.items():
        if metric not in mesh_quality_metrics:
            raise ValueError(f"Unknown mesh quality metric: {metric}.")
        # None disables threshold comparison for the selected metric
        if threshold is not None:
            if (isinstance(threshold, (bool, np.bool_)) or (not isinstance(threshold, (int, float, np.integer, np.floating))) or (not np.isfinite(threshold)) or threshold < 0 ):
                raise ValueError(f"Invalid threshold for {metric}.")
        configured_thresholds[metric] = threshold
    return configured_thresholds

def evaluate_quality_metric(values, criterion, threshold = None):
    values = np.asarray(values, dtype = float)
    if values.ndim != 1:
        raise ValueError("Quality metric values must be one-dimensional.")
    if criterion not in ("maximum", "minimum"):
        raise ValueError("Invalid quality evaluation criterion.")
    # Separate finite and non-finite metric values
    finite_mask = np.isfinite(values)
    finite_values = values[finite_mask]
    non_finite_indices = np.flatnonzero(~finite_mask)
    # Calculate statistics using finite values only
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
    # Evaluate finite values against the selected threshold
    failed_mask = np.zeros(values.size, dtype = bool)
    if threshold is not None:
        if criterion == "maximum":
            failed_mask = finite_mask & (values > threshold)
        else:
            failed_mask = finite_mask & (values < threshold)
    failed_indices = np.flatnonzero(failed_mask)
    # Include non-finite values in the overall problematic indices
    problematic_indices = np.flatnonzero(failed_mask | ~finite_mask)
    # Normalise the problematic count by the total number of entities to obtain a mesh-size-independent failure ratio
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


