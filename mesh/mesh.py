import numpy as np
import math #No factorial calculations in numpy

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
    if dimension not in mesh_dimensions:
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

        self.n_points = len(self.points)
        self.n_cells = len(self.cells)

        # Validate mesh configuration for each unique cell type
        for cell_type in set(self.cell_types):
            validate_mesh_configuration(self.dimension, self.topology, self.spacing, self.geometry, cell_type, self.source, self.motion, self.refinement)

        # Validate mesh data
        self.validate_points()
        self.validate_cells()

        self.build_face_connectivity() # Construct mesh connectivity
        self.compute_cell_geometry()# Calculate cell volumes and geometric centroids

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
        self.owner = np.asarray(self.owner, dtype = int)
        self.neighbour = np.asarray(self.neighbour, dtype = int)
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
                volume += simplex_volume # Accumulate signed volume
                weighted_centre += simplex_volume * simplex_centre # Accumulate the first moment of volume
            if not np.isfinite(volume) or volume <= 0: # Validate total cell volume before division
                raise ValueError(f"Invalid volume in cell {cell_index}.")
            # Store cell volume and volume-weighted centroid
            self.cell_volumes[cell_index] = volume
            self.cell_centres[cell_index] = weighted_centre / volume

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
        for i in range(1, len(vertices) - 1):
            simplices.append(vertices[[0, i, i + 1]])
        return simplices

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
    



