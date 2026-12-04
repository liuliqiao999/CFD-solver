import numpy as np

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

        self.validate_points()
        self.validate_cells()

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


