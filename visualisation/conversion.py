import numpy as np
import pyvista as pv

########## /////----------Coordinate Conversion----------///// ##########
def convert_points(points):
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] not in (2, 3):
        raise ValueError("Invalid point coordinate shape.")
    if np.iscomplexobj(points):
        raise ValueError("Point coordinates must be real.")
    points = np.array(points, dtype = np.float64, order = "C", copy = True)
    if not np.all(np.isfinite(points)):
        raise ValueError("Point coordinates must be finite.")
    # Embed 2D coordinates in the xy-plane.
    if points.shape[1] == 2:
        points = np.column_stack((points, np.zeros(points.shape[0], dtype = np.float64)))
    return points

########## /////----------Connectivity Conversion----------///// ##########
def convert_connectivity(connectivity, offsets):
    connectivity = np.asarray(connectivity)
    offsets = np.asarray(offsets)
    if connectivity.ndim != 1 or offsets.ndim != 1:
        raise ValueError("Invalid CSR connectivity dimensions.")
    if (not np.issubdtype(connectivity.dtype, np.integer) or not np.issubdtype(offsets.dtype, np.integer)):
        raise ValueError("Connectivity and offsets must be integers.")
    if offsets.size < 2:
        raise ValueError("Empty connectivity.")
    if offsets[0] != 0 or offsets[-1] != connectivity.size:
        raise ValueError("Invalid connectivity offsets.")
    if np.any(offsets[1:] <= offsets[:-1]):
        raise ValueError("Connectivity offsets must be increasing.")
    if np.any(connectivity < 0):
        raise ValueError("Negative point index.")
    counts = np.diff(offsets)
    n_entities = counts.size
    # Positions of entity-size entries in VTK connectivity.
    positions = offsets[:-1] + np.arange(n_entities, dtype = np.int64)
    vtk_connectivity = np.empty(connectivity.size + n_entities, dtype = np.int64)
    mask = np.ones(vtk_connectivity.size, dtype = bool)
    mask[positions] = False
    vtk_connectivity[positions] = counts
    vtk_connectivity[mask] = connectivity
    return vtk_connectivity

########## /////----------Cell Type Conversion----------///// ##########
def convert_cell_types(cell_types):
    vtk_cell_types = {
        "triangle": pv.CellType.TRIANGLE,
        "quadrilateral": pv.CellType.QUAD,
        "polygon": pv.CellType.POLYGON,
        "tetrahedron": pv.CellType.TETRA,
        "hexahedron": pv.CellType.HEXAHEDRON,
        "prism": pv.CellType.WEDGE,
        "pyramid": pv.CellType.PYRAMID
    }
    for cell_type in set(cell_types):
        if cell_type not in vtk_cell_types:
            raise ValueError(f"Unsupported VTK cell type: {cell_type}.")
    return np.fromiter((vtk_cell_types[cell_type] for cell_type in cell_types), dtype = np.uint8, count = len(cell_types))

def convert_face_types(dimension, face_offsets):
    face_offsets = np.asarray(face_offsets)
    counts = np.diff(face_offsets)
    if dimension == 2:
        if np.any(counts != 2):
            raise ValueError("Invalid 2D face connectivity.")
        return np.full(counts.size, pv.CellType.LINE, dtype = np.uint8)
    elif dimension == 3:
        if np.any(counts < 3):
            raise ValueError("Invalid 3D face connectivity.")
        face_types = np.full(counts.size, pv.CellType.POLYGON, dtype = np.uint8)
        face_types[counts == 3] = pv.CellType.TRIANGLE
        face_types[counts == 4] = pv.CellType.QUAD
        return face_types
    else:
        raise ValueError("Unsupported mesh dimension.")

########## /////----------Dataset Construction----------///// ##########
def create_grid(points, connectivity, offsets, vtk_cell_types):
    points = convert_points(points)
    vtk_connectivity = convert_connectivity(connectivity, offsets)
    vtk_cell_types = np.asarray(vtk_cell_types, dtype = np.uint8)
    n_entities = len(offsets) - 1
    if vtk_cell_types.shape != (n_entities,):
        raise ValueError("Cell type count mismatch.")
    if np.any(np.asarray(connectivity) >= points.shape[0]):
        raise ValueError("Point index out of range.")
    grid = pv.UnstructuredGrid(vtk_connectivity, vtk_cell_types, points)
    # Preserve original solver point numbering.
    grid.point_data["solver_point_id"] = np.arange(points.shape[0], dtype = np.int64)
    return grid

def create_cell_dataset(mesh):
    vtk_cell_types = convert_cell_types(mesh.cell_types)
    grid = create_grid(mesh.points, mesh.cell_connectivity, mesh.cell_offsets, vtk_cell_types)
    # Preserve original solver cell numbering.
    grid.cell_data["solver_cell_id"] = np.arange(mesh.n_cells, dtype = np.int64)
    grid.field_data["mesh_dimension"] = np.array([mesh.dimension], dtype = np.int32)
    return grid

def create_face_dataset(mesh):
    vtk_face_types = convert_face_types(mesh.dimension, mesh.face_offsets)
    grid = create_grid(mesh.points, mesh.face_connectivity, mesh.face_offsets, vtk_face_types)
    # Preserve original solver face numbering.
    grid.cell_data["solver_face_id"] = np.arange(mesh.n_faces, dtype = np.int64)
    # Preserve face ownership information.
    grid.cell_data["owner"] = mesh.owner.copy()
    grid.cell_data["neighbour"] = mesh.neighbour.copy()
    # Identify boundary faces.
    grid.cell_data["is_boundary"] = (mesh.neighbour == -1).astype(np.uint8)
    grid.field_data["mesh_dimension"] = np.array([mesh.dimension], dtype = np.int32)
    return grid


########## /////----------Dataset Extraction----------///// ##########
def extract_boundary_dataset(mesh):
    grid = create_face_dataset(mesh)
    return grid.extract_cells(mesh.boundary_faces)

def extract_boundary_patch_dataset(mesh, patch_name):
    if patch_name not in mesh.boundary_patches:
        raise ValueError(f"Unknown boundary patch: {patch_name}.")
    grid = create_face_dataset(mesh)
    return grid.extract_cells(mesh.boundary_patches[patch_name])
