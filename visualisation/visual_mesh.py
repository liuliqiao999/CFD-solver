import numpy as np
import pyvista as pv

from .conversion import (convert_points, create_cell_dataset, create_face_dataset)

########## /////----------Camera Configuration----------///// ##########
def configure_mesh_camera(plotter, dimension):
    if dimension == 2:
        plotter.view_xy()
        plotter.enable_parallel_projection()
        plotter.enable_2d_style()
    elif dimension == 3:
        plotter.view_isometric()
        plotter.enable_trackball_style()
    else:
        raise ValueError("Unsupported mesh dimension.")
    plotter.reset_camera()

########## /////----------Visualisation Utilities----------///// ##########
def create_mesh_plotter(title, window_size = (1200, 900)):
    plotter = pv.Plotter(window_size = window_size, title = f"CFD Solver - {title}")
    plotter.set_background("white")
    return plotter


def show_mesh_plotter(plotter, mesh, show_axes = True):
    if show_axes:
        plotter.add_axes()
    configure_mesh_camera(plotter, mesh.dimension)
    plotter.show()

########## /////----------Mesh Visualisation----------///// ##########
def plot_mesh(mesh, *, style = "surface", colour = "lightsteelblue", edge_colour = "black", show_edges = True, show_axes = True, opacity = 1.0, window_size = (1200, 900)):
    # Validate the display style.
    if style not in ("surface", "wireframe", "points"):
        raise ValueError("Unsupported mesh display style.")
    if not 0.0 <= opacity <= 1.0:
        raise ValueError("Opacity must lie between 0 and 1.")
    # Convert solver mesh into a VTK dataset.
    grid = create_cell_dataset(mesh)
    # Initialise the visualisation window.
    plotter = pv.Plotter(window_size = window_size, title = "CFD Solver - Mesh Visualisation")
    plotter.set_background("white")
    # Display mesh geometry.
    plotter.add_mesh(
        grid,
        style = style,
        color = colour,
        edge_color = edge_colour,
        show_edges = show_edges,
        opacity = opacity,
        line_width = 1.0,
        point_size = 5.0,
        lighting = mesh.dimension == 3,
        show_scalar_bar = False
    )
    if show_axes:
        plotter.add_axes()
    # Display mesh information.
    information = (
        f"{mesh.dimension}D {mesh.topology.capitalize()} Mesh\n"
        f"Points: {mesh.n_points:,}\n"
        f"Cells: {mesh.n_cells:,}\n"
        f"Faces: {mesh.n_faces:,}\n"
        f"Boundary faces: {mesh.n_boundary_faces:,}"
    )
    plotter.add_text(information, position = "upper_left", font_size = 11, color = "black")
    # Configure the camera according to mesh dimension.
    configure_mesh_camera(plotter, mesh.dimension)
    plotter.show()

########## /////----------Boundary Patch Visualisation----------///// ##########
def plot_boundary_patches(mesh, *, show_mesh = True, opacity = 1.0, window_size = (1200, 900)):
    if not 0.0 <= opacity <= 1.0:
        raise ValueError("Opacity must lie between 0 and 1.")
    if mesh.n_boundary_faces == 0:
        raise ValueError("Mesh contains no boundary faces.")
    face_grid = create_face_dataset(mesh)
    plotter = create_mesh_plotter("Boundary Patches", window_size)
    colours = ("royalblue", "firebrick", "darkorange", "seagreen", "purple", "gold", "cyan", "pink", "brown", "slateblue")
    # Display the original mesh as a reference.
    if show_mesh:
        cell_grid = create_cell_dataset(mesh)
        plotter.add_mesh(cell_grid, style = "wireframe", color = "lightgrey", opacity = 0.25, show_scalar_bar = False)
    # Display each boundary patch.
    for index, (name, face_indices) in enumerate(mesh.boundary_patches.items()):
        patch_grid = face_grid.extract_cells(face_indices)
        plotter.add_mesh(
            patch_grid,
            color = colours[index % len(colours)],
            show_edges = True,
            edge_color = "black",
            line_width = 4.0 if mesh.dimension == 2 else 1.0,
            opacity = opacity,
            lighting = mesh.dimension == 3,
            label = f"{name} ({face_indices.size})",
            show_scalar_bar = False
        )
    # Highlight unassigned boundary faces.
    unassigned = mesh.get_unassigned_boundary_faces()
    if unassigned.size > 0:
        unassigned_grid = face_grid.extract_cells(unassigned)
        plotter.add_mesh(
            unassigned_grid,
            color = "magenta",
            line_width = 4.0,
            show_edges = True,
            label = f"Unassigned ({unassigned.size})",
            show_scalar_bar = False
        )
    plotter.add_legend(loc = "upper right", bcolor = "white")
    show_mesh_plotter(plotter, mesh)

########## /////----------Internal Edge Visualisation----------///// ##########
def plot_internal_edges(mesh, *, colour = "black", opacity = 1.0, line_width = 1.0, show_points = False, window_size = (1200, 900)):
    if not 0.0 <= opacity <= 1.0:
        raise ValueError("Opacity must lie between 0 and 1.")
    grid = create_cell_dataset(mesh)
    # Extract all internal and external mesh edges.
    edges = grid.extract_all_edges(clear_data = True)
    plotter = create_mesh_plotter("Internal Mesh Edges", window_size)
    plotter.add_mesh(edges, color = colour, line_width = line_width, opacity = opacity, lighting = False, show_scalar_bar = False)
    if show_points:
        plotter.add_points(grid.points, color = "royalblue", point_size = 5.0)
    plotter.add_text(f"Mesh edges: {edges.n_cells:,}", position = "upper_left", font_size = 11, color = "black")
    show_mesh_plotter(plotter, mesh)


########## /////----------Mesh Section Visualisation----------///// ##########
def plot_mesh_section(mesh, *, mode = "slice", axis = "x", position = None, interactive = False, invert = True, window_size = (1200, 900)):
    if mode not in ("slice", "clip"):
        raise ValueError("Unsupported mesh section mode.")
    supported_axes = ("x", "y") if mesh.dimension == 2 else ("x", "y", "z")
    if axis not in supported_axes:
        raise ValueError("Invalid section axis.")
    if interactive and mesh.dimension == 2:
        raise ValueError("Interactive plane widgets currently require a 3D mesh.")
    grid = create_cell_dataset(mesh)
    axis_index = ("x", "y", "z").index(axis)
    lower = grid.bounds[2 * axis_index]
    upper = grid.bounds[2 * axis_index + 1]
    if position is None:
        position = 0.5 * lower + 0.5 * upper
    if not np.isfinite(position) or not lower < position < upper:
        raise ValueError("Section position lies outside the mesh interior.")
    origin = np.array(grid.center, dtype = np.float64)
    origin[axis_index] = position
    # Calculate the initial section.
    if mode == "slice":
        section = grid.slice(normal = axis, origin = origin)
    else:
        section = grid.clip(normal = axis, origin = origin, invert = invert)
    if section.n_cells == 0:
        raise ValueError("Section contains no cells.")
    plotter = create_mesh_plotter(f"Mesh {mode.capitalize()}", window_size)
    # Display the original domain bounds.
    plotter.add_mesh(grid.outline(), color = "grey", line_width = 1.0)
    display_options = {
        "color": "lightsteelblue",
        "show_edges": True,
        "edge_color": "black",
        "line_width": 2.0,
        "show_scalar_bar": False
    }
    if interactive:
        if mode == "slice":
            plotter.add_mesh_slice(
                grid,
                normal = axis,
                origin = origin,
                assign_to_axis = axis,
                widget_color = "darkorange",
                **display_options
            )
        else:
            plotter.add_mesh_clip_plane(
                grid,
                normal = axis,
                origin = origin,
                assign_to_axis = axis,
                invert = invert,
                widget_color = "darkorange",
                **display_options
            )
    else:
        plotter.add_mesh(section, **display_options)
    show_mesh_plotter(plotter, mesh)

########## /////----------Entity ID Visualisation----------///// ##########
def select_entity_indices(n_entities, indices = None, max_labels = 200):
    if (isinstance(max_labels, (bool, np.bool_)) or not isinstance(max_labels, (int, np.integer)) or max_labels <= 0):
        raise ValueError("Invalid maximum label count.")
    if indices is None:
        if n_entities > max_labels:
            raise ValueError(f"Mesh contains {n_entities} entities. " "Specify a subset of entity indices.")
        indices = np.arange(n_entities, dtype = np.intp)
    else:
        indices = np.atleast_1d(indices)
        if indices.ndim != 1:
            raise ValueError("Entity indices must be one-dimensional.")
        if not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("Entity indices must be integers.")
        if np.any(indices < 0) or np.any(indices >= n_entities):
            raise ValueError("Entity index out of range.")
        indices = np.unique(indices).astype(np.intp)
    if indices.size == 0:
        raise ValueError("No entities selected.")
    if indices.size > max_labels:
        raise ValueError("Maximum label count exceeded.")
    return indices

def plot_mesh_ids(mesh, *, entity = "cell", indices = None, max_labels = 200, font_size = 12, boundary_only = False, window_size = (1200, 900)):
    entity_data = {"point": (mesh.points, "P", "royalblue"), "cell": (mesh.cell_centres, "C", "seagreen"), "face": (mesh.face_centres, "F", "darkorange")}
    if entity not in entity_data:
        raise ValueError("Unsupported mesh entity.")
    positions, prefix, colour = entity_data[entity]
    if boundary_only:
        if entity != "face":
            raise ValueError("boundary_only requires face entities.")
        if indices is None:
            indices = mesh.boundary_faces
    selected = select_entity_indices(positions.shape[0], indices, max_labels)
    if boundary_only:
        if np.any(mesh.neighbour[selected] != -1):
            raise ValueError("Selected face is not a boundary face.")
    label_positions = convert_points(positions[selected])
    labels = [f"{prefix}{index}" for index in selected]
    grid = create_cell_dataset(mesh)
    plotter = create_mesh_plotter(f"{entity.capitalize()} IDs", window_size)
    # Display mesh edges without obscuring internal labels.
    edges = grid.extract_all_edges(clear_data = True)
    plotter.add_mesh(edges, color = "grey", opacity = 0.5, line_width = 1.0, show_scalar_bar = False)
    # Display original solver entity IDs.
    plotter.add_point_labels(
        label_positions,
        labels,
        text_color = colour,
        point_color = colour,
        point_size = 6.0,
        font_size = font_size,
        shape = None,
        show_points = True,
        always_visible = True
    )
    plotter.add_text(f"{entity.capitalize()} IDs: {selected.size:,}", position = "upper_left", font_size = 11, color = "black")
    show_mesh_plotter(plotter, mesh)
