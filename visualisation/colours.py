import numpy as np

########## /////----------Default Colours----------///// ##########
DEFAULT_MESH_COLOUR = (176, 196, 222)
DEFAULT_EDGE_COLOUR = (0, 0, 0)
DEFAULT_BACKGROUND_COLOUR = (255, 255, 255)
DEFAULT_TEXT_COLOUR = (0, 0, 0)
DEFAULT_POINT_COLOUR = (65, 105, 225)
DEFAULT_CELL_COLOUR = (46, 139, 87)
DEFAULT_FACE_COLOUR = (255, 140, 0)
DEFAULT_HIGHLIGHT_COLOUR = (255, 0, 0)
DEFAULT_UNASSIGNED_COLOUR = (255, 0, 255)
DEFAULT_REFERENCE_COLOUR = (211, 211, 211)

########## /////----------Colour Validation----------///// ##########
def validate_rgb(colour):
    colour = tuple(colour)
    if len(colour) != 3:
        raise ValueError("RGB colour must contain three components.")
    for component in colour:
        if (isinstance(component, (bool, np.bool_)) or not isinstance(component, (int, np.integer))):
            raise TypeError("RGB components must be integers.")
        if not 0 <= component <= 255:
            raise ValueError("RGB components must lie between 0 and 255.")
    return tuple(int(component) for component in colour)

def normalise_rgb(colour):
    colour = validate_rgb(colour)
    return tuple(component / 255.0 for component in colour)