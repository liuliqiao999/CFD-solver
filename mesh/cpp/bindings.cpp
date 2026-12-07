#include <pybind11/pybind11.h>

#include "quality.hpp"
#include "geometry.hpp"

PYBIND11_MODULE(_mesh_backend, m) {
    ////////// Quality //////////
        m.def(
        "compute_face_quality",
        &compute_face_quality,
        py::arg("cell_centres").noconvert(),
        py::arg("face_centres").noconvert(),
        py::arg("face_normals").noconvert(),
        py::arg("owner").noconvert(),
        py::arg("neighbour").noconvert()
    );
        m.def(
        "compute_cell_quality",
        &compute_cell_quality,
        py::arg("cell_volumes").noconvert(),
        py::arg("face_areas").noconvert(),
        py::arg("face_area_vectors").noconvert(),
        py::arg("owner").noconvert(),
        py::arg("neighbour").noconvert()
    );
    ////////// Geometry //////////
        m.def(
        "compute_cell_geometry",
        &compute_cell_geometry,
        py::arg("points").noconvert(),
        py::arg("cell_connectivity").noconvert(),
        py::arg("cell_offsets").noconvert(),
        py::arg("face_connectivity").noconvert(),
        py::arg("face_offsets").noconvert(),
        py::arg("cell_face_connectivity").noconvert(),
        py::arg("cell_face_offsets").noconvert(),
        py::arg("owner").noconvert(),
        py::arg("neighbour").noconvert()
    );
        m.def(
        "compute_face_geometry",
        &compute_face_geometry,
        py::arg("points").noconvert(),
        py::arg("face_connectivity").noconvert(),
        py::arg("face_offsets").noconvert()
    );
        m.def(
        "compute_face_shape_quality",
        &compute_face_shape_quality,
        py::arg("points").noconvert(),
        py::arg("face_connectivity").noconvert(),
        py::arg("face_offsets").noconvert(),
        py::arg("face_areas").noconvert(),
        py::arg("face_centres").noconvert(),
        py::arg("face_normals").noconvert()
    );
        m.def(
        "compute_geometric_degeneracy",
        &compute_geometric_degeneracy,
        py::arg("points").noconvert(),
        py::arg("cell_connectivity").noconvert(),
        py::arg("cell_offsets").noconvert(),
        py::arg("face_connectivity").noconvert(),
        py::arg("face_offsets").noconvert(),
        py::arg("cell_volumes").noconvert(),
        py::arg("face_areas").noconvert()
    );
        m.def(
        "compute_cell_aspect_ratio",
        &compute_cell_aspect_ratio,
        py::arg("points").noconvert(),
        py::arg("face_connectivity").noconvert(),
        py::arg("face_offsets").noconvert(),
        py::arg("cell_face_connectivity").noconvert(),
        py::arg("cell_face_offsets").noconvert()
    );
}