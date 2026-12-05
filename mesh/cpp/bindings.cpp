#include <pybind11/pybind11.h>

#include "quality.hpp"

PYBIND11_MODULE(_mesh_backend, m) {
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
}