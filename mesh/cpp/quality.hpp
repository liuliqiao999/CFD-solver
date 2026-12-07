#pragma once
#include <pybind11/numpy.h>

namespace py = pybind11;

py::tuple compute_face_quality(
    py::array_t<double, py::array::c_style> cell_centres,
    py::array_t<double, py::array::c_style> face_centres,
    py::array_t<double, py::array::c_style> face_normals,
    py::array_t<py::ssize_t, py::array::c_style> owner,
    py::array_t<py::ssize_t, py::array::c_style> neighbour
);

py::tuple compute_cell_quality(
    py::array_t<double, py::array::c_style> cell_volumes,
    py::array_t<double, py::array::c_style> face_areas,
    py::array_t<double, py::array::c_style> face_area_vectors,
    py::array_t<py::ssize_t, py::array::c_style> owner,
    py::array_t<py::ssize_t, py::array::c_style> neighbour
);

py::tuple compute_face_shape_quality(
    py::array_t<double, py::array::c_style> points,
    py::array_t<py::ssize_t, py::array::c_style> face_connectivity,
    py::array_t<py::ssize_t, py::array::c_style> face_offsets,
    py::array_t<double, py::array::c_style> face_areas,
    py::array_t<double, py::array::c_style> face_centres,
    py::array_t<double, py::array::c_style> face_normals
);

py::tuple compute_geometric_degeneracy(
    py::array_t<double, py::array::c_style> points,
    py::array_t<py::ssize_t, py::array::c_style> cell_connectivity,
    py::array_t<py::ssize_t, py::array::c_style> cell_offsets,
    py::array_t<py::ssize_t, py::array::c_style> face_connectivity,
    py::array_t<py::ssize_t, py::array::c_style> face_offsets,
    py::array_t<double, py::array::c_style> cell_volumes,
    py::array_t<double, py::array::c_style> face_areas
);

py::array_t<double> compute_cell_aspect_ratio(
    py::array_t<double, py::array::c_style> points,
    py::array_t<py::ssize_t, py::array::c_style> face_connectivity,
    py::array_t<py::ssize_t, py::array::c_style> face_offsets,
    py::array_t<py::ssize_t, py::array::c_style> cell_face_connectivity,
    py::array_t<py::ssize_t, py::array::c_style> cell_face_offsets
);
