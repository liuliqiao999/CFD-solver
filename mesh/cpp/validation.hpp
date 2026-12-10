#ifndef MESH_VALIDATION_HPP
#define MESH_VALIDATION_HPP

#include <pybind11/numpy.h>
#include <cmath>
#include <stdexcept>

namespace mesh_validation
{
    namespace py = pybind11;

    ////////// Spatial Dimension //////////
    inline void validate_dimension(py::ssize_t dimension)
    {
        if (dimension != 2 && dimension != 3)
        {throw std::invalid_argument("Invalid spatial dimension.");}
    }


    ////////// Point Coordinates //////////
    inline void validate_points(const py::array_t<double, py::array::c_style>& points)
    {
        if (points.ndim() != 2)
        {throw std::invalid_argument("Points must be a two-dimensional array.");}
        const auto dimension = points.shape(1);
        validate_dimension(dimension);
        if (points.shape(0) == 0)
        {throw std::invalid_argument("Points array is empty.");}
        const auto coordinates = points.unchecked<2>();
        for (py::ssize_t i = 0; i < points.shape(0); ++i)
        {
            for (py::ssize_t j = 0; j < dimension; ++j)
            {
                if (!std::isfinite(coordinates(i, j)))
                {throw std::invalid_argument("Non-finite point coordinates.");}
            }
        }
    }


    ////////// CSR Connectivity //////////
    inline void validate_connectivity(
        const py::array_t<py::ssize_t, py::array::c_style>& connectivity,
        const py::array_t<py::ssize_t, py::array::c_style>& offsets,
        py::ssize_t upper_bound,
        py::ssize_t minimum_count
    )
    {
        if (connectivity.ndim() != 1 || offsets.ndim() != 1)
        {throw std::invalid_argument("Invalid connectivity dimensions.");}
        if (offsets.size() < 2)
        {throw std::invalid_argument("Invalid connectivity offsets.");}
        const auto indices = connectivity.unchecked<1>();
        const auto positions = offsets.unchecked<1>();
        const auto n_entities = offsets.size() - 1;
        const auto n_indices = connectivity.size();
        if (positions(0) != 0 || positions(n_entities) != n_indices)
        {throw std::invalid_argument("Invalid connectivity offset range.");}
        for (py::ssize_t i = 0; i < n_entities; ++i)
        {
            const auto start = positions(i);
            const auto end = positions(i + 1);
            if (start < 0 || end < start || end > n_indices)
            {throw std::invalid_argument("Invalid connectivity offset.");}
            if (end - start < minimum_count)
            {throw std::invalid_argument("Insufficient connectivity entries.");}
        }
        for (py::ssize_t i = 0; i < n_indices; ++i)
        {
            if (indices(i) < 0 || indices(i) >= upper_bound)
            {throw std::invalid_argument("Connectivity index out of range.");}
        }
    }


    ////////// Face Connectivity //////////
    inline void validate_face_connectivity(
        const py::array_t<py::ssize_t, py::array::c_style>& connectivity,
        const py::array_t<py::ssize_t, py::array::c_style>& offsets,
        py::ssize_t n_points,
        py::ssize_t dimension
    )
    {
        validate_dimension(dimension);
        validate_connectivity(connectivity, offsets, n_points, dimension);
        // A two-dimensional face must contain exactly two vertices.
        if (dimension == 2)
        {
            const auto positions = offsets.unchecked<1>();
            for (py::ssize_t f = 0; f < offsets.size() - 1; ++f)
            {
                if (positions(f + 1) - positions(f) != 2)
                {throw std::invalid_argument("Invalid face vertex count.");}
            }
        }
    }


    ////////// Face Ownership //////////
    inline void validate_face_ownership(
        py::ssize_t owner,
        py::ssize_t neighbour,
        py::ssize_t n_cells
    )
    {
        if (owner < 0 || owner >= n_cells)
        {throw std::invalid_argument("Invalid face owner.");}
        if (neighbour < -1 || neighbour >= n_cells)
        {throw std::invalid_argument("Invalid face neighbour.");}
        if (owner == neighbour)
        {throw std::invalid_argument("Face owner and neighbour cannot be identical.");}
    }


    inline void validate_face_ownership(
        const py::array_t<py::ssize_t, py::array::c_style>& owner,
        const py::array_t<py::ssize_t, py::array::c_style>& neighbour,
        py::ssize_t n_cells,
        py::ssize_t n_faces
    )
    {
        if (owner.ndim() != 1 || neighbour.ndim() != 1)
        {throw std::invalid_argument("Invalid owner or neighbour dimensions.");}
        if (owner.size() != n_faces || neighbour.size() != n_faces)
        {throw std::invalid_argument("Invalid owner or neighbour size.");}
        const auto owners = owner.unchecked<1>();
        const auto neighbours = neighbour.unchecked<1>();
        for (py::ssize_t f = 0; f < n_faces; ++f)
        {
            validate_face_ownership(owners(f), neighbours(f), n_cells);
        }
    }
}

#endif
