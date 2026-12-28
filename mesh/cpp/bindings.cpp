#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <string>
#include <vector>
#include <cmath>

#include "topology.hpp"
#include "quality.hpp"
#include "geometry.hpp"
#include "geometry_kernels.hpp"

namespace py = pybind11;
namespace
{
    py::array_t<mesh_topology::Index> to_numpy(const std::vector<mesh_topology::Index>& values)
    {
        py::array_t<mesh_topology::Index> result(static_cast<py::ssize_t>(values.size()));
        std::copy(values.begin(), values.end(), result.mutable_data());
        return result;
    }
}

PYBIND11_MODULE(_mesh_backend, m) {
        ////////// Topology //////////
        m.def(
        "build_topology",[](
            mesh_topology::Index dimension,
            mesh_topology::Index n_points,
            const py::array_t<mesh_topology::Index, py::array::c_style>& cell_connectivity,
            const py::array_t<mesh_topology::Index, py::array::c_style>& cell_offsets,
            const std::vector<std::string>& cell_types
        )
        {
            std::vector<mesh_topology::CellType> types;
            types.reserve(cell_types.size());
            for (const auto& name : cell_types)
                {types.push_back(mesh_topology::parse_cell_type(name));}
            const auto topology = mesh_topology::build_topology(
                dimension,
                n_points,
                cell_connectivity,
                cell_offsets,
                types
            );
            return py::make_tuple(
                to_numpy(topology.face_connectivity),
                to_numpy(topology.face_offsets),
                to_numpy(topology.cell_face_connectivity),
                to_numpy(topology.cell_face_offsets),
                to_numpy(topology.owner),
                to_numpy(topology.neighbour)
            );
        },
        py::arg("dimension").noconvert(),
        py::arg("n_points").noconvert(),
        py::arg("cell_connectivity").noconvert(),
        py::arg("cell_offsets").noconvert(),
        py::arg("cell_types")
    );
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
        py::arg("neighbour").noconvert(),
        py::arg("strict_geometry").noconvert() = false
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
        m.def(
        "validate_simple_polygon",
        [](const py::array_t<double, py::array::c_style>& points)
        {
            if (points.ndim() != 2 || points.shape(1) != 2)
            throw py::value_error("Polygon vertices must have shape (N, 2).");
            if (points.shape(0) < 3)
            throw py::value_error("A polygon requires at least three vertices.");
            auto data = points.unchecked<2>();
            std::vector<mathematics::Vector<2>> vertices;
            vertices.reserve(points.shape(0));
            for (py::ssize_t i = 0; i < points.shape(0); ++i)
            {
                const double x = data(i, 0);
                const double y = data(i, 1);
                if (!std::isfinite(x) || !std::isfinite(y))
                throw py::value_error("Polygon coordinates must be finite.");
                vertices.push_back({x, y});
            }
            mesh_geometry::validate_simple_polygon<2>(vertices);
        },
        py::arg("vertices").noconvert()
    );
        m.def(
        "compute_simplex_cell_geometry",
        &compute_simplex_cell_geometry,
        py::arg("points").noconvert(),
        py::arg("cell_connectivity").noconvert()
    );
}