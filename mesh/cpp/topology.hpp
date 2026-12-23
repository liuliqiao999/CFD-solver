#ifndef MESH_TOPOLOGY_HPP
#define MESH_TOPOLOGY_HPP

#include <cstdint>
#include <string_view>
#include <vector>
#include <array>
#include <pybind11/numpy.h>

namespace mesh_topology
{
    namespace py = pybind11;

    using Index = py::ssize_t;
    using Face = std::vector<Index>;
    using Edge = std::array<Index, 2>;

    enum class CellType : std::uint8_t
    {
        Triangle = 0,
        Quadrilateral = 1,
        Polygon = 2,
        Tetrahedron = 3,
        Hexahedron = 4,
        Prism = 5,
        Pyramid = 6,
        Polyhedron = 7
    };

    struct CellTypeInfo
    {CellType type; std::string_view name; int dimension; int vertex_count;};

    struct TopologyData
    {
        std::vector<Index> face_connectivity;
        std::vector<Index> face_offsets = {0};
        std::vector<Index> cell_face_connectivity;
        std::vector<Index> cell_face_offsets = {0};
        std::vector<Index> owner;
        std::vector<Index> neighbour;
    };

    ////////// Cell Type //////////
    CellType parse_cell_type(std::string_view name);
    const CellTypeInfo& get_cell_type_info(CellType type);

    ////////// Local Connectivity //////////
    std::vector<Face> get_cell_faces(CellType type, const std::vector<Index>& cell);
    std::vector<Edge> get_cell_edges(CellType type, const std::vector<Index>& cell);

    ////////// Global Connectivity //////////
    TopologyData build_topology(
        Index dimension,
        Index n_points,
        const py::array_t<Index, py::array::c_style>& cell_connectivity,
        const py::array_t<Index, py::array::c_style>& cell_offsets,
        const std::vector<CellType>& types
    );
}

#endif