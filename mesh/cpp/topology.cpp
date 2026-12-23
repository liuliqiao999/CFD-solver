#include "topology.hpp"
#include "validation.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <algorithm>
#include <utility>
#include <unordered_map>
#include <functional>

namespace mesh_topology
{
    namespace
    {
        // A negative vertex count indicates variable connectivity
        constexpr std::array<CellTypeInfo, 8> cell_type_table = {{
            {CellType::Triangle,      "triangle",      2,  3},
            {CellType::Quadrilateral, "quadrilateral", 2,  4},
            {CellType::Polygon,       "polygon",       2, -1},
            {CellType::Tetrahedron,   "tetrahedron",   3,  4},
            {CellType::Hexahedron,    "hexahedron",    3,  8},
            {CellType::Prism,         "prism",         3,  6},
            {CellType::Pyramid,       "pyramid",       3,  5},
            {CellType::Polyhedron,    "polyhedron",    3, -1}
        }};

        // Local face ordering follows the outward orientation convention
        const std::vector<Face> tetrahedron_faces =
        {
            {0, 2, 1},
            {0, 1, 3},
            {1, 2, 3},
            {2, 0, 3}
        };

        const std::vector<Face> hexahedron_faces =
        {
            {0, 3, 2, 1},
            {4, 5, 6, 7},
            {0, 1, 5, 4},
            {1, 2, 6, 5},
            {2, 3, 7, 6},
            {3, 0, 4, 7}
        };

        const std::vector<Face> prism_faces =
        {
            {0, 2, 1},
            {3, 4, 5},
            {0, 1, 4, 3},
            {1, 2, 5, 4},
            {2, 0, 3, 5}
        };

        const std::vector<Face> pyramid_faces =
        {
            {0, 3, 2, 1},
            {0, 1, 4},
            {1, 2, 4},
            {2, 3, 4},
            {3, 0, 4}
        };
        const std::vector<Face>& get_local_face_template(CellType type)
        {
            switch (type)
            {
                case CellType::Tetrahedron: return tetrahedron_faces;
                case CellType::Hexahedron: return hexahedron_faces;
                case CellType::Prism: return prism_faces;
                case CellType::Pyramid: return pyramid_faces;
                default: throw std::invalid_argument("Unsupported cell face template.");
            }
        }

        struct FaceHash
        {
            std::size_t operator()(const Face& face) const noexcept
            {
                std::size_t seed = face.size();
                for (const auto index : face)
                {
                    const auto hash = std::hash<Index>{}(index);
                    seed ^= hash + static_cast<std::size_t>(0x9e3779b97f4a7c15ULL) + (seed << 6) + (seed >> 2);
                }
                return seed;
            }
        };
        using FaceMap = std::unordered_map<Face, Index, FaceHash>;
        Face make_face_key(const Face& face)
        {
            Face key = face;
            std::sort(key.begin(), key.end());
            return key;
        }
    }

    CellType parse_cell_type(std::string_view name)
    {
        for (const auto& info : cell_type_table)
        {
            if (info.name == name)
            {return info.type;}
        }
        throw std::invalid_argument("Invalid cell type.");
    }

    const CellTypeInfo& get_cell_type_info(CellType type)
    {
        const auto index = static_cast<std::size_t>(type);
        if (index >= cell_type_table.size())
        {throw std::invalid_argument("Invalid cell type.");}
        return cell_type_table[index];
    }

    std::vector<Face> get_cell_faces(CellType type, const std::vector<Index>& cell)
    {
        const auto& info = get_cell_type_info(type);
        const auto count = cell.size();
        mesh_validation::validate_cell_vertex_count(info, count);
        std::vector<Face> faces;
        // In 2D, each face is an oriented edge
        if (info.dimension == 2)
        {
            faces.reserve(count);
            for (std::size_t i = 0; i < count; ++i)
            {faces.push_back({cell[i], cell[(i + 1) % count]});}
            return faces;
        }
        if (type == CellType::Polyhedron)
        {throw std::invalid_argument("Explicit polyhedral connectivity required.");}
        // Convert local point indices to global point indices
        const auto& local_faces = get_local_face_template(type);
        faces.reserve(local_faces.size());
        for (const auto& local_face : local_faces)
        {
            Face face;
            face.reserve(local_face.size());
            for (const auto index : local_face)
            {face.push_back(cell[index]);}
            faces.push_back(std::move(face));
        }
        return faces;
    }

    std::vector<Edge> get_cell_edges(CellType type, const std::vector<Index>& cell)
    {
        const auto faces = get_cell_faces(type, cell);
        const auto& info = get_cell_type_info(type);
        std::vector<Edge> edges;
        // Preserve oriented edge ordering in 2D
        if (info.dimension == 2)
        {
            edges.reserve(faces.size());
            for (const auto& face : faces)
            {edges.push_back({face[0], face[1]});}
            return edges;
        }
        // Extract unoriented edges from 3D faces
        for (const auto& face : faces)
        {
            for (std::size_t i = 0; i < face.size(); ++i)
            {
                Edge edge = {face[i], face[(i + 1) % face.size()]};
                if (edge[0] > edge[1])
                {std::swap(edge[0], edge[1]);}
                edges.push_back(edge);
            }
        }
        // Remove duplicate edges and preserve deterministic ordering
        std::sort(edges.begin(), edges.end());
        edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
        return edges;
    }

    ////////// Global Connectivity //////////
    TopologyData build_topology(
        Index dimension,
        Index n_points,
        const py::array_t<Index, py::array::c_style>& cell_connectivity,
        const py::array_t<Index, py::array::c_style>& cell_offsets,
        const std::vector<CellType>& types
    )
    {
        mesh_validation::validate_cell_connectivity(cell_connectivity, cell_offsets, n_points, dimension, types);
        const auto indices = cell_connectivity.unchecked<1>();
        const auto offsets = cell_offsets.unchecked<1>();
        const Index n_cells = cell_offsets.size() - 1;
        TopologyData topology;
        FaceMap face_map;
        topology.cell_face_offsets.reserve(static_cast<std::size_t>(n_cells) + 1);
        std::vector<Index> cell;
        for (Index c = 0; c < n_cells; ++c)
        {
            const Index start = offsets(c);
            const Index end = offsets(c + 1);
            // Reuse the local cell buffer
            cell.clear();
            cell.reserve(static_cast<std::size_t>(end - start));
            for (Index i = start; i < end; ++i)
            {cell.push_back(indices(i));}
            const auto faces = get_cell_faces(types[c], cell);
            for (const auto& face : faces)
            {
                auto key = make_face_key(face);
                const auto iterator = face_map.find(key);
                Index face_index;
                if (iterator == face_map.end())
                {
                    // Register a new global face
                    face_index = static_cast<Index>(topology.owner.size());
                    face_map.emplace(std::move(key), face_index);
                    topology.face_connectivity.insert(topology.face_connectivity.end(), face.begin(), face.end());
                    topology.face_offsets.push_back(static_cast<Index>(topology.face_connectivity.size()));
                    topology.owner.push_back(c);
                    topology.neighbour.push_back(-1);
                }
                else
                {
                    // Retrieve an existing global face
                    face_index = iterator->second;
                    if (topology.owner[face_index] == c)
                    {throw std::invalid_argument("Duplicate face in cell.");}
                    if (topology.neighbour[face_index] != -1)
                    {throw std::invalid_argument("Non-manifold face.");}
                    const Index face_start = topology.face_offsets[face_index];
                    const Index face_end = topology.face_offsets[face_index + 1];
                    const Face owner_face( topology.face_connectivity.begin() + face_start, topology.face_connectivity.begin() + face_end);
                    mesh_validation::validate_face_orientation(owner_face, face);
                    topology.neighbour[face_index] = c;
                }
                topology.cell_face_connectivity.push_back(face_index);
            }
            topology.cell_face_offsets.push_back(static_cast<Index>(topology.cell_face_connectivity.size()));
        }
        return topology;
    }
}