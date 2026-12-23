#ifndef MESH_VALIDATION_HPP
#define MESH_VALIDATION_HPP

#include "topology.hpp"

#include <pybind11/numpy.h>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <cstddef>
#include <vector>
#include <array>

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

    ////////// Cell Connectivity //////////
    inline void validate_cell_vertex_count(
        const mesh_topology::CellTypeInfo& info,
        std::size_t count
    )
    {
        if (info.vertex_count >= 0)
        {
            if (count != static_cast<std::size_t>(info.vertex_count))
            {throw std::invalid_argument("Invalid vertex count.");}
        }
        else if (count < static_cast<std::size_t>(info.dimension + 1))
        {throw std::invalid_argument("Insufficient cell vertices.");}
    }

    inline void validate_cell_connectivity(
        const py::array_t<py::ssize_t, py::array::c_style>& connectivity,
        const py::array_t<py::ssize_t, py::array::c_style>& offsets,
        py::ssize_t n_points,
        py::ssize_t dimension,
        const std::vector<mesh_topology::CellType>& types
    )
    {
        validate_dimension(dimension);
        if (n_points <= 0)
        {throw std::invalid_argument("Mesh contains no points.");}
        validate_connectivity(connectivity, offsets, n_points, dimension + 1);
        const auto n_cells = offsets.size() - 1;
        if (types.size() != static_cast<std::size_t>(n_cells))
        {throw std::invalid_argument("Cell type count mismatch.");}
        const auto indices = connectivity.unchecked<1>();
        const auto positions = offsets.unchecked<1>();
        std::vector<py::ssize_t> vertices;
        for (py::ssize_t c = 0; c < n_cells; ++c)
        {
            const auto& info = mesh_topology::get_cell_type_info(types[c]);
            if (info.dimension != dimension)
            {throw std::invalid_argument("Invalid cell type for the selected dimension.");}
            const auto start = positions(c);
            const auto end = positions(c + 1);
            const auto count = static_cast<std::size_t>(end - start);
            validate_cell_vertex_count(info, count);
            // Check duplicate point indices without modifying connectivity
            vertices.clear();
            vertices.reserve(count);
            for (py::ssize_t i = start; i < end; ++i)
            {vertices.push_back(indices(i));}
            std::sort(vertices.begin(), vertices.end());
            if (std::adjacent_find(vertices.begin(), vertices.end()) != vertices.end())
            {throw std::invalid_argument("Duplicate point indices in cell.");}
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
        const auto indices = connectivity.unchecked<1>();
        const auto positions = offsets.unchecked<1>();
        const auto n_faces = offsets.size() - 1;
        std::vector<py::ssize_t> vertices;
        for (py::ssize_t f = 0; f < n_faces; ++f)
        {
            const auto start = positions(f);
            const auto end = positions(f + 1);
            const auto count = end - start;
            // A two-dimensional face must contain exactly two vertices.
            if (dimension == 2 && count != 2)
            {throw std::invalid_argument("Invalid face vertex count.");}
            // Check duplicate point indices without modifying connectivity.
            vertices.clear();
            vertices.reserve(static_cast<std::size_t>(count));
            for (py::ssize_t i = start; i < end; ++i)
            {vertices.push_back(indices(i));}
            std::sort(vertices.begin(), vertices.end());
            if (std::adjacent_find(vertices.begin(), vertices.end()) != vertices.end())
            {throw std::invalid_argument("Duplicate point indices in face.");}
        }
    }

    ////////// Face Orientation //////////
    inline void validate_face_orientation(const mesh_topology::Face& owner_face, const mesh_topology::Face& neighbour_face)
    {
        const auto count = owner_face.size();
        if (count < 2 || neighbour_face.size() != count)
        {throw std::invalid_argument("Invalid shared face connectivity.");}
        // In 2D, shared edges must have opposite directions
        if (count == 2)
        {
            if (owner_face[0] != neighbour_face[1] || owner_face[1] != neighbour_face[0])
            {throw std::invalid_argument("Inconsistent shared face orientation.");}
            return;
        }
        // Locate the corresponding starting vertex
        const auto iterator = std::find(neighbour_face.begin(), neighbour_face.end(), owner_face.front());
        if (iterator == neighbour_face.end())
        {throw std::invalid_argument("Invalid shared face connectivity.");}
        auto position = static_cast<std::size_t>(iterator - neighbour_face.begin());
        // Check reverse cyclic ordering
        for (std::size_t i = 0; i < count; ++i)
        {
            if (owner_face[i] != neighbour_face[position])
            {throw std::invalid_argument("Inconsistent shared face orientation.");}
            position = (position == 0) ? count - 1 : position - 1;
        }
    }


    ////////// Face Ownership //////////

    // Validate the owner and neighbour indices of a single face.
    // A neighbour index of -1 identifies a boundary face.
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


    // Validate the ownership arrays of the entire mesh.
    // Check array dimensions and sizes before validating each face
    // using the scalar overload.
    inline void validate_face_ownership(
        const py::array_t<py::ssize_t, py::array::c_style>& owner,
        const py::array_t<py::ssize_t, py::array::c_style>& neighbour,
        py::ssize_t n_cells,
        py::ssize_t n_faces
    )
    {
        if (n_cells <= 0 || n_faces <= 0)
        {throw std::invalid_argument("Invalid mesh size.");}
        if (owner.ndim() != 1 || neighbour.ndim() != 1)
        {throw std::invalid_argument("Invalid owner or neighbour dimensions.");}
        if (owner.size() != n_faces || neighbour.size() != n_faces)
        {throw std::invalid_argument("Invalid owner or neighbour size.");}
        const auto owners = owner.unchecked<1>();
        const auto neighbours = neighbour.unchecked<1>();
        for (py::ssize_t f = 0; f < n_faces; ++f)
        {validate_face_ownership(owners(f), neighbours(f), n_cells);}
    }

    ////////// Closed Cell Boundary //////////
    // Validate the directed boundary of a single 2D cell. Vertex degrees are local to the current cell, not the mesh.
    // Temporary geometric decomposition is excluded. Requires validated connectivity and sorted, unique cell vertices.
    template <typename FaceVertices, typename FacePositions, typename CellFaces, typename Owners>
    inline void validate_closed_cell_boundary_2d(
        py::ssize_t cell,
        const std::vector<py::ssize_t>& vertices,
        py::ssize_t start,
        py::ssize_t end,
        const FaceVertices& face_vertices,
        const FacePositions& face_positions,
        const CellFaces& cell_faces,
        const Owners& owners
    )
    {
        const auto count = static_cast<py::ssize_t>(vertices.size());
        // A closed polygon has equal numbers of vertices and edges.
        if (count < 3 || end - start != count)
        {throw std::invalid_argument("Invalid 2D cell boundary size.");}
        // Store the successor and incoming degree of each local vertex.
        std::vector<py::ssize_t> successors(count, -1);
        std::vector<unsigned char> incoming(count, 0);
        // Convert a global vertex index into a local vertex index.
        const auto local_index = [&](py::ssize_t vertex)
        {
            const auto iterator = std::lower_bound(vertices.begin(), vertices.end(), vertex);
            if (iterator == vertices.end() || *iterator != vertex)
            {throw std::invalid_argument("Boundary vertex does not belong to cell.");}
            return static_cast<py::ssize_t>(iterator - vertices.begin());
        };
        // Construct the directed boundary connectivity.
        for (auto i = start; i < end; ++i)
        {
            const auto f = cell_faces(i);
            const auto position = face_positions(f);
            auto a = face_vertices(position);
            auto b = face_vertices(position + 1);
            // Reverse the global face orientation for the neighbour cell.
            if (owners(f) != cell)
            {std::swap(a, b);}
            const auto u = local_index(a);
            const auto v = local_index(b);
            // Each vertex must have exactly one outgoing edge.
            if (successors[u] != -1)
            {throw std::invalid_argument("Invalid outgoing boundary degree.");}
            // Each vertex must have exactly one incoming edge.
            if (incoming[v] != 0)
            {throw std::invalid_argument("Invalid incoming boundary degree.");}
            successors[u] = v;
            incoming[v] = 1;
        }
        // Verify that every cell vertex participates in the boundary.
        for (py::ssize_t i = 0; i < count; ++i)
        {
            if (successors[i] == -1 || incoming[i] != 1)
            {throw std::invalid_argument("Incomplete 2D cell boundary.");}
        }
        // Traverse the boundary from an arbitrary local vertex.
        py::ssize_t current = 0;
        for (py::ssize_t i = 0; i < count; ++i)
        {
            current = successors[current];
            // Returning too early indicates disconnected boundary cycles.
            if (current == 0 && i + 1 != count)
            {throw std::invalid_argument("Disconnected 2D cell boundary.");}
        }
        // The complete traversal must return to its starting vertex.
        if (current != 0)
        {throw std::invalid_argument("Open 2D cell boundary.");}
    }


    // Validate the oriented boundary of a single 3D cell.
    // Edge incidence and vertex neighbourhoods are cell-local.
    // Temporary geometric decomposition is excluded.
    // Requires validated connectivity and sorted, unique cell vertices.
    template <typename FaceVertices, typename FacePositions, typename CellFaces, typename Owners>
    inline void validate_closed_cell_boundary_3d(
        py::ssize_t cell,
        const std::vector<py::ssize_t>& vertices,
        py::ssize_t start,
        py::ssize_t end,
        const FaceVertices& face_vertices,
        const FacePositions& face_positions,
        const CellFaces& cell_faces,
        const Owners& owners
    )
    {
        const auto n_vertices = static_cast<py::ssize_t>(vertices.size());
        const auto n_faces = end - start;
        if (n_vertices < 4 || n_faces < 4)
        {throw std::invalid_argument("Invalid 3D cell boundary size.");}
        // Convert global vertex indices into local vertex indices.
        const auto local_index = [&](py::ssize_t vertex)
        {
            const auto iterator = std::lower_bound(vertices.begin(), vertices.end(), vertex);
            if (iterator == vertices.end() || *iterator != vertex)
            {throw std::invalid_argument("Boundary vertex does not belong to cell.");}
            return static_cast<py::ssize_t>(iterator - vertices.begin());
        };
        // Edge record: {minimum vertex, maximum vertex, local face index, orientation}.
        using EdgeRecord = std::array<py::ssize_t, 4>;
        using FacePair = std::array<py::ssize_t, 2>;
        std::vector<EdgeRecord> edges;
        // Store incident faces for each local vertex.
        std::vector<std::vector<py::ssize_t>> vertex_faces(n_vertices);
        // Construct oriented boundary edges.
        for (auto i = start; i < end; ++i)
        {
            const auto f = cell_faces(i);
            const auto local_face = i - start;
            const auto first = face_positions(f);
            const auto last = face_positions(f + 1);
            const auto count = last - first;
            const bool reverse = owners(f) != cell;
            for (py::ssize_t j = 0; j < count; ++j)
            {
                auto a = local_index(face_vertices(first + j));
                auto b = local_index(face_vertices(first + (j + 1) % count));
                vertex_faces[a].push_back(local_face);
                // Reverse orientation for the neighbour cell.
                if (reverse) {std::swap(a, b);}
                const py::ssize_t orientation = a < b ? 1 : -1;
                edges.push_back({std::min(a, b), std::max(a, b), local_face, orientation});
            }
        }
        // Verify that every cell vertex belongs to the boundary.
        for (const auto& incident_faces : vertex_faces)
        {
            if (incident_faces.size() < 3)
            {throw std::invalid_argument("Invalid boundary vertex incidence.");}
        }
        // Group records belonging to the same undirected edge.
        std::sort(edges.begin(), edges.end());
        std::vector<std::vector<py::ssize_t>> face_adjacency(n_faces);// Face-to-face adjacency through shared edges.
        // Face adjacency restricted to each vertex neighbourhood.
        std::vector<std::vector<FacePair>> vertex_links(n_vertices);
        // Validate boundary edge incidence and orientation.
        for (std::size_t i = 0; i < edges.size();)
        {
            std::size_t j = i + 1;
            // Locate all records sharing the same edge key.
            while (
                j < edges.size() &&
                edges[j][0] == edges[i][0] &&
                edges[j][1] == edges[i][1]
            )
            {++j;}
            // Each boundary edge must belong to exactly two faces.
            if (j - i != 2)
            {throw std::invalid_argument("Invalid boundary edge incidence.");}
            const auto& first = edges[i];
            const auto& second = edges[i + 1];
            const auto f1 = first[2];
            const auto f2 = second[2];
            // The two incident faces must be distinct.
            if (f1 == f2)
            {throw std::invalid_argument("Repeated edge within boundary face.");}
            // Shared edges must have opposite orientations.
            if (first[3] == second[3])
            {throw std::invalid_argument("Inconsistent boundary edge orientation.");}
            // Construct face adjacency within the cell.
            face_adjacency[f1].push_back(f2);
            face_adjacency[f2].push_back(f1);
            // Construct local adjacency around both edge vertices.
            vertex_links[first[0]].push_back({f1, f2});
            vertex_links[first[1]].push_back({f1, f2});
            i = j;
        }
        // Reusable storage for connectivity traversal.
        std::vector<unsigned char> visited;
        std::vector<py::ssize_t> stack;
        // Verify that an adjacency graph is connected.
        const auto is_connected = [&](const auto& adjacency)
        {
            const auto count = static_cast<py::ssize_t>(adjacency.size());
            if (count == 0)
            {return false;}
            visited.assign(count, 0);
            stack.clear();
            stack.push_back(0);
            visited[0] = 1;
            py::ssize_t visited_count = 0;
            while (!stack.empty())
            {
                const auto f = stack.back();
                stack.pop_back();
                ++visited_count;
                for (const auto adjacent : adjacency[f])
                {
                    if (!visited[adjacent])
                    {
                        visited[adjacent] = 1;
                        stack.push_back(adjacent);
                    }
                }
            }
            return visited_count == count;
        };
        // Verify that the entire boundary surface is connected.
        if (!is_connected(face_adjacency))
        {throw std::invalid_argument("Disconnected 3D cell boundary.");}
        // Verify manifold neighbourhoods around every vertex.
        for (py::ssize_t v = 0; v < n_vertices; ++v)
        {
            auto& incident_faces = vertex_faces[v];
            std::sort(incident_faces.begin(), incident_faces.end());
            const auto count = static_cast<py::ssize_t>(incident_faces.size());
            // Convert cell-local face indices into vertex-local face indices.
            const auto local_face_index = [&](py::ssize_t face)
            {
                const auto iterator = std::lower_bound(incident_faces.begin(), incident_faces.end(), face);
                if (iterator == incident_faces.end() || *iterator != face)
                {throw std::invalid_argument("Invalid vertex-face membership.");}
                return static_cast<py::ssize_t>(iterator - incident_faces.begin());
            };
            // Construct the vertex-local face adjacency graph.
            std::vector<std::vector<py::ssize_t>> adjacency(count);
            for (const auto& link : vertex_links[v])
            {
                const auto a = local_face_index(link[0]);
                const auto b = local_face_index(link[1]);
                adjacency[a].push_back(b);
                adjacency[b].push_back(a);
            }
            // Each incident face must have two distinct neighbours.
            for (const auto& adjacent : adjacency)
            {
                if (adjacent.size() != 2 || adjacent[0] == adjacent[1])
                {throw std::invalid_argument("Non-manifold vertex neighbourhood.");}
            }
            // The vertex link must form a single connected cycle.
            if (!is_connected(adjacency))
            {throw std::invalid_argument("Disconnected vertex neighbourhood.");}
        }
        // Restrict supported cells to genus-zero boundaries.
        const auto n_edges = static_cast<py::ssize_t>(edges.size() / 2);
        if (n_vertices - n_edges + n_faces != 2)
        {throw std::invalid_argument("Unsupported cell boundary topology.");}
    }

    ////////// Cell-Face Connectivity //////////
    inline void validate_cell_face_connectivity(
        const py::array_t<py::ssize_t, py::array::c_style>& cell_connectivity,
        const py::array_t<py::ssize_t, py::array::c_style>& cell_offsets,
        const py::array_t<py::ssize_t, py::array::c_style>& face_connectivity,
        const py::array_t<py::ssize_t, py::array::c_style>& face_offsets,
        const py::array_t<py::ssize_t, py::array::c_style>& cell_face_connectivity,
        const py::array_t<py::ssize_t, py::array::c_style>& cell_face_offsets,
        const py::array_t<py::ssize_t, py::array::c_style>& owner,
        const py::array_t<py::ssize_t, py::array::c_style>& neighbour,
        py::ssize_t n_points,
        py::ssize_t dimension
    )
    {
        validate_dimension(dimension);
        if (n_points <= 0)
        {throw std::invalid_argument("Mesh contains no points.");}
        // Validate cell and face CSR connectivity.
        validate_connectivity(cell_connectivity, cell_offsets, n_points, dimension + 1);
        validate_face_connectivity(face_connectivity, face_offsets, n_points, dimension);
        const auto n_cells = cell_offsets.size() - 1;
        const auto n_faces = face_offsets.size() - 1;
        // Validate cell-face CSR connectivity.
        validate_connectivity(cell_face_connectivity, cell_face_offsets, n_faces, dimension + 1);
        if (cell_face_offsets.size() != cell_offsets.size())
        {throw std::invalid_argument("Inconsistent cell connectivity sizes.");}
        // Validate global face ownership.
        validate_face_ownership(owner, neighbour, n_cells, n_faces);
        // Access validated connectivity arrays.
        const auto cell_vertices = cell_connectivity.unchecked<1>();
        const auto cell_positions = cell_offsets.unchecked<1>();
        const auto face_vertices = face_connectivity.unchecked<1>();
        const auto face_positions = face_offsets.unchecked<1>();
        const auto cell_faces = cell_face_connectivity.unchecked<1>();
        const auto cell_face_positions = cell_face_offsets.unchecked<1>();
        const auto owners = owner.unchecked<1>();
        const auto neighbours = neighbour.unchecked<1>();
        // Track the incidence of each global face.
        std::vector<unsigned char> owner_seen(n_faces, 0);
        std::vector<unsigned char> neighbour_seen(n_faces, 0);
        // Reusable storage for sorted cell vertices.
        std::vector<py::ssize_t> vertices;
        // Validate each cell and its oriented boundary.
        for (py::ssize_t c = 0; c < n_cells; ++c)
        {
            const auto vertex_start = cell_positions(c);
            const auto vertex_end = cell_positions(c + 1);
            vertices.clear();
            vertices.reserve(static_cast<std::size_t>(vertex_end - vertex_start));
            for (auto i = vertex_start; i < vertex_end; ++i)
            {vertices.push_back(cell_vertices(i));}
            std::sort(vertices.begin(), vertices.end());
            // Reject duplicate vertices in the cell.
            if (std::adjacent_find(vertices.begin(), vertices.end()) != vertices.end())
            {throw std::invalid_argument("Duplicate point indices in cell.");}
            const auto start = cell_face_positions(c);
            const auto end = cell_face_positions(c + 1);
            // Validate cell-face membership.
            for (auto i = start; i < end; ++i)
            {
                const auto f = cell_faces(i);
                // Validate ownership and prevent duplicate references.
                if (owners(f) == c)
                {
                    if (owner_seen[f])
                    {throw std::invalid_argument("Duplicate face within the same cell.");}
                    owner_seen[f] = 1;
                }
                else if (neighbours(f) == c)
                {
                    if (neighbour_seen[f])
                    {throw std::invalid_argument("Duplicate face within the same cell.");}
                    neighbour_seen[f] = 1;
                }
                else
                {throw std::invalid_argument("Invalid cell-face membership.");}
                // Every face vertex must belong to the cell.
                for (auto j = face_positions(f); j < face_positions(f + 1); ++j)
                {
                    if (!std::binary_search(vertices.begin(), vertices.end(), face_vertices(j)))
                    {throw std::invalid_argument("Face vertex does not belong to cell.");}
                }
            }
            // Validate the closed boundary of the current cell.
            if (dimension == 2)
            {validate_closed_cell_boundary_2d(c, vertices, start, end, face_vertices, face_positions, cell_faces, owners);}
            else
            {validate_closed_cell_boundary_3d(c, vertices, start, end, face_vertices, face_positions, cell_faces, owners);}
        }
        // Verify complete owner-neighbour incidence.
        for (py::ssize_t f = 0; f < n_faces; ++f)
        {
            if (!owner_seen[f])
            {throw std::invalid_argument("Face is missing from its owner cell.");}
            if (neighbours(f) >= 0 && !neighbour_seen[f])
            {throw std::invalid_argument("Face is missing from its neighbour cell.");}
        }
    }

    ////////// Unit Normal Validation //////////
    inline void validate_unit_normals(
        const py::array_t<double, py::array::c_style>& normals,
        py::ssize_t n_faces,
        py::ssize_t dimension,
        double tolerance = 1e-12
    )
    {
        validate_dimension(dimension);
        if (!std::isfinite(tolerance) || tolerance <= 0.0 || tolerance >= 1.0)
        {throw std::invalid_argument("Invalid unit normal tolerance.");}
        if (normals.ndim() != 2 || normals.shape(0) != n_faces || normals.shape(1) != dimension)
        {throw std::invalid_argument("Invalid face normal dimensions.");}
        const auto values = normals.unchecked<2>();
        for (py::ssize_t f = 0; f < n_faces; ++f)
        {
            double magnitude = 0.0;
            for (py::ssize_t d = 0; d < dimension; ++d)
            {
                const double component = values(f, d);
                if (!std::isfinite(component))
                {throw std::invalid_argument("Non-finite face normal.");}
                magnitude = std::hypot(magnitude, component);
            }
            if (!std::isfinite(magnitude) || std::abs(magnitude - 1.0) > tolerance)
            {throw std::invalid_argument("Face normal must be a unit vector.");}
        }
    }

    ////////// Face Area Consistency //////////
    inline void validate_face_area_consistency(
        const py::array_t<double, py::array::c_style>& face_areas,
        const py::array_t<double, py::array::c_style>& face_area_vectors,
        double tolerance = 1e-12
    )
    {
        // Validate the consistency tolerance.
        if (!std::isfinite(tolerance) || tolerance <= 0.0 || tolerance >= 1.0)
        {throw std::invalid_argument("Invalid face area consistency tolerance.");}
        // Validate array dimensions.
        if (face_areas.ndim() != 1 || face_area_vectors.ndim() != 2)
        {throw std::invalid_argument("Invalid face area array dimensions.");}
        const auto n_faces = face_areas.shape(0);
        const auto dimension = face_area_vectors.shape(1);
        validate_dimension(dimension);
        if (n_faces <= 0 || face_area_vectors.shape(0) != n_faces)
        {throw std::invalid_argument("Inconsistent face area array dimensions.");}
        const auto areas = face_areas.unchecked<1>();
        const auto vectors = face_area_vectors.unchecked<2>();
        for (py::ssize_t f = 0; f < n_faces; ++f)
        {
            const double area = areas(f);
            if (!std::isfinite(area) || area <= 0.0)
            {throw std::invalid_argument("Invalid face area.");}
            // Determine a common scale.
            double scale = area;
            for (py::ssize_t d = 0; d < dimension; ++d)
            {
                const double component = vectors(f, d);
                if (!std::isfinite(component))
                {throw std::invalid_argument("Invalid face area vector.");}
                scale = std::max(scale, std::abs(component));
            }
            // Calculate the scaled area-vector magnitude.
            double magnitude = 0.0;
            for (py::ssize_t d = 0; d < dimension; ++d)
            {magnitude = std::hypot(magnitude, vectors(f, d) / scale);}
            if (magnitude <= 0.0)
            {throw std::invalid_argument("Zero face area vector.");}
            const double scaled_area = area / scale;
            // Calculate the dimensionless consistency error.
            const double error = std::abs(scaled_area - magnitude) / std::max(scaled_area, magnitude);
            if (!std::isfinite(error) || error > tolerance)
            {throw std::invalid_argument("Inconsistent face area and area vector.");}
        }
    }
}

#endif
