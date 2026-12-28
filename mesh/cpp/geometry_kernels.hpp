#ifndef MESH_GEOMETRY_KERNELS_HPP
#define MESH_GEOMETRY_KERNELS_HPP

#include "mathematics/vectors.hpp"
#include "mathematics/precision.hpp"
#include "mathematics/predicates.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>
#include <utility>

namespace mesh_geometry
{
    ////////// Geometric Validity //////////
    // Validate that all vertices of a geometric entity have distinct, finite coordinates.
    // Coincidence is tested exactly, without a tolerance. Validation is local to the current geometric entity.
    template <std::size_t D>
    inline void validate_distinct_vertices(const std::vector<mathematics::Vector<D>>& vertices)
    {
        static_assert(D == 2 || D == 3);
        // Validate coordinate components.
        for (const auto& vertex : vertices)
        {
            for (const double component : vertex)
            {
                if (!std::isfinite(component))
                {throw std::invalid_argument("Invalid geometry coordinates.");}
            }
        }
        // Sort a copy without modifying the original vertex ordering.
        auto sorted_vertices = vertices;
        std::sort(sorted_vertices.begin(), sorted_vertices.end());
        // Reject geometrically coincident vertices.
        if (std::adjacent_find(sorted_vertices.begin(), sorted_vertices.end()) != sorted_vertices.end())
        {throw std::invalid_argument("Coincident geometry vertices.");}
    }

    // Validate the boundary of a polygon in 2D or 3D. Vertices must be supplied in cyclic boundary order.
    // Concave polygons and non-overlapping collinear adjacent edges are permitted.
    // Planarity of 3D polygons is validated separately.
    template <std::size_t D>
    inline void validate_simple_polygon(const std::vector<mathematics::Vector<D>>& vertices)
    {
        static_assert(D == 2 || D == 3);
        const std::size_t count = vertices.size();
        // Validate the minimum vertex count.
        if (count < 3)
        {throw std::invalid_argument("Invalid polygon vertex count.");}
        // Reject non-finite and coincident vertices.
        validate_distinct_vertices(vertices);
        // Reject completely collinear polygons.
        bool non_collinear = false;
        for (std::size_t i = 2; i < count; ++i)
        {
            if (!mathematics::are_collinear(vertices[0], vertices[1], vertices[i]))
            {
                non_collinear = true;
                break;
            }
        }
        if (!non_collinear)
        {throw std::invalid_argument("Degenerate polygon.");}
        if (count == 3)
        {return;}
        // Check adjacent edges for illegal overlap.
        for (std::size_t i = 0; i < count; ++i)
        {
            const auto& a = vertices[i];
            const auto& b = vertices[(i + 1) % count];
            const auto& c = vertices[(i + 2) % count];
            if (mathematics::point_on_segment(c, a, b) || mathematics::point_on_segment(a, b, c))
            {throw std::invalid_argument("Overlapping adjacent polygon edges.");}
        }
        // Check all non-adjacent edge pairs.
        for (std::size_t i = 0; i < count; ++i)
        {
            const std::size_t next_i = (i + 1) % count;
            for (std::size_t j = i + 1; j < count; ++j)
            {
                const std::size_t next_j = (j + 1) % count;
                // Adjacent edges have already been checked.
                if (next_i == j || next_j == i)
                {continue;}
                if (mathematics::segments_intersect(vertices[i], vertices[next_i], vertices[j], vertices[next_j]))
                {throw std::invalid_argument("Self-intersecting polygon.");}
            }
        }
    }

    // Validate exact coplanarity of a 3D polygon. Engineering planarity tolerances are handled separately.
    inline void validate_planar_polygon(const std::vector<mathematics::Vector<3>>& vertices)
    {
        const std::size_t count = vertices.size();
        // Validate the minimum vertex count.
        if (count < 3)
        {throw std::invalid_argument("Invalid polygon vertex count.");}
        // Reject non-finite and coincident vertices.
        validate_distinct_vertices(vertices);
        const auto& a = vertices[0];
        const auto& b = vertices[1];
        // Find a third vertex defining a non-degenerate plane.
        std::size_t reference = 2;
        while (reference < count)
        {
            if (!mathematics::are_collinear(a, b, vertices[reference]))
            {break;}
            ++reference;
        }
        // No unique plane can be defined.
        if (reference == count)
        {throw std::invalid_argument("Degenerate polygon.");}
        const auto& c = vertices[reference];
        // Validate coplanarity of all remaining vertices.
        for (std::size_t i = 2; i < count; ++i)
        {
            if (i == reference)
            {continue;}
            if (!mathematics::are_coplanar(a, b, c, vertices[i]))
            {throw std::invalid_argument("Non-planar polygon.");}
        }
    }

    // Validate strict convexity of a simple polygon.
    // Requires a planar polygon in 3D. Collinear consecutive edges are not supported.
    template <std::size_t D>
    inline void validate_strictly_convex_polygon(const std::vector<mathematics::Vector<D>>& vertices)
    {
        static_assert(D == 2 || D == 3);
        const std::size_t count = vertices.size();
        if (count < 3)
        {throw std::invalid_argument("Invalid polygon vertex count.");}
        if constexpr (D == 2)
        {
            int reference = 0;
            for (std::size_t i = 0; i < count; ++i)
            {
                const int sign = mathematics::orientation(vertices[i], vertices[(i + 1) % count], vertices[(i + 2) % count]);
                if (sign == 0)
                {throw std::invalid_argument("Unsupported collinear polygon vertices.");}
                if (reference == 0)
                {reference = sign;}
                else if (sign != reference)
                {throw std::invalid_argument("Unsupported concave polygon.");}
            }
        }
        else
        {
            // Find a non-degenerate coordinate projection.
            for (std::size_t i = 0; i < 3; ++i)
            {
                const std::size_t j = (i + 1) % 3;
                const mathematics::Vector<2> a{vertices[0][i], vertices[0][j]};
                const mathematics::Vector<2> b{vertices[1][i], vertices[1][j]};
                const mathematics::Vector<2> c{vertices[2][i], vertices[2][j]};
                if (mathematics::orientation(a, b, c) == 0)
                {continue;}
                std::vector<mathematics::Vector<2>> projected;
                projected.reserve(count);
                for (const auto& vertex : vertices)
                {projected.push_back({vertex[i], vertex[j]});}
                validate_strictly_convex_polygon(projected);
                return;
            }
            throw std::invalid_argument("Degenerate or collinear polygon vertices.");
        }
    }

    // Triangulate a convex polygon using its first vertex.
    // Returned indices refer to the original polygon vertices. Requires a validated, planar and convex polygon. Collinear fan triangles are omitted.
    // Does not modify mesh topology.
    template <std::size_t D>
    inline std::vector<std::array<std::size_t, 3>> triangulate_convex_polygon(const std::vector<mathematics::Vector<D>>& vertices)
    {
        static_assert(D == 2 || D == 3);
        const std::size_t count = vertices.size();
        if (count < 3)
        {throw std::invalid_argument("Invalid polygon vertex count.");}
        std::vector<std::array<std::size_t, 3>> triangles;
        triangles.reserve(count - 2);
        for (std::size_t i = 1; i < count - 1; ++i)
        {
            // Skip zero-area fan triangles.
            if (mathematics::are_collinear(vertices[0], vertices[i], vertices[i + 1]))
            {continue;}
            triangles.push_back({0, i, i + 1});
        }
        if (triangles.empty())
        {throw std::invalid_argument("Degenerate polygon triangulation.");}
        return triangles;
    }

    // Check whether two vertex IDs form an original polygon boundary edge.
    // Edge orientation is ignored.
    template <typename Index>
    inline bool is_polygon_boundary_edge(const std::vector<Index>& face, Index a, Index b)
    {
        if (face.size() < 3 || a == b)
        {return false;}
        for (std::size_t i = 0; i < face.size(); ++i)
        {
            const auto current = face[i];
            const auto next = face[(i + 1) % face.size()];
            if ((current == a && next == b) || (current == b && next == a))
            {return true;}
        }
        return false;
    }

    // Validate the intersection of two non-degenerate triangles. Shared vertices are identified using original mesh point IDs.
    // Only intersections matching the shared topology are permitted. Requires consistent coordinates for identical point IDs.
    template <typename Index>
    inline void validate_triangle_pair(
        const std::array<mathematics::Vector<3>, 3>& first,
        const std::array<mathematics::Vector<3>, 3>& second,
        const std::array<Index, 3>& first_ids,
        const std::array<Index, 3>& second_ids,
        const std::vector<Index>& first_face,
        const std::vector<Index>& second_face
    )
    {
        std::array<std::size_t, 3> shared{};
        std::array<std::size_t, 3> first_unique{};
        std::array<std::size_t, 3> second_unique{};
        std::size_t shared_count = 0;
        std::size_t first_unique_count = 0;
        std::size_t second_unique_count = 0;
        std::array<bool, 3> second_matched{};
        // Identify shared and unique vertices.
        for (std::size_t i = 0; i < 3; ++i)
        {
            bool matched = false;
            for (std::size_t j = 0; j < 3; ++j)
            {
                if (first_ids[i] == second_ids[j])
                {
                    shared[shared_count++] = i;
                    second_matched[j] = true;
                    matched = true;
                    break;
                }
            }
            if (!matched)
            {first_unique[first_unique_count++] = i;}
        }
        for (std::size_t j = 0; j < 3; ++j)
        {
            if (!second_matched[j])
            {second_unique[second_unique_count++] = j;}
        }
        // No shared vertices.
        if (shared_count == 0)
        {
            if (mathematics::triangles_intersect(first[0], first[1], first[2], second[0], second[1], second[2]))
            {throw std::invalid_argument("Intersecting triangles.");}
            return;
        }
        // One shared vertex.
        if (shared_count == 1)
        {
            if (
            mathematics::segment_intersects_triangle(first[first_unique[0]], first[first_unique[1]], second[0], second[1], second[2])
            ||
            mathematics::segment_intersects_triangle(second[second_unique[0]], second[second_unique[1]], first[0], first[1], first[2])
            )
            {throw std::invalid_argument("Illegal intersection at shared triangle vertex.");}
            return;
        }
        // Two shared vertices.
        if (shared_count == 2)
        {
            // Identify the shared vertex IDs.
            const auto a_id = first_ids[shared[0]];
            const auto b_id = first_ids[shared[1]];
            // The shared segment must be an original edge of both polygonal faces.
            if (!is_polygon_boundary_edge(first_face, a_id, b_id) || !is_polygon_boundary_edge(second_face, a_id, b_id))
            {throw std::invalid_argument("Illegal intersection along triangulation diagonal.");}
            const auto& a = first[shared[0]];
            const auto& b = first[shared[1]];
            const auto& c = first[first_unique[0]];
            const auto& d = second[second_unique[0]];
            // Non-coplanar triangles can only share AB.
            if (!mathematics::are_coplanar(a, b, c, d))
            {return;}
            // Coplanar triangles must lie on opposite sides of AB.
            for (std::size_t i = 0; i < 3; ++i)
            {
                const std::size_t j = (i + 1) % 3;
                const mathematics::Vector<2> pa{a[i], a[j]};
                const mathematics::Vector<2> pb{b[i], b[j]};
                const mathematics::Vector<2> pc{c[i], c[j]};
                const mathematics::Vector<2> pd{d[i], d[j]};
                const int sc = mathematics::orientation(pa, pb, pc);
                // Skip degenerate projections.
                if (sc == 0)
                {continue;}
                const int sd = mathematics::orientation(pa, pb, pd);
                if (sc * sd >= 0)
                {throw std::invalid_argument("Overlapping coplanar triangles.");}
                return;
            }
            throw std::invalid_argument("Degenerate triangle.");
        }
        // Three shared vertices.
        throw std::invalid_argument("Duplicate triangle.");
    }

    // Validate the geometric surface of a polyhedral cell. Face indices refer to cell-local vertices.
    // Requires previously validated closed manifold topology. Only planar, strictly convex faces are supported.
    // The polyhedron itself may be concave.
    inline void validate_polyhedron_surface(
        const std::vector<mathematics::Vector<3>>& vertices,
        const std::vector<std::vector<std::size_t>>& faces
    )
    {
        if (vertices.size() < 4 || faces.size() < 4)
        {throw std::invalid_argument("Invalid polyhedron size.");}
        validate_distinct_vertices(vertices);
        // Store triangulated faces using cell-local vertex IDs.
        using Triangle = std::array<std::size_t, 3>;
        std::vector<std::vector<Triangle>> face_triangles;
        face_triangles.reserve(faces.size());
        std::vector<mathematics::Vector<3>> face_vertices;
        // Validate and triangulate each face.
        for (const auto& face : faces)
        {
            if (face.size() < 3)
            {throw std::invalid_argument("Invalid polyhedron face size.");}
            face_vertices.clear();
            face_vertices.reserve(face.size());
            for (const auto index : face)
            {
                if (index >= vertices.size())
                {throw std::invalid_argument("Invalid polyhedron vertex index.");}
                face_vertices.push_back(vertices[index]);
            }
            // Individual face validation.
            validate_simple_polygon(face_vertices);
            validate_planar_polygon(face_vertices);
            validate_strictly_convex_polygon(face_vertices);
            // Triangulate the validated face.
            auto triangles = triangulate_convex_polygon(face_vertices);
            // Convert face-local indices to cell-local indices.
            for (auto& triangle : triangles)
            {
                for (auto& index : triangle)
                {index = face[index];}
            }
            face_triangles.push_back(std::move(triangles));
        }
        // Check intersections between different faces.
        for (std::size_t i = 0; i < faces.size(); ++i)
        {
            for (std::size_t j = i + 1; j < faces.size(); ++j)
            {
                for (const auto& first_ids : face_triangles[i])
                {
                    const std::array<mathematics::Vector<3>, 3> first{vertices[first_ids[0]], vertices[first_ids[1]], vertices[first_ids[2]]};
                    for (const auto& second_ids : face_triangles[j])
                    {
                        const std::array<mathematics::Vector<3>, 3> second{vertices[second_ids[0]], vertices[second_ids[1]], vertices[second_ids[2]]};
                        validate_triangle_pair(first, second, first_ids, second_ids, faces[i], faces[j]);
                    }
                }
            }
        }
    }

    using namespace mathematics;
    ////////// Coordinate Scaling //////////
    template <std::size_t D, typename Index, typename CoordinateAccessor>
    std::array<int, D> geometry_scaling_exponents(Index start, Index end, const CoordinateAccessor& coordinate)
    {
        Vector<D> maxima{};
        std::array<int, D> exponents{};
        for (auto i = start; i < end; ++i)
        {
            for (std::size_t j = 0; j < D; ++j)
            {
                const double value = coordinate(i, j);
                if (!std::isfinite(value))
                {throw std::invalid_argument("Invalid geometry coordinates.");}
                maxima[j] = std::max(maxima[j], std::abs(value));
            }
        }
        for (std::size_t j = 0; j < D; ++j)
        {
            if (maxima[j] != 0.0)
            {std::frexp(maxima[j], &exponents[j]);}
        }
        return exponents;
    }


    ////////// Expansion Vector Scaling //////////
    template <std::size_t D>
    int common_vector_exponent(const std::vector<ExpansionVector<D>>& vectors, const std::array<int, D>& exponents)
    {
        int common_exponent = std::numeric_limits<int>::min();
        for (const auto& vector : vectors)
        {
            for (std::size_t j = 0; j < D; ++j)
            {
                const double component = estimate_expansion(vector[j]);
                if (component != 0.0)
                {
                    int exponent = 0;
                    std::frexp(std::abs(component), &exponent);
                    common_exponent = std::max(common_exponent, exponent + exponents[j]);
                }
            }
        }
        if (common_exponent == std::numeric_limits<int>::min())
        {throw std::invalid_argument("Invalid area vector.");}
        return common_exponent;
    }


    template <std::size_t D>
    Vector<D> normalise_expansion_vector(const ExpansionVector<D>& vector, const std::array<int, D>& exponents, int common_exponent)
    {
        Vector<D> result{};
        for (std::size_t j = 0; j < D; ++j)
        {
            try
                {result[j] = estimate_scaled_expansion({vector[j], exponents[j] - common_exponent});}
            catch (const std::underflow_error&)
                {result[j] = 0.0;} // A relative component may legitimately round to zero.
        }
        return result;
    }



    ///////// Area Vector Exponents //////////
    template <std::size_t D>
    std::array<int, D> area_vector_exponents(const std::array<int, D>& exponents)
    {
        static_assert(D == 2 || D == 3);
        if constexpr (D == 2)
            {return {exponents[1], exponents[0]};}
        else
            {return {exponents[1] + exponents[2], exponents[2] + exponents[0], exponents[0] + exponents[1]};}
    }

    ////////// Exact Fan Triangulation //////////
    struct FanAreaVectors
    {std::vector<ExpansionVector3> simplex_vectors; ExpansionVector3 total_area_vector{};};
    template <typename LocalCoordinateAccessor>
    FanAreaVectors compute_fan_area_vectors(std::size_t count, const LocalCoordinateAccessor& local)
    {
        if (count < 3)
            {throw std::invalid_argument("Invalid face vertex count.");}
        FanAreaVectors result;
        result.simplex_vectors.reserve(count - 2);
        for (std::size_t i = 1; i + 1 < count; ++i)
        {
            auto simplex_vector = expansion_cross_product(local(i), local(i + 1));
            for (std::size_t j = 0; j < 3; ++j)
            {result.total_area_vector[j] = expansion_sum(result.total_area_vector[j], simplex_vector[j]);}
            result.simplex_vectors.push_back(std::move(simplex_vector));
        }
        return result;
    }

    ////////// Normalised Simplex Areas //////////
    struct NormalisedSimplexAreas
    {std::vector<double> simplex_areas; Expansion total_area;};
    template <std::size_t D>
    NormalisedSimplexAreas compute_normalised_simplex_areas(
        const std::vector<ExpansionVector<D>>& simplex_vectors,
        const std::array<int, D>& exponents,
        int common_exponent,
        double area_factor
    )
    {
        NormalisedSimplexAreas result;
        result.simplex_areas.reserve(simplex_vectors.size());
        for (const auto& simplex_vector : simplex_vectors)
        {
            const auto scaled_vector = normalise_expansion_vector(simplex_vector, exponents, common_exponent);
            const double simplex_area = area_factor * vector_norm(scaled_vector);
            if (!std::isfinite(simplex_area))
            {throw std::invalid_argument("Invalid simplex area.");}
            result.simplex_areas.push_back(simplex_area);
            result.total_area = grow_expansion(result.total_area, simplex_area);
        }
        return result;
    }

    // Calculate signed simplex areas projected onto a unit normal.
    // Negative contributions are retained for concave polygons.
    template <std::size_t D>
    NormalisedSimplexAreas compute_normalised_signed_simplex_areas(
        const std::vector<ExpansionVector<D>>& simplex_vectors,
        const std::array<int, D>& exponents,
        int common_exponent,
        const Vector<D>& normal,
        double area_factor
    )
    {
        static_assert(D == 2 || D == 3);
        NormalisedSimplexAreas result;
        result.simplex_areas.reserve(simplex_vectors.size());
        for (const auto& simplex_vector : simplex_vectors)
        {
            const auto scaled_vector = normalise_expansion_vector(simplex_vector, exponents, common_exponent);
            const double simplex_area = area_factor * compensated_dot_product(scaled_vector, normal);
            if (!std::isfinite(simplex_area))
            {throw std::invalid_argument("Invalid signed simplex area.");}
            result.simplex_areas.push_back(simplex_area);
            result.total_area = grow_expansion(result.total_area, simplex_area);
        }
        return result;
    }
}

#endif
