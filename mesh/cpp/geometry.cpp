#include "geometry.hpp"
#include "validation.hpp"
#include "geometry_kernels.hpp"
#include "mathematics/vectors.hpp"
#include "mathematics/precision.hpp"
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

namespace
{
    using namespace mathematics;
    using namespace mesh_validation;
    using namespace mesh_geometry;

    ////////// Data Access //////////
    template <std::size_t D, typename PointArray>
    Vector<D> get_point(const PointArray& points, py::ssize_t index)
    {
        Vector<D> point{};
        for (std::size_t i = 0; i < D; ++i)
        {point[i] = points(index, i);}
        return point;
    }

    ////////// Simplex Geometry //////////
    // Exact signed determinant of a two-dimensional triangle.
    Expansion signed_simplex_determinant(
        const Vector<2>& a,
        const Vector<2>& b,
        const Vector<2>& c
    )
    {
        const auto ab = expansion_vector_difference(b, a);
        const auto ac = expansion_vector_difference(c, a);
        return expansion_cross_product(ab, ac);
    }

    // Exact signed determinant of a three-dimensional tetrahedron.
    Expansion signed_simplex_determinant(
        const Vector<3>& a,
        const Vector<3>& b,
        const Vector<3>& c,
        const Vector<3>& d
    )
    {
        const auto ab = expansion_vector_difference(b, a);
        const auto ac = expansion_vector_difference(c, a);
        const auto ad = expansion_vector_difference(d, a);
        return expansion_scalar_triple_product(ab, ac, ad);
    }

    ////////// Cell Geometry //////////
    template <std::size_t D>
    struct CellSimplex
    {Expansion determinant; Vector<D> centre_offset;};

    template <std::size_t D>
    py::tuple compute_cell_geometry_impl(
        const py::array_t<double, py::array::c_style>& points,
        const py::array_t<py::ssize_t, py::array::c_style>& cell_connectivity,
        const py::array_t<py::ssize_t, py::array::c_style>& cell_offsets,
        const py::array_t<py::ssize_t, py::array::c_style>& face_connectivity,
        const py::array_t<py::ssize_t, py::array::c_style>& face_offsets,
        const py::array_t<py::ssize_t, py::array::c_style>& cell_face_connectivity,
        const py::array_t<py::ssize_t, py::array::c_style>& cell_face_offsets,
        const py::array_t<py::ssize_t, py::array::c_style>& owner,
        const py::array_t<py::ssize_t, py::array::c_style>& neighbour
    )
    {
        const auto coordinates = points.unchecked<2>();
        const auto cell_vertices = cell_connectivity.unchecked<1>();
        const auto cell_positions = cell_offsets.unchecked<1>();
        const auto face_vertices = face_connectivity.unchecked<1>();
        const auto face_positions = face_offsets.unchecked<1>();
        const auto cell_faces = cell_face_connectivity.unchecked<1>();
        const auto cell_face_positions = cell_face_offsets.unchecked<1>();
        const auto owners = owner.unchecked<1>();
        const auto neighbours = neighbour.unchecked<1>();
        const py::ssize_t n_cells = cell_offsets.size() - 1;
        py::array_t<double> cell_volumes(n_cells);
        py::array_t<double> cell_centres({n_cells, static_cast<py::ssize_t>(D)});
        auto volumes = cell_volumes.mutable_unchecked<1>();
        auto centres = cell_centres.mutable_unchecked<2>();
        for (py::ssize_t c = 0; c < n_cells; ++c)
        {
            const auto vertex_start = cell_positions(c);
            const auto vertex_end = cell_positions(c + 1);
            // Scale each coordinate axis independently.
            const auto exponents = geometry_scaling_exponents<D>(vertex_start, vertex_end,[&](auto i, std::size_t j){return coordinates(cell_vertices(i), j);});
            int measure_exponent = 0;
            for (const int exponent : exponents)
            {measure_exponent += exponent;}
            // Calculate the reference point in scaled coordinates.
            Vector<D> reference{};
            for (auto i = vertex_start; i < vertex_end; ++i)
            {reference += scale_coordinates(get_point<D>(coordinates, cell_vertices(i)), exponents);}
            reference /= static_cast<double>(vertex_end - vertex_start);

            Expansion total_determinant;
            std::vector<CellSimplex<D>> simplices;
            // Loop over the faces of the cell.
            for (auto i = cell_face_positions(c); i < cell_face_positions(c + 1); ++i)
            {
                const auto f = cell_faces(i);
                double orientation;
                if (owners(f) == c) {orientation = 1.0;}
                else if (neighbours(f) == c) {orientation = -1.0;}
                else {throw std::invalid_argument("Invalid cell-face membership.");}
                const auto start = face_positions(f);
                const auto end = face_positions(f + 1);
                const auto a = scale_coordinates(get_point<D>(coordinates, face_vertices(start)), exponents);
                if constexpr (D == 2)
                {
                    const auto b = scale_coordinates(get_point<D>(coordinates, face_vertices(start + 1)),exponents);
                    auto determinant = signed_simplex_determinant(reference, a, b);
                    if (orientation < 0.0)
                    {
                        for (double& component : determinant)
                        {component = -component;}
                    }
                    total_determinant = expansion_sum(total_determinant,determinant);
                    const auto centre_offset = ((a - reference) + (b - reference)) / 3.0;
                    simplices.push_back({std::move(determinant), centre_offset});
                }
                else if constexpr (D == 3)
                {
                    // Fan triangulation of the face.
                    for (auto j = start + 1; j < end - 1; ++j)
                    {
                        const auto b = scale_coordinates(get_point<D>(coordinates,face_vertices(j)),exponents);
                        const auto d = scale_coordinates(get_point<D>(coordinates, face_vertices(j + 1)), exponents);
                        auto determinant = signed_simplex_determinant(reference, a, b, d);
                        if (orientation < 0.0)
                        {
                            for (double& component : determinant)
                            {component = -component;}
                        }
                        total_determinant = expansion_sum(total_determinant, determinant);
                        const auto centre_offset =((a - reference) + (b - reference) + (d - reference)) / 4.0;
                        simplices.push_back({std::move(determinant), centre_offset});
                    }
                }
            }

            // Validate the scaled determinant.
            const double determinant_sum = estimate_expansion(total_determinant);
            if (!std::isfinite(determinant_sum) || determinant_sum <= 0.0)
            {throw std::invalid_argument("Invalid scaled cell determinant at cell " + std::to_string(c) + ".");}
            // Restore the physical measure with a single rounding.
            constexpr unsigned int divisor = (D == 2) ? 2 : 6;
            const double physical_volume = estimate_scaled_expansion({total_determinant, measure_exponent}, divisor);
            if (!std::isfinite(physical_volume) || physical_volume <= 0.0)
            {throw std::invalid_argument("Invalid cell volume at cell " + std::to_string(c) + ".");}
            // Calculate the centroid using normalised signed weights.
            ExpansionVector<D> weighted_centre;
            for (const auto& simplex : simplices)
            {
                const double weight = estimate_expansion(simplex.determinant) / determinant_sum;
                for (std::size_t j = 0; j < D; ++j)
                {
                    const double contribution = weight * simplex.centre_offset[j];
                    weighted_centre[j] = grow_expansion(weighted_centre[j], contribution);
                }
            }
            volumes(c) = physical_volume;
            // Restore the physical cell centre.
            for (std::size_t j = 0; j < D; ++j)
            {
                const auto centre = grow_expansion(weighted_centre[j], reference[j]);
                double coordinate = 0.0;
                try
                    {
                        coordinate = estimate_scaled_expansion({centre, exponents[j]});
                    }
                catch (const std::underflow_error&)
                    {
                        // A centroid coordinate may legitimately round to zero.
                        coordinate = 0.0;
                    }
                if (!std::isfinite(coordinate))
                {throw std::invalid_argument("Invalid cell centre at cell " + std::to_string(c) + ".");}
                centres(c, j) = coordinate;
            }
        }
        return py::make_tuple(cell_volumes, cell_centres);
    }

    ////////// Face Geometry //////////
    template <std::size_t D>
    py::tuple compute_face_geometry_impl(
        const py::array_t<double, py::array::c_style>& points,
        const py::array_t<py::ssize_t, py::array::c_style>& face_connectivity,
        const py::array_t<py::ssize_t, py::array::c_style>& face_offsets
    )
    {
        const auto coordinates = points.unchecked<2>();
        const auto face_vertices = face_connectivity.unchecked<1>();
        const auto face_positions = face_offsets.unchecked<1>();
        const py::ssize_t n_faces = face_offsets.size() - 1;
        const auto dimension = static_cast<py::ssize_t>(D);
        py::array_t<double> face_areas(n_faces);
        py::array_t<double> face_centres({n_faces, dimension});
        py::array_t<double> face_area_vectors({n_faces, dimension});
        py::array_t<double> face_normals({n_faces, dimension});
        auto areas = face_areas.mutable_unchecked<1>();
        auto centres = face_centres.mutable_unchecked<2>();
        auto area_vectors = face_area_vectors.mutable_unchecked<2>();
        auto normals = face_normals.mutable_unchecked<2>();
        for (py::ssize_t f = 0; f < n_faces; ++f)
        {
            const auto start = face_positions(f);
            const auto end = face_positions(f + 1);
            // Scale each coordinate axis independently.
            const auto exponents = geometry_scaling_exponents<D>(start, end, [&](auto i, std::size_t j)
            {return coordinates(face_vertices(i), j);});
            std::vector<Vector<D>> vertices;
            vertices.reserve(end - start);
            for (auto i = start; i < end; ++i)
            {
                vertices.push_back(scale_coordinates(get_point<D>(coordinates, face_vertices(i)), exponents));
            }
            const auto& a = vertices.front();
            const auto area_exponents = area_vector_exponents(exponents);
            ExpansionVector<D> total_area_vector;
            ExpansionVector<D> centre;
            std::vector<ExpansionVector<D>> simplex_vectors;
            if constexpr (D == 2)
            {
                const auto edge = expansion_vector_difference(vertices[1], a);
                ExpansionVector<2> edge_vector = {edge[1], edge[0]};
                for (double& component : edge_vector[1])
                {component = -component;}
                total_area_vector = edge_vector;
                simplex_vectors.push_back(std::move(edge_vector));
                // Calculate the edge midpoint.
                for (std::size_t j = 0; j < D; ++j)
                {
                    centre[j] = grow_expansion(make_expansion(a[j]), vertices[1][j]);
                }
            }
            else if constexpr (D == 3)
            {
                // Fan triangulation using exact coordinate differences.
                auto fan = compute_fan_area_vectors(vertices.size(), [&](std::size_t i)
                    {
                        return expansion_vector_difference(vertices[i], a);
                    }
                );
                simplex_vectors = std::move(fan.simplex_vectors);
                total_area_vector = std::move(fan.total_area_vector);
            }
            // Determine a common physical area-vector scale.
            const int common_exponent = common_vector_exponent(simplex_vectors, area_exponents);
            // Calculate the area in normalised physical coordinates.
            const auto [simplex_areas, total_area] = compute_normalised_simplex_areas(simplex_vectors, area_exponents, common_exponent, 1.0);
            const double area = estimate_expansion(total_area);
            if (!std::isfinite(area) || area <= 0.0)
            {
                throw std::invalid_argument("Invalid scaled face area at face " + std::to_string(f) + ".");
            }
            // Calculate the normal before restoring the physical scale.
            const auto scaled_area_vector = normalise_expansion_vector(total_area_vector, area_exponents, common_exponent);
            const double magnitude = vector_norm(scaled_area_vector);
            if (!std::isfinite(magnitude) || magnitude <= 0.0)
            {
                throw std::invalid_argument("Invalid scaled face area vector at face " + std::to_string(f) + ".");
            }
            const auto normal = scaled_area_vector / magnitude;
            if constexpr (D == 3)
            {
                ExpansionVector<D> weighted_centre;
                // Calculate the centroid using normalised area weights.
                for (std::size_t i = 0; i < simplex_areas.size(); ++i)
                {
                    const double weight = simplex_areas[i] / area;
                    const auto offset = ((vertices[i + 1] - a) + (vertices[i + 2] - a)) / 3.0;
                    for (std::size_t j = 0; j < D; ++j)
                    {
                        weighted_centre[j] = grow_expansion(weighted_centre[j], weight * offset[j]);
                    }
                }
                for (std::size_t j = 0; j < D; ++j)
                {
                    centre[j] = grow_expansion(weighted_centre[j],a[j]);
                }
            }
            // Apply the deferred factor of one half in three dimensions.
            constexpr unsigned int area_divisor = (D == 3) ? 2 : 1;
            double physical_area = 0.0;
            try
                {
                    physical_area = estimate_scaled_expansion({total_area, common_exponent}, area_divisor);
                }
            catch (const std::underflow_error&)
                {
                    throw std::invalid_argument("Invalid face area at face " + std::to_string(f) + ".");
                }
            catch (const std::overflow_error&)
                {
                    throw std::invalid_argument("Invalid face area at face " + std::to_string(f) + ".");
                }
            if (!std::isfinite(physical_area) || physical_area <= 0.0)
                {
                    throw std::invalid_argument("Invalid face area at face " + std::to_string(f) + "." );
                }
            // Restore the physical area vector with a single rounding.
            Vector<D> physical_area_vector{};
            bool nonzero_area_vector = false;
            for (std::size_t j = 0; j < D; ++j)
            {
                try
                {
                    physical_area_vector[j] = estimate_scaled_expansion({total_area_vector[j], area_exponents[j]},area_divisor);
                }
                catch (const std::underflow_error&)
                {
                    physical_area_vector[j] = 0.0;
                }
                if (!std::isfinite(physical_area_vector[j]))
                {
                    throw std::invalid_argument("Invalid face area vector at face " + std::to_string(f) + ".");
                }
                if (physical_area_vector[j] != 0.0)
                    {nonzero_area_vector = true;}
            }
            if (!nonzero_area_vector)
            {
                throw std::invalid_argument("Unrepresentable face area vector at face " + std::to_string(f) + ".");
            }
            areas(f) = physical_area;
            // Restore the physical centroid coordinates.
            constexpr unsigned int centre_divisor = (D == 2) ? 2 : 1;
            for (std::size_t j = 0; j < D; ++j)
            {
                double coordinate = 0.0;
                try
                {
                    coordinate = estimate_scaled_expansion({centre[j], exponents[j]}, centre_divisor);
                }
                catch (const std::underflow_error&)
                {
                    // A centroid coordinate may legitimately round to zero.
                    coordinate = 0.0;
                }
                if (!std::isfinite(coordinate))
                {
                    throw std::invalid_argument("Invalid face centre at face " +std::to_string(f) + ".");
                }
                centres(f, j) = coordinate;
                area_vectors(f, j) = physical_area_vector[j];
                normals(f, j) = normal[j];
            }
        }
        return py::make_tuple(face_areas, face_centres, face_area_vectors, face_normals);
    }
}


////////// Public Interface //////////
py::tuple compute_cell_geometry(
    py::array_t<double, py::array::c_style> points,
    py::array_t<py::ssize_t, py::array::c_style> cell_connectivity,
    py::array_t<py::ssize_t, py::array::c_style> cell_offsets,
    py::array_t<py::ssize_t, py::array::c_style> face_connectivity,
    py::array_t<py::ssize_t, py::array::c_style> face_offsets,
    py::array_t<py::ssize_t, py::array::c_style> cell_face_connectivity,
    py::array_t<py::ssize_t, py::array::c_style> cell_face_offsets,
    py::array_t<py::ssize_t, py::array::c_style> owner,
    py::array_t<py::ssize_t, py::array::c_style> neighbour
)
{
    validate_points(points);
    const auto dimension = points.shape(1);
    const auto n_points = points.shape(0);
    validate_connectivity(cell_connectivity, cell_offsets, n_points, dimension + 1);
    validate_face_connectivity(face_connectivity, face_offsets, n_points, dimension);
    const auto n_cells = cell_offsets.size() - 1;
    const auto n_faces = face_offsets.size() - 1;
    validate_connectivity(cell_face_connectivity, cell_face_offsets, n_faces, dimension + 1);
    if (cell_face_offsets.size() != cell_offsets.size())
    {throw std::invalid_argument("Inconsistent cell connectivity sizes.");}
    validate_face_ownership(owner, neighbour, n_cells, n_faces);
    // Dispatch to the corresponding spatial dimension.
    if (dimension == 2)
    {
        return compute_cell_geometry_impl<2>(
            points,
            cell_connectivity,
            cell_offsets,
            face_connectivity,
            face_offsets,
            cell_face_connectivity,
            cell_face_offsets,
            owner,
            neighbour
        );
    }
    return compute_cell_geometry_impl<3>(
        points,
        cell_connectivity,
        cell_offsets,
        face_connectivity,
        face_offsets,
        cell_face_connectivity,
        cell_face_offsets,
        owner,
        neighbour
    );
}
py::tuple compute_face_geometry(
    py::array_t<double, py::array::c_style> points,
    py::array_t<py::ssize_t, py::array::c_style> face_connectivity,
    py::array_t<py::ssize_t, py::array::c_style> face_offsets
)
{
    validate_points(points);
    const auto dimension = points.shape(1);
    const auto n_points = points.shape(0);
    validate_face_connectivity( face_connectivity, face_offsets, n_points, dimension);
    // Dispatch to the corresponding spatial dimension.
    if (dimension == 2)
    {
        return compute_face_geometry_impl<2>(points, face_connectivity, face_offsets);
    }
    return compute_face_geometry_impl<3>(points, face_connectivity, face_offsets);
}
