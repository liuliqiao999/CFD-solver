#include "quality.hpp"
#include "validation.hpp"
#include "geometry_kernels.hpp"
#include "mathematics/vectors.hpp"
#include "mathematics/precision.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <limits>
#include <vector>

using namespace mesh_validation;
using namespace mesh_geometry;

namespace {
    // Robust face planarity
    double compute_robust_face_planarity(const std::vector<mathematics::Vector<3>>& vertices)
    {
        using namespace mathematics;
        const std::size_t count = vertices.size();
        if (count < 3)
        {throw std::invalid_argument("Invalid face vertex count.");}
        if (count == 3)
        {return 0.0;}
        // Scale each coordinate axis independently.
        const auto exponents = geometry_scaling_exponents<3>(std::size_t{0}, vertices.size(), [&](std::size_t i, std::size_t j){return vertices[i][j];});
        const int volume_exponent = exponents[0] + exponents[1] + exponents[2];
        const auto area_exponents = area_vector_exponents(exponents);
        std::vector<Vector<3>> scaled_vertices(count);
        for (std::size_t i = 0; i < count; ++i)
        {scaled_vertices[i] = scale_coordinates(vertices[i], exponents);}
        // Construct exact local coordinates.
        std::vector<ExpansionVector3> local(count);
        const auto& origin = scaled_vertices[0];
        for (std::size_t i = 0; i < count; ++i)
        {local[i] = expansion_vector_difference(scaled_vertices[i], origin);}
        // Construct exact triangle and total area vectors.
        const auto [triangle_vectors, area_vector] = compute_fan_area_vectors(count, [&](std::size_t i) -> const ExpansionVector3& {return local[i];});
        // Determine a common physical area-vector scale.
        const int common_area_exponent = common_vector_exponent(triangle_vectors, area_exponents);
        // Calculate the normalised total area vector.
        const auto scaled_area_vector = normalise_expansion_vector(area_vector, area_exponents, common_area_exponent);
        const double magnitude = vector_norm(scaled_area_vector);
        if (!std::isfinite(magnitude) || magnitude <= 0.0)
        {throw std::invalid_argument("Invalid face area vector.");}
        // Calculate the unit normal.
        const auto normal = scaled_area_vector / magnitude;
        // Calculate signed triangle areas in a common physical scale.
        const auto [triangle_areas, total_area] = compute_normalised_signed_simplex_areas(triangle_vectors, area_exponents, common_area_exponent, normal, 0.5);
        const double area = estimate_expansion(total_area);
        if (!std::isfinite(area) || area <= 0.0)
        {throw std::invalid_argument("Invalid face area.");}
        // All projection components share the same volume exponent.
        std::vector<double> projected_values(count);
        double projection_scale = 0.0;
        for (std::size_t i = 0; i < count; ++i)
        {
            const auto projection = expansion_dot_product(local[i], area_vector);
            projected_values[i] = estimate_expansion(projection);
            projection_scale = std::max(projection_scale, std::abs(projected_values[i]));
        }
        // All exact projections vanish for a planar face.
        if (projection_scale == 0.0)
        {return 0.0;}
        // Normalise projections before centroid accumulation.
        int projection_exponent = 0;
        std::frexp(projection_scale, &projection_exponent);
        for (double& value : projected_values)
        {value = std::ldexp(value, -projection_exponent);}
        // Calculate the area-weighted centre projection.
        Expansion weighted_projection;
        for (std::size_t i = 1; i + 1 < count; ++i)
        {
            const double weight = triangle_areas[i - 1] / area;
            const double triangle_projection = (projected_values[0] + projected_values[i] + projected_values[i + 1]) / 3.0;
            weighted_projection = grow_expansion(weighted_projection, weight * triangle_projection);
        }
        const double centre_projection = estimate_expansion(weighted_projection);
        double maximum_distance = 0.0;
        for (const double projection : projected_values)
        {maximum_distance = std::max(maximum_distance, std::abs(projection - centre_projection));}
        // Separate the physical area exponent for square-root scaling.
        int length_scale_exponent = common_area_exponent / 2;
        int remainder = common_area_exponent - 2 * length_scale_exponent;
        if (remainder < 0)
        {
            --length_scale_exponent;
            remainder += 2;
        }
        const double length = std::sqrt(std::ldexp(area, remainder));
        // Separate mantissas and exponents before normalisation.
        int magnitude_exponent = 0;
        int length_exponent = 0;
        const double magnitude_mantissa = std::frexp(magnitude, &magnitude_exponent);
        const double length_mantissa = std::frexp(length, &length_exponent);
        const double planarity_mantissa = (maximum_distance / magnitude_mantissa) / length_mantissa;
        const int planarity_exponent = projection_exponent + volume_exponent - common_area_exponent - magnitude_exponent - length_scale_exponent - length_exponent;
        const double planarity = std::ldexp(planarity_mantissa, planarity_exponent);
        if (!std::isfinite(planarity))
        {throw std::invalid_argument("Invalid face planarity error.");}
        return planarity;
    }

    // Fast path for axis-aligned planar faces.
    bool is_axis_aligned_planar(const std::vector<mathematics::Vector<3>>& vertices)
    {
        for (std::size_t d = 0; d < 3; ++d)
        {
            const double reference = vertices[0][d];
            bool constant_coordinate = true;
            for (const auto& vertex : vertices)
            {
                if (vertex[d] != reference)
                {
                    constant_coordinate = false;
                    break;
                }
            }
            if (constant_coordinate){return true;}
        }
        return false;
    }

    ////////// Face Quality //////////
    template <std::size_t D, typename Cells, typename Faces, typename Normals, typename Owners, typename Neighbours, typename Angles, typename Skewness>
    void compute_face_quality_impl(
        const Cells& cells,
        const Faces& faces,
        const Normals& normals,
        const Owners& owners,
        const Neighbours& neighbours,
        Angles& angles,
        Skewness& skewness
    )
    {
        using namespace mathematics;
        const double radians_to_degrees = 180.0 / std::acos(-1.0);
        constexpr double tolerance = 1e-12;
        for (py::ssize_t f = 0; f < faces.shape(0); ++f)
        {
            const auto p = owners(f);
            const auto n = neighbours(f);
            Vector<D> owner_centre{};
            Vector<D> neighbour_centre{};
            Vector<D> face_centre{};
            Vector<D> normal{};
            // Collect face and cell geometry.
            for (std::size_t i = 0; i < D; ++i)
            {
                owner_centre[i] = cells(p, i);
                face_centre[i] = faces(f, i);
                normal[i] = normals(f, i);
                neighbour_centre[i] = n >= 0 ? cells(n, i) : face_centre[i];
            }
            // Calculate independently scaled displacements.
            const auto r = scaled_displacement(owner_centre, face_centre);
            const auto d = n >= 0 ? scaled_displacement(owner_centre, neighbour_centre): r;
            const double characteristic_length = vector_norm(d.vector);
            if (!std::isfinite(characteristic_length) || characteristic_length <= 0.0)
            {throw std::invalid_argument("Invalid face geometry.");}
            const double numerator = compensated_dot_product(r.vector, normal);
            const double denominator = compensated_dot_product(d.vector, normal);
            if (!std::isfinite(numerator) || !std::isfinite(denominator))
            {throw std::invalid_argument("Invalid face projection.");}
            // Non-orthogonality.
            const double cosine = denominator / characteristic_length;
            angles(f) = std::acos(std::clamp(cosine, -1.0, 1.0)) * radians_to_degrees;
            Vector<D> offset{};
            if (n >= 0)
            {
                // Detect nearly parallel centre-to-centre lines.
                if (std::abs(cosine) <= tolerance)
                {
                    skewness(f) = std::numeric_limits<double>::infinity();
                    continue;
                }
                // Calculate the scaled intersection offset.
                const double lambda = numerator / denominator;
                for (std::size_t i = 0; i < D; ++i)
                {offset[i] = std::fma(-lambda, d.vector[i], r.vector[i]);}
            }
            else
            {
                // Project the owner centre onto the boundary plane.
                for (std::size_t i = 0; i < D; ++i)
                {offset[i] = std::fma(-numerator, normal[i], r.vector[i]);}
            }
            // Calculate the dimensionless skewness.
            const double skewness_length = vector_norm(offset);
            const double skewness_value = std::ldexp(skewness_length / characteristic_length, r.exponent - d.exponent);
            if (!std::isfinite(skewness_value))
            {throw std::invalid_argument("Invalid face skewness.");}
            skewness(f) = skewness_value;
        }
    }

    ////////// Geometric Degeneracy //////////
    template <std::size_t D, typename Points, typename Indices, typename Offsets, typename Measures, typename Ratios>
    void compute_degeneracy_ratios(
        const Points& points,
        const Indices& indices,
        const Offsets& offsets,
        const Measures& measures,
        Ratios& ratios,
        std::size_t intrinsic_dimension
    )
    {
        using namespace mathematics;
        for (py::ssize_t i = 0; i < measures.shape(0); ++i)
        {
            const double measure = measures(i);
            if (!std::isfinite(measure) || measure <= 0.0)
            {throw std::invalid_argument("Invalid geometric measure.");}
            ScaledNorm length{0.0, 0};
            // Calculate the maximum pairwise vertex separation.
            for (auto a = offsets(i); a < offsets(i + 1); ++a)
            {
                Vector<D> point_a{};
                for (std::size_t d = 0; d < D; ++d)
                {point_a[d] = points(indices(a), d);}
                for (auto b = a + 1; b < offsets(i + 1); ++b)
                {
                    Vector<D> point_b{};
                    for (std::size_t d = 0; d < D; ++d)
                    {point_b[d] = points(indices(b), d);}
                    const auto distance = scaled_distance(point_a, point_b);
                    length = std::max(length, distance);
                }
            }
            if (!std::isfinite(length.mantissa) || length.mantissa <= 0.0)
            {throw std::invalid_argument("Invalid characteristic length.");}
            // Separate the geometric measure into mantissa and exponent.
            int measure_exponent = 0;
            const double measure_mantissa = std::frexp(measure, &measure_exponent);
            double ratio_mantissa = measure_mantissa;
            for (std::size_t d = 0; d < intrinsic_dimension; ++d)
            {ratio_mantissa /= length.mantissa;}
            const int ratio_exponent = measure_exponent - static_cast<int>(intrinsic_dimension) * length.exponent;
            // Restore the dimensionless ratio.
            const double ratio = std::ldexp(ratio_mantissa, ratio_exponent);
            if (!std::isfinite(ratio))
            {throw std::invalid_argument("Invalid geometric degeneracy ratio.");}
            ratios(i) = ratio;
        }
    }

    ////////// Cell Aspect Ratio //////////
    template <std::size_t D, typename Points, typename Indices, typename Offsets>
    void compute_face_edge_extrema(
        const Points& points,
        const Indices& indices,
        const Offsets& offsets,
        std::vector<mathematics::ScaledNorm>& min_lengths,
        std::vector<mathematics::ScaledNorm>& max_lengths
    )
    {
        using namespace mathematics;
        for (py::ssize_t f = 0; f < offsets.shape(0) - 1; ++f)
        {
            const auto start = offsets(f);
            const auto end = offsets(f + 1);
            const auto count = end - start;
            ScaledNorm min_length{0.5, std::numeric_limits<int>::max()};
            ScaledNorm max_length{0.0, 0};
            // A two-dimensional face contains a single edge.
            const auto n_edges = D == 2 ? 1 : count;
            for (py::ssize_t i = 0; i < n_edges; ++i)
                {
                    const auto a = indices(start + i);
                    const auto b = indices(start + (i + 1) % count);
                    Vector<D> point_a{};
                    Vector<D> point_b{};
                    for (std::size_t d = 0; d < D; ++d)
                    {
                        point_a[d] = points(a, d);
                        point_b[d] = points(b, d);
                    }
                    const auto length = scaled_distance(point_a, point_b);
                    if (!std::isfinite(length.mantissa) || length.mantissa <= 0.0)
                    {throw std::invalid_argument("Invalid face edge length.");}
                    min_length = std::min(min_length, length);
                    max_length = std::max(max_length, length);
                }
            min_lengths[f] = min_length;
            max_lengths[f] = max_length;
        }
    }
}

py::tuple compute_face_quality(
    py::array_t<double, py::array::c_style> cell_centres,
    py::array_t<double, py::array::c_style> face_centres,
    py::array_t<double, py::array::c_style> face_normals,
    py::array_t<py::ssize_t, py::array::c_style> owner,
    py::array_t<py::ssize_t, py::array::c_style> neighbour
) {
    // Validate cell and face centre coordinates.
    validate_points(cell_centres);
    validate_points(face_centres);
    const auto n_cells = cell_centres.shape(0);
    const auto n_faces = face_centres.shape(0);
    const auto dimension = cell_centres.shape(1);
    // Validate spatial dimension consistency.
    if (face_centres.shape(1) != dimension)
    {throw std::invalid_argument("Inconsistent mesh array dimensions.");}
    // Validate face normals and ownership.
    validate_unit_normals(face_normals, n_faces, dimension);
    validate_face_ownership(owner, neighbour, n_cells, n_faces);
    // Access validated mesh arrays.
    const auto cells = cell_centres.unchecked<2>();
    const auto faces = face_centres.unchecked<2>();
    const auto normals = face_normals.unchecked<2>();
    const auto owners = owner.unchecked<1>();
    const auto neighbours = neighbour.unchecked<1>();
    py::array_t<double> angles(n_faces);
    py::array_t<double> skewness(n_faces);
    auto angle_result = angles.mutable_unchecked<1>();
    auto skewness_result = skewness.mutable_unchecked<1>();
    // Dispatch according to the spatial dimension.
    if (dimension == 2)
    {compute_face_quality_impl<2>(cells, faces, normals, owners, neighbours, angle_result, skewness_result);}
    else
    {compute_face_quality_impl<3>(cells, faces, normals, owners, neighbours, angle_result, skewness_result);}
    return py::make_tuple(angles, skewness);
}

py::tuple compute_cell_quality(
    py::array_t<double, py::array::c_style> cell_volumes,
    py::array_t<double, py::array::c_style> face_areas,
    py::array_t<double, py::array::c_style> face_area_vectors,
    py::array_t<py::ssize_t, py::array::c_style> owner,
    py::array_t<py::ssize_t, py::array::c_style> neighbour
) {
    // Validate mesh array dimensions.
    if (cell_volumes.ndim() != 1 || face_areas.ndim() != 1 || face_area_vectors.ndim() != 2)
    {throw std::invalid_argument("Invalid mesh array dimensions.");}
    const auto n_cells = cell_volumes.shape(0);
    const auto n_faces = face_areas.shape(0);
    const auto dimension = face_area_vectors.shape(1);
    validate_dimension(dimension);
    // Reject empty mesh geometry.
    if (n_cells <= 0 || n_faces <= 0)
    {throw std::invalid_argument("Empty mesh geometry.");}
    // Validate face area vector dimensions.
    if (face_area_vectors.shape(0) != n_faces)
    {throw std::invalid_argument("Inconsistent mesh array dimensions.");}
    validate_face_ownership(owner, neighbour, n_cells, n_faces); // Validate face ownership.
    validate_face_area_consistency(face_areas, face_area_vectors); // Validate scalar and oriented face measures.
    // Access validated mesh arrays.
    const auto volumes = cell_volumes.unchecked<1>();
    const auto areas = face_areas.unchecked<1>();
    const auto area_vectors = face_area_vectors.unchecked<2>();
    const auto owners = owner.unchecked<1>();
    const auto neighbours = neighbour.unchecked<1>();
    py::array_t<double> closure_errors(n_cells);
    py::array_t<double> compactness(n_cells);
    auto closure_result = closure_errors.mutable_unchecked<1>();
    auto compactness_result = compactness.mutable_unchecked<1>();
    using namespace mathematics;
    // Determine the maximum face measure for each cell.
    std::vector<double> cell_scales(n_cells, 0.0);
    for (py::ssize_t f = 0; f < n_faces; ++f)
    {
        const auto p = owners(f);
        const auto n = neighbours(f);
        double face_scale = areas(f);
        for (py::ssize_t i = 0; i < dimension; ++i)
        {face_scale = std::max(face_scale, std::abs(area_vectors(f, i)));}
        cell_scales[p] = std::max(cell_scales[p], face_scale);
        if (n >= 0)
        {cell_scales[n] = std::max(cell_scales[n], face_scale);}
    }
    // Determine a binary scaling exponent for each cell.
    std::vector<int> cell_exponents(n_cells, 0);
    for (py::ssize_t c = 0; c < n_cells; ++c)
    {
        if (cell_scales[c] <= 0.0)
        {throw std::invalid_argument("Invalid cell boundary measure.");}
        std::frexp(cell_scales[c], &cell_exponents[c]);
    }
    // Accumulate scaled scalar and oriented face measures.
    std::vector<Expansion> area_sums(n_cells);
    std::vector<Expansion> area_vector_sums(n_cells * dimension);
    // Accumulate a face contribution to a cell.
    const auto accumulate_face = [&](py::ssize_t c, py::ssize_t f, double orientation)
    {
        const int exponent = cell_exponents[c];
        const double scaled_area = std::ldexp(areas(f), -exponent);
        area_sums[c] = grow_expansion(area_sums[c], scaled_area);
        for (py::ssize_t i = 0; i < dimension; ++i)
        {
            const auto index = c * dimension + i;
            const double component = std::ldexp(area_vectors(f, i), -exponent);
            area_vector_sums[index] = grow_expansion(area_vector_sums[index], orientation * component);
        }
    };
    // Accumulate owner and neighbour contributions.
    for (py::ssize_t f = 0; f < n_faces; ++f)
    {
        accumulate_face(owners(f), f, 1.0);
        if (neighbours(f) >= 0)
        {accumulate_face(neighbours(f), f, -1.0);}
    }
    const double pi = std::acos(-1.0);
    // Calculate cell quality metrics.
    for (py::ssize_t c = 0; c < n_cells; ++c)
    {
        const double volume = volumes(c);
        const double scaled_total_area = estimate_expansion(area_sums[c]);
        if (!std::isfinite(volume) || volume <= 0.0 || !std::isfinite(scaled_total_area) || scaled_total_area <= 0.0)
        {throw std::invalid_argument("Invalid cell geometry.");}
        // Cell closure.
        double closure = 0.0;
        for (py::ssize_t i = 0; i < dimension; ++i)
        {
            const auto index = c * dimension + i;
            const double component = estimate_expansion(area_vector_sums[index]) / scaled_total_area;
            closure = std::hypot(closure, component);
        }
        if (!std::isfinite(closure))
        {throw std::invalid_argument("Invalid cell closure error.");}
        closure_result(c) = closure;
        // Separate mantissas and exponents.
        int volume_exponent = 0;
        int area_exponent = 0;
        const double volume_mantissa = std::frexp(volume, &volume_exponent);
        const double area_mantissa = std::frexp(scaled_total_area, &area_exponent);
        // Recover the physical boundary measure exponent.
        area_exponent += cell_exponents[c];
        double compactness_mantissa;
        int compactness_exponent;
        if (dimension == 2)
        {
            // Q = 4*pi*A/P^2
            compactness_mantissa = 4.0 * pi * volume_mantissa / (area_mantissa * area_mantissa);
            compactness_exponent = volume_exponent - 2 * area_exponent;
        }
        else
        {
            // Q = 36*pi*V^2/A^3
            compactness_mantissa = 36.0 * pi * volume_mantissa * volume_mantissa/ (area_mantissa * area_mantissa * area_mantissa);
            compactness_exponent = 2 * volume_exponent - 3 * area_exponent;
        }
        // Restore the dimensionless compactness.
        const double compactness_value = std::ldexp(compactness_mantissa, compactness_exponent);
        if (!std::isfinite(compactness_value))
        {throw std::invalid_argument("Invalid cell compactness.");}
        compactness_result(c) = compactness_value;
    }
    return py::make_tuple(closure_errors, compactness);
}

////////// Face Shape Quality //////////
py::tuple compute_face_shape_quality(
    py::array_t<double, py::array::c_style> points,
    py::array_t<py::ssize_t, py::array::c_style> face_connectivity,
    py::array_t<py::ssize_t, py::array::c_style> face_offsets,
    py::array_t<double, py::array::c_style> face_areas,
    py::array_t<double, py::array::c_style> face_centres,
    py::array_t<double, py::array::c_style> face_normals
)
{
    using namespace mathematics;
    // Validate point and face centre coordinates.
    validate_points(points);
    validate_points(face_centres);
    const auto n_points = points.shape(0);
    const auto dimension = points.shape(1);
    // Validate face connectivity.
    validate_face_connectivity(face_connectivity, face_offsets, n_points, dimension);
    const auto n_faces = face_offsets.size() - 1;
    // Validate face geometry array dimensions.
    if (face_areas.ndim() != 1 || face_areas.shape(0) != n_faces || face_centres.shape(0) != n_faces || face_centres.shape(1) != dimension)
    {throw std::invalid_argument("Inconsistent mesh array dimensions.");}
    // Validate face normals.
    validate_unit_normals(face_normals, n_faces, dimension);
    // Access validated mesh arrays.
    const auto vertices = points.unchecked<2>();
    const auto connectivity = face_connectivity.unchecked<1>();
    const auto offsets = face_offsets.unchecked<1>();
    const auto areas = face_areas.unchecked<1>();
    const auto normals = face_normals.unchecked<2>();
    py::array_t<double> planarity_errors(n_faces);
    py::array_t<double> convexity_errors(n_faces);
    auto planarity_result = planarity_errors.mutable_unchecked<1>();
    auto convexity_result = convexity_errors.mutable_unchecked<1>();
    for (py::ssize_t f = 0; f < n_faces; ++f)
    {
        planarity_result(f) = 0.0;
        convexity_result(f) = 0.0;
        if (!std::isfinite(areas(f)) || areas(f) <= 0.0)
        {throw std::invalid_argument("Invalid face measure.");}
    }
    // Two-dimensional faces are line segments.
    if (dimension == 2)
    {return py::make_tuple(planarity_errors, convexity_errors);}
    // Reuse vertex and edge storage across polygonal faces.
    std::vector<Vector<3>> unit_edges;
    std::vector<Vector<3>> face_vertices;
    for (py::ssize_t f = 0; f < n_faces; ++f)
    {
        const auto start = offsets(f);
        const auto count = offsets(f + 1) - start;
        // Non-degenerate triangular faces are planar and convex.
        if (count == 3) {continue;}
        const Vector<3> normal = {normals(f, 0), normals(f, 1), normals(f, 2)};
        double convexity_error = 0.0;
        unit_edges.resize(count);
        face_vertices.resize(count);
        // Collect face vertices.
        for (py::ssize_t i = 0; i < count; ++i)
        {
            const auto current = connectivity(start + i);
            face_vertices[i] = {vertices(current, 0), vertices(current, 1), vertices(current, 2)};
        }
        // Normalise scaled edges before calculating turning measures.
        for (py::ssize_t i = 0; i < count; ++i)
        {
            const auto edge = scaled_displacement(face_vertices[i], face_vertices[(i + 1) % count]);
            unit_edges[i] = normalise_vector(edge.vector);
        }
        // Face planarity.
        if (is_axis_aligned_planar(face_vertices))
            {planarity_result(f) = 0.0;}
        else
            {planarity_result(f) = compute_robust_face_planarity(face_vertices);}
        // Negative turning measures indicate concavity.
        for (py::ssize_t i = 0; i < count; ++i)
        {
            const double turning_measure = dot_product(cross_product(unit_edges[i], unit_edges[(i + 1) % count]), normal);
            if (!std::isfinite(turning_measure)) {throw std::invalid_argument("Invalid face turning measure.");}
            convexity_error = std::max(convexity_error, -turning_measure);
        }
        convexity_result(f) = convexity_error;
    }
    return py::make_tuple(planarity_errors, convexity_errors);
}

////////// Geometric Degeneracy //////////
py::tuple compute_geometric_degeneracy(
    py::array_t<double, py::array::c_style> points,
    py::array_t<py::ssize_t, py::array::c_style> cell_connectivity,
    py::array_t<py::ssize_t, py::array::c_style> cell_offsets,
    py::array_t<py::ssize_t, py::array::c_style> face_connectivity,
    py::array_t<py::ssize_t, py::array::c_style> face_offsets,
    py::array_t<double, py::array::c_style> cell_volumes,
    py::array_t<double, py::array::c_style> face_areas
)
{
    // Validate point coordinates.
    validate_points(points);
    const auto dimension = points.shape(1);
    const auto n_points = points.shape(0);
    // Validate geometric measure dimensions.
    if (cell_volumes.ndim() != 1 || face_areas.ndim() != 1)
    {throw std::invalid_argument("Invalid geometric measure dimensions.");}
    const auto n_cells = cell_volumes.shape(0);
    const auto n_faces = face_areas.shape(0);
    // Reject empty mesh geometry.
    if (n_cells <= 0 || n_faces <= 0)
    {throw std::invalid_argument("Empty mesh geometry.");}
    // Validate cell and face connectivity.
    validate_connectivity(cell_connectivity, cell_offsets, n_points, dimension + 1);
    validate_face_connectivity(face_connectivity, face_offsets, n_points, dimension);
    // Validate connectivity and geometry consistency.
    if (cell_offsets.size() - 1 != n_cells || face_offsets.size() - 1 != n_faces)
    {throw std::invalid_argument("Inconsistent mesh array dimensions.");}
    // Access validated mesh arrays.
    const auto coordinates = points.unchecked<2>();
    const auto ci = cell_connectivity.unchecked<1>();
    const auto co = cell_offsets.unchecked<1>();
    const auto fi = face_connectivity.unchecked<1>();
    const auto fo = face_offsets.unchecked<1>();
    const auto volumes = cell_volumes.unchecked<1>();
    const auto areas = face_areas.unchecked<1>();
    py::array_t<double> cell_ratios(n_cells);
    py::array_t<double> face_ratios(n_faces);
    auto cr = cell_ratios.mutable_unchecked<1>();
    auto fr = face_ratios.mutable_unchecked<1>();
    if (dimension == 2)
    {
        compute_degeneracy_ratios<2>(coordinates, ci, co, volumes, cr, 2);
        compute_degeneracy_ratios<2>(coordinates, fi, fo, areas, fr, 1);
    }
    else
    {
        compute_degeneracy_ratios<3>(coordinates, ci, co, volumes, cr, 3);
        compute_degeneracy_ratios<3>(coordinates, fi, fo, areas, fr, 2);
    }
    return py::make_tuple(cell_ratios, face_ratios);
}

////////// Cell Aspect Ratio //////////
py::array_t<double> compute_cell_aspect_ratio(
    py::array_t<double, py::array::c_style> points,
    py::array_t<py::ssize_t, py::array::c_style> face_connectivity,
    py::array_t<py::ssize_t, py::array::c_style> face_offsets,
    py::array_t<py::ssize_t, py::array::c_style> cell_face_connectivity,
    py::array_t<py::ssize_t, py::array::c_style> cell_face_offsets
)
{
    // Validate point coordinates.
    validate_points(points);
    const auto dimension = points.shape(1);
    const auto n_points = points.shape(0);
    // Validate face connectivity.
    validate_face_connectivity(face_connectivity, face_offsets, n_points, dimension);
    const auto n_faces = face_offsets.size() - 1;
    // Validate cell-face connectivity.
    validate_connectivity(cell_face_connectivity, cell_face_offsets, n_faces, dimension + 1);
    const auto n_cells = cell_face_offsets.size() - 1;
    // Access validated mesh arrays.
    const auto coordinates = points.unchecked<2>();
    const auto fi = face_connectivity.unchecked<1>();
    const auto fo = face_offsets.unchecked<1>();
    const auto cfi = cell_face_connectivity.unchecked<1>();
    const auto cfo = cell_face_offsets.unchecked<1>();
    using namespace mathematics;
    std::vector<ScaledNorm> min_lengths(n_faces);
    std::vector<ScaledNorm> max_lengths(n_faces);
    // Compute edge length extrema for each face.
    if (dimension == 2)
    {compute_face_edge_extrema<2>(coordinates, fi, fo, min_lengths, max_lengths);}
    else
    {compute_face_edge_extrema<3>(coordinates, fi, fo, min_lengths, max_lengths);}
    py::array_t<double> aspect_ratios(n_cells);
    auto ratios = aspect_ratios.mutable_unchecked<1>();
    // Aggregate face edge extrema for each cell.
    for (py::ssize_t c = 0; c < n_cells; ++c)
    {
        ScaledNorm min_length{0.5, std::numeric_limits<int>::max()};
        ScaledNorm max_length{0.0, 0};
        for (auto i = cfo(c); i < cfo(c + 1); ++i)
        {
            const auto face = cfi(i);
            min_length = std::min(min_length, min_lengths[face]);
            max_length = std::max(max_length, max_lengths[face]);
        }
        // Restore the combined exponent only after division.
        const double ratio_mantissa = max_length.mantissa / min_length.mantissa;
        const int ratio_exponent = max_length.exponent - min_length.exponent;
        const double ratio = std::ldexp(ratio_mantissa, ratio_exponent);
        if (!std::isfinite(ratio) || ratio < 1.0)
        {throw std::invalid_argument("Invalid cell aspect ratio.");}
        ratios(c) = ratio;
    }
    return aspect_ratios;
}
