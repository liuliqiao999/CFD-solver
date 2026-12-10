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
        {
            scaled_vertices[i] = scale_coordinates(vertices[i], exponents);
        }
        // Construct exact local coordinates.
        std::vector<ExpansionVector3> local(count);
        const auto& origin = scaled_vertices[0];
        for (std::size_t i = 0; i < count; ++i)
        {
            local[i] = expansion_vector_difference(scaled_vertices[i], origin);
        }
        // Construct exact triangle and total area vectors.
        const auto [triangle_vectors, area_vector] = compute_fan_area_vectors(count, [&](std::size_t i) -> const ExpansionVector3& {return local[i];});
        // Determine a common physical area-vector scale.
        const int common_area_exponent = common_vector_exponent(triangle_vectors, area_exponents);
        // Calculate triangle areas in a common physical scale.
        const auto [triangle_areas, total_area] =
        compute_normalised_simplex_areas(triangle_vectors, area_exponents, common_area_exponent, 0.5);
        const double area = estimate_expansion(total_area);
        const double magnitude = vector_norm(normalise_expansion_vector(area_vector, area_exponents, common_area_exponent));
        if (!std::isfinite(area) || area <= 0.0 || !std::isfinite(magnitude) || magnitude <= 0.0)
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
        {
            value = std::ldexp(value, -projection_exponent);
        }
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
        {
            maximum_distance = std::max(maximum_distance, std::abs(projection - centre_projection));
        }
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

    ////////// Geometric Degeneracy //////////
    template <std::size_t D, typename Points, typename Indices, typename Offsets, typename Measures, typename Ratios>
    void compute_degeneracy_ratios(
        const Points& points, const Indices& indices,
        const Offsets& offsets, const Measures& measures,
        Ratios& ratios, std::size_t intrinsic_dimension
    )
    {
        using namespace mathematics;
        for (py::ssize_t i = 0; i < measures.shape(0); ++i)
        {
            const double measure = measures(i);
            if (!std::isfinite(measure) || measure <= 0.0) {throw std::invalid_argument("Invalid geometric measure.");}
            double length = 0.0;
            // Calculate the maximum pairwise vertex separation.
            for (auto a = offsets(i); a < offsets(i + 1); ++a)
            {
                for (auto b = a + 1; b < offsets(i + 1); ++b)
                {
                    Vector<D> displacement{};
                    for (std::size_t d = 0; d < D; ++d)
                    {displacement[d] = points(indices(b), d) - points(indices(a), d);}
                    const double distance = vector_norm(displacement);
                    if (!std::isfinite(distance)) {throw std::invalid_argument("Invalid vertex separation.");}
                    length = std::max(length, distance);
                }
            }
            if (!std::isfinite(length) || length <= 0.0)
            {throw std::invalid_argument("Invalid characteristic length.");}
            // Separate mantissas and exponents to avoid intermediate
            // overflow, underflow and premature subnormal rounding.
            int measure_exponent = 0;
            int length_exponent = 0;
            const double measure_mantissa = std::frexp(measure, &measure_exponent);
            const double length_mantissa = std::frexp(length, &length_exponent);
            double ratio_mantissa = measure_mantissa;
            for (std::size_t d = 0; d < intrinsic_dimension; ++d) {ratio_mantissa /= length_mantissa;}
            const int ratio_exponent = measure_exponent - static_cast<int>(intrinsic_dimension) * length_exponent;
            // Apply the combined exponent only after normalisation.
            const double ratio = std::ldexp(ratio_mantissa, ratio_exponent);
            if (!std::isfinite(ratio)) {throw std::invalid_argument("Invalid geometric degeneracy ratio.");}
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
                Vector<D> displacement{};
                for (std::size_t d = 0; d < D; ++d)
                {displacement[d] = points(b, d) - points(a, d);}
                const auto length = scaled_vector_norm(displacement);
                if (length.mantissa <= 0.0)
                {throw std::invalid_argument("Invalid face edge length.");}
                // Preserve rejection of unrepresentable edge lengths.
                if (!std::isfinite(std::ldexp(length.mantissa, length.exponent)))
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
    auto cells = cell_centres.unchecked<2>();
    auto faces = face_centres.unchecked<2>();
    auto normals = face_normals.unchecked<2>();
    auto owners = owner.unchecked<1>();
    auto neighbours = neighbour.unchecked<1>();
    const auto n_cells = cells.shape(0);
    const auto n_faces = faces.shape(0);
    const auto dimension = cells.shape(1);
    // Validate array dimensions and sizes
    validate_dimension(dimension);
    if (faces.shape(1) != dimension || normals.shape(1) != dimension || normals.shape(0) != n_faces || owners.shape(0) != n_faces || neighbours.shape(0) != n_faces)
        {throw std::invalid_argument("Inconsistent mesh array dimensions.");}
    py::array_t<double> angles(n_faces);
    py::array_t<double> skewness(n_faces);
    auto angle_result = angles.mutable_unchecked<1>();
    auto skewness_result = skewness.mutable_unchecked<1>();
    const double radians_to_degrees = 180.0 / std::acos(-1.0);
    const double tolerance = 1e-12;
    for (py::ssize_t f = 0; f < n_faces; ++f) {
        const auto p = owners(f);
        const auto n = neighbours(f);
        // Validate owner and neighbour indices
        validate_face_ownership(p, n, n_cells);
        double displacement[3] = {};
        double face_displacement[3] = {};
        double distance_squared = 0.0;
        double numerator = 0.0;
        double denominator = 0.0;
        // Calculate shared geometric quantities
        for (py::ssize_t i = 0; i < dimension; ++i)
        {
            face_displacement[i] = faces(f, i) - cells(p, i);
            displacement[i] = n >= 0
                ? cells(n, i) - cells(p, i)
                : face_displacement[i];
            distance_squared += displacement[i] * displacement[i];
            numerator += face_displacement[i] * normals(f, i);
            denominator += displacement[i] * normals(f, i);
        }
        if (!std::isfinite(distance_squared) || distance_squared <= 0.0 || !std::isfinite(numerator) || !std::isfinite(denominator))
        {throw std::invalid_argument("Invalid face geometry.");}
        const double characteristic_length = std::sqrt(distance_squared);
        // Non-orthogonality
        const double cosine = denominator / characteristic_length;
        angle_result(f) = std::acos(std::clamp(cosine, -1.0, 1.0)) * radians_to_degrees;
        // Skewness
        double skewness_squared = 0.0;
        if (n >= 0)
        {
            // Detect nearly parallel centre-to-centre lines
            // using a dimensionless angular tolerance
            if (std::abs(denominator) <= tolerance * characteristic_length)
            {
                skewness_result(f) =std::numeric_limits<double>::infinity();
                continue;
            }
            // Calculate the intersection with the face plane
            const double lambda = numerator / denominator;
            for (py::ssize_t i = 0; i < dimension; ++i)
            {
                const double offset = face_displacement[i] - lambda * displacement[i];
                skewness_squared += offset * offset;
            }
        }
        else
        {
            // Project the owner cell centre onto the boundary face plane
            for (py::ssize_t i = 0; i < dimension; ++i)
            {
                const double offset = face_displacement[i] - numerator * normals(f, i);
                skewness_squared += offset * offset;
            }
        }
        // Normalise by the characteristic distance to obtain a dimensionless, scale-independent skewness measure
        skewness_result(f) = std::sqrt(skewness_squared) / characteristic_length;
    }
    return py::make_tuple(angles, skewness);
}

py::tuple compute_cell_quality(
    py::array_t<double, py::array::c_style> cell_volumes,
    py::array_t<double, py::array::c_style> face_areas,
    py::array_t<double, py::array::c_style> face_area_vectors,
    py::array_t<py::ssize_t, py::array::c_style> owner,
    py::array_t<py::ssize_t, py::array::c_style> neighbour
) {
    auto volumes = cell_volumes.unchecked<1>();
    auto areas = face_areas.unchecked<1>();
    auto area_vectors = face_area_vectors.unchecked<2>();
    auto owners = owner.unchecked<1>();
    auto neighbours = neighbour.unchecked<1>();

    const auto n_cells = volumes.shape(0);
    const auto n_faces = areas.shape(0);
    const auto dimension = area_vectors.shape(1);
    // Validate array dimensions and sizes
    validate_dimension(dimension);
    if (area_vectors.shape(0) != n_faces || owners.shape(0) != n_faces ||neighbours.shape(0) != n_faces)
    {throw std::invalid_argument("Inconsistent mesh array dimensions.");}
    py::array_t<double> closure_errors(n_cells);
    py::array_t<double> compactness(n_cells);
    auto closure_result = closure_errors.mutable_unchecked<1>();
    auto compactness_result = compactness.mutable_unchecked<1>();
    // Store accumulated outward area vectors in contiguous memory
    std::vector<double> area_vector_sums(n_cells * dimension, 0.0);
    // Temporarily use the compactness array to store
    // the total boundary measure of each cell
    for (py::ssize_t c = 0; c < n_cells; ++c) {compactness_result(c) = 0.0;}
    // Accumulate scalar and oriented face measures
    for (py::ssize_t f = 0; f < n_faces; ++f) {
        const auto p = owners(f);
        const auto n = neighbours(f);
        // Validate owner and neighbour indices
        validate_face_ownership(p, n, n_cells);
        const double area = areas(f);
        if (!std::isfinite(area) || area <= 0.0)
        {throw std::invalid_argument("Invalid face measure."); }
        // Accumulate scalar face measures
        compactness_result(p) += area;
        if (n >= 0)
        {compactness_result(n) += area;}
        // Accumulate outward face area vectors
        for (py::ssize_t i = 0; i < dimension; ++i) {
            const double component = area_vectors(f, i);
            if (!std::isfinite(component))
            {throw std::invalid_argument("Invalid face area vector.");}
            // Global face orientation follows the owner
            area_vector_sums[p * dimension + i] += component;
            // The neighbour uses the opposite orientation
            if (n >= 0)
            {area_vector_sums[n * dimension + i] -= component;}
        }
    }
    const double pi = std::acos(-1.0);
    // Calculate cell quality metrics
    for (py::ssize_t c = 0; c < n_cells; ++c) {
        const double volume = volumes(c);
        const double total_area = compactness_result(c);
        if (!std::isfinite(volume) || volume <= 0.0 || !std::isfinite(total_area) || total_area <= 0.0)
        {throw std::invalid_argument("Invalid cell geometry.");}
        // Cell closure
        double closure_squared = 0.0;
        for (py::ssize_t i = 0; i < dimension; ++i)
        {
            // Normalise by the total boundary measure to obtain a dimensionless, scale-independent closure error
            const double component = area_vector_sums[c * dimension + i] / total_area;
            closure_squared += component * component;
        }
        closure_result(c) = std::sqrt(closure_squared);
        // Cell compactness
        // Normalise the cell measure by its boundary measure to obtain a dimensionless, scale-independent compactness
        if (dimension == 2)
        {compactness_result(c) = 4.0 * pi * (volume / total_area) / total_area;}
        else
        {
            const double ratio = (volume / total_area) / std::sqrt(total_area);
            compactness_result(c) = 36.0 * pi * ratio * ratio;
        }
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
    auto vertices = points.unchecked<2>();
    auto connectivity = face_connectivity.unchecked<1>();
    auto offsets = face_offsets.unchecked<1>();
    auto areas = face_areas.unchecked<1>();
    auto centres = face_centres.unchecked<2>();
    auto normals = face_normals.unchecked<2>();
    const auto n_points = vertices.shape(0);
    const auto dimension = vertices.shape(1);
    const auto n_faces = areas.shape(0);
    validate_dimension(dimension);
    if (n_points <= 0 || n_faces <= 0)
    {throw std::invalid_argument("Empty mesh geometry.");}
    if (centres.shape(0) != n_faces || normals.shape(0) != n_faces ||
        centres.shape(1) != dimension || normals.shape(1) != dimension ||
        offsets.shape(0) - 1 != n_faces)
    {throw std::invalid_argument("Inconsistent mesh array dimensions.");}
    validate_points(points);
    validate_face_connectivity(face_connectivity, face_offsets, n_points, dimension);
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
        for (py::ssize_t d = 0; d < dimension; ++d)
        {
            if (!std::isfinite(centres(f, d)) || !std::isfinite(normals(f, d)))
            {throw std::invalid_argument("Invalid face geometry.");}
        }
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
        // Normalise edges before calculating turning measures.
        for (py::ssize_t i = 0; i < count; ++i)
        {
            const auto edge = face_vertices[(i + 1) % count] - face_vertices[i];
            const double length = vector_norm(edge);
            if (!std::isfinite(length) || length <= 0.0) {throw std::invalid_argument("Invalid face edge length.");}
            unit_edges[i] = edge / length;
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
    auto coordinates = points.unchecked<2>();
    auto ci = cell_connectivity.unchecked<1>();
    auto co = cell_offsets.unchecked<1>();
    auto fi = face_connectivity.unchecked<1>();
    auto fo = face_offsets.unchecked<1>();
    auto volumes = cell_volumes.unchecked<1>();
    auto areas = face_areas.unchecked<1>();
    const auto dimension = coordinates.shape(1);
    const auto n_points = coordinates.shape(0);
    const auto n_cells = volumes.shape(0);
    const auto n_faces = areas.shape(0);
    validate_dimension(dimension);
    if (n_points <= 0 || n_cells <= 0 || n_faces <= 0)
    {throw std::invalid_argument("Empty mesh geometry.");}
    if (co.shape(0) - 1 != n_cells || fo.shape(0) - 1 != n_faces)
    {throw std::invalid_argument("Inconsistent mesh array dimensions.");}
    validate_points(points);
    validate_connectivity(cell_connectivity, cell_offsets, n_points, dimension + 1);
    validate_face_connectivity(face_connectivity, face_offsets, n_points, dimension);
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
    auto coordinates = points.unchecked<2>();
    auto fi = face_connectivity.unchecked<1>();
    auto fo = face_offsets.unchecked<1>();
    auto cfi = cell_face_connectivity.unchecked<1>();
    auto cfo = cell_face_offsets.unchecked<1>();
    const auto dimension = coordinates.shape(1);
    const auto n_points = coordinates.shape(0);
    const auto n_faces = fo.shape(0) - 1;
    const auto n_cells = cfo.shape(0) - 1;
    validate_dimension(dimension);
    if (n_points <= 0 || n_faces <= 0 || n_cells <= 0)
    {throw std::invalid_argument("Empty mesh geometry.");}
    validate_points(points);
    validate_face_connectivity(face_connectivity, face_offsets, n_points, dimension);
    validate_connectivity(cell_face_connectivity, cell_face_offsets, n_faces, dimension + 1);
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
