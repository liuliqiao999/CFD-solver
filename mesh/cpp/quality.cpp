#include "quality.hpp"
#include "mathematics/vectors.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <limits>
#include <vector>

namespace {
    void validate_dimension(py::ssize_t dimension)
    {
        if (dimension != 2 && dimension != 3) 
        {throw std::invalid_argument("Invalid spatial dimension.");}
    }

    void validate_face_connectivity(
        py::ssize_t owner,
        py::ssize_t neighbour,
        py::ssize_t n_cells
    ) 
    {
        if (owner < 0 || owner >= n_cells ||neighbour < -1 || neighbour >= n_cells ||owner == neighbour) 
        {throw std::invalid_argument("Invalid face connectivity.");}
    }

    ////////// Face Shape Input Validation //////////
    void validate_face_shape_connectivity(
        py::array_t<py::ssize_t, py::array::c_style> face_connectivity,
        py::array_t<py::ssize_t, py::array::c_style> face_offsets,
        py::ssize_t n_points,
        py::ssize_t dimension
    )
    {
        auto connectivity = face_connectivity.unchecked<1>();
        auto offsets = face_offsets.unchecked<1>();
        const auto n_indices = connectivity.shape(0);
        const auto n_offsets = offsets.shape(0);

        if (n_offsets < 2 || offsets(0) != 0 || offsets(n_offsets - 1) != n_indices)
        {throw std::invalid_argument("Invalid face offsets.");}

        for (py::ssize_t f = 0; f < n_offsets - 1; ++f)
        {
            const auto start = offsets(f);
            const auto end = offsets(f + 1);
            if (start < 0 || end < start || end > n_indices)
            {throw std::invalid_argument("Invalid face connectivity range.");}
            const auto count = end - start;
            if ((dimension == 2 && count != 2) || (dimension == 3 && count < 3))
            {throw std::invalid_argument("Invalid face vertex count.");}
        }

        for (py::ssize_t i = 0; i < n_indices; ++i)
        {
            if (connectivity(i) < 0 || connectivity(i) >= n_points)
            {throw std::invalid_argument("Invalid face point index.");}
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
        validate_face_connectivity(p, n, n_cells);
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
            for (py::ssize_t i = 0; i < dimension; ++i)  // Project the owner cell centre onto the boundary face plane
            {
                const double offset = face_displacement[i] - numerator * normals(f, i);
                skewness_squared += offset * offset;
            }
        }
        skewness_result(f) = std::sqrt(skewness_squared) / characteristic_length; // Normalise by the characteristic distance to obtain a dimensionless, scale-independent skewness measure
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
        validate_face_connectivity(p, n, n_cells);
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
    validate_face_shape_connectivity(face_connectivity, face_offsets, n_points, dimension);
    for (py::ssize_t p = 0; p < n_points; ++p)
    {
        for (py::ssize_t d = 0; d < dimension; ++d)
        {
            if (!std::isfinite(vertices(p, d)))
            {throw std::invalid_argument("Invalid point coordinates.");}
        }
    }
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
    // Reuse edge storage across polygonal faces.
    std::vector<Vector<3>> unit_edges;
    for (py::ssize_t f = 0; f < n_faces; ++f)
    {
        const auto start = offsets(f);
        const auto count = offsets(f + 1) - start;
        // Non-degenerate triangular faces are planar and convex.
        if (count == 3) {continue;}
        const Vector<3> centre = {centres(f, 0), centres(f, 1), centres(f, 2)};
        const Vector<3> normal = {normals(f, 0), normals(f, 1), normals(f, 2)};
        const double characteristic_length = std::sqrt(areas(f));
        double max_distance = 0.0;
        double convexity_error = 0.0;
        unit_edges.resize(count);
        for (py::ssize_t i = 0; i < count; ++i)
        {
            const auto current = connectivity(start + i);
            const auto next = connectivity(start + (i + 1) % count);
            const Vector<3> a = {vertices(current, 0), vertices(current, 1), vertices(current, 2)};
            const Vector<3> b = {vertices(next, 0), vertices(next, 1), vertices(next, 2)};
            // Face planarity.
            const double distance = std::abs(dot_product(a - centre, normal));
            if (!std::isfinite(distance))
            {throw std::invalid_argument("Invalid face planarity distance.");}
            max_distance = std::max(max_distance, distance);
            // Normalise edges before calculating turning measures.
            const auto edge = b - a;
            const double length = vector_norm(edge);
            if (!std::isfinite(length) || length <= 0.0)
            {throw std::invalid_argument("Invalid face edge length.");}
            unit_edges[i] = edge / length;
        }
        planarity_result(f) = max_distance / characteristic_length;
        if (!std::isfinite(planarity_result(f)))
        {throw std::invalid_argument("Invalid face planarity error.");}
        // Negative turning measures indicate concavity.
        for (py::ssize_t i = 0; i < count; ++i)
        {
            const double turning_measure = dot_product(cross_product(unit_edges[i], unit_edges[(i + 1) % count]), normal);
            if (!std::isfinite(turning_measure))
            {throw std::invalid_argument("Invalid face turning measure.");}
            convexity_error = std::max(convexity_error, -turning_measure);
        }
        convexity_result(f) = convexity_error;
    }
    return py::make_tuple(planarity_errors, convexity_errors);
}
