#include "quality.hpp"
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