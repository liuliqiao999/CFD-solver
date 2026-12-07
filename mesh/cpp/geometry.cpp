#include "geometry.hpp"
#include "mathematics/vectors.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace
{
    using namespace mathematics;
    ////////// Input Validation //////////
    void validate_points(const py::array_t<double, py::array::c_style>& points)
    {
        if (points.ndim() != 2) {throw std::invalid_argument("Points must be a two-dimensional array.");}
        const auto dimension = points.shape(1);
        if (dimension != 2 && dimension != 3) {throw std::invalid_argument("Invalid spatial dimension.");}
        if (points.shape(0) == 0) {throw std::invalid_argument("Points array is empty.");}
        const auto coordinates = points.unchecked<2>();
        for (py::ssize_t i = 0; i < points.shape(0); ++i)
        {
            for (py::ssize_t j = 0; j < dimension; ++j)
            { if (!std::isfinite(coordinates(i, j))) {throw std::invalid_argument("Non-finite point coordinates.");}}
        }
    }

    void validate_connectivity(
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
    void validate_face_vertex_counts(
        const py::array_t<py::ssize_t, py::array::c_style>& face_offsets,
        py::ssize_t dimension
    )
    {
        if (dimension != 2) {return;}

        const auto offsets = face_offsets.unchecked<1>();
        for (py::ssize_t f = 0; f < face_offsets.size() - 1; ++f)
        {
            if (offsets(f + 1) - offsets(f) != 2)
            {throw std::invalid_argument("A two-dimensional face must have exactly two vertices.");}
        }
    }
    void validate_face_ownership(
        const py::array_t<py::ssize_t, py::array::c_style>& owner,
        const py::array_t<py::ssize_t, py::array::c_style>& neighbour,
        py::ssize_t n_cells,
        py::ssize_t n_faces
    )
    {
        if (owner.ndim() != 1 || neighbour.ndim() != 1)
        {throw std::invalid_argument("Invalid owner or neighbour dimensions.");}

        if (owner.size() != n_faces || neighbour.size() != n_faces)
        {throw std::invalid_argument("Invalid owner or neighbour size.");}

        const auto owners = owner.unchecked<1>();
        const auto neighbours = neighbour.unchecked<1>();

        for (py::ssize_t f = 0; f < n_faces; ++f)
        {
            const auto o = owners(f);
            const auto n = neighbours(f);
            if (o < 0 || o >= n_cells)
            {throw std::invalid_argument("Invalid face owner.");}
            if (n < -1 || n >= n_cells)
            {throw std::invalid_argument("Invalid face neighbour.");}
            if (o == n)
            {throw std::invalid_argument("Face owner and neighbour cannot be identical.");}
        }
    }

    ////////// Data Access //////////
    template <std::size_t D, typename PointArray>
    Vector<D> get_point(const PointArray& points, py::ssize_t index)
    {
        Vector<D> point{};
        for (std::size_t i = 0; i < D; ++i) {point[i] = points(index, i);}
        return point;
    }

    ////////// Simplex Geometry //////////
    template <std::size_t D, typename... Vertices>
    Vector<D> simplex_centroid(const Vector<D>& first, const Vertices&... remaining)
    {return (first + ... + remaining) / static_cast<double>(1 + sizeof...(remaining));}

    // Signed area of a two-dimensional triangle
    double signed_simplex_measure(const Vector<2>& a, const Vector<2>& b, const Vector<2>& c)
    {return cross_product(b - a, c - a) / 2.0;}

    // Signed volume of a three-dimensional tetrahedron
    double signed_simplex_measure(const Vector<3>& a, const Vector<3>& b, const Vector<3>& c, const Vector<3>& d)
    {return dot_product(b - a, cross_product(c - a, d - a)) / 6.0;}
    
    // Outward area vector of an oriented two-dimensional edge.
    Vector<2> simplex_area_vector(const Vector<2>& a, const Vector<2>& b)
    {
        const auto edge = b - a;
        return {edge[1], -edge[0]};
    }

    // Oriented area vector of a three-dimensional triangle.
    Vector<3> simplex_area_vector(const Vector<3>& a,const Vector<3>& b, const Vector<3>& c)
    {
        const auto ab = b - a;
        const auto bc = c - b;
        const auto ca = a - c;

        const double length_ab = vector_norm(ab);
        const double length_bc = vector_norm(bc);
        const double length_ca = vector_norm(ca);

        // Use the two shorter edges to reduce cancellation. Preserve the original triangle orientation.
        if (length_ab >= length_bc && length_ab >= length_ca)
        {return cross_product(bc, ca) / 2.0;}
        if (length_bc >= length_ab && length_bc >= length_ca)
        {return cross_product(ca, ab) / 2.0;}
        return cross_product(ab, bc) / 2.0;
    }

    ////////// Cell Geometry //////////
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
            // Calculate the reference point.
            Vector<D> reference{};
            const auto vertex_start = cell_positions(c);
            const auto vertex_end = cell_positions(c + 1);
            for (auto i = vertex_start; i < vertex_end; ++i) {reference += get_point<D>(coordinates, cell_vertices(i));}
            reference /= static_cast<double>(vertex_end - vertex_start);
            double volume = 0.0;
            Vector<D> weighted_centre{};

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
                const auto a = get_point<D>(coordinates, face_vertices(start));

                if constexpr (D == 2)
                {
                    const auto b = get_point<D>(coordinates, face_vertices(start + 1));
                    const double measure = orientation * signed_simplex_measure(reference, a, b);
                    const auto centre = simplex_centroid(reference, a, b);
                    volume += measure;
                    weighted_centre += measure * centre;
                }
                else if constexpr (D == 3)
                {
                    for (auto j = start + 1; j < end - 1; ++j) // Fan triangulation of the face.
                    {
                        const auto b = get_point<D>(coordinates, face_vertices(j));
                        const auto d = get_point<D>(coordinates, face_vertices(j + 1));
                        const double measure = orientation * signed_simplex_measure(reference, a, b, d);
                        const auto centre = simplex_centroid(reference, a, b, d);
                        volume += measure;
                        weighted_centre += measure * centre;
                    }
                }
            }

            // Validate the total signed measure.
            if (!std::isfinite(volume) || volume <= 0.0)
            {throw std::invalid_argument("Invalid cell volume at cell " + std::to_string(c) + ".");}
            const auto centre = weighted_centre / volume;
            volumes(c) = volume;

            for (std::size_t j = 0; j < D; ++j)
            {
                if (!std::isfinite(centre[j])) {throw std::invalid_argument("Invalid cell centre at cell " + std::to_string(c) + ".");}
                centres(c, j) = centre[j];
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
            const auto a = get_point<D>(coordinates, face_vertices(start));
            double area = 0.0;
            Vector<D> area_vector{};
            Vector<D> centre{};

            if constexpr (D == 2)
            {
                const auto b = get_point<D>(coordinates, face_vertices(start + 1));
                area_vector = simplex_area_vector(a, b);
                area = vector_norm(area_vector);
                centre = simplex_centroid(a, b);
            }

            else if constexpr (D == 3)
            {
                Vector<D> weighted_centre{};
                for (auto j = start + 1; j < end - 1; ++j) // Fan triangulation of the face.
                {
                    const auto b = get_point<D>(coordinates, face_vertices(j));
                    const auto c = get_point<D>(coordinates, face_vertices(j + 1));
                    const auto simplex_vector = simplex_area_vector(a, b, c);
                    const double simplex_area = vector_norm(simplex_vector);
                    area += simplex_area;
                    area_vector += simplex_vector;
                    weighted_centre += simplex_area * ((b - a) + (c - a)) / 3.0;
                }
                if (std::isfinite(area) && area > 0.0)
                {centre = a + weighted_centre / area;}
            }

            // Validate the total face measure.
            if (!std::isfinite(area) || area <= 0.0)
            {throw std::invalid_argument("Invalid face area at face " + std::to_string(f) + ".");}

            // Validate the resultant area vector.
            const double magnitude = (D == 2) ? area : vector_norm(area_vector);
            if (!std::isfinite(magnitude) || magnitude <= 0.0)
            {throw std::invalid_argument("Invalid face area vector at face " + std::to_string(f) + ".");}

            // Normalise the resultant area vector.
            const auto normal = area_vector / magnitude;
            areas(f) = area;
            for (std::size_t j = 0; j < D; ++j)
            {
                if (!std::isfinite(centre[j]))
                {throw std::invalid_argument("Invalid face centre at face " + std::to_string(f) + ".");}
                centres(f, j) = centre[j];
                area_vectors(f, j) = area_vector[j];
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

    validate_connectivity(
        cell_connectivity,
        cell_offsets,
        n_points,
        dimension + 1
    );

    validate_connectivity(
        face_connectivity,
        face_offsets,
        n_points,
        dimension
    );

    const auto n_cells = cell_offsets.size() - 1;
    const auto n_faces = face_offsets.size() - 1;

    validate_connectivity(
        cell_face_connectivity,
        cell_face_offsets,
        n_faces,
        dimension + 1
    );

    if (cell_face_offsets.size() != cell_offsets.size())
    {throw std::invalid_argument("Inconsistent cell connectivity sizes.");}

    validate_face_vertex_counts(face_offsets, dimension);

    validate_face_ownership(
        owner, neighbour, n_cells, n_faces
    );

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

    validate_connectivity(
        face_connectivity,
        face_offsets,
        n_points,
        dimension
    );

    validate_face_vertex_counts(face_offsets, dimension);

    // Dispatch to the corresponding spatial dimension.
    if (dimension == 2)
    {
        return compute_face_geometry_impl<2>(
            points,
            face_connectivity,
            face_offsets
        );
    }

    return compute_face_geometry_impl<3>(
        points,
        face_connectivity,
        face_offsets
    );
}
