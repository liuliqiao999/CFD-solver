#pragma once

#include "vectors.hpp"
#include "precision.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace mathematics
{
    ////////// Internal Helpers //////////
    namespace detail
    {
        // Determine independent binary scaling exponents for each coordinate axis.
        template <std::size_t D, std::size_t N>
        inline std::array<int, D> predicate_scaling_exponents(const std::array<Vector<D>, N>& points)
        {
            static_assert(D == 2 || D == 3);
            Vector<D> maximum{};
            std::array<int, D> exponents{};
            for (const auto& point : points)
            {
                for (std::size_t i = 0; i < D; ++i)
                {
                    if (!std::isfinite(point[i]))
                    {throw std::invalid_argument("Non-finite predicate coordinate.");}
                    maximum[i] = std::max(maximum[i], std::abs(point[i]));
                }
            }
            for (std::size_t i = 0; i < D; ++i)
            {
                if (maximum[i] != 0.0)
                {std::frexp(maximum[i], &exponents[i]);}
            }
            return exponents;
        }
        // Return the sign of an expansion.
        inline int predicate_sign(const Expansion& expansion)
        {
            const double value = estimate_expansion(expansion);
            return (value > 0.0) - (value < 0.0);
        }
    }

    ////////// Orientation Predicates //////////
    // Determine the orientation of three points in 2D.
    // +1: counterclockwise; 0: collinear; -1: clockwise
    inline int orientation(const Vector<2>& a, const Vector<2>& b, const Vector<2>& c)
    {
        const std::array<Vector<2>, 3> points{a, b, c};
        const auto exponents = detail::predicate_scaling_exponents(points);
        const auto scaled_a = scale_coordinates(a, exponents);
        const auto scaled_b = scale_coordinates(b, exponents);
        const auto scaled_c = scale_coordinates(c, exponents);
        const auto u = expansion_vector_difference(scaled_b, scaled_a);
        const auto v = expansion_vector_difference(scaled_c, scaled_a);
        const auto determinant = expansion_cross_product(u, v);
        return detail::predicate_sign(determinant);
    }

    // Determine the orientation of four points in 3D.
    // +1: positive signed tetrahedral orientation; 0: coplanar; -1: negative signed tetrahedral orientation
    inline int orientation(const Vector<3>& a, const Vector<3>& b, const Vector<3>& c, const Vector<3>& d)
    {
        const std::array<Vector<3>, 4> points{a, b, c, d};
        const auto exponents = detail::predicate_scaling_exponents(points);
        const auto scaled_a = scale_coordinates(a, exponents);
        const auto scaled_b = scale_coordinates(b, exponents);
        const auto scaled_c = scale_coordinates(c, exponents);
        const auto scaled_d = scale_coordinates(d, exponents);
        const auto u = expansion_vector_difference(scaled_b, scaled_a);
        const auto v = expansion_vector_difference(scaled_c, scaled_a);
        const auto w = expansion_vector_difference(scaled_d, scaled_a);
        const auto determinant = expansion_scalar_triple_product(u, v, w);
        return detail::predicate_sign(determinant);
    }

    ////////// Incidence Predicates //////////
    // Determine whether two points have identical coordinates.
    template <std::size_t D>
    inline bool points_coincident(const Vector<D>& a, const Vector<D>& b)
    {
        static_assert(D == 2 || D == 3);
        for (std::size_t i = 0; i < D; ++i)
        {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
            {throw std::invalid_argument("Non-finite predicate coordinate.");}
        }
        return a == b;
    }

    // Determine whether three points are collinear.
    template <std::size_t D>
    inline bool are_collinear(const Vector<D>& a, const Vector<D>& b, const Vector<D>& c)
    {
        static_assert(D == 2 || D == 3);
        if constexpr (D == 2)
        {return orientation(a, b, c) == 0;}
        else
        {
            // Validate all coordinates before short-circuit evaluation.
            for (std::size_t i = 0; i < D; ++i)
            {
                if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || !std::isfinite(c[i]))
                {throw std::invalid_argument("Non-finite predicate coordinate.");}
            }
            // Projection onto the xy-plane.
            const int xy = orientation(Vector<2>{a[0], a[1]}, Vector<2>{b[0], b[1]}, Vector<2>{c[0], c[1]});
            if (xy != 0)
            {return false;}
            // Projection onto the yz-plane.
            const int yz = orientation(Vector<2>{a[1], a[2]}, Vector<2>{b[1], b[2]}, Vector<2>{c[1], c[2]});
            if (yz != 0)
            {return false;}
            // Projection onto the zx-plane.
            const int zx = orientation(Vector<2>{a[2], a[0]}, Vector<2>{b[2], b[0]}, Vector<2>{c[2], c[0]});
            return zx == 0;
        }
    }

    // Determine whether four points are coplanar.
    inline bool are_coplanar(const Vector<3>& a, const Vector<3>& b, const Vector<3>& c, const Vector<3>& d)
    {return orientation(a, b, c, d) == 0;}

    // Determine whether a point lies on a closed line segment. Both segment endpoints are included.
    template <std::size_t D>
    inline bool point_on_segment(const Vector<D>& p, const Vector<D>& a, const Vector<D>& b)
    {
        static_assert(D == 2 || D == 3);
        // Validate all coordinates.
        for (std::size_t i = 0; i < D; ++i)
        {
            if (!std::isfinite(p[i]) || !std::isfinite(a[i]) || !std::isfinite(b[i]))
            {throw std::invalid_argument("Non-finite predicate coordinate.");}
        }
        // Accept exact endpoint contact.
        if (p == a || p == b)
        {return true;}
        // Reject points outside a degenerate segment.
        if (a == b)
        {return false;}
        // Reject points outside the segment bounding box.
        for (std::size_t i = 0; i < D; ++i)
        {
            const double lower = std::min(a[i], b[i]);
            const double upper = std::max(a[i], b[i]);
            if (p[i] < lower || p[i] > upper)
            {return false;}
        }
        // Check exact collinearity.
        return are_collinear(a, b, p);
    }

    ////////// Intersection Predicates //////////
    // Determine whether two closed line segments intersect.
    // Endpoint contact and collinear overlap are included.
    template <std::size_t D>
    inline bool segments_intersect(const Vector<D>& a, const Vector<D>& b, const Vector<D>& c, const Vector<D>& d)
    {
        static_assert(D == 2 || D == 3);
        // Validate all coordinates.
        for (std::size_t i = 0; i < D; ++i)
        {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || !std::isfinite(c[i]) || !std::isfinite(d[i]))
            {throw std::invalid_argument("Non-finite predicate coordinate.");}
        }
        // Reject disjoint bounding boxes.
        for (std::size_t i = 0; i < D; ++i)
        {
            const double lower_ab = std::min(a[i], b[i]);
            const double upper_ab = std::max(a[i], b[i]);
            const double lower_cd = std::min(c[i], d[i]);
            const double upper_cd = std::max(c[i], d[i]);
            if (upper_ab < lower_cd || upper_cd < lower_ab)
            {return false;}
        }
        // Handle degenerate segments.
        if (points_coincident(a, b))
        {return point_on_segment(a, c, d);}
        if (points_coincident(c, d))
        {return point_on_segment(c, a, b);}
        if constexpr (D == 2)
        {
            const int o1 = orientation(a, b, c);
            const int o2 = orientation(a, b, d);
            const int o3 = orientation(c, d, a);
            const int o4 = orientation(c, d, b);
            // Proper intersection.
            if (o1 * o2 < 0 && o3 * o4 < 0)
            {return true;}
            // Endpoint contact and collinear overlap.
            if (o1 == 0 && point_on_segment(c, a, b))
            {return true;}
            if (o2 == 0 && point_on_segment(d, a, b))
            {return true;}
            if (o3 == 0 && point_on_segment(a, c, d))
            {return true;}
            if (o4 == 0 && point_on_segment(b, c, d))
            {return true;}
            return false;
        }
        else
        {
            // Non-coplanar segments cannot intersect.
            if (!are_coplanar(a, b, c, d))
            {return false;}
            // Handle endpoint contact and collinear overlap.
            if (point_on_segment(a, c, d) || point_on_segment(b, c, d) || point_on_segment(c, a, b) || point_on_segment(d, a, b))
            {return true;}
            // Find a non-degenerate coordinate projection of the plane containing the segments.
            for (std::size_t i = 0; i < 3; ++i)
            {
                const std::size_t j = (i + 1) % 3;
                const Vector<2> pa{a[i], a[j]};
                const Vector<2> pb{b[i], b[j]};
                const Vector<2> pc{c[i], c[j]};
                const Vector<2> pd{d[i], d[j]};
                // A non-collinear projected triple guarantees that the projection preserves the plane.
                if (orientation(pa, pb, pc) != 0 || orientation(pa, pb, pd) != 0)
                {return segments_intersect<2>(pa, pb, pc, pd);}
            }
            // All points are collinear. Overlapping cases have already been handled.
            return false;
        }
    }

    // Determine whether a point lies on a closed triangle. Interior points, edges and vertices are included.
    // Degenerate triangles are treated as segments or points.
    template <std::size_t D>
    inline bool point_on_triangle(const Vector<D>& p, const Vector<D>& a, const Vector<D>& b, const Vector<D>& c)
    {
        static_assert(D == 2 || D == 3);
        // Validate all coordinates.
        for (std::size_t i = 0; i < D; ++i)
        {
            if (!std::isfinite(p[i]) || !std::isfinite(a[i]) || !std::isfinite(b[i]) || !std::isfinite(c[i]))
            {throw std::invalid_argument("Non-finite predicate coordinate.");}
        }
        // Reject points outside the triangle bounding box.
        for (std::size_t i = 0; i < D; ++i)
        {
            const double lower = std::min({a[i], b[i], c[i]});
            const double upper = std::max({a[i], b[i], c[i]});
            if (p[i] < lower || p[i] > upper)
            {return false;}
        }
        if constexpr (D == 2)
        {
            const int o = orientation(a, b, c);
            // Handle degenerate triangles.
            if (o == 0)
            {return point_on_segment(p, a, b) || point_on_segment(p, b, c) || point_on_segment(p, c, a);}
            // Check the three oriented half-planes.
            const int o1 = orientation(a, b, p);
            const int o2 = orientation(b, c, p);
            const int o3 = orientation(c, a, p);
            return o * o1 >= 0 && o * o2 >= 0 && o * o3 >= 0;
        }
        else
        {
            // Reject points outside the triangle plane.
            if (!are_coplanar(a, b, c, p))
            {return false;}
            // Find a non-degenerate coordinate projection.
            for (std::size_t i = 0; i < 3; ++i)
            {
                const std::size_t j = (i + 1) % 3;
                const Vector<2> pa{a[i], a[j]};
                const Vector<2> pb{b[i], b[j]};
                const Vector<2> pc{c[i], c[j]};
                const Vector<2> pp{p[i], p[j]};
                if (orientation(pa, pb, pc) != 0)
                {return point_on_triangle<2>(pp, pa, pb, pc);}
            }
            // All triangle vertices are collinear.
            return point_on_segment(p, a, b) || point_on_segment(p, b, c) || point_on_segment(p, c, a);
        }
    }

    // Determine whether a closed line segment intersects a closed triangle.
    // Boundary contact and coplanar overlap are included. Degenerate geometric entities are supported.
    template <std::size_t D>
    inline bool segment_intersects_triangle(const Vector<D>& p, const Vector<D>& q, const Vector<D>& a, const Vector<D>& b, const Vector<D>& c)
    {
        static_assert(D == 2 || D == 3);
        // Validate all coordinates.
        for (std::size_t i = 0; i < D; ++i)
        {
            if (!std::isfinite(p[i]) || !std::isfinite(q[i]) || !std::isfinite(a[i]) || !std::isfinite(b[i]) || !std::isfinite(c[i]))
            {throw std::invalid_argument("Non-finite predicate coordinate.");}
        }
        // Reject disjoint bounding boxes.
        for (std::size_t i = 0; i < D; ++i)
        {
            const double segment_lower = std::min(p[i], q[i]);
            const double segment_upper = std::max(p[i], q[i]);
            const double triangle_lower = std::min({a[i], b[i], c[i]});
            const double triangle_upper = std::max({a[i], b[i], c[i]});
            if (segment_upper < triangle_lower || triangle_upper < segment_lower)
            {return false;}
        }
        // Handle degenerate segments.
        if (points_coincident(p, q))
        {return point_on_triangle(p, a, b, c);}
        // Common triangle boundary intersection test.
        const auto intersects_boundary = [&]()
        {return segments_intersect(p, q, a, b) || segments_intersect(p, q, b, c) || segments_intersect(p, q, c, a);};
        if constexpr (D == 2)
        {return point_on_triangle(p, a, b, c) || point_on_triangle(q, a, b, c) || intersects_boundary();}
        else
        {
            // Handle degenerate triangles.
            if (are_collinear(a, b, c))
            {return intersects_boundary();}
            // Determine endpoint positions relative to the triangle plane.
            const int op = orientation(a, b, c, p);
            const int oq = orientation(a, b, c, q);
            // Both endpoints lie on the same side.
            if (op * oq > 0)
            {return false;}
            // Coplanar segment.
            if (op == 0 && oq == 0)
            {return point_on_triangle(p, a, b, c) || point_on_triangle(q, a, b, c) || intersects_boundary();}
            // Endpoint contact with the triangle plane.
            if (op == 0)
            {return point_on_triangle(p, a, b, c);}
            if (oq == 0)
            {return point_on_triangle(q, a, b, c);}
            // The segment crosses the triangle plane. Determine the signs of the three tetrahedral orientations.
            const int o1 = orientation(p, q, a, b);
            const int o2 = orientation(p, q, b, c);
            const int o3 = orientation(p, q, c, a);
            // Consistent orientation signs imply that the plane intersection lies on the triangle.
            return (o1 >= 0 && o2 >= 0 && o3 >= 0) || (o1 <= 0 && o2 <= 0 && o3 <= 0);
        }
    }

    // Determine whether two closed triangles intersect. Boundary contact and coplanar overlap are included.
    // Degenerate triangles are supported.
    template <std::size_t D>
    inline bool triangles_intersect(
        const Vector<D>& a,
        const Vector<D>& b,
        const Vector<D>& c,
        const Vector<D>& d,
        const Vector<D>& e,
        const Vector<D>& f
    )
    {
        static_assert(D == 2 || D == 3);
        // Validate all coordinates.
        for (std::size_t i = 0; i < D; ++i)
        {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || !std::isfinite(c[i]) || !std::isfinite(d[i]) || !std::isfinite(e[i]) || !std::isfinite(f[i]))
            {throw std::invalid_argument("Non-finite predicate coordinate.");}
        }
        // Reject disjoint bounding boxes.
        for (std::size_t i = 0; i < D; ++i)
        {
            const double lower_abc = std::min({a[i], b[i], c[i]});
            const double upper_abc = std::max({a[i], b[i], c[i]});
            const double lower_def = std::min({d[i], e[i], f[i]});
            const double upper_def = std::max({d[i], e[i], f[i]});
            if (upper_abc < lower_def || upper_def < lower_abc)
            {return false;}
        }
        // Test the edges of triangle ABC against triangle DEF.
        if (segment_intersects_triangle(a, b, d, e, f) || segment_intersects_triangle(b, c, d, e, f) || segment_intersects_triangle(c, a, d, e, f))
        {return true;}
        // Test the edges of triangle DEF against triangle ABC.
        return segment_intersects_triangle(d, e, a, b, c) || segment_intersects_triangle(e, f, a, b, c) || segment_intersects_triangle(f, d, a, b, c);
    }
}
