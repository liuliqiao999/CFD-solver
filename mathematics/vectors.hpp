#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace mathematics
{
    ////////// Definitions //////////
    template <std::size_t Dimension>
    using Vector = std::array<double, Dimension>;
    inline constexpr int kronecker_delta[3][3] = 
    {
        {1, 0, 0},
        {0, 1, 0},
        {0, 0, 1}
    };

    inline constexpr int levi_civita[3][3][3] =
    {
        {{0, 0, 0}, {0, 0, 1}, {0, -1, 0}},
        {{0, 0, -1}, {0, 0, 0}, {1, 0, 0}},
        {{0, 1, 0}, {-1, 0, 0}, {0, 0, 0}}
    };


    ////////// Compound Assignment Operators //////////
    template <std::size_t D>
    Vector<D>& operator+=(Vector<D>& a, const Vector<D>& b)
    {
        for (std::size_t i = 0; i < D; ++i) {a[i] += b[i];}
        return a;
    }

    template <std::size_t D>
    Vector<D>& operator-=(Vector<D>& a, const Vector<D>& b)
    {
        for (std::size_t i = 0; i < D; ++i) {a[i] -= b[i];}
        return a;
    }

    template <std::size_t D>
    Vector<D>& operator*=(Vector<D>& a, double scalar)
    {
        for (auto& component : a) {component *= scalar;}
        return a;
    }

    template <std::size_t D>
    Vector<D>& operator/=(Vector<D>& a, double scalar)
    {
        if (scalar == 0.0) {throw std::domain_error("Division by zero.");}
        for (auto& component : a) {component /= scalar;}
        return a;
    }


    ////////// Arithmetic Operators //////////
    template <std::size_t D>
    Vector<D> operator+(Vector<D> a, const Vector<D>& b)
    {return a += b;}

    template <std::size_t D>
    Vector<D> operator-(Vector<D> a, const Vector<D>& b)
    {return a -= b;}

    template <std::size_t D>
    Vector<D> operator*(Vector<D> a, double scalar)
    {return a *= scalar;}

    template <std::size_t D>
    Vector<D> operator*(double scalar, Vector<D> a)
    {return a *= scalar;}

    template <std::size_t D>
    Vector<D> operator/(Vector<D> a, double scalar)
    {return a /= scalar;}

    template <std::size_t D>
    Vector<D> operator-(Vector<D> a)
    {return a *= -1.0;}


    ////////// Vector Products //////////

    template <std::size_t D>
    double dot_product(const Vector<D>& a, const Vector<D>& b)
    {
        double result = 0.0;

        for (std::size_t i = 0; i < D; ++i)
        {result += a[i] * b[i];}

        return result;
    }

    // Signed scalar cross product in two dimensions.
    inline double cross_product(
        const Vector<2>& a, const Vector<2>& b
    )
    {
        return a[0] * b[1] - a[1] * b[0];
    }

    // Vector cross product in three dimensions.
    inline Vector<3> cross_product(
        const Vector<3>& a, const Vector<3>& b
    )
    {
        return {
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]
        };
    }


    ////////// Vector Properties //////////
    template <std::size_t D>
    double vector_norm(const Vector<D>& a)
    {
        if constexpr (D == 2)
        {return std::hypot(a[0], a[1]);}
        else if constexpr (D == 3)
        {return std::hypot(a[0], a[1], a[2]);}
        else
        {
            double magnitude = 0.0;
            for (const auto component : a){magnitude = std::hypot(magnitude, component);}
            return magnitude;
        }
    }

    template <std::size_t D>
    Vector<D> normalise_vector(const Vector<D>& a)
    {
        const double magnitude = vector_norm(a);
        if (!std::isfinite(magnitude) || magnitude <= 0.0) {throw std::domain_error("Invalid vector magnitude.");}
        return a / magnitude;
    }
}
