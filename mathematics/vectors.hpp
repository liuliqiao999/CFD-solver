#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace mathematics
{
    ////////// Definitions //////////
    template <std::size_t Dimension>
    using Vector = std::array<double, Dimension>;
    struct ScaledNorm {double mantissa; int exponent;};
    template <std::size_t D>
    struct ScaledDisplacement {Vector<D> vector; int exponent;};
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

    ////////// Scaled Norm Comparison //////////
    inline bool operator<(const ScaledNorm& a, const ScaledNorm& b)
    {
        if (a.mantissa == 0.0) {return b.mantissa > 0.0;}
        if (b.mantissa == 0.0) {return false;}
        if (a.exponent != b.exponent) {return a.exponent < b.exponent;}
        return a.mantissa < b.mantissa;
    }


    ////////// Vector Products //////////
    template <std::size_t D>
    double dot_product(const Vector<D>& a, const Vector<D>& b)
    {
        double result = 0.0;
        for (std::size_t i = 0; i < D; ++i)
        {result += a[i] * b[i];}
        return result;
    }


    // Compensated dot product.
    template <std::size_t D>
    double compensated_dot_product(
        const Vector<D>& a, const Vector<D>& b
    )
    {
        double result = 0.0;
        double correction = 0.0;
        for (std::size_t i = 0; i < D; ++i)
        {
            const double product = a[i] * b[i];
            // Recover multiplication rounding error.
            const double product_error =std::fma(a[i], b[i], -product);
            const double sum = result + product;
            const double residual = sum - result;
            // Recover addition rounding error.
            const double sum_error =(result - (sum - residual)) + (product - residual);
            correction += product_error + sum_error;
            result = sum;
        }
        return result + correction;
    }

    // Compensated difference of two products.
    inline double difference_of_products(double a, double b, double c, double d)
    {
        const double cd = c * d;
        const double correction = std::fma(-c, d, cd);
        const double difference = std::fma(a, b, -cd);
        return difference + correction;
    }
    // Signed scalar cross product in two dimensions.
    inline double cross_product(const Vector<2>& a, const Vector<2>& b)
    {return difference_of_products(a[0], b[1], a[1], b[0]);}

    // Vector cross product in three dimensions.
    inline Vector<3> cross_product(const Vector<3>& a, const Vector<3>& b)
    {
        return
        {
            difference_of_products(a[1], b[2], a[2], b[1]),
            difference_of_products(a[2], b[0], a[0], b[2]),
            difference_of_products(a[0], b[1], a[1], b[0])
        };
    }


    ////////// Vector Properties //////////
    template <std::size_t D>
    double vector_norm(const Vector<D>& a)
    {
        double magnitude = 0.0;
        for (const auto component : a)
        {magnitude = std::hypot(magnitude, component);}
        return magnitude;
    }

    // Compute a vector norm without restoring its original scale.
    template <std::size_t D>
    ScaledNorm scaled_vector_norm(const Vector<D>& a)
    {
        double maximum = 0.0;
        for (const auto component : a)
        {
            if (!std::isfinite(component))
            {throw std::invalid_argument("Invalid vector component.");}
            const double magnitude = std::abs(component);
            if (magnitude > maximum)
            {maximum = magnitude;}
        }
        if (maximum == 0.0) {return {0.0, 0};}
        int exponent = 0;
        std::frexp(maximum, &exponent);
        double squared_norm = 0.0;
        // Scale components before squaring.
        for (const auto component : a)
        {
            const double scaled = std::ldexp(component, -exponent);
            squared_norm += scaled * scaled;
        }
        const double magnitude = std::sqrt(squared_norm);
        int correction = 0;
        const double mantissa = std::frexp(magnitude, &correction);
        return {mantissa, exponent + correction};
    }

    template <std::size_t D>
    Vector<D> normalise_vector(const Vector<D>& a)
    {
        const auto length = scaled_vector_norm(a);
        if (length.mantissa == 0.0)
        {throw std::domain_error("Invalid vector magnitude.");}
        Vector<D> result{};
        for (std::size_t i = 0; i < D; ++i)
        {result[i] = std::ldexp(a[i], -length.exponent) / length.mantissa;}
        return result;
    }


    ////////// Scaled Displacement //////////
    template <std::size_t D>
    ScaledDisplacement<D> scaled_displacement(const Vector<D>& a, const Vector<D>& b) // Calculate b - a without restoring the physical displacement scale.
    {
        Vector<D> differences{};
        std::array<int, D> exponents{};
        int common_exponent = std::numeric_limits<int>::min();
        // Calculate each displacement component independently.
        for (std::size_t d = 0; d < D; ++d)
        {
            if (!std::isfinite(a[d]) || !std::isfinite(b[d]))
            {throw std::invalid_argument("Invalid vector component.");}
            if (a[d] == b[d])
            {continue;}
            const double scale = std::max(std::abs(a[d]), std::abs(b[d]));
            int exponent = 0;
            std::frexp(scale, &exponent);
            const double difference = std::ldexp(b[d], -exponent) - std::ldexp(a[d], -exponent);
            if (difference == 0.0)
            {continue;}
            int difference_exponent = 0;
            differences[d] = std::frexp(difference, &difference_exponent);
            exponents[d] = exponent + difference_exponent;
            common_exponent = std::max(common_exponent, exponents[d]);
        }
        // Return a zero displacement for coincident points.
        if (common_exponent == std::numeric_limits<int>::min())
        {return {Vector<D>{}, 0};}
        // Restore components to a common displacement scale.
        Vector<D> displacement{};
        for (std::size_t d = 0; d < D; ++d)
        {
            if (differences[d] != 0.0)
            {
                displacement[d] = std::ldexp(differences[d], exponents[d] - common_exponent);
            }
        }
        return {displacement, common_exponent};
    }

    ////////// Scaled Distance //////////
    template <std::size_t D>
    ScaledNorm scaled_distance(const Vector<D>& a, const Vector<D>& b) // Calculate the Euclidean distance without restoring its physical scale.
    {
        const auto displacement = scaled_displacement(a, b);
        auto length = scaled_vector_norm(displacement.vector);
        if (length.mantissa == 0.0)
        {return {0.0, 0};}
        length.exponent += displacement.exponent;
        return length;
    }
}
