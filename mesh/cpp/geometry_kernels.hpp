#ifndef MESH_GEOMETRY_KERNELS_HPP
#define MESH_GEOMETRY_KERNELS_HPP

#include "mathematics/vectors.hpp"
#include "mathematics/precision.hpp"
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
    using namespace mathematics;

    ////////// Coordinate Scaling //////////
    template <std::size_t D, typename Index, typename CoordinateAccessor>
    std::array<int, D> geometry_scaling_exponents(
        Index start,
        Index end,
        const CoordinateAccessor& coordinate
    )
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
    int common_vector_exponent(
        const std::vector<ExpansionVector<D>>& vectors,
        const std::array<int, D>& exponents
    )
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
    Vector<D> normalise_expansion_vector(
        const ExpansionVector<D>& vector,
        const std::array<int, D>& exponents,
        int common_exponent
    )
    {
        Vector<D> result{};
        for (std::size_t j = 0; j < D; ++j)
        {
            try
            {
                result[j] = estimate_scaled_expansion({vector[j], exponents[j] - common_exponent});
            }
            catch (const std::underflow_error&)
            {
                result[j] = 0.0; // A relative component may legitimately round to zero.
            }
        }
        return result;
    }

    ///////// Area Vector Exponents //////////
    template <std::size_t D>
    std::array<int, D> area_vector_exponents(
        const std::array<int, D>& exponents
    )
    {
        static_assert(D == 2 || D == 3);
        if constexpr (D == 2)
        {
            return {exponents[1], exponents[0]};
        }
        else
        {
            return {
                exponents[1] + exponents[2],
                exponents[2] + exponents[0],
                exponents[0] + exponents[1]
            };
        }
    }

    ////////// Exact Fan Triangulation //////////
    struct FanAreaVectors
    {
        std::vector<ExpansionVector3> simplex_vectors;
        ExpansionVector3 total_area_vector{};
    };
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
            {
                result.total_area_vector[j] = expansion_sum(result.total_area_vector[j], simplex_vector[j]);
            }
            result.simplex_vectors.push_back(std::move(simplex_vector));
        }
        return result;
    }

    ////////// Normalised Simplex Areas //////////
    struct NormalisedSimplexAreas
    {
        std::vector<double> simplex_areas;
        Expansion total_area;
    };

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
}

#endif
