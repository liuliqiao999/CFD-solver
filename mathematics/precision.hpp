
#pragma once

#include <cmath>
#include <stdexcept>
#include <vector>
#include <algorithm>
#include <array>
#include <limits>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace mathematics
{
    struct ErrorFreeResult
    {double value; double error;};
    using Expansion = std::vector<double>;
    // Error-free transformations
    inline ErrorFreeResult two_sum(double a, double b)
    {
        const double value = a + b;
        const double b_virtual = value - a;
        const double a_virtual = value - b_virtual;
        const double b_error = b - b_virtual;
        const double a_error = a - a_virtual;
        return {value, a_error + b_error};
    }

    inline ErrorFreeResult two_diff(double a, double b)
    {
        const double value = a - b;
        const double b_virtual = a - value;
        const double a_virtual = value + b_virtual;
        const double b_error = b_virtual - b;
        const double a_error = a - a_virtual;
        return {value, a_error + b_error};
    }

    // Exponent of the least significant non-zero bit.
    inline int least_significant_bit_exponent(double value)
    {
        if (!std::isfinite(value) || value == 0.0)
        {throw std::invalid_argument("Invalid bit exponent operand.");}
        constexpr int digits = std::numeric_limits<double>::digits;
        int exponent = 0;
        const double mantissa = std::frexp(std::abs(value), & exponent);
        double significand = std::ldexp(mantissa, digits);
        int bit_exponent = exponent - digits;
        while (std::fmod(significand, 2.0) == 0.0)
        {significand *= 0.5; ++bit_exponent;}
        return bit_exponent;
    }

    inline ErrorFreeResult checked_two_product(double a, double b)
    {
        if (!std::isfinite(a) || !std::isfinite(b))
        {throw std::invalid_argument("Non-finite product operand.");}
        if (a == 0.0 || b == 0.0)
        {return {0.0, 0.0};}
        constexpr int digits = std::numeric_limits<double>::digits;
        constexpr int minimum_exponent = std::numeric_limits<double>::min_exponent - digits;
        const double value = a * b;
        if (!std::isfinite(value)) {throw std::overflow_error("Product overflow.");}
        int exponent_a = 0;
        int exponent_b = 0;
        std::frexp(a, &exponent_a);
        std::frexp(b, &exponent_b);
        // Fast path using the conservative exponent bound.
        if (exponent_a + exponent_b - 2 * digits < minimum_exponent)
        {
            // Refine the bound using the actual significant bits.
            const int bit_exponent_a = least_significant_bit_exponent(a);
            const int bit_exponent_b = least_significant_bit_exponent(b);
            if (bit_exponent_a + bit_exponent_b < minimum_exponent)
            {throw std::underflow_error("Product residual is unrepresentable.");}
        }
        const double error = std::fma(a, b, -value);
        if (!std::isfinite(error))
        {throw std::overflow_error("Product residual overflow.");}
        return {value, error};
    }

    // Expansion construction
    inline Expansion make_expansion(double value)
    {
        if (!std::isfinite(value)) {throw std::invalid_argument("Non-finite expansion value.");}
        if (value == 0.0) {return {};}
        return {value};
    }

    inline Expansion make_expansion(const ErrorFreeResult& result)
    {
        if (!std::isfinite(result.value) || !std::isfinite(result.error))
        {throw std::overflow_error("Non-finite arithmetic result.");}
        Expansion expansion;
        expansion.reserve(2);
        if (result.error != 0.0)
        {expansion.push_back(result.error);}
        if (result.value != 0.0)
        {expansion.push_back(result.value);}
        return expansion;
    }

    // Expansion arithmetic
    inline Expansion grow_expansion(const Expansion& expansion, double value)
    {
        if (!std::isfinite(value))
        {throw std::invalid_argument("Non-finite expansion value.");}
        Expansion result;
        result.reserve(expansion.size() + 1);
        double accumulator = value;
        for (const double component : expansion)
        {
            const auto sum = two_sum(accumulator, component);
            if (!std::isfinite(sum.value) || !std::isfinite(sum.error))
            {throw std::overflow_error("Expansion addition overflow.");}
            if (sum.error != 0.0)
            {result.push_back(sum.error);}
            accumulator = sum.value;
        }
        if (accumulator != 0.0)
        {result.push_back(accumulator);}
        return result;
    }

    inline Expansion expansion_sum(const Expansion& a, const Expansion& b)
    {
        Expansion result = a;
        for (const double component : b)
        {result = grow_expansion(result, component);}
        return result;
    }

    inline Expansion expansion_difference(const Expansion& a, const Expansion& b)
    {
        Expansion result = a;
        for (const double component : b)
        {result = grow_expansion(result, -component);}
        return result;
    }

    inline Expansion scale_expansion(const Expansion& expansion, double scalar)
    {
        if (!std::isfinite(scalar))
        {throw std::invalid_argument("Non-finite expansion scalar.");}
        if (scalar == 0.0 || expansion.empty())
        {return {};}
        Expansion result;
        for (const double component : expansion)
        {
            const auto product = checked_two_product(component, scalar);
            const Expansion terms = make_expansion(product);
            result = expansion_sum(result, terms);
        }
        return result;
    }

    inline Expansion expansion_product(const Expansion& a, const Expansion& b)
    {
        if (a.empty() || b.empty()) {return {};}
        Expansion result;
        for (const double component : b)
        {result = expansion_sum(result, scale_expansion(a, component));}
        return result;
    }

    // Exact expansion accumulation
    namespace detail
    {
        using Accumulator = std::array<std::uint64_t, 34>;
        inline void add_word(Accumulator& accumulator, std::size_t index, std::uint64_t value)
        {
            while (value != 0)
            {
                if (index >= accumulator.size())
                {throw std::overflow_error("Accumulator overflow.");}
                const std::uint64_t previous = accumulator[index];
                accumulator[index] += value;
                value = accumulator[index] < previous ? 1 : 0;
                ++index;
            }
        }

        inline void accumulate(Accumulator& accumulator, std::uint64_t significand, unsigned int shift)
        {
            const std::size_t index = shift / 64;
            const unsigned int offset = shift % 64;
            add_word(accumulator, index, significand << offset);
            if (offset != 0)
            {
                add_word(accumulator, index + 1, significand >> (64 - offset));
            }
        }

        inline int compare(const Accumulator& a, const Accumulator& b)
        {
            for (std::size_t i = a.size(); i-- > 0;)
            {
                if (a[i] > b[i]) {return 1;}
                if (a[i] < b[i]) {return -1;}
            }
            return 0;
        }

        inline Accumulator subtract(const Accumulator& a, const Accumulator& b)
        {
            Accumulator result{};
            std::uint64_t borrow = 0;
            for (std::size_t i = 0; i < a.size(); ++i)
            {
                const std::uint64_t difference = a[i] - b[i];
                result[i] = difference - borrow;
                borrow = (a[i] < b[i]) || (difference < borrow);
            }
            return result;
        }

        inline bool get_bit(const Accumulator& accumulator, long long index)
        {
            if (index < 0 || index >= static_cast<long long>(accumulator.size() * 64))
            {return false;}
            return (accumulator[index / 64] >> (index % 64)) & std::uint64_t{1};
        }

        inline int highest_bit(const Accumulator& accumulator)
        {
            for (std::size_t i = accumulator.size(); i-- > 0;)
            {
                std::uint64_t word = accumulator[i];
                if (word != 0)
                {
                    int bit = 0;
                    while (word >>= 1) {++bit;}
                    return static_cast<int>(i * 64) + bit;
                }
            }
            return -1;
        }

        inline unsigned int divide_by_three(Accumulator& accumulator)
        {
            constexpr std::uint64_t mask = 0xffffffffULL;
            std::uint64_t remainder = 0;
            std::size_t i = accumulator.size();
            while (i > 0 && accumulator[i - 1] == 0)
            {--i;}
            while (i > 0)
            {
                --i;
                const std::uint64_t word = accumulator[i];
                const std::uint64_t high = (remainder << 32) | (word >> 32);
                const std::uint64_t q_high = high / 3;
                remainder = high % 3;
                const std::uint64_t low = (remainder << 32) | (word & mask);
                const std::uint64_t q_low = low / 3;
                remainder = low % 3;
                accumulator[i] = (q_high << 32) | q_low;
            }
            return static_cast<unsigned int>(remainder);
        }

        inline bool has_lower_bits(const Accumulator& accumulator, long long limit)
        {
            if (limit <= 0) {return false;}
            const long long capacity = static_cast<long long>(accumulator.size() * 64);
            limit = std::min(limit, capacity);
            const std::size_t words = static_cast<std::size_t>(limit / 64);
            const unsigned int remaining = static_cast<unsigned int>(limit % 64);
            for (std::size_t i = 0; i < words; ++i)
            {
                if (accumulator[i] != 0) {return true;}
            }
            if (remaining != 0)
            {
                const std::uint64_t mask = (std::uint64_t{1} << remaining) - 1;
                if ((accumulator[words] & mask) != 0)
                {return true;}
            }
            return false;
        }

        inline double round_expansion(const Expansion& expansion, int exponent, unsigned int divisor = 1)
        {
            static_assert(
                sizeof(double) == sizeof(std::uint64_t) &&
                std::numeric_limits<double>::is_iec559 &&
                std::numeric_limits<double>::digits == 53 &&
                std::numeric_limits<double>::max_exponent == 1024 &&
                std::numeric_limits<double>::min_exponent == -1021,
                "IEEE 754 binary64 is required."
            );
            if (divisor != 1 && divisor != 2 && divisor != 6)
            {throw std::invalid_argument("Unsupported expansion divisor.");}
            long long adjusted_exponent = exponent;
            if (divisor == 2 || divisor == 6)
            {--adjusted_exponent;}
            constexpr int minimum_exponent = -1074;
            Accumulator positive{};
            Accumulator negative{};
            // Accumulate exact binary64 significands.
            for (const double component : expansion)
            {
                if (!std::isfinite(component))
                {throw std::invalid_argument("Non-finite expansion component.");}
                if (component == 0.0) {continue;}
                std::uint64_t bits = 0;
                std::memcpy(&bits, &component, sizeof(bits));
                const bool sign = (bits >> 63) != 0;
                const unsigned int biased_exponent = static_cast<unsigned int>((bits >> 52) & 0x7ff);
                std::uint64_t significand = bits & ((std::uint64_t{1} << 52) - 1);
                unsigned int shift = 0;
                if (biased_exponent != 0)
                {
                    significand |= std::uint64_t{1} << 52;
                    shift = biased_exponent - 1;
                }
                accumulate(sign ? negative : positive, significand, shift);
            }
            // Resolve exact cancellation.
            const int comparison = compare(positive, negative);
            if (comparison == 0) {return 0.0;}
            const bool sign = comparison < 0;
            Accumulator magnitude = sign ? subtract(negative, positive) : subtract(positive, negative);
            // Divide the exact integer magnitude before rounding.
            unsigned int remainder = 0;
            if (divisor == 6)
            {remainder = divide_by_three(magnitude);}
            int leading_bit = highest_bit(magnitude);
            // Account for a non-zero fractional quotient.
            if (leading_bit < 0)
            {
                if (remainder == 0) {return 0.0;}
                leading_bit = (remainder == 1) ? -2 : -1;
            }
            // Access integer and fractional quotient bits.
            const auto quotient_bit = [&](long long index) -> bool
            {
                if (index >= 0)
                {return get_bit(magnitude, index);}
                if (remainder == 0) {return false;}
                const bool odd = (index % 2) != 0;
                return remainder == 1 ? !odd : odd;
            };
            const long long leading_exponent =  static_cast<long long>(leading_bit) + minimum_exponent + adjusted_exponent;
            if (leading_exponent > 1023)
            {throw std::overflow_error("Expansion evaluation overflow.");}
            // Select the final binary64 rounding position.
            const long long target_exponent = std::max(leading_exponent - 52, static_cast<long long>(minimum_exponent));
            const long long shift = target_exponent - minimum_exponent - adjusted_exponent;
            std::uint64_t significand = 0;
            for (long long i = leading_bit; i >= shift; --i)
            {significand = (significand << 1) | static_cast<std::uint64_t>(quotient_bit(i));}
            // Round to nearest, ties to even.
            const bool guard = quotient_bit(shift - 1);
            const bool sticky = has_lower_bits(magnitude, shift - 1)|| remainder != 0;
            if (guard && (sticky || (significand & 1)))
            {++significand;}
            if (significand == 0)
            {throw std::underflow_error("Expansion evaluation underflow.");
            }
            const double result = std::ldexp(static_cast<double>(significand), static_cast<int>(target_exponent));
            if (!std::isfinite(result))
            {throw std::overflow_error("Expansion evaluation overflow.");}
            return sign ? -result : result;
        }
    }

    // Expansion evaluation
    inline double estimate_expansion(const Expansion& expansion)
    {
        return detail::round_expansion(expansion, 0);
    }

    // Expansion vector operations
    template <std::size_t D>
    using ExpansionVector = std::array<Expansion, D>;
    using ExpansionVector3 = ExpansionVector<3>;
    template <std::size_t D>
    inline ExpansionVector<D> expansion_vector_difference(
        const std::array<double, D>& a,
        const std::array<double, D>& b
    )
    {
        ExpansionVector<D> result;
        for (std::size_t i = 0; i < D; ++i)
        {
            result[i] = make_expansion(two_diff(a[i], b[i]));
        }
        return result;
    }

    inline Expansion expansion_dot_product(
        const ExpansionVector3& a,
        const ExpansionVector3& b
    )
    {
        Expansion result;
        for (std::size_t i = 0; i < 3; ++i)
        {result = expansion_sum(result, expansion_product(a[i], b[i]));}
        return result;
    }

    inline Expansion expansion_cross_product(
        const ExpansionVector<2>& a,
        const ExpansionVector<2>& b
    )
    {
        return expansion_difference(expansion_product(a[0], b[1]), expansion_product(a[1], b[0]));
    }

    inline ExpansionVector3 expansion_cross_product(
        const ExpansionVector3& a,
        const ExpansionVector3& b
    )
    {
        return
        {
            expansion_difference(expansion_product(a[1], b[2]), expansion_product(a[2], b[1])),
            expansion_difference(expansion_product(a[2], b[0]), expansion_product(a[0], b[2])),
            expansion_difference(expansion_product(a[0], b[1]), expansion_product(a[1], b[0]))
        };
    }

    inline Expansion expansion_scalar_triple_product(
        const ExpansionVector3& a,
        const ExpansionVector3& b,
        const ExpansionVector3& c
    )
    {
        return expansion_dot_product(a, expansion_cross_product(b, c));
    }

    // Power-of-two scaling
    struct ScaledExpansion{Expansion components; int exponent;};
    inline double scale_coordinate(double value, int exponent)
    {
        if (!std::isfinite(value))
        {throw std::invalid_argument("Non-finite coordinate.");}
        if (exponent == std::numeric_limits<int>::min())
        {throw std::invalid_argument("Invalid scaling exponent.");}
        const double scaled = std::ldexp(value, -exponent);
        if (!std::isfinite(scaled))
        {throw std::overflow_error("Coordinate scaling overflow.");}
        if (std::ldexp(scaled, exponent) != value)
        {throw std::underflow_error("Coordinate scaling loses precision.");}
        return scaled;
    }

    template <std::size_t D>
    inline std::array<double, D> scale_coordinates(
        const std::array<double, D>& point,
        const std::array<int, D>& exponents
    )
    {
        std::array<double, D> scaled{};
        for (std::size_t i = 0; i < D; ++i)
        {
            scaled[i] = scale_coordinate(point[i], exponents[i]);
        }
        return scaled;
    }


    inline double estimate_scaled_expansion(
        const ScaledExpansion& expansion,
        unsigned int divisor = 1
    )
    {
        return detail::round_expansion(
            expansion.components,
            expansion.exponent,
            divisor
        );
    }
}
