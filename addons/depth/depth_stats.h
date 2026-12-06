#pragma once

// Figures the Depth add-on keeps about its stages and its depth's age, for its log and its controls. Each value is
// counted in a bucket rather than kept, so a game played for hours takes no more memory than one played for a minute.
// No graphics API, so tests can check it on every system.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace depth
{
class Series
{
public:
    // Values from 0 to buckets times width fall in buckets of that width, and larger ones in the last.
    Series(double bucketWidth, size_t buckets) : width(bucketWidth), counts(buckets, 0) {}

    void Add(double value)
    {
        if (!std::isfinite(value) || value < 0)
            return;
        sum += value;
        most = count++ ? std::max(most, value) : value;
        ++counts[std::min(counts.size() - 1, static_cast<size_t>(value / width))];
    }

    void Clear()
    {
        sum = most = 0;
        count = 0;
        std::fill(counts.begin(), counts.end(), 0);
    }

    uint64_t Count() const { return count; }
    double Mean() const { return count ? sum / static_cast<double>(count) : 0; }
    double Max() const { return most; }

    // The value at or below which share of values lie, to the width of a bucket: the top of the bucket it falls in, and
    // no more than the largest value.
    double Percentile(double share) const
    {
        if (!count)
            return 0;
        const double wanted = std::clamp(share, 0.0, 1.0) * static_cast<double>(count);
        uint64_t seen = 0;
        for (size_t i = 0; i < counts.size(); ++i)
        {
            seen += counts[i];
            // The last bucket also holds every larger value, so only the largest bounds it.
            if (static_cast<double>(seen) >= wanted && seen)
                return i + 1 == counts.size() ? most : std::min(most, (static_cast<double>(i) + 1) * width);
        }
        return most;
    }

private:
    double width;
    std::vector<uint64_t> counts;
    double sum = 0;
    double most = 0;
    uint64_t count = 0;
};
} // namespace depth
