#include "depth/depth_stats.h"

#include <cmath>
#include <cstdio>
#include <limits>

using depth::Series;

namespace
{
bool Check(bool condition, const char* message)
{
    if (!condition)
        std::printf("Failed: %s\n", message);
    return condition;
}

bool Near(double a, double b)
{
    return std::abs(a - b) < 1e-9;
}
} // namespace

int main()
{
    bool ok = true;

    Series empty(1, 10);
    ok &= Check(empty.Count() == 0 && empty.Mean() == 0 && empty.Max() == 0 && empty.Percentile(0.95) == 0, "an empty series reads as zero");

    Series series(1, 100);
    for (int i = 1; i <= 100; ++i)
        series.Add(i - 0.5);
    ok &= Check(series.Count() == 100, "every value is counted");
    ok &= Check(Near(series.Mean(), 50), "the mean is exact");
    ok &= Check(Near(series.Max(), 99.5), "so is the largest");
    ok &= Check(Near(series.Percentile(0.5), 50), "the middle to a bucket");
    ok &= Check(Near(series.Percentile(0.95), 95), "the 95th percentile to a bucket");
    ok &= Check(Near(series.Percentile(1), 99.5), "never above the largest");

    series.Add(-1);
    series.Add(std::numeric_limits<double>::quiet_NaN());
    series.Add(std::numeric_limits<double>::infinity());
    ok &= Check(series.Count() == 100, "values that are not times are left out");

    Series small(0.1, 10);
    small.Add(0.05);
    small.Add(250);
    ok &= Check(Near(small.Max(), 250) && Near(small.Percentile(1), 250), "values past the last bucket still count as they are at the top");
    ok &= Check(Near(small.Percentile(0.5), 0.1), "and the rest stay in theirs");

    small.Clear();
    ok &= Check(small.Count() == 0 && small.Max() == 0 && small.Percentile(0.5) == 0, "clearing starts over");
    small.Add(0.25);
    ok &= Check(Near(small.Max(), 0.25), "the largest after clearing is the new one");
    return ok ? 0 : 1;
}
