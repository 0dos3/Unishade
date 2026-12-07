#include "depth/depth_precision.h"

#include <cstdio>

using depth::Faster;
using depth::FindPrecisionChoice;
using depth::FormatPrecisionChoices;
using depth::MedianOf;
using depth::ParsePrecisionChoices;
using depth::Precision;
using depth::RememberPrecision;

namespace
{
bool Check(bool condition, const char* message)
{
    if (!condition)
        std::printf("Failed: %s\n", message);
    return condition;
}
} // namespace

int main()
{
    bool ok = true;

    // Which export is faster.
    ok &= Check(Faster(85, 30) == Precision::Full, "full precision three times faster is taken");
    ok &= Check(Faster(30, 85) == Precision::Half, "half precision faster keeps half");
    ok &= Check(Faster(50, 49) == Precision::Half, "within the noise, half precision is kept, which uses half the memory");
    ok &= Check(Faster(50, 47) == Precision::Full, "past the noise, full precision is taken");

    ok &= Check(MedianOf({ 5, 1, 3 }) == 3, "the middle of an odd set");
    ok &= Check(MedianOf({ 4, 1, 3, 2 }) == 2.5, "the middle of an even set");
    ok &= Check(MedianOf({}) == 0, "no times");

    // The file the choices are remembered in.
    const auto choices = ParsePrecisionChoices("10DE:21C4:C75A1462 32.0.15.6094=full\r\n8086:9A49:00000000 31.0.101.4502=half\n"
                                               "broken line\nnothing=\n=full\nA=quarter\nB=full");
    ok &= Check(choices.size() == 3, "lines that are not a choice are left out");
    const auto* nvidia = FindPrecisionChoice(choices, "10DE:21C4:C75A1462 32.0.15.6094");
    ok &= Check(nvidia && nvidia->precision == Precision::Full, "a card's choice is found by its identity and driver");
    ok &= Check(!FindPrecisionChoice(choices, "10DE:21C4:C75A1462 32.0.15.7000"), "a new driver is measured again");
    ok &= Check(FormatPrecisionChoices(choices) == "10DE:21C4:C75A1462 32.0.15.6094=full\n8086:9A49:00000000 31.0.101.4502=half\nB=full\n",
                "choices are written back one a line");

    auto remembered = choices;
    RememberPrecision(remembered, "B", Precision::Half);
    ok &= Check(remembered.size() == 3 && FindPrecisionChoice(remembered, "B")->precision == Precision::Half, "a card measured again is replaced");
    RememberPrecision(remembered, "C", Precision::Full);
    ok &= Check(remembered.size() == 4 && FindPrecisionChoice(remembered, "C")->precision == Precision::Full, "a new card is added");
    ok &= Check(ParsePrecisionChoices(FormatPrecisionChoices(remembered)).size() == 4, "what is written reads back");
    return ok ? 0 : 1;
}
