#include "depth/depth_precision.h"

#include <cstdio>
#include <string>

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
    ok &= Check(Faster(50, 49) == Precision::Half, "within the noise, half precision is kept, which Depth always ran");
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
    ok &= Check(remembered.back().card == "C", "the newest choice is last");
    RememberPrecision(remembered, "A long key 518x294 files 0123456789ABCDEF", Precision::Full);
    ok &= Check(FindPrecisionChoice(ParsePrecisionChoices(FormatPrecisionChoices(remembered)), "A long key 518x294 files 0123456789ABCDEF"),
                "a key with spaces reads back");

    // Only so many choices are kept, the newest.
    std::vector<depth::PrecisionChoice> many;
    for (int i = 0; i < 40; ++i)
        RememberPrecision(many, "card " + std::to_string(i), Precision::Half);
    ok &= Check(many.size() == depth::kMostPrecisionChoices, "the file keeps a limited number of choices");
    ok &= Check(!FindPrecisionChoice(many, "card 0") && FindPrecisionChoice(many, "card 39"), "the oldest choices go first");
    RememberPrecision(many, "card 10", Precision::Full);
    ok &= Check(many.size() == depth::kMostPrecisionChoices && many.back().card == "card 10", "a choice made again becomes the newest");

    // Which export is used when one of them fails.
    using depth::PickPrecision;
    ok &= Check(PickPrecision({ true, 85 }, { true, 30 }) == Precision::Full, "both work: the faster");
    ok &= Check(PickPrecision({ true, 85 }, { false, 30 }) == Precision::Half, "full precision returned unusable depth: half");
    ok &= Check(PickPrecision({ false, 30 }, { true, 85 }) == Precision::Full, "half precision returned unusable depth: full, however slow");
    ok &= Check(PickPrecision({ false, 0 }, { false, 0 }) == Precision::Half, "neither works: half, which fails as before");

    // Files told apart.
    using depth::Fnv1a;
    ok &= Check(Fnv1a("") == 14695981039346656037ull && Fnv1a("a") == 0xaf63dc4c8601ec8cull, "FNV-1a's published values");
    ok &= Check(Fnv1a("b", Fnv1a("a")) == Fnv1a("ab"), "a hash carries on");
    return ok ? 0 : 1;
}
