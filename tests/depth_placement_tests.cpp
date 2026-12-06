#include "depth/depth_placement.h"

#include <cstdio>

using depth::Adapter;
using depth::GpuChoice;
using depth::Placement;
using depth::Where;

namespace
{
bool Check(bool condition, const char* message)
{
    if (!condition)
        std::printf("Failed: %s\n", message);
    return condition;
}

// Feeds estimates that each took latencyMs, enough for Automatic to decide.
void Feed(Placement& placement, double latencyMs)
{
    for (unsigned i = 0; i < Placement::kWarmup + Placement::kDecideAfter; ++i)
        placement.Observe(latencyMs);
}
} // namespace

int main()
{
    bool ok = true;

    // Picking the other card.
    std::string reason;
    ok &= Check(depth::PickOther({}, reason) == -1 && !reason.empty(), "no cards leaves nothing to pick, and says why");
    const std::vector<Adapter> single = { { "Dedicated", 8ull << 30, true, false, true }, { "Basic Render", 0, false, true, true } };
    ok &= Check(depth::PickOther(single, reason) == -1 && reason == "This computer has no other graphics card.",
                "Unishade's card and a software one are never picked");
    const std::vector<Adapter> unusable = { { "Dedicated", 8ull << 30, true, false, true }, { "Old", 0, false, false, false } };
    ok &= Check(depth::PickOther(unusable, reason) == -1 && reason == "No other graphics card can run the model.",
                "a card that cannot run the model is not picked, and the reason says it is there");
    const std::vector<Adapter> three = { { "Integrated", 512ull << 20, false, false, true },
                                         { "Dedicated", 8ull << 30, true, false, true },
                                         { "Second dedicated", 6ull << 30, false, false, true } };
    ok &= Check(depth::PickOther(three, reason) == 2, "of several other cards, the one with the most memory of its own is picked");

    // The setting decides, as long as the other card is there.
    Placement fixed;
    ok &= Check(fixed.Decide(GpuChoice::Unishade, 250, true, 0) == Where::Unishade, "Unishade's card stays when the setting says so");
    ok &= Check(fixed.Decide(GpuChoice::Other, 250, true, 1) == Where::Other, "the other card is used when the setting says so");
    Feed(fixed, 900);
    ok &= Check(fixed.Decide(GpuChoice::Other, 250, true, 2) == Where::Other, "a slow other card stays when the setting asks for it");
    ok &= Check(fixed.Decide(GpuChoice::Other, 250, false, 3) == Where::Unishade, "without another card the model comes back");
    fixed.SetUnavailable("No other graphics card can run the model.");
    fixed.Decide(GpuChoice::Other, 250, false, 4);
    ok &= Check(fixed.Reason() == "No other graphics card can run the model.", "the reason says why the other card is unavailable");

    // Automatic starts on the other card and stays while it keeps up.
    Placement automatic;
    ok &= Check(automatic.Decide(GpuChoice::Automatic, 250, true, 0) == Where::Other, "Automatic tries the other card first");
    Feed(automatic, 120);
    ok &= Check(automatic.Decide(GpuChoice::Automatic, 250, true, 1) == Where::Other, "a card that keeps up keeps the model");
    ok &= Check(automatic.HasAverage() && automatic.Average() > 119 && automatic.Average() < 121, "the average follows the estimates");

    // Warm-up estimates do not count, and a few slow ones are not enough to move.
    Placement warming;
    warming.Decide(GpuChoice::Automatic, 250, true, 0);
    for (unsigned i = 0; i < Placement::kWarmup; ++i)
        warming.Observe(5000);
    ok &= Check(!warming.HasAverage(), "warm-up estimates are left out of the average");
    for (unsigned i = 0; i + 1 < Placement::kDecideAfter; ++i)
        warming.Observe(900);
    ok &= Check(warming.Decide(GpuChoice::Automatic, 250, true, 1) == Where::Other, "too few estimates decide nothing");

    // A card that cannot keep up gives the model back, and is tried again after a wait that doubles.
    Placement slow;
    slow.Decide(GpuChoice::Automatic, 250, true, 0);
    Feed(slow, 400);
    ok &= Check(slow.Decide(GpuChoice::Automatic, 250, true, 10) == Where::Unishade, "a card slower than the limit gives the model back");
    ok &= Check(!slow.Reason().empty(), "moving back says why");
    ok &= Check(!slow.HasAverage(), "the average starts over on the new card");
    ok &= Check(slow.Decide(GpuChoice::Automatic, 250, true, 10 + Placement::kFirstRetry - 1) == Where::Unishade,
                "the other card is not tried again before the wait");
    ok &= Check(slow.Decide(GpuChoice::Automatic, 250, true, 10 + Placement::kFirstRetry) == Where::Other, "it is tried again after it");
    Feed(slow, 400);
    const double second = 10 + Placement::kFirstRetry + 1;
    ok &= Check(slow.Decide(GpuChoice::Automatic, 250, true, second) == Where::Unishade, "it gives the model back again");
    ok &= Check(slow.Decide(GpuChoice::Automatic, 250, true, second + Placement::kFirstRetry) == Where::Unishade,
                "the second wait is longer than the first");
    ok &= Check(slow.Decide(GpuChoice::Automatic, 250, true, second + 2 * Placement::kFirstRetry) == Where::Other,
                "and doubles");

    // A new limit is tried at once.
    Placement changed;
    changed.Decide(GpuChoice::Automatic, 250, true, 0);
    Feed(changed, 400);
    changed.Decide(GpuChoice::Automatic, 250, true, 1);
    ok &= Check(changed.Decide(GpuChoice::Automatic, 500, true, 2) == Where::Other, "raising the limit tries the other card again at once");

    // A failure keeps the other card out for a while, even when the setting asks for it.
    Placement failing;
    failing.Decide(GpuChoice::Other, 250, true, 0);
    failing.Fail("The other graphics card stopped responding.", 1);
    ok &= Check(failing.Decide(GpuChoice::Other, 250, true, 2) == Where::Unishade, "a failed card is not used at once");
    ok &= Check(failing.Reason() == "The other graphics card stopped responding.", "the failure is the reason");
    ok &= Check(failing.Decide(GpuChoice::Other, 250, true, 1 + Placement::kFirstRetry) == Where::Other, "it is used again after the wait");
    failing.Fail("Again.", 100);
    ok &= Check(failing.Decide(GpuChoice::Other, 250, true, 100 + Placement::kFirstRetry) == Where::Unishade,
                "a second failure waits longer");
    return ok ? 0 : 1;
}
