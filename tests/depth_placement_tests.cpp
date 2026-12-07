#include "depth/depth_placement.h"

#include <cmath>
#include <cstdio>
#include <limits>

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

enum Role
{
    Other,
    Unishade,
    Software,
    Unusable,
    Integrated,
};

Adapter Card(const char* name, uint64_t memory, Role role, uint32_t device = 1)
{
    Adapter card;
    card.name = name;
    card.vendorId = 0x10DE;
    card.deviceId = device;
    card.dedicatedMemory = memory;
    card.unishade = role == Unishade;
    card.software = role == Software;
    card.usable = role != Unusable;
    card.integrated = role == Integrated;
    return card;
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
    using depth::OtherKind;
    using depth::PickOther;
    ok &= Check(PickOther({}, OtherKind::Automatic, "", reason) == -1 && !reason.empty(), "no cards leaves nothing to pick, and says why");
    const std::vector<Adapter> single = { Card("Dedicated", 8ull << 30, Unishade), Card("Basic Render", 0, Software) };
    ok &= Check(PickOther(single, OtherKind::Automatic, "", reason) == -1 && reason == "This computer has no other graphics card.",
                "Unishade's card and a software one are never picked");
    const std::vector<Adapter> unusable = { Card("Dedicated", 8ull << 30, Unishade), Card("Old", 0, Unusable) };
    ok &= Check(PickOther(unusable, OtherKind::Automatic, "", reason) == -1 && reason == "No other graphics card can run the model.",
                "a card that cannot run the model is not picked, and the reason says it is there");

    // A card built into the processor that reports more memory of its own than a dedicated one, as some do from what
    // the firmware sets aside, is still told apart by sharing the processor's memory.
    const std::vector<Adapter> three = { Card("Integrated", 12ull << 30, Integrated, 2), Card("Dedicated", 8ull << 30, Unishade, 3),
                                         Card("Second dedicated", 6ull << 30, Other, 4) };
    ok &= Check(PickOther(three, OtherKind::Automatic, "", reason) == 2, "automatic takes a dedicated card over a built-in one, whatever their memory");
    ok &= Check(PickOther(three, OtherKind::Integrated, "", reason) == 0, "built in is asked for");
    ok &= Check(PickOther(three, OtherKind::Dedicated, "", reason) == 2, "dedicated is asked for");
    ok &= Check(PickOther(three, OtherKind::Picked, depth::AdapterId(three[0]), reason) == 0, "a picked card is found by its identity");
    ok &= Check(PickOther(three, OtherKind::Picked, depth::AdapterId(three[1]), reason) == -1, "Unishade's own card cannot be picked as the other");
    ok &= Check(PickOther(three, OtherKind::Picked, "10DE:9999:00000000", reason) == -1 &&
                    reason.find("not in this computer any more") != std::string::npos,
                "a picked card that is gone says so");
    ok &= Check(PickOther(three, OtherKind::Picked, "", reason) == -1 && reason.find("No graphics card is picked") != std::string::npos,
                "with none picked, it says so");

    const std::vector<Adapter> laptop = { Card("Integrated", 128ull << 20, Integrated, 2), Card("Dedicated", 8ull << 30, Unishade, 3) };
    ok &= Check(PickOther(laptop, OtherKind::Automatic, "", reason) == 0, "with only a built-in card besides Unishade's, automatic takes it");
    ok &= Check(PickOther(laptop, OtherKind::Dedicated, "", reason) == -1 && reason.find("no other dedicated") != std::string::npos,
                "asking for a dedicated card a laptop lacks says so");
    const std::vector<Adapter> twoDedicated = { Card("Dedicated", 8ull << 30, Unishade, 3), Card("Smaller", 4ull << 30, Other, 4),
                                                Card("Larger", 6ull << 30, Other, 5) };
    ok &= Check(PickOther(twoDedicated, OtherKind::Automatic, "", reason) == 2, "of two of a kind, the one with more memory of its own");
    ok &= Check(PickOther(twoDedicated, OtherKind::Integrated, "", reason) == -1 && reason.find("built into the processor") != std::string::npos,
                "asking for a built-in card a desktop lacks says so");
    ok &= Check(depth::AdapterId(Card("A", 0, Other, 0x21C4)) == "10DE:21C4:00000000", "the identity reads as vendor, device and subsystem");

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

    // Times that cannot be times are left out.
    Placement odd;
    odd.Decide(GpuChoice::Automatic, 250, true, 0);
    Feed(odd, 100);
    odd.Observe(std::nan(""));
    odd.Observe(std::numeric_limits<double>::infinity());
    odd.Observe(-5);
    ok &= Check(odd.Average() > 99 && odd.Average() < 101, "NaN, infinite and negative times leave the average alone");
    ok &= Check(odd.Decide(GpuChoice::Automatic, 250, true, 1) == Where::Other, "and decide nothing");

    // A limit that is not a usable number falls back to the default rather than keeping a slow card.
    Placement badLimit;
    badLimit.Decide(GpuChoice::Automatic, std::nan(""), true, 0);
    Feed(badLimit, 400);
    ok &= Check(badLimit.Decide(GpuChoice::Automatic, std::nan(""), true, 1) == Where::Unishade, "a NaN limit acts as the default");

    // Missing samples: without estimates there is nothing to decide on, however long it has been.
    Placement quiet;
    quiet.Decide(GpuChoice::Automatic, 250, true, 0);
    ok &= Check(quiet.Decide(GpuChoice::Automatic, 250, true, 10000) == Where::Other && !quiet.HasAverage(),
                "no estimates keep the model where it is");

    // Near the limit: an average right at it stays, so times that hover around it do not move the model.
    Placement edge;
    edge.Decide(GpuChoice::Automatic, 250, true, 0);
    Feed(edge, 250);
    ok &= Check(edge.Decide(GpuChoice::Automatic, 250, true, 1) == Where::Other, "an average at the limit keeps the model");
    for (int i = 0; i < 5; ++i)
        edge.Observe(i % 2 ? 260 : 240);
    ok &= Check(edge.Decide(GpuChoice::Automatic, 250, true, 2) == Where::Other, "times around the limit keep it too");

    // The retry wait has a ceiling.
    Placement capped;
    double now = 0;
    for (int i = 0; i < 12; ++i)
    {
        capped.Decide(GpuChoice::Automatic, 250, true, now);
        Feed(capped, 400);
        capped.Decide(GpuChoice::Automatic, 250, true, now);
        now += Placement::kLongestRetry + 1;
    }
    capped.Decide(GpuChoice::Automatic, 250, true, now);
    Feed(capped, 400);
    capped.Decide(GpuChoice::Automatic, 250, true, now);
    ok &= Check(capped.Decide(GpuChoice::Automatic, 250, true, now + Placement::kLongestRetry) == Where::Other,
                "the wait never grows past the longest");

    // A card that works again after failing earns short waits back.
    Placement recovered;
    recovered.Decide(GpuChoice::Automatic, 250, true, 0);
    recovered.Fail("Stopped.", 0);
    recovered.Fail("Stopped again.", 1);
    ok &= Check(recovered.Decide(GpuChoice::Automatic, 250, true, 1 + 2 * Placement::kFirstRetry) == Where::Other, "it comes back after the wait");
    Feed(recovered, 100);
    recovered.Fail("Once more.", 1000);
    ok &= Check(recovered.Decide(GpuChoice::Automatic, 250, true, 1000 + Placement::kFirstRetry) == Where::Other,
                "after working well, the next failure waits only the first wait");

    // A permanent incompatibility is never retried, whatever the setting.
    Placement incompatible;
    incompatible.Decide(GpuChoice::Other, 250, true, 0);
    incompatible.Fail("The cards cannot share memory.", 1, true);
    ok &= Check(incompatible.Decide(GpuChoice::Other, 250, true, 1e9) == Where::Unishade, "a permanent failure is not retried");
    ok &= Check(incompatible.Decide(GpuChoice::Automatic, 500, true, 2e9) == Where::Unishade, "not even after the setting changes");
    ok &= Check(incompatible.Reason() == "The cards cannot share memory.", "and says why");

    // The other card going away and coming back.
    Placement comings;
    ok &= Check(comings.Decide(GpuChoice::Automatic, 250, true, 0) == Where::Other, "the card is used while it is there");
    ok &= Check(comings.Decide(GpuChoice::Automatic, 250, false, 1) == Where::Unishade, "not while it is not");
    ok &= Check(comings.Decide(GpuChoice::Automatic, 250, true, 2) == Where::Other, "and again once it is back");

    // A new model size or Detail starts the measurements over, without moving the model.
    Placement resized;
    resized.Decide(GpuChoice::Automatic, 250, true, 0);
    Feed(resized, 100);
    resized.Restart();
    ok &= Check(!resized.HasAverage() && resized.Current() == Where::Other, "a restart clears the average and keeps the card");
    return ok ? 0 : 1;
}
