#pragma once

// Which graphics card the Depth add-on runs its model on, decided without any graphics API, so tests can check it on
// every system. depth_addon.cpp measures and moves the model. Only the model moves: shrinking the frame for it and
// turning its output into DEPTH stay on the graphics card Unishade draws with, which holds the frame and DEPTH, so
// only the model's small input and output cross between the cards.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace depth
{
// The choices of the "Run the model on" setting, in its order.
enum class GpuChoice
{
    Unishade = 0, // the graphics card Unishade draws with
    Automatic = 1, // another one while it keeps up, otherwise Unishade's
    Other = 2,     // another one whenever it works
};

enum class Where
{
    Unishade,
    Other,
};

// The choices of the "Other graphics card" setting, in its order: which card the model moves to.
enum class OtherKind
{
    Automatic = 0,  // a dedicated one when there is one, otherwise the one built into the processor
    Integrated = 1, // the one built into the processor
    Dedicated = 2,  // one with memory of its own
    Picked = 3,     // the one picked in Depth's controls, saved by its identity
};

// A graphics card as the system lists it.
struct Adapter
{
    std::string name;
    uint32_t vendorId = 0; // PCI identity, which stays the same across restarts and driver updates, unlike the LUID
    uint32_t deviceId = 0;
    uint32_t subsystemId = 0;
    uint64_t dedicatedMemory = 0; // bytes of its own memory
    uint64_t sharedMemory = 0;    // bytes of the processor's memory it can use
    bool unishade = false;        // the one Unishade draws with
    bool software = false;        // drawn by the processor, such as Microsoft's Basic Render Driver
    bool usable = false;          // it can make the device the model runs on
    // It shares memory with the processor, as Direct3D 12 says of a card built into it, whatever memory of its own it
    // reports. Only known for usable cards.
    bool integrated = false;
};

// How a card is saved when it is picked: its PCI identity, so the same card is found after a restart, whatever its LUID
// and its place in the list. Two of the same model in one computer cannot be told apart this way, and the first is
// taken.
inline std::string AdapterId(const Adapter& adapter)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%04X:%04X:%08X", adapter.vendorId, adapter.deviceId, adapter.subsystemId);
    return text;
}

// The card the model runs on when it leaves Unishade's, as kind says, of the usable hardware cards other than
// Unishade's. Of several that fit, the one with the most memory of its own. Automatic takes a dedicated card over one
// built into the processor, which is usually slower, until the model is measured on them. -1 when none fits, with why
// in reason.
inline int PickOther(const std::vector<Adapter>& adapters, OtherKind kind, const std::string& picked, std::string& reason)
{
    int best = -1;
    bool sawOther = false, sawUsable = false;
    const auto better = [&](size_t i) {
        if (best < 0)
            return true;
        const Adapter& a = adapters[i];
        const Adapter& b = adapters[best];
        if (kind == OtherKind::Automatic && a.integrated != b.integrated)
            return !a.integrated;
        return a.dedicatedMemory > b.dedicatedMemory;
    };
    for (size_t i = 0; i < adapters.size(); ++i)
    {
        const Adapter& adapter = adapters[i];
        if (adapter.unishade || adapter.software)
            continue;
        sawOther = true;
        if (!adapter.usable)
            continue;
        sawUsable = true;
        const bool fits = kind == OtherKind::Automatic || (kind == OtherKind::Integrated && adapter.integrated) ||
                          (kind == OtherKind::Dedicated && !adapter.integrated) || (kind == OtherKind::Picked && AdapterId(adapter) == picked);
        if (fits && better(i))
            best = static_cast<int>(i);
    }
    if (best >= 0)
        return best;
    if (!sawOther)
        reason = "This computer has no other graphics card.";
    else if (!sawUsable)
        reason = "No other graphics card can run the model.";
    else if (kind == OtherKind::Integrated)
        reason = "This computer has no other graphics card built into the processor that can run the model.";
    else if (kind == OtherKind::Dedicated)
        reason = "This computer has no other dedicated graphics card that can run the model.";
    else if (picked.empty())
        reason = "No graphics card is picked under Depth's settings.";
    else
        reason = "The graphics card picked under Depth's settings is not in this computer any more, or cannot run the model.";
    return -1;
}

// Moves the model between the cards as GpuChoice says. Automatic starts on the other card, since what runs there costs
// the game nothing, and comes back to Unishade's once depth takes longer than the setting allows from frame to result.
// It tries the other card again after a wait that doubles each time, so a card that cannot keep up costs one rebuild
// of the model every few minutes at most, rather than moving back and forth.
class Placement
{
public:
    // Estimates that only warm the model up, which DirectML runs slower, and the estimates averaged before deciding.
    static constexpr unsigned kWarmup = 3;
    static constexpr unsigned kDecideAfter = 10;
    // Weight of each new estimate in the average.
    static constexpr double kSmoothing = 0.1;
    // Seconds before the other card is tried again, doubled each time up to the longest.
    static constexpr double kFirstRetry = 30;
    static constexpr double kLongestRetry = 600;
    // The default of Longest wait for depth, used for a limit that is not a usable number.
    static constexpr double kDefaultLimitMs = 250;

    // Where the model should run now. available says whether there is another card to run on. Changing choice or
    // limitMs starts over, so a new setting is tried at once.
    Where Decide(GpuChoice newChoice, double newLimitMs, bool available, double now)
    {
        // A limit that is not a number would make every comparison false and keep a slow card for good.
        if (!std::isfinite(newLimitMs) || newLimitMs <= 0)
            newLimitMs = kDefaultLimitMs;
        if (newChoice != choice || newLimitMs != limitMs)
        {
            choice = newChoice;
            limitMs = newLimitMs;
            retryAfter = kFirstRetry;
            retryAt = 0;
            if (where == Where::Unishade)
                Reset();
        }
        Where wanted = Where::Unishade;
        if (choice == GpuChoice::Unishade)
            reason = "The setting keeps it on Unishade's graphics card.";
        else if (!available)
            reason = unavailable.empty() ? "There is no other graphics card to run it on." : unavailable;
        else if (now < failedUntil)
            reason = failure;
        else if (choice == GpuChoice::Other)
        {
            wanted = Where::Other;
            reason.clear();
        }
        else if (where == Where::Other)
        {
            wanted = Where::Other;
            if (count >= kDecideAfter && average > limitMs)
            {
                wanted = Where::Unishade;
                reason = "The other graphics card took " + Milliseconds(average) + " from frame to depth, longer than the " +
                         Milliseconds(limitMs) + " allowed.";
                retryAt = now + retryAfter;
                retryAfter = std::min(retryAfter * 2, kLongestRetry);
            }
            else
                reason.clear();
        }
        else if (now >= retryAt)
        {
            wanted = Where::Other;
            reason.clear();
        }
        if (wanted != where)
        {
            where = wanted;
            Reset();
        }
        return where;
    }

    // An estimate finished on the card the model runs on, latencyMs after its frame arrived. A value that cannot be a
    // time, such as one from a clock that went wrong, is left out rather than spoiling the average.
    void Observe(double latencyMs)
    {
        if (!std::isfinite(latencyMs) || latencyMs < 0)
            return;
        if (++seen <= kWarmup)
            return;
        average = count ? average + (latencyMs - average) * kSmoothing : latencyMs;
        ++count;
        // A card that keeps working has earned short waits again after an earlier failure or giving the model back.
        if (where == Where::Other && count == kDecideAfter && average <= limitMs)
        {
            failureWait = kFirstRetry;
            retryAfter = kFirstRetry;
        }
    }

    // What the model works on changed, such as its size or Detail, so the times measured before no longer say how fast
    // it is.
    void Restart() { Reset(); }

    // The other card failed. A temporary failure, such as its driver restarting or a run that did not finish, keeps it
    // out for a while, also when the setting asks for it, and longer each time. A permanent one, where the card lacks
    // something the model needs, keeps it out until Unishade starts again, since building the model there again could
    // only fail the same way.
    void Fail(const std::string& why, double now, bool permanent = false)
    {
        failure = why;
        if (permanent)
        {
            failedUntil = std::numeric_limits<double>::infinity();
            return;
        }
        failedUntil = now + failureWait;
        failureWait = std::min(failureWait * 2, kLongestRetry);
    }

    // Why there is no other card, said in place of the reason Decide gives otherwise.
    void SetUnavailable(const std::string& why) { unavailable = why; }

    Where Current() const { return where; }
    // Why the model runs on Unishade's card although the setting asks for another, or empty.
    const std::string& Reason() const { return reason; }
    // The average from frame to result on the current card, once there is one.
    bool HasAverage() const { return count > 0; }
    double Average() const { return average; }

private:
    static std::string Milliseconds(double value) { return std::to_string(static_cast<long long>(value + 0.5)) + " ms"; }

    void Reset()
    {
        seen = count = 0;
        average = 0;
    }

    GpuChoice choice = GpuChoice::Unishade;
    double limitMs = 0;
    Where where = Where::Unishade;
    double retryAt = 0;
    double retryAfter = kFirstRetry;
    double failedUntil = 0;
    double failureWait = kFirstRetry;
    std::string failure;
    std::string unavailable;
    std::string reason;
    unsigned seen = 0;
    unsigned count = 0;
    double average = 0;
};
} // namespace depth
