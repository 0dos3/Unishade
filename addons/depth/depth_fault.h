#pragma once

// Failures the Depth add-on can be told to act out, so depth_check can run the paths that handle a failing graphics
// card on a computer whose cards work. The plans come from the UNISHADE_DEPTH_FAULT environment variable, which only
// tests set, separated by commas. Each is the name of a failure, then optionally @ and which load or run of the model it
// strikes, counted from 1, or for output- which result becoming DEPTH, with + after it to strike every that many, and for other-late : and how many milliseconds
// the other card is held. Such as other-late@3:8000, or other-hang@4,removed@8, or removed@10+ for a device removed
// again and again. No graphics API, so tests can check it on every system.

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string_view>
#include <utility>
#include <vector>

namespace depth
{
enum class Fault : uint8_t
{
    None,
    OtherDevice,  // the other card makes no Direct3D 12 device, as when it lacks DirectX 12
    OtherFence,   // the cards cannot share a fence
    OtherMemory,  // the cards cannot share memory
    ModelLoad,    // building the model fails, as when DirectML lacks an operator
    Submit,       // handing a run to the graphics card fails
    OtherLate,    // the other card starts a run only after a delay, which past five seconds is given up on
    OtherHang,    // the other card never starts a run, so what it holds is kept until Depth stops
    OtherRemoved, // the other card's device is removed during a run, as when its driver restarts
    Removed,      // Unishade's card's Direct3D 12 device is removed during a run
    Output,       // the model's output is replaced with made-up values before it becomes DEPTH, as FaultPlan::output says
};

// The made-up outputs of Fault::Output. Every one also fills the texture's padding past the output's end with values
// that are not numbers, which the shaders must leave out.
enum class FakeOutput : uint8_t
{
    Ordinary,         // a ramp from near to far, as the model returns
    Zeros,            // nothing but zeros, as WARP returns
    NaN,              // nothing but values that are not numbers
    OneNaN,           // the ramp with one value that is not a number
    Infinity,         // the ramp with one positive infinity
    NegativeInfinity, // the ramp with one negative infinity
    Huge,             // the ramp scaled to near the largest finite value the output holds
    Negative,         // the ramp shifted so its far part is below zero, which the model's last layer never returns
    AllNegative,      // nothing above zero
    Constant,         // one value everywhere, as for a flat wall
    Flat,             // one value with differences of a thousandth of a percent
};

struct FaultPlan
{
    Fault fault = Fault::None;
    // The load of the model for ModelLoad and the other card's faults on setting up, otherwise the run.
    unsigned at = 1;
    bool every = false;  // strikes at every multiple of at, not only at it
    double delayMs = 0; // for OtherLate
    FakeOutput output = FakeOutput::Ordinary; // for Output
};

// The names of the made-up outputs in UNISHADE_DEPTH_FAULT, in FakeOutput's order.
inline constexpr std::string_view kFakeOutputNames[] = { "output-ordinary", "output-zeros",    "output-nan",          "output-one-nan",
                                                         "output-inf",      "output-negative-inf", "output-huge",     "output-negative",
                                                         "output-all-negative", "output-constant", "output-flat" };
static_assert(std::size(kFakeOutputNames) == static_cast<std::size_t>(FakeOutput::Flat) + 1);

// Reads one plan. False, with plan left as it was, for text that is not one.
inline bool ParseFault(std::string_view text, FaultPlan& plan)
{
    constexpr struct
    {
        std::string_view name;
        Fault fault;
    } kNames[] = { { "other-device", Fault::OtherDevice }, { "other-fence", Fault::OtherFence }, { "other-memory", Fault::OtherMemory },
                   { "model-load", Fault::ModelLoad },     { "submit", Fault::Submit },          { "other-late", Fault::OtherLate },
                   { "other-hang", Fault::OtherHang },     { "other-removed", Fault::OtherRemoved }, { "removed", Fault::Removed } };
    const auto number = [](std::string_view digits, double& value) {
        if (digits.empty() || digits.size() > 9)
            return false;
        value = 0;
        for (const char c : digits)
        {
            if (c < '0' || c > '9')
                return false;
            value = value * 10 + (c - '0');
        }
        return true;
    };
    std::string_view name = text, at, delay;
    bool delayed = false, counted = false;
    if (const size_t colon = name.find(':'); colon != std::string_view::npos)
    {
        delayed = true;
        delay = name.substr(colon + 1);
        name = name.substr(0, colon);
    }
    if (const size_t sign = name.find('@'); sign != std::string_view::npos)
    {
        counted = true;
        at = name.substr(sign + 1);
        name = name.substr(0, sign);
    }
    FaultPlan parsed;
    for (const auto& known : kNames)
        if (known.name == name)
            parsed.fault = known.fault;
    for (std::size_t i = 0; i < std::size(kFakeOutputNames); ++i)
        if (kFakeOutputNames[i] == name)
        {
            parsed.fault = Fault::Output;
            parsed.output = static_cast<FakeOutput>(i);
        }
    if (parsed.fault == Fault::None)
        return false;
    if (counted && !at.empty() && at.back() == '+')
    {
        parsed.every = true;
        at.remove_suffix(1);
    }
    double value = 1;
    if (counted && (!number(at, value) || value < 1))
        return false;
    parsed.at = static_cast<unsigned>(value);
    // Only a delay can be held, and a delay has to say how long.
    if ((parsed.fault == Fault::OtherLate) != delayed)
        return false;
    if (parsed.fault == Fault::OtherLate && !number(delay, parsed.delayMs))
        return false;
    plan = parsed;
    return true;
}

// Reads plans separated by commas. False, with plans left as they were, when any of them is not one.
inline bool ParseFaults(std::string_view text, std::vector<FaultPlan>& plans)
{
    std::vector<FaultPlan> parsed;
    for (;;)
    {
        const size_t comma = text.find(',');
        FaultPlan plan;
        if (!ParseFault(text.substr(0, comma), plan))
            return false;
        parsed.push_back(plan);
        if (comma == std::string_view::npos)
            break;
        text.remove_prefix(comma + 1);
    }
    plans = std::move(parsed);
    return true;
}

// The plan whose failure strikes at this count of loads or runs, or null. A plan strikes once unless it repeats, so
// what follows shows how Depth recovers.
inline const FaultPlan* Strikes(const std::vector<FaultPlan>& plans, Fault fault, unsigned count)
{
    for (const FaultPlan& plan : plans)
        if (plan.fault == fault && count && (plan.every ? count % plan.at == 0 : count == plan.at))
            return &plan;
    return nullptr;
}

inline bool Plans(const std::vector<FaultPlan>& plans, Fault fault)
{
    for (const FaultPlan& plan : plans)
        if (plan.fault == fault)
            return true;
    return false;
}
} // namespace depth
