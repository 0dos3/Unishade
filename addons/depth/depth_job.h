#pragma once

// What the Depth add-on keeps about the one estimate it has in flight: what it was made from, so a result that no longer
// fits what Unishade shows is dropped instead of becoming DEPTH, and which stage it is in, so a stage that takes too
// long is noticed even while the worker thread is inside it. No graphics API, so tests can check it on every system.

#include <cstdint>

namespace depth
{
// What an estimate was made from.
struct JobKey
{
    uint64_t generation = 0; // of Unishade's images, which a new game or capture makes again
    uint64_t picture = 0;    // the game's picture it was estimated from
    uint32_t sourceWidth = 0;
    uint32_t sourceHeight = 0;
    int modelWidth = 0;
    int modelHeight = 0;
    unsigned resources = 0; // the version of the textures the model's input and output go through
};

// Whether a finished estimate can become DEPTH for what Unishade shows now. The picture may have moved on, since depth
// always trails it while the model runs. Everything else has to be the same: a result made for other images, another
// size or other textures would be drawn into images it does not belong to, such as a new game's after a switch.
inline bool Publishable(const JobKey& job, const JobKey& now)
{
    return job.generation == now.generation && job.sourceWidth == now.sourceWidth && job.sourceHeight == now.sourceHeight &&
           job.modelWidth == now.modelWidth && job.modelHeight == now.modelHeight && job.resources == now.resources;
}

// Where the worker is with the estimate in flight.
enum class JobState : uint8_t
{
    Idle,
    Loading,         // building the model, which takes seconds and cannot be cancelled
    Submitting,      // handing work to a graphics card, inside Direct3D or ONNX Runtime
    WaitingForOther, // waiting for the other card's result, which the worker checks for cancelling every few milliseconds
    Returning,       // copying the result to Unishade's card
};

// What to do about a stage that has gone on too long.
enum class Stall
{
    None,
    Cancel,       // give up on the other card's result; the worker notices within milliseconds
    Unresponsive, // the worker is stuck inside a call it cannot leave, so all that can be done is to say so
};

struct StallLimits
{
    double load = 120; // seconds; DirectML compiles the model when it loads, which is slow on small cards
    double submit = 10;
    double other = 5;  // for the other card's result
    double cancel = 2; // for the worker to notice a cancel
};

// inState is how long the job has been in its state, and sinceCancel how long ago it was cancelled, or below 0 when it
// was not.
inline Stall CheckStall(JobState state, double inState, double sinceCancel, const StallLimits& limits = {})
{
    switch (state)
    {
    case JobState::Idle:
        return Stall::None;
    case JobState::Loading:
        return inState > limits.load ? Stall::Unresponsive : Stall::None;
    case JobState::WaitingForOther:
        if (sinceCancel >= 0)
            return sinceCancel > limits.cancel ? Stall::Unresponsive : Stall::None;
        return inState > limits.other ? Stall::Cancel : Stall::None;
    case JobState::Submitting:
    case JobState::Returning:
        return inState > limits.submit ? Stall::Unresponsive : Stall::None;
    }
    return Stall::None;
}
} // namespace depth
