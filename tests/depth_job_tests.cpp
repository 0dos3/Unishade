#include "depth/depth_job.h"

#include <cstdio>

using depth::CheckStall;
using depth::JobKey;
using depth::JobState;
using depth::Publishable;
using depth::Stall;
using depth::Verdict;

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

    // Which finished estimates can become DEPTH.
    const JobKey job{ 3, 100, 1920, 1080, 518, 294, 7 };
    ok &= Check(Publishable(job, job), "a result for what is shown is published");
    JobKey later = job;
    later.picture = 140;
    ok &= Check(Publishable(job, later), "a result is published although the picture moved on, as depth trails it");
    JobKey switched = job;
    switched.generation = 4;
    ok &= Check(!Publishable(job, switched), "a result for images made before a game or capture switch is dropped, even at the same size");
    JobKey resized = job;
    resized.sourceWidth = 2560;
    resized.sourceHeight = 1440;
    ok &= Check(!Publishable(job, resized), "a result for another picture size is dropped");
    JobKey detail = job;
    detail.modelWidth = 392;
    detail.modelHeight = 224;
    ok &= Check(!Publishable(job, detail), "a result for another model size is dropped");
    JobKey remade = job;
    remade.resources = 8;
    ok &= Check(!Publishable(job, remade), "a result in textures made again is dropped");
    JobKey cut = job;
    cut.scene = 1;
    ok &= Check(!Publishable(job, cut), "a result from before a scene cut is dropped");

    // Scene cuts.
    depth::CutFinder finder;
    ok &= Check(!finder.Add(true), "one frame that matches nothing is not yet a cut");
    ok &= Check(!finder.Add(false), "a frame that matches starts over");
    ok &= Check(!finder.Add(true) && finder.Add(true), "two in a row are a cut");
    ok &= Check(!finder.Add(true), "and counting starts again after one");

    // Stages that go on too long.
    ok &= Check(CheckStall(JobState::Idle, 1e6, -1) == Stall::None, "an idle worker is never stalled");
    ok &= Check(CheckStall(JobState::Loading, 60, -1) == Stall::None, "a model may take a minute to load");
    ok &= Check(CheckStall(JobState::Loading, 121, -1) == Stall::Unresponsive, "a load that never ends is reported, not cancelled");
    ok &= Check(CheckStall(JobState::WaitingForOther, 4, -1) == Stall::None, "the other card gets a few seconds");
    ok &= Check(CheckStall(JobState::WaitingForOther, 6, -1) == Stall::Cancel, "then its result is given up on");
    ok &= Check(CheckStall(JobState::WaitingForOther, 7, 1) == Stall::None, "the worker gets time to notice the cancel");
    ok &= Check(CheckStall(JobState::WaitingForOther, 9, 3) == Stall::Unresponsive, "a worker that does not notice is reported");
    ok &= Check(CheckStall(JobState::Submitting, 11, -1) == Stall::Unresponsive, "a call into the driver that never returns is reported");
    ok &= Check(CheckStall(JobState::Returning, 2, -1) == Stall::None, "copying back gets time too");

    depth::StallLimits strict;
    strict.other = 0.5;
    ok &= Check(CheckStall(JobState::WaitingForOther, 0.6, -1, strict) == Stall::Cancel, "the limits can be changed");

    // Unusable results in a row from the other card.
    {
        depth::UnusableStreak streak;
        const auto bad = [](uint64_t job) { return Verdict{ job, 2, 5, true, false }; };
        ok &= Check(!streak.Add(bad(1), 2, 5) && !streak.Add(bad(2), 2, 5), "two unusable results are not enough");
        ok &= Check(streak.Add(bad(3), 2, 5) && streak.Count() == 0, "the third in a row sends the model back, and the count starts over");

        depth::UnusableStreak reset;
        reset.Add(bad(1), 2, 5);
        reset.Add(bad(2), 2, 5);
        ok &= Check(!reset.Add(Verdict{ 3, 2, 5, true, true }, 2, 5) && reset.Count() == 0, "a usable result ends the streak");
        ok &= Check(!reset.Add(bad(4), 2, 5) && !reset.Add(bad(5), 2, 5), "and the count starts again from it");

        depth::UnusableStreak stale;
        stale.Add(bad(1), 2, 5);
        stale.Add(bad(2), 2, 5);
        ok &= Check(!stale.Add(bad(3), 3, 5) && stale.Count() == 2, "a result of a model built before does not count for the new one");
        ok &= Check(!stale.Add(Verdict{ 4, 3, 5, true, false }, 3, 5) && stale.Count() == 1, "the new model starts its own count");
        ok &= Check(!stale.Add(Verdict{ 5, 3, 4, true, false }, 3, 5) && stale.Count() == 1, "a result for images from before a switch does not count");
        ok &= Check(!stale.Add(Verdict{ 6, 3, 5, false, false }, 3, 5) && stale.Count() == 1, "a result from Unishade's card does not count");
        ok &= Check(!stale.Add(Verdict{ 4, 3, 5, true, false }, 3, 5) && stale.Count() == 1, "a verdict read after a later one is left out");
    }
    return ok ? 0 : 1;
}
