#include "depth/depth_fault.h"

#include <cstdio>
#include <vector>

using depth::Fault;
using depth::FaultPlan;
using depth::ParseFault;
using depth::ParseFaults;
using depth::Strikes;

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

    FaultPlan plan;
    ok &= Check(ParseFault("submit", plan) && plan.fault == Fault::Submit && plan.at == 1 && !plan.every, "a failure without a count strikes first");
    ok &= Check(ParseFault("other-removed@4", plan) && plan.fault == Fault::OtherRemoved && plan.at == 4, "a count says which run");
    ok &= Check(ParseFault("other-late@2:8000", plan) && plan.fault == Fault::OtherLate && plan.at == 2 && plan.delayMs == 8000,
                "a delay says how long");
    ok &= Check(ParseFault("other-late:300", plan) && plan.at == 1 && plan.delayMs == 300, "a delay needs no count");
    ok &= Check(ParseFault("removed@5+", plan) && plan.at == 5 && plan.every, "a plus repeats it");
    ok &= Check(ParseFault("output-one-nan@3", plan) && plan.fault == Fault::Output && plan.output == depth::FakeOutput::OneNaN && plan.at == 3,
                "a made-up output says which");
    ok &= Check(ParseFault("output-flat@2+", plan) && plan.output == depth::FakeOutput::Flat && plan.every, "a made-up output can repeat");

    const FaultPlan kept = plan;
    for (const char* bad : { "", "nothing", "submit@", "submit@0", "submit@x", "submit:5", "other-late", "other-late:", "other-late:5s",
                             "other-late@1:9999999999", "Submit", "submit@1@2", "submit@+", "submit@0+", "submit+", "output", "output-",
                             "output-nan:5" })
    {
        FaultPlan tried = kept;
        if (!Check(!ParseFault(bad, tried), bad) || !Check(tried.fault == kept.fault && tried.at == kept.at, "a bad plan leaves the plan as it was"))
            ok = false;
    }

    std::vector<FaultPlan> plans;
    ok &= Check(ParseFaults("model-load@2", plans) && plans.size() == 1, "one plan alone");
    ok &= Check(!Strikes(plans, Fault::ModelLoad, 1), "not before its count");
    ok &= Check(Strikes(plans, Fault::ModelLoad, 2) != nullptr, "at its count");
    ok &= Check(!Strikes(plans, Fault::ModelLoad, 3), "and only once");
    ok &= Check(!Strikes(plans, Fault::Submit, 2), "only the failure planned");

    ok &= Check(ParseFaults("other-hang@4,removed@8", plans) && plans.size() == 2, "plans separated by commas");
    ok &= Check(Strikes(plans, Fault::OtherHang, 4) && Strikes(plans, Fault::Removed, 8), "each strikes at its own count");
    ok &= Check(depth::Plans(plans, Fault::OtherHang) && !depth::Plans(plans, Fault::OtherLate), "which failures are planned at all");

    ok &= Check(ParseFaults("removed@3+", plans), "a repeating plan");
    ok &= Check(!Strikes(plans, Fault::Removed, 0) && !Strikes(plans, Fault::Removed, 2) && Strikes(plans, Fault::Removed, 3) &&
                    !Strikes(plans, Fault::Removed, 4) && Strikes(plans, Fault::Removed, 6) && Strikes(plans, Fault::Removed, 9),
                "strikes at every multiple");

    ok &= Check(ParseFaults("other-late@2:100", plans) && Strikes(plans, Fault::OtherLate, 2)->delayMs == 100, "the plan that strikes carries its delay");

    const std::vector<FaultPlan> before = plans;
    ok &= Check(!ParseFaults("submit,", plans) && !ParseFaults(",submit", plans) && !ParseFaults("submit,nothing", plans), "a list with a bad plan");
    ok &= Check(plans.size() == before.size() && plans[0].fault == before[0].fault, "leaves the plans as they were");
    return ok ? 0 : 1;
}
