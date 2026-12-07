// Depth estimation as a Unishade add-on, Depth.dll. Depth Anything V2 runs through ONNX Runtime on DirectML
// (depth_model.cpp) on a Direct3D 12 device of its own. Direct3D 11 on the same graphics card takes the frame Unishade
// shares, makes the model's input from it and turns the model's output into DEPTH. The model runs on a worker thread
// and can take longer than a frame: frames that arrive meanwhile are skipped, and DEPTH keeps the last estimate.
//
// The files it needs are in its folder with it: depth-anything-v2-small.onnx, onnxruntime.dll and DirectML.dll, and
// depth-anything-v2-small-fp32.onnx when it was downloaded, which LoadModel times against the first.
//
// The model can also run on another graphics card, as depth_placement.h decides. Shrinking the frame and making DEPTH
// stay on Unishade's card, which holds the frame and DEPTH, so only the model's input and output cross, a few
// megabytes at most. They go through buffers in a heap both cards reach, which Direct3D 12 shares across adapters with
// D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER, with a fence shared the same way. A copy queue on Unishade's card moves them
// between those buffers and the textures Direct3D 11 shares, so neither card waits for the processor.

#include "depth_fault.h"
#include "depth_job.h"
#include "depth_model.h"
#include "depth_placement.h"
#include "depth_precision.h"
#include "depth_shared.h"
#include "depth_stats.h"
#include <unishade_addon.h>

#include <d3d11_4.h>
#include <d3d12.h>
#include <DirectXPackedVector.h>
#include <d3dcompiler.h>
#include <dxgi1_4.h>
#include <winrt/base.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace
{
using Clock = std::chrono::steady_clock;

using namespace depth;

constexpr wchar_t kModelFile[] = L"" DEPTH_MODEL_FILE;
// The same model exported with float32 weights, which some cards run several times faster than the float16 export above
// and others slower, as depth_precision.h says. An install from before it was downloaded has only the other.
constexpr wchar_t kFullModelFile[] = L"depth-anything-v2-small-fp32.onnx";
// The model's input and output go between the Direct3D 11 and 12 devices in textures, since only textures can be
// shared between them, and DirectML takes buffers. The textures hold the values in order, in rows of this many bytes,
// so Direct3D 12 copies them to and from packed buffers. Rows this wide keep the largest input under 16384 of them.
constexpr UINT kRowBytes = 16 * D3D12_TEXTURE_DATA_PITCH_ALIGNMENT;

// Preprocess turns the frame into the model's input. Peak, Smooth and Upsample turn its output into DEPTH. They follow
// kShaderShared.
constexpr char kShaders[] = R"(
cbuffer Sizes : register(b0)
{
    uint2 SourceSize;
    uint2 ModelSize;  // of the model's input and output
    uint InputWidth;  // values in a row of the input texture
    uint OutputWidth; // and of the output texture
    uint2 LumaSize;   // of the luminance motion is found from, an eighth of the source's
    float Elapsed;    // seconds since the last estimate became DEPTH, for PeakBlend
};
Texture2D<float4> Source : register(t0);
Texture2D<float> Result : register(t1);
StructuredBuffer<float4> Smoothed : register(t2);
Texture2D<float4> Guide : register(t3);
RWTexture2D<float> Input : register(u0);
RWByteAddressBuffer Keys : register(u1);
RWStructuredBuffer<float4> State : register(u2);
RWTexture2D<float> Depth : register(u3);
RWTexture2D<float4> GuideTarget : register(u4);

void Store(uint index, float value)
{
    Input[uint2(index % InputWidth, index / InputWidth)] = value;
}

float Load(uint index)
{
    return Result.Load(int3(index % OutputWidth, index / OutputWidth, 0));
}

// Box-filters the frame down to the model size and writes planar, ImageNet-normalized RGB, and the colors themselves
// for Upsample.
[numthreads(16, 16, 1)]
void Preprocess(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= ModelSize))
        return;
    uint2 begin = id.xy * SourceSize / ModelSize;
    uint2 end = max((id.xy + 1) * SourceSize / ModelSize, begin + 1);
    float3 sum = 0;
    for (uint y = begin.y; y < end.y; ++y)
        for (uint x = begin.x; x < end.x; ++x)
            sum += Source.Load(int3(x, y, 0)).rgb;
    float3 average = sum / ((end.x - begin.x) * (end.y - begin.y));
    GuideTarget[id.xy] = float4(average, 1);
    float3 color = (average - Mean) / Std;
    uint plane = ModelSize.x * ModelSize.y;
    uint index = id.y * ModelSize.x + id.x;
    Store(index, color.r);
    Store(index + plane, color.g);
    Store(index + 2 * plane, color.b);
}

// Floats as unsigned numbers in the same order, for atomics.
uint Ordered(float value)
{
    uint bits = asuint(value);
    return bits & 0x80000000 ? ~bits : bits | 0x80000000;
}

float Unordered(uint key)
{
    return asfloat(key & 0x80000000 ? key & 0x7FFFFFFF : ~key);
}

groupshared float Highs[256];
groupshared float Lows[256];
groupshared uint Counts[3];

// Whether a value is a number other than an infinity, from its bits, which the compiler cannot reason away as it can
// comparisons with NaN.
bool Finite(float value)
{
    return (asuint(value) & 0x7F800000) != 0x7F800000;
}

// Looks at every value of the output: Keys gets the highest finite one, the nearest point, at 0, the lowest at 4 as
// the complement of its key, and how many values are finite, are not and are zero at 8, 12 and 16. Keys starts out
// zero, below every key. Lanes past the end of the output count for nothing.
[numthreads(256, 1, 1)]
void Peak(uint3 id : SV_DispatchThreadID, uint thread : SV_GroupIndex)
{
    if (thread < 3)
        Counts[thread] = 0;
    GroupMemoryBarrierWithGroupSync();
    float high = -3.402823e38;
    float low = 3.402823e38;
    if (id.x < ModelSize.x * ModelSize.y)
    {
        float value = Load(id.x);
        uint ignored;
        if (Finite(value))
        {
            high = value;
            low = value;
            InterlockedAdd(Counts[0], 1, ignored);
            if (value == 0)
                InterlockedAdd(Counts[2], 1, ignored);
        }
        else
            InterlockedAdd(Counts[1], 1, ignored);
    }
    Highs[thread] = high;
    Lows[thread] = low;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 128; step > 0; step >>= 1)
    {
        if (thread < step)
        {
            Highs[thread] = max(Highs[thread], Highs[thread + step]);
            Lows[thread] = min(Lows[thread], Lows[thread + step]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (thread == 0)
    {
        uint previous;
        Keys.InterlockedMax(0, Ordered(Highs[0]), previous);
        Keys.InterlockedMax(4, ~Ordered(Lows[0]), previous);
        Keys.InterlockedAdd(8, Counts[0], previous);
        Keys.InterlockedAdd(12, Counts[1], previous);
        Keys.InterlockedAdd(16, Counts[2], previous);
    }
}

// Decides whether the output can be used and moves the peak kept in State[0].x towards the output's. State starts out
// zero, until z marks the peak as set by a usable output; w says whether the last output was usable. State[1] and
// State[2] keep what Peak found, for the log. An output is usable when every value is a number and the nearest point
// is in front, since DEPTH divides by it: the model's last layer leaves no value below zero, so a peak of zero is an
// output of zeros. A flat output with a peak above zero is a flat scene, and usable.
[numthreads(1, 1, 1)]
void Smooth()
{
    uint finite = Keys.Load(8);
    uint broken = Keys.Load(12);
    float peak = Unordered(Keys.Load(0));
    float lowest = Unordered(~Keys.Load(4));
    bool usable = finite > 0 && broken == 0 && peak > 0;
    float4 state = State[0];
    if (usable)
    {
        if (state.z == 0)
            state.x = peak;
        state.x += (peak - state.x) * PeakBlend(Elapsed);
        state.z = 1;
    }
    State[0] = float4(state.x, 0, state.z, usable ? 1 : 0);
    State[1] = float4(finite, broken, Keys.Load(16), usable ? 1 : 0);
    State[2] = float4(finite > 0 ? lowest : 0, finite > 0 ? peak : 0, 0, 0);
}

// Upsamples the output to the frame's size with a joint bilateral filter, as Weight says. An output Smooth found
// unusable leaves DEPTH as the last usable one made it, or at the far plane, which 1 stores, before there was one.
[numthreads(16, 16, 1)]
void Upsample(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= SourceSize))
        return;
    float4 state = Smoothed[0];
    if (state.w == 0)
    {
        if (state.z == 0)
            Depth[id.xy] = 1;
        return;
    }
    float3 color = Source.Load(int3(id.xy, 0)).rgb;
    float2 position = (id.xy + 0.5) * ModelSize / SourceSize - 0.5;
    // Each value is divided by the peak before it is summed, since sixteen values near the largest a float holds would
    // add up to infinity.
    float peak = max(state.x, 1e-6);
    int2 corner = int2(floor(position)) - 1;
    float sum = 0;
    float weights = 0;
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
        {
            int2 texel = corner + int2(x, y);
            float2 offset = texel - position;
            texel = clamp(texel, 0, int2(ModelSize) - 1);
            float3 difference = Guide.Load(int3(texel, 0)).rgb - color;
            float weight = Weight(offset, difference);
            sum += weight * (Load(texel.y * ModelSize.x + texel.x) / peak);
            weights += weight;
        }
    Depth[id.xy] = StoredDepth(sum / weights);
}
)"
                             // MSVC takes a string literal of at most 16 KB, so the shaders are several, which make one.
                             R"(
// Only with UNISHADE_DEPTH_MOTION, for testing: Upsample writes the anchor, depth made from an older frame, and every
// frame Luma, Search and Pick find how far the whole picture moved since that frame, and ReprojectWhole moves the anchor
// by that much into DEPTH. With local motion, BlockSearch finds how far each block of it moved around that, and
// Reproject moves the anchor by that instead.
Texture2D<float> AnchorLuma : register(t4);
Texture2D<float> CurrentLuma : register(t5);
StructuredBuffer<float4> Motion : register(t6);
Texture2D<float> Anchor : register(t7);
RWTexture2D<float> LumaTarget : register(u5);
RWStructuredBuffer<uint> Scores : register(u6);
RWStructuredBuffer<float4> MotionTarget : register(u7);

// How far, in luminance pixels, the search looks each way: an eighth of the frame's size, so 96 of a frame's pixels.
static const int SearchRadius = 12;
static const uint SearchWidth = uint(2 * SearchRadius + 1);

// Motion[0] is the whole picture's motion, Motion[AnchorRecord] says in x whether the anchor holds a usable estimate's
// depth together with the luminance of the frame it came from, and each block's motion follows from FirstBlock on.
static const uint AnchorRecord = 1;
static const uint FirstBlock = 2;

// The source's luminance at a luminance pixel, box-filtered down to LumaSize.
float LumaOf(uint2 id)
{
    uint2 begin = id * SourceSize / LumaSize;
    uint2 end = max((id + 1) * SourceSize / LumaSize, begin + 1);
    float sum = 0;
    for (uint y = begin.y; y < end.y; ++y)
        for (uint x = begin.x; x < end.x; ++x)
            sum += dot(Source.Load(int3(x, y, 0)).rgb, float3(0.2126, 0.7152, 0.0722));
    return sum / ((end.x - begin.x) * (end.y - begin.y));
}

// The luminance of the frame now.
[numthreads(16, 16, 1)]
void Luma(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= LumaSize))
        return;
    LumaTarget[id.xy] = LumaOf(id.xy);
}

// The luminance of the frame an estimate came from, after Upsample made the anchor from it, and the record that the
// anchor holds a usable estimate. Upsample leaves the anchor as it was when Smooth found the estimate unusable, so
// this leaves the luminance and the record as they were too, and the anchor's depth and luminance always come from
// the same frame.
[numthreads(16, 16, 1)]
void CommitLuma(uint3 id : SV_DispatchThreadID)
{
    if (Smoothed[0].w == 0 || any(id.xy >= LumaSize))
        return;
    LumaTarget[id.xy] = LumaOf(id.xy);
    if (all(id.xy == 0))
        MotionTarget[AnchorRecord] = float4(1, 0, 0, 0);
}

groupshared float Sums[256];
groupshared float Pairs[256];

// The search at the coarse level, which UNISHADE_DEPTH_SEARCH=full leaves out: luminance at half of LumaSize, where the
// same shifts reach twice as far, and then FineRadius each way around the best of them at LumaSize. Its scores follow
// the coarse ones in Scores, from FineScores on.
static const int FineRadius = 2;
static const uint FineWidth = uint(2 * FineRadius + 1);
static const uint FineScores = SearchWidth * SearchWidth;

uint2 CoarseSize()
{
    return max(LumaSize / 2, uint2(1, 1));
}

// How well the picture now matches the anchor's picture moved by one shift, both at size, in the group calling it:
// the mean difference of their luminance where they overlap, so a pixel of the picture now at p matches the anchor's
// at p plus the shift. A shift that leaves less than half of the picture to compare is no match. Thread 0 gets it.
float Match(uint2 size, int2 shift, uint thread)
{
    uint count = size.x * size.y;
    float sum = 0;
    float pairs = 0;
    for (uint i = thread; i < count; i += 256)
    {
        int2 at = int2(i % size.x, i / size.x);
        int2 from = at + shift;
        if (all(from >= 0) && all(from < int2(size)))
        {
            sum += abs(CurrentLuma.Load(int3(at, 0)) - AnchorLuma.Load(int3(from, 0)));
            pairs += 1;
        }
    }
    Sums[thread] = sum;
    Pairs[thread] = pairs;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 128; step > 0; step >>= 1)
    {
        if (thread < step)
        {
            Sums[thread] += Sums[thread + step];
            Pairs[thread] += Pairs[thread + step];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    return Pairs[0] * 2 >= float(count) ? Sums[0] / Pairs[0] : 1e9;
}

// Every shift of the search at LumaSize, a group for each.
[numthreads(256, 1, 1)]
void Search(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    float score = Match(LumaSize, int2(group.x % SearchWidth, group.x / SearchWidth) - SearchRadius, thread);
    if (thread == 0)
        Scores[group.x] = asuint(score);
}

// Luminance halved again, from AnchorLuma's LumaSize to CoarseSize, for the coarse search.
[numthreads(16, 16, 1)]
void Halve(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= CoarseSize()))
        return;
    float sum = 0;
    for (uint y = 0; y < 2; ++y)
        for (uint x = 0; x < 2; ++x)
            sum += AnchorLuma.Load(int3(min(id.xy * 2 + uint2(x, y), LumaSize - 1), 0));
    LumaTarget[id.xy] = sum / 4;
}

// Every shift of the search at CoarseSize, a group for each.
[numthreads(256, 1, 1)]
void SearchCoarse(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    float score = Match(CoarseSize(), int2(group.x % SearchWidth, group.x / SearchWidth) - SearchRadius, thread);
    if (thread == 0)
        Scores[group.x] = asuint(score);
}

// The best of the coarse shifts, in the group calling it, as a place in the search's grid.
int2 BestCoarse(uint thread)
{
    float best = 1e9;
    uint bestAt = 0;
    for (uint i = thread; i < SearchWidth * SearchWidth; i += 256)
    {
        float score = asfloat(Scores[i]);
        if (score < best)
        {
            best = score;
            bestAt = i;
        }
    }
    Sums[thread] = best;
    Pairs[thread] = float(bestAt);
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 128; step > 0; step >>= 1)
    {
        if (thread < step && Sums[thread + step] < Sums[thread])
        {
            Sums[thread] = Sums[thread + step];
            Pairs[thread] = Pairs[thread + step];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    uint at = uint(Pairs[0]);
    GroupMemoryBarrierWithGroupSync();
    return int2(at % SearchWidth, at / SearchWidth);
}

// The shifts around the best coarse one at LumaSize, a group for each, where a coarse pixel is two.
[numthreads(256, 1, 1)]
void SearchFine(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    int2 centre = 2 * (BestCoarse(thread) - SearchRadius);
    float score = Match(LumaSize, centre + int2(group.x % FineWidth, group.x / FineWidth) - FineRadius, thread);
    if (thread == 0)
        Scores[FineScores + group.x] = asuint(score);
}

)"
                             R"(
groupshared float Best[1024];
groupshared uint BestAt[1024];
groupshared float Total[1024];
groupshared float Counted[1024];
groupshared float Second[1024];

// What Pick found, in Motion[0].z: only Trusted is followed. A picture without enough detail to tell shifts apart, such
// as a night sky or a wall, is Flat, a best match at the edge of the search may be further still and is Beyond, a best
// match about as good as another apart from it, as on a repeating pattern, or a poor one, is Ambiguous, and a picture
// with detail whose best match stands out neither from the rest on average nor from the next best, as after a scene
// cut, is Unexplained, however bright it is. On depth_check's pictures, a pan's best scored at most 0.17 of the average
// and 0.45 of the next best, and a cut to another picture 0.45 and 0.82. A pan further than the search reaches matches poorly too, but better towards it, so its best is at
// the edge and Beyond.
static const float Trusted = 1;
static const float Ambiguous = 0;
static const float Flat = -1;
static const float Beyond = -2;
static const float Unexplained = -3;

// A score is one shift's, and not a shift that left too little of the picture to compare.
bool Valid(float score)
{
    return score < 1e8;
}

// Where between a best score and the scores either side of it the true best lies, from a parabola through them, or 0
// when one of them is no match.
float Between(float before, float best, float after)
{
    float bend = before - 2 * best + after;
    return bend > 0 && Valid(before) && Valid(after) ? clamp(0.5 * (before - after) / bend, -0.5, 0.5) : 0;
}

// Picks the shift that matched best, to a fraction of a luminance pixel from the scores beside it, in the frame's
// pixels, and says how far to trust it, as Trusted says. w keeps the best score. The grid of scores tells how much
// detail the picture has, how far apart the best match is from the next and whether it is at the edge of the search;
// with levels, the grid is the coarse one, and the best match and its fraction come from the fine scores around it.
void PickFrom(uint thread, bool levels)
{
    float score = thread < SearchWidth * SearchWidth ? asfloat(Scores[thread]) : 1e9;
    Best[thread] = score;
    BestAt[thread] = thread;
    Total[thread] = Valid(score) ? score : 0;
    Counted[thread] = Valid(score) ? 1 : 0;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 512; step > 0; step >>= 1)
    {
        if (thread < step)
        {
            if (Best[thread + step] < Best[thread])
            {
                Best[thread] = Best[thread + step];
                BestAt[thread] = BestAt[thread + step];
            }
            Total[thread] += Total[thread + step];
            Counted[thread] += Counted[thread + step];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    // The best score apart from the best match and the shifts next to it, which a smooth match also scores well at.
    int2 at = int2(BestAt[0] % SearchWidth, BestAt[0] / SearchWidth);
    int2 here = int2(thread % SearchWidth, thread / SearchWidth);
    Second[thread] = any(abs(here - at) > 1) ? score : 1e9;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = 512; stride > 0; stride >>= 1)
    {
        if (thread < stride)
            Second[thread] = min(Second[thread], Second[thread + stride]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (thread != 0)
        return;
    // Without a usable estimate in the anchor there is nothing to move.
    if (MotionTarget[AnchorRecord].x == 0)
    {
        MotionTarget[0] = float4(0, 0, Ambiguous, 1e9);
        return;
    }
    float best = Best[0];
    float2 place = float2(at - SearchRadius);
    float2 fraction = 0;
    if (levels)
    {
        uint fineAt = 0;
        float fine = 1e9;
        for (uint i = 0; i < FineWidth * FineWidth; ++i)
        {
            float candidate = asfloat(Scores[FineScores + i]);
            if (candidate < fine)
            {
                fine = candidate;
                fineAt = i;
            }
        }
        int2 offset = int2(fineAt % FineWidth, fineAt / FineWidth);
        if (offset.x > 0 && offset.x < int(FineWidth) - 1)
            fraction.x = Between(asfloat(Scores[FineScores + fineAt - 1]), fine, asfloat(Scores[FineScores + fineAt + 1]));
        if (offset.y > 0 && offset.y < int(FineWidth) - 1)
            fraction.y = Between(asfloat(Scores[FineScores + fineAt - FineWidth]), fine, asfloat(Scores[FineScores + fineAt + FineWidth]));
        // The coarse scores are of a smoother picture, so the fine best is what says how well it matched.
        place = 2 * place + float2(offset - FineRadius);
        best = fine;
    }
    else
    {
        uint bestAt = BestAt[0];
        if (at.x > 0 && at.x < int(SearchWidth) - 1)
            fraction.x = Between(asfloat(Scores[bestAt - 1]), best, asfloat(Scores[bestAt + 1]));
        if (at.y > 0 && at.y < int(SearchWidth) - 1)
            fraction.y = Between(asfloat(Scores[bestAt - SearchWidth]), best, asfloat(Scores[bestAt + SearchWidth]));
    }
    float mean = Counted[0] > 0 ? Total[0] / Counted[0] : 0;
    float verdict = Trusted;
    if (!Valid(best) || mean < 0.01)
        verdict = Flat;
    else if (any(at == 0) || any(at == int(SearchWidth) - 1))
        verdict = Beyond;
    else if (Best[0] >= 0.35 * mean && Best[0] >= 0.7 * Second[0])
        verdict = Unexplained;
    else if (best >= 0.08 || Best[0] >= 0.5 * mean || Best[0] >= 0.7 * Second[0])
        verdict = Ambiguous;
    float2 shift = (place + fraction) * float2(SourceSize) / float2(LumaSize);
    MotionTarget[0] = float4(shift, verdict, best);
}

[numthreads(1024, 1, 1)]
void Pick(uint thread : SV_GroupIndex)
{
    PickFrom(thread, false);
}

[numthreads(1024, 1, 1)]
void PickLevels(uint thread : SV_GroupIndex)
{
    PickFrom(thread, true);
}

// A block is this many luminance pixels on a side, 64 of a frame's pixels, and BlockSearch looks this far each way from
// the whole picture's motion: 32 of a frame's pixels, as far as a part moving across still ground goes in a few frames.
static const uint BlockLuma = 8;
static const int BlockRadius = 4;
static const uint BlockWidth = uint(2 * BlockRadius + 1);
// What a luminance pixel of difference costs a block's shift for each luminance pixel it is from the whole picture's,
// so a block with too little detail to tell shifts apart follows the whole picture.
static const float BlockPull = 0.002;

uint2 BlockCount()
{
    return (LumaSize + BlockLuma - 1) / BlockLuma;
}

groupshared float BlockScores[128];

// For each block of the picture now, a group: how well it matches the anchor's picture at each shift around the whole
// picture's motion, as Search does for the whole, and then the best of them, to a fraction of a luminance pixel. A block
// whose best does not match well and clearly better than its shifts on average, such as one without detail or one where
// something came into view, takes the whole picture's motion, and so does one that matches it nearly as well, so blocks
// on a pan all move alike. MotionTarget[FirstBlock + block] gets it as Motion[0] has it.
[numthreads(128, 1, 1)]
void BlockSearch(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint2 blocks = BlockCount();
    uint2 block = uint2(group.x % blocks.x, group.x / blocks.x);
    float4 whole = MotionTarget[0];
    float2 toLuma = float2(LumaSize) / float2(SourceSize);
    int2 centre = whole.z > 0 ? int2(round(whole.xy * toLuma)) : int2(0, 0);
    int2 offset = int2(thread % BlockWidth, thread / BlockWidth) - BlockRadius;
    float score = 1e9;
    if (thread < BlockWidth * BlockWidth)
    {
        uint2 begin = block * BlockLuma;
        uint2 end = min(begin + BlockLuma, LumaSize);
        int2 shift = centre + offset;
        float sum = 0;
        float pairs = 0;
        for (uint y = begin.y; y < end.y; ++y)
            for (uint x = begin.x; x < end.x; ++x)
            {
                int2 from = int2(x, y) + shift;
                if (all(from >= 0) && all(from < int2(LumaSize)))
                {
                    sum += abs(CurrentLuma.Load(int3(x, y, 0)) - AnchorLuma.Load(int3(from, 0)));
                    pairs += 1;
                }
            }
        if (pairs * 2 >= float((end.x - begin.x) * (end.y - begin.y)))
            score = sum / pairs + BlockPull * length(float2(offset));
    }
    BlockScores[thread] = score;
    GroupMemoryBarrierWithGroupSync();
    if (thread != 0)
        return;
    float best = 1e9;
    uint bestAt = 0;
    float total = 0;
    float counted = 0;
    for (uint i = 0; i < BlockWidth * BlockWidth; ++i)
    {
        float candidate = BlockScores[i];
        if (candidate < best)
        {
            best = candidate;
            bestAt = i;
        }
        if (candidate < 1e8)
        {
            total += candidate;
            counted += 1;
        }
    }
    int2 at = int2(bestAt % BlockWidth, bestAt / BlockWidth);
    float2 fraction = 0;
    if (at.x > 0 && at.x < int(BlockWidth) - 1)
    {
        float left = BlockScores[bestAt - 1];
        float right = BlockScores[bestAt + 1];
        float bend = left - 2 * best + right;
        fraction.x = bend > 0 && left < 1e8 && right < 1e8 ? clamp(0.5 * (left - right) / bend, -0.5, 0.5) : 0;
    }
    if (at.y > 0 && at.y < int(BlockWidth) - 1)
    {
        float up = BlockScores[bestAt - BlockWidth];
        float down = BlockScores[bestAt + BlockWidth];
        float bend = up - 2 * best + down;
        fraction.y = bend > 0 && up < 1e8 && down < 1e8 ? clamp(0.5 * (up - down) / bend, -0.5, 0.5) : 0;
    }
    float centreScore = BlockScores[BlockRadius * BlockWidth + BlockRadius];
    bool trusted = best < 0.08 && counted > 0 && best < 0.7 * total / counted && best < 0.8 * centreScore;
    float2 shift = (float2(centre + at - BlockRadius) + fraction) / toLuma;
    MotionTarget[FirstBlock + group.x] = trusted ? float4(shift, 1, best) : whole;
}

// DEPTH for the frame now from the whole picture's motion alone: the anchor moved by how far the picture moved since the
// anchor's frame. Where the moved place falls outside the anchor, as where something came in from the edge, there is no
// depth for it, and the nearest at the anchor's edge is taken: what just came into view mostly goes on from what was
// beside it, and that was closer to the depth at rest on a pan than the unmoved anchor was. Where the motion is not
// trusted, the anchor stays as it was, which is the depth Depth shows without this.
[numthreads(16, 16, 1)]
void ReprojectWhole(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= SourceSize))
        return;
    float4 motion = Motion[0];
    int2 from = clamp(int2(id.xy) + int2(round(motion.xy)), 0, int2(SourceSize) - 1);
    Depth[id.xy] = Anchor.Load(int3(motion.z > 0 ? from : int2(id.xy), 0));
}

)"
                             R"(
// The luminance at a place in the frame's pixels, between the luminance pixels around it.
float LumaAt(Texture2D<float> luma, float2 place)
{
    float2 at = place * float2(LumaSize) / float2(SourceSize) - 0.5;
    float2 low = floor(at);
    float2 weight = at - low;
    int2 a = clamp(int2(low), 0, int2(LumaSize) - 1);
    int2 b = clamp(int2(low) + 1, 0, int2(LumaSize) - 1);
    return lerp(lerp(luma.Load(int3(a.x, a.y, 0)), luma.Load(int3(b.x, a.y, 0)), weight.x),
                lerp(luma.Load(int3(a.x, b.y, 0)), luma.Load(int3(b.x, b.y, 0)), weight.x), weight.y);
}

// Above this difference in luminance, no block's motion brings anything like this pixel from the anchor, as where the
// ground came into view from behind something that moved.
static const float Unmatched = 0.04;

// DEPTH for the frame now: the anchor moved by how far the picture moved since the anchor's frame. A pixel near the
// edge of a block can belong to the block beside it, so the motions of its block and of the eight around it are each
// tried, and the one that brings the most alike luminance from the anchor's frame is taken. Where none brings anything
// alike, which is mostly ground that came into view, the farthest depth they bring is taken, since what came into view
// was behind. A moved place outside the anchor takes the nearest at its edge, as in ReprojectWhole. Where no motion is
// trusted, the anchor stays as it was there, which is the depth Depth shows without this. Most pixels' blocks
// all move alike, so a motion that brings the same place as the pixel's own block's is not tried again, and with only
// one place to bring from no luminance is compared.
// A block and the eight around it, the block itself first, so the others are compared with it.
static const int2 Around[9] = { int2(0, 0), int2(-1, -1), int2(0, -1), int2(1, -1), int2(-1, 0), int2(1, 0), int2(-1, 1), int2(0, 1), int2(1, 1) };

// The motions of the blocks around a group of Reproject's, read once for the group rather than nine times a pixel. A
// block is wider than a group, so a group's pixels are all in its first pixel's block or the next one each way, and the
// blocks around any of them are among the 4 by 4 from the one before. Those beyond the picture have no trusted motion.
groupshared float4 Nearby[16];
// The shift every trusted block around the group brings its pixels by, in z when they all agree and there is one, as on
// most of a pan, so its pixels move as the whole picture's motion moves them, at the same cost.
groupshared float4 Shared;

// Where in the anchor the motion of the block at Around[i] from this pixel's brings the pixel from, or false where that
// motion is not trusted.
bool PlaceFrom(uint i, int2 block, int2 corner, uint2 pixel, out int2 from)
{
    int2 near = block + Around[i] - corner;
    float4 motion = Nearby[near.y * 4 + near.x];
    from = clamp(int2(pixel) + int2(round(motion.xy)), 0, int2(SourceSize) - 1);
    return motion.z > 0;
}

[numthreads(16, 16, 1)]
void Reproject(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint2 blocks = BlockCount();
    int2 corner = int2(group.xy * 16 * LumaSize / SourceSize / BlockLuma) - 1;
    if (thread < 16)
    {
        int2 at = corner + int2(thread % 4, thread / 4);
        Nearby[thread] = all(at >= 0) && all(at < int2(blocks)) ? Motion[FirstBlock + at.y * blocks.x + at.x] : float4(0, 0, 0, 0);
    }
    GroupMemoryBarrierWithGroupSync();
    if (thread == 0)
    {
        float2 shift = 0;
        bool found = false;
        bool agree = true;
        for (uint n = 0; n < 16; ++n)
        {
            float4 motion = Nearby[n];
            if (motion.z <= 0)
                continue;
            agree = agree && (!found || all(round(motion.xy) == shift));
            shift = round(motion.xy);
            found = true;
        }
        Shared = float4(shift, found && agree ? 1 : 0, 0);
    }
    GroupMemoryBarrierWithGroupSync();
    if (any(id.xy >= SourceSize))
        return;
    float4 common = Shared;
    if (common.z > 0)
    {
        Depth[id.xy] = Anchor.Load(int3(clamp(int2(id.xy) + int2(common.xy), 0, int2(SourceSize) - 1), 0));
        return;
    }
    int2 block = int2(id.xy * LumaSize / SourceSize / BlockLuma);
    // The first trusted place, and whether any other motion brings another.
    int2 first = int2(id.xy);
    bool found = false;
    bool several = false;
    int2 from;
    for (uint i = 0; i < 9; ++i)
    {
        if (!PlaceFrom(i, block, corner, id.xy, from))
            continue;
        several = several || (found && any(from != first));
        first = found ? first : from;
        found = true;
    }
    if (!several)
    {
        Depth[id.xy] = Anchor.Load(int3(first, 0));
        return;
    }
    float here = LumaAt(CurrentLuma, float2(id.xy) + 0.5);
    float bestCost = 1e9;
    float bestDepth = 0;
    float farthest = 0;
    bool firstSeen = false;
    for (uint j = 0; j < 9; ++j)
    {
        if (!PlaceFrom(j, block, corner, id.xy, from))
            continue;
        bool isFirst = all(from == first);
        if (isFirst && firstSeen)
            continue;
        firstSeen = firstSeen || isFirst;
        float depth = Anchor.Load(int3(from, 0));
        // The first place wins unless another brings clearly more alike luminance, so one block keeps one motion.
        float cost = abs(here - LumaAt(AnchorLuma, float2(from) + 0.5)) + (isFirst ? 0 : 0.01);
        if (cost < bestCost)
        {
            bestCost = cost;
            bestDepth = depth;
        }
        farthest = max(farthest, depth);
    }
    Depth[id.xy] = bestCost > Unmatched ? farthest : bestDepth;
}
)";

constexpr const char* kEntryPoints[] = { "Preprocess", "Peak", "Smooth", "Upsample", "Luma", "Search", "Pick", "Reproject", "BlockSearch", "CommitLuma", "ReprojectWhole", "Halve", "SearchCoarse",
                                         "SearchFine", "PickLevels" };
// The shaders by name, in kEntryPoints' order, so a dispatch says which it runs.
enum class Shader : size_t
{
    Preprocess,
    Peak,
    Smooth,
    Upsample,
    Luma,
    Search,
    Pick,
    Reproject,
    BlockSearch,
    CommitLuma,
    ReprojectWhole,
    Halve,
    SearchCoarse,
    SearchFine,
    PickLevels,
};
static_assert(static_cast<size_t>(Shader::PickLevels) + 1 == std::size(kEntryPoints));
// The shifts Search and SearchCoarse try, as their SearchWidth squared, and SearchFine, as its FineWidth squared.
constexpr UINT kShifts = 25 * 25;
constexpr UINT kFineShifts = 5 * 5;
// A block of BlockSearch's is this many of the shaders' luminance pixels on a side, each of which is 8 of a frame's.
constexpr UINT kBlockLuma = 8;
// Where the first block's motion is in the motion buffer, after the whole picture's and the anchor's record, as the
// shaders' FirstBlock says.
constexpr UINT kFirstBlock = 2;

// What Depth measures. The stages on a graphics card come from timestamps on that card's queue, read once the work is
// done, so measuring never waits. Each is the time between two timestamps on one queue, since queues and cards each
// have a clock of their own: how long work waited for another queue is not among them.
enum Figure : size_t
{
    kCopy,       // Direct3D 11 copying the frame
    kPreprocess, // and shrinking it into the model's input
    kPeak,       // finding the nearest point of the model's output
    kSmooth,
    kUpsample,   // making DEPTH
    kCopyIn,     // the model's card copying its input into its own memory
    kModel,
    kCopyOut,
    kSend,       // Unishade's copy queue putting the input where the other card reads it
    kReturn,     // and copying the other card's output back
    kSubmit,     // the worker handing a run over, on the processor
    kAwait,      // the worker waiting for the other card, on the processor
    // The inference cycle on the processor's clock, from Seconds(), so these add up: from the request to the worker
    // waking, to its call of the model, the call itself, the rest of its work, the main thread seeing the output done,
    // and from making it DEPTH to the next request. A cycle is from one request to the next.
    kWake,
    kBeforeRun,
    kRunCall,
    kAfterRun,
    kNotice,
    kGap,
    kCycle,
    kPublished,  // from making DEPTH to the first frame that saw Direct3D 11 finish it, so at most a frame late
    kLatency,    // from the frame reaching Depth to its depth being made DEPTH, the age of DEPTH's picture then
    kAge,        // how long ago DEPTH's picture was last shown when effects read it, 0 while it still is: staleness, not age
    kSinceEstimate, // how long ago the last usable estimate was made DEPTH when effects read it
    // The model's queue's timestamps put on the processor's clock, which splits the cycle where the graphics card is:
    // from the request to the model's card starting on the input, which waits until Direct3D 11 made it; from the
    // output being done on that card to the main thread seeing it; and the model's card idle between one output and the
    // next input.
    kInputStart,
    kOutputSeen,
    kModelIdle,
    // With motion, on Unishade's card: keeping the luminance of an estimate's frame with the anchor, and each frame
    // copying the frame, shrinking it to luminance, searching and picking the whole picture's motion, searching each
    // block's, and moving the anchor into DEPTH, and all of that together.
    kAnchorLuma,
    kTrackCopy,
    kTrackLuma,
    kSearch,
    kPick,
    kBlockSearch,
    kReproject,
    kTrack,
    kFigures,
};

constexpr const char* kFigureNames[] = { "copying the frame", "shrinking it", "finding the nearest point", "smoothing that", "making DEPTH",
                                         "copying the input on the model's card", "the model", "copying the output on the model's card",
                                         "sending the input to the other card", "copying the output back", "handing a run over, on the processor",
                                         "waiting for the other card, on the processor", "the worker waking", "the worker's work before the model",
                                         "the call of the model", "the worker's work after the model", "the main thread seeing the output done",
                                         "waiting for the next request", "a cycle of the model", "Direct3D 11 finishing DEPTH", "from frame to DEPTH",
                                         "how far DEPTH trails the picture as effects read it",
                                         "the time since the last usable estimate as effects read it",
                                         "from the request to the model's card starting on the input",
                                         "from the output being done to the main thread seeing it", "the model's card idle between runs",
                                         "keeping the estimate's frame's luminance", "copying the frame for motion", "shrinking it to luminance",
                                         "searching the whole picture's motion", "picking it", "searching each block's motion",
                                         "moving depth into DEPTH", "following motion in all" };
static_assert(std::size(kFigureNames) == kFigures);

std::vector<Series> MakeFigures()
{
    std::vector<Series> figures;
    for (size_t i = 0; i < kFigures; ++i)
        // Stages and copies take fractions of a millisecond, the worker's steps up to a few hundred, and the model, waits
        // and ages up to seconds.
        figures.emplace_back(i == kModel || i == kAwait || i == kCycle || (i >= kLatency && i < kInputStart) || i == kModelIdle ? 1.0
                             : i < kSubmit || i == kWake || i >= kAnchorLuma                                             ? 0.01
                                                                                                                          : 0.1,
                             4000);
    return figures;
}

// Hands each message a debug layer has stored to report, with its severity as Direct3D counts it, 0 for corruption, 1
// for an error, 2 for a warning and more for information, then empties the store. Direct3D 11 and 12 have the same
// calls for it.
template <typename Queue, typename Message, typename Report>
void DrainInfoQueue(Queue* queue, const Report& report)
{
    const UINT64 count = queue->GetNumStoredMessages();
    std::vector<char> storage;
    for (UINT64 i = 0; i < count; ++i)
    {
        SIZE_T size = 0;
        if (FAILED(queue->GetMessage(i, nullptr, &size)) || size == 0)
            continue;
        storage.resize(size);
        auto* message = reinterpret_cast<Message*>(storage.data());
        if (SUCCEEDED(queue->GetMessage(i, message, &size)))
            report(static_cast<int>(message->Severity), static_cast<int>(message->ID), message->pDescription);
    }
    queue->ClearStoredMessages();
}

// The points Direct3D 11 puts timestamps at in a frame: making DEPTH from the last result, then copying the frame and
// making the next input. A frame that does only one of them has only its points.
enum Point : size_t
{
    kPublishStart,
    kPeakEnd,
    kSmoothEnd,
    kUpsampleEnd,
    kCopyStart,
    kCopyEnd,
    kPreprocessEnd,
    kCommitEnd,
    kTrackStart,
    kTrackCopyEnd,
    kTrackLumaEnd,
    kSearchEnd,
    kPickEnd,
    kBlocksEnd,
    kReprojectEnd,
    kPoints,
};

// The three records the Smooth shader writes to State, as it says.
constexpr UINT kStateBytes = 3 * 16;

// A copy of what Smooth decided about one estimate, read a few frames later without waiting for the graphics card,
// with what the main thread knew about the estimate when it was made into DEPTH. A slot is reused only once read.
struct Check
{
    winrt::com_ptr<ID3D11Buffer> staging;
    bool pending = false;
    bool fromOther = false;      // whether the other card ran the model
    uint64_t job = 0;            // which request it answered
    uint64_t engine = 0;         // the model and card that made it, as Engine::serial
    unsigned version = 0;        // of the textures it went through
    uint64_t generation = 0;     // Unishade's images it was made for
    winrt::com_ptr<ID3D11Query> finished; // done once Direct3D 11 finished making DEPTH
    double at = 0;               // when DEPTH was made, in Seconds()
    bool seen = false;           // whether finished was seen done yet
    // Which result it checks, by its place among all results, and what DEPTH's result was before it, which DEPTH still
    // holds if the check finds this one unusable.
    uint64_t serial = 0;
    uint64_t picture = 0; // the picture it was estimated from
    uint64_t previousSerial = 0;
    double previousFrom = -1;
    uint64_t previousPicture = 0;
    double previousShownAt = 0;
};

// Timestamps of one frame, read a few frames later.
struct FrameTimer
{
    winrt::com_ptr<ID3D11Query> disjoint;
    std::array<winrt::com_ptr<ID3D11Query>, kPoints> stamps;
    unsigned used = 0;
    bool open = false;
    bool pending = false;
};

std::wstring Wide(const char* text)
{
    const int size = MultiByteToWideChar(CP_UTF8, 0, text, -1, nullptr, 0);
    std::wstring wide(size > 0 ? size - 1 : 0, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, text, -1, wide.data(), size);
    return wide;
}

std::string Hex(HRESULT result)
{
    char text[16];
    std::snprintf(text, sizeof(text), "0x%08X", static_cast<unsigned>(result));
    return text;
}

std::string Narrow(const std::wstring& text)
{
    const int size = WideCharToMultiByte(CP_UTF8, 0, text.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string narrow(size > 0 ? size - 1 : 0, '\0');
    WideCharToMultiByte(CP_UTF8, 0, text.c_str(), -1, narrow.data(), size, nullptr, nullptr);
    return narrow;
}

// Thrown where the other card lacks something the model needs on it, so building the model there again could only fail
// the same way.
class Incompatible : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

// Waits up to timeout milliseconds for a fence to reach a value. False when it did not, or there was no event to wait
// with. A removed device's fence reads UINT64_MAX, which counts as reached here; callers that need to know whether work
// finished rather than stopped ask the device too.
bool WaitFor(ID3D12Fence* fence, uint64_t value, DWORD timeout)
{
    if (fence->GetCompletedValue() >= value)
        return true;
    const HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!event)
        return false;
    const bool reached = SUCCEEDED(fence->SetEventOnCompletion(value, event)) && WaitForSingleObject(event, timeout) == WAIT_OBJECT_0;
    CloseHandle(event);
    return reached;
}

void CreateLists(ID3D12Device* device, D3D12_COMMAND_LIST_TYPE type, winrt::com_ptr<ID3D12CommandAllocator>& allocator,
                 winrt::com_ptr<ID3D12GraphicsCommandList>& list, const wchar_t* name);
winrt::com_ptr<ID3D12Resource> CreateD3D12Buffer(ID3D12Device* device, UINT64 bytes);
D3D12_RESOURCE_DESC BufferDesc(UINT64 bytes, D3D12_RESOURCE_FLAGS flags);
void Execute(ID3D12CommandQueue* queue, ID3D12GraphicsCommandList* list);

// The model and everything its runs use on the card it runs on, kept together so it is released together, and only once
// no graphics card still uses any of it.
struct Engine
{
    bool other = false;
    winrt::com_ptr<ID3D12Device> device;
    // The other card it was made on, which only identifies it, as one of Depth's adapterObjects.
    IDXGIAdapter1* adapter = nullptr;
    std::unique_ptr<DepthModel> model;
    int width = 0;
    int height = 0;
    unsigned boundVersion = 0;
    uint64_t serial = 0; // a new number each time a model is built, so results tell which built them
    int precisionSetting = 0; // Model precision as it was set when the model was built, a PrecisionSetting
    // On device: what the model reads and writes.
    winrt::com_ptr<ID3D12Resource> inputBuffer;
    winrt::com_ptr<ID3D12Resource> outputBuffer;
    // Timestamps on the model's queue: before and after copying the input in, after the model and after copying the
    // output out.
    winrt::com_ptr<ID3D12QueryHeap> timerHeap;
    winrt::com_ptr<ID3D12Resource> timerReadback;
    UINT64 timerFrequency = 0;

    // Only on the other card. list runs on the model's queue. toOther is signalled by Unishade's copy queue once an
    // input is in the heap, and fromOther by the model's queue once an output is; each is made on the card that signals
    // it and opened on the other, and has one queue that signals it, so its value only goes up.
    winrt::com_ptr<ID3D12CommandAllocator> allocator;
    winrt::com_ptr<ID3D12GraphicsCommandList> list;
    winrt::com_ptr<ID3D12Fence> toOther;
    winrt::com_ptr<ID3D12Fence> toOtherThere;
    winrt::com_ptr<ID3D12Fence> fromOther;
    winrt::com_ptr<ID3D12Fence> fromOtherHere;
    uint64_t sent = 0;
    uint64_t returned = 0;
    // The heap on Unishade's card the input and output cross in, and the same memory as the other card sees it.
    winrt::com_ptr<ID3D12Heap> heap;
    winrt::com_ptr<ID3D12Heap> heapThere;
    winrt::com_ptr<ID3D12Resource> crossInput;
    winrt::com_ptr<ID3D12Resource> crossOutput;
    winrt::com_ptr<ID3D12Resource> thereInput;
    winrt::com_ptr<ID3D12Resource> thereOutput;
    UINT64 inputBytes = 0;
    UINT64 outputBytes = 0;
    // Only when UNISHADE_DEPTH_FAULT holds the other card back: a fence on it that a run waits for, which the processor
    // signals once opensAt passes, as Depth::OpenGate says.
    winrt::com_ptr<ID3D12Fence> gate;
    uint64_t gateValue = 0;
    double opensAt = 0;

    // Set once it is retired: a fence the model's queue signals behind everything it was given, whether that fence could
    // be made, and the value of Unishade's copy queue's fence that the heap's last use there is done at.
    winrt::com_ptr<ID3D12Fence> idle;
    bool idleUnknown = false;
    winrt::com_ptr<ID3D12Fence> bridge;
    uint64_t bridgeValue = 0;

    Engine() = default;
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    // What hands work to the card goes before what the work uses: the model with its queue, then the list. Members would
    // otherwise go in the reverse of their order here, the buffers and timers before the queue whose lists use them.
    ~Engine()
    {
        model.reset();
        list = nullptr;
        allocator = nullptr;
    }

    bool Removed() const { return device && FAILED(device->GetDeviceRemovedReason()); }
    // No graphics card uses any of it any more: the queues that did finished, or the card was removed, after which
    // nothing runs there.
    bool Finished() const
    {
        const bool queue = Removed() || (!idleUnknown && (!idle || idle->GetCompletedValue() >= 1));
        const bool copies = !bridge || bridge->GetCompletedValue() >= bridgeValue;
        return queue && copies;
    }

    // Releases what is made on Unishade's card for the path between the cards, once its copy queue is done with it, or
    // that card was removed. The other card holds its own references to the shared heap and fences, so whatever it still
    // runs keeps them. Nothing else on Unishade's card then holds its device, which has to be released entirely before
    // a new one can be made after it was removed, even while the other card still has work.
    void ReleaseUnishadeSide()
    {
        if (!other || (bridge && bridge->GetCompletedValue() < bridgeValue))
            return;
        crossInput = nullptr;
        crossOutput = nullptr;
        heap = nullptr;
        toOther = nullptr;
        fromOtherHere = nullptr;
        bridge = nullptr;
    }
};

class Depth
{
public:
    explicit Depth(const UnishadeHost& host);
    ~Depth();
    void Frame(const UnishadeFrame& frame);
    void Ui(const UnishadeUi& ui);

private:
    void Log(UnishadeLogLevel level, const char* format, ...);
    void ListAdapters(IDXGIFactory4* factory, const LUID& unishade);
    std::wstring PickedFile() const;
    std::unique_ptr<DepthModel> LoadModel(Engine& made, IDXGIAdapter1* card);
    std::unique_ptr<DepthModel> LoadExport(Engine& made, Precision precision);
    PrecisionTrial TryExport(Engine& made, IDXGIAdapter1* card, Precision precision, std::unique_ptr<DepthModel>& kept, double& memoryMb);
    double TimeModel(DepthModel& model, Engine& made, bool& usable);
    std::string FilesSignature();
    void ChooseOther(OtherKind kind);
    double Seconds() const;
    void CreateD3D12();
    void ReleaseD3D12();
    bool D3D12Removed() const;
    void CreateBridge();
    void PrepareBridge();
    std::unique_ptr<Engine> CreateOtherEngine();
    void CreateCrossBuffers(Engine& engine, UINT64 inputSize, UINT64 outputSize);
    void CreateTimer(Engine& engine);
    void CreateBridgeTimer();
    void RecordRunTimes(size_t slot, double submitMs);
    void Act(Fault fault, unsigned count, const char* what);
    void RemoveDevice(ID3D12Device* removed);
    void OpenGate(Engine& engine);
    void Retire(std::unique_ptr<Engine> old);
    void DrainRetired();
    void SetStage(JobState stage);
    void RunHere(Engine& engine, ID3D12Resource* inputTexture, ID3D12Resource* outputTexture, size_t slot);
    bool RunOnOther(Engine& engine, ID3D12Resource* inputTexture, ID3D12Resource* outputTexture, size_t slot);
    bool AwaitOther(Engine& engine);
    void Stop();
    void Worker();
    void Request(uint64_t value, size_t slot = 0);
    uint64_t Prepare(ID3D11Texture2D* source, size_t slot);
    void QueueNext(ID3D11Texture2D* source, uint64_t picture, const D3D11_TEXTURE2D_DESC& desc, int longest);
    void Dispatch(Shader shader, std::array<ID3D11ShaderResourceView*, 8> views, std::array<ID3D11UnorderedAccessView*, 8> targets, UINT x, UINT y);
    void Track();
    void ForgetAnchor();
    void CollectMotion();
    void Cut();
    void Reject(const Check& check);
    // How many blocks BlockSearch finds the motion of.
    UINT Blocks() const { return ((lumaWidth + kBlockLuma - 1) / kBlockLuma) * ((lumaHeight + kBlockLuma - 1) / kBlockLuma); }
    void Open(const UnishadeFrame& frame);
    void Update(ID3D11Texture2D* source, uint64_t picture, int size, GpuChoice choice, double limitMs);
    void WatchStall();
    void AbandonOther(const std::string& reason, bool permanent);
    void Resize(const D3D11_TEXTURE2D_DESC& frame, int size);
    void CreateSharedTexture(size_t count, bool half, UINT bind, winrt::com_ptr<ID3D11Texture2D>& texture, HANDLE& handle);
    void CreateShared();
    void ReleaseShared();
    void Publish();
    void LogState();
    const char* ModelCard() const;
    void Record(Figure figure, double value);
    void CreateFrameTimers();
    void Stamp(Point point);
    void EndFrameTimer();
    void CollectFrameTimers(bool wait);
    void CreateChecks();
    void CollectChecks(bool wait);
    void Fake(FakeOutput kind);
    unsigned publishes = 0; // results made into DEPTH, which Fault::Output counts by
    void LogFigures();
    void ReportDebug(const char* api, int severity, int id, const char* where, const char* text);
    void DrainDebug(ID3D12Device* checked, const char* where);
    void DrainDebug(ID3D11Device* checked);
    void DebugPoint(const char* point);
    void LogRemoval(ID3D12Device* removed, const char* which);
    void LogInterval();

    const UnishadeHost& host;
    std::wstring directory;
    const Clock::time_point startedAt = Clock::now();
    winrt::com_ptr<IDXGIAdapter1> adapter;

    // Every graphics card the system lists, and the one the model moves to, which is empty without one. Read once at
    // the start: a card that goes away makes the other device fail, which brings the model back.
    std::vector<Adapter> adapters;
    std::vector<winrt::com_ptr<IDXGIAdapter1>> adapterObjects;
    winrt::com_ptr<IDXGIAdapter1> otherAdapter;
    std::string otherName;
    std::string otherUnavailable;
    Placement placement;
    // How the other card is picked, and the card picked under Depth's settings, by AdapterId. A test's card set by the
    // environment is kept whatever the setting says.
    OtherKind otherKind = OtherKind::Automatic;
    OtherKind wantedKind = OtherKind::Automatic;
    std::string picked;
    bool pickedChanged = false;
    bool chosen = false;
    bool testedOther = false;
    // WARP, which a test picked for the other card, and whose model returns nothing but zeros. Its unusable results do not
    // send the model back, so tests of the path between the cards still run on it.
    bool knownZeros = false;
    // Which export of the model each card ran faster, read from PrecisionFile when the worker first needs it. Only the
    // worker touches them; the precision of the model in use is for the controls.
    std::vector<PrecisionChoice> precisionChoices;
    bool precisionChoicesRead = false;
    std::string filesSignature;
    std::atomic<int> modelPrecision = -1; // a Precision, or -1 before a model was built
    std::atomic<int> wantedPrecision = 0; // Model precision under the settings, a PrecisionSetting
    std::atomic<bool> precisionTimed = false; // whether the export in use was the faster of two timed on this card

    // Direct3D 11, which Unishade's frames and DEPTH are opened on. Only the main thread uses it.
    winrt::com_ptr<ID3D11Device5> device;
    winrt::com_ptr<ID3D11DeviceContext4> context;
    std::array<winrt::com_ptr<ID3D11ComputeShader>, std::size(kEntryPoints)> shaders;
    winrt::com_ptr<ID3D11Buffer> sizes;
    std::array<UINT, 12> sizeValues{}; // as Sizes in the shaders, the last three only filling it to 16 bytes
    double smoothedAt = -1;             // when the last estimate's output was smoothed, for Elapsed
    // Unishade's, for the frame's generation.
    uint64_t generation = UINT64_MAX;
    winrt::com_ptr<ID3D11Fence> hostFence;
    winrt::com_ptr<ID3D11Texture2D> color;
    winrt::com_ptr<ID3D11Texture2D> depth;
    winrt::com_ptr<ID3D11UnorderedAccessView> depthTarget;

    int width = 0; // model input and output size, follows the frame's aspect ratio
    int height = 0;
    int size = 0;  // their longest side, as Detail picks it
    UINT sourceWidth = 0;
    UINT sourceHeight = 0;
    std::optional<uint64_t> lastInput;
    // A picture whose estimate was unusable is estimated again, since a still picture is otherwise never estimated
    // again and DEPTH would keep nothing for it, but only this many times in a row, so a model that only ever returns
    // unusable depth does not run flat out on a still picture.
    static constexpr unsigned kRetries = 3;
    uint64_t retriedPicture = 0;
    unsigned retries = 0;
    Clock::time_point requestedAt{};
    std::atomic<double> workerMs = 0;
    bool slowRequestLogged = false;
    // What the estimate in flight was made from, and which slot holds it.
    JobKey job;
    size_t jobSlot = 0;

    // Made for each frame and model size, twice, so the next estimate can be made ready while the one before is still
    // on the graphics card. Each slot holds the frame its estimate was made from, which making DEPTH needs along with the
    // output, and the input and output textures, which are shared with the Direct3D 12 device. A slot is only written
    // once the estimate it held became DEPTH or was dropped.
    struct Slot
    {
        winrt::com_ptr<ID3D11Texture2D> frameCopy;
        winrt::com_ptr<ID3D11ShaderResourceView> frameView;
        winrt::com_ptr<ID3D11Texture2D> input;
        winrt::com_ptr<ID3D11UnorderedAccessView> inputTarget;
        winrt::com_ptr<ID3D11Texture2D> guide;
        winrt::com_ptr<ID3D11UnorderedAccessView> guideTarget;
        winrt::com_ptr<ID3D11ShaderResourceView> guideView;
        winrt::com_ptr<ID3D11Texture2D> output;
        winrt::com_ptr<ID3D11ShaderResourceView> outputView;
        HANDLE inputHandle = nullptr;
        HANDLE outputHandle = nullptr;
    };
    std::array<Slot, 2> slots;
    // Only the experimental pipeline prepares an estimate while another is in flight, so without it the second slot's
    // copies of the frame, the model's input and output and the guide are never made.
    size_t SlotsInUse() const { return pipeline ? slots.size() : 1; }
    // Only with UNISHADE_DEPTH_MOTION, a prototype for testing: depth from the last estimate, the anchor, is moved every
    // frame by how far the whole picture moved since the frame it was estimated from, as the shaders' ReprojectWhole
    // says, and with blocks by how far each block of it moved, as Reproject says.
    bool motion = false;
    bool blocks = false;
    // The picture DEPTH was last made for from the anchor, and whether an estimate was offered to the anchor since, so a
    // picture that stays, with an anchor that stays, is not followed again.
    std::optional<uint64_t> trackedPicture;
    bool anchorChanged = false;
    // The frame as Track reads it, when Unishade's texture can be read by a shader, and otherwise a copy of it.
    winrt::com_ptr<ID3D11ShaderResourceView> colorView;
    // Copies of what Pick found, read a few frames later without waiting, to find scene cuts, as CutFinder says. The
    // scene is counted up at each, so estimates of the scene before are not made DEPTH.
    struct MotionRead
    {
        winrt::com_ptr<ID3D11Buffer> staging;
        bool pending = false;
        uint64_t scene = 0;
    };
    std::array<MotionRead, 4> motionReads;
    size_t nextMotionRead = 0;
    CutFinder cutFinder;
    uint64_t scene = 0;
    unsigned long long sceneCuts = 0;
    // How many frames Pick found each verdict for, from Trusted to Unexplained, as the shaders' Trusted says.
    std::array<unsigned long long, 5> verdicts{};
    // Summed over frames with trusted motion, the share of the picture the whole picture's motion brings from beyond the
    // anchor's edge, where there is no depth to move and the anchor's edge is stretched instead.
    double beyondEdge = 0;
    // Whether an estimate was offered to the anchor for these images. Whether one was usable, and so whether the anchor
    // holds anything, only the graphics card knows, in the motion buffer's anchor record, so nothing waits to read it.
    bool anchorOffered = false;
    std::optional<size_t> unfinished; // the check whose DEPTH Track makes this frame, which ends its query after it
    uint64_t tracked = 0;             // frames Track ran on
    uint64_t framesSeen = 0;
    UINT lumaWidth = 0;
    UINT lumaHeight = 0;
    winrt::com_ptr<ID3D11Texture2D> anchor;
    winrt::com_ptr<ID3D11UnorderedAccessView> anchorTarget;
    winrt::com_ptr<ID3D11ShaderResourceView> anchorView;
    std::array<winrt::com_ptr<ID3D11Texture2D>, 2> lumas; // of the anchor's frame and of the frame now
    std::array<winrt::com_ptr<ID3D11UnorderedAccessView>, 2> lumaTargets;
    std::array<winrt::com_ptr<ID3D11ShaderResourceView>, 2> lumaViews;
    // Both halved again for the coarse search, unless UNISHADE_DEPTH_SEARCH=full has Search try every shift at the
    // luminance's size instead, which the coarse search is measured against.
    bool fullSearch = false;
    std::array<winrt::com_ptr<ID3D11Texture2D>, 2> coarse;
    std::array<winrt::com_ptr<ID3D11UnorderedAccessView>, 2> coarseTargets;
    std::array<winrt::com_ptr<ID3D11ShaderResourceView>, 2> coarseViews;
    winrt::com_ptr<ID3D11Buffer> scores;
    winrt::com_ptr<ID3D11UnorderedAccessView> scoresTarget;
    winrt::com_ptr<ID3D11Buffer> motionBuffer;
    winrt::com_ptr<ID3D11UnorderedAccessView> motionTarget;
    winrt::com_ptr<ID3D11ShaderResourceView> motionView;
    winrt::com_ptr<ID3D11Texture2D> currentCopy;
    winrt::com_ptr<ID3D11ShaderResourceView> currentView;
    winrt::com_ptr<ID3D11Buffer> keys;
    winrt::com_ptr<ID3D11UnorderedAccessView> keysTarget;
    winrt::com_ptr<ID3D11Buffer> state;
    winrt::com_ptr<ID3D11UnorderedAccessView> stateTarget;
    winrt::com_ptr<ID3D11ShaderResourceView> stateView;
    // A fence for each direction, each signalled by one device only, so its value only goes up even while one estimate
    // runs and the next is made ready: fence is set by Direct3D 11 once an input is made, and outFence by Direct3D 12
    // once an output is. Each run takes the next two values, its input ready at the first and its output at the second,
    // and fenceValue is the last taken.
    winrt::com_ptr<ID3D11Fence> fence;
    winrt::com_ptr<ID3D11Fence> outFence;
    uint64_t fenceValue = 0;

    winrt::com_ptr<ID3D12Device> d3d12;
    winrt::com_ptr<ID3D12Fence> d3d12Fence;
    winrt::com_ptr<ID3D12Fence> d3d12OutFence;
    HANDLE fenceHandle = nullptr;
    HANDLE outFenceHandle = nullptr;
    // One allocator and list for each slot, since the next run is recorded while the one before may still be on the
    // card. A slot's allocator is only reset once the output it last held was seen done.
    std::array<winrt::com_ptr<ID3D12CommandAllocator>, 2> allocators;
    std::array<winrt::com_ptr<ID3D12GraphicsCommandList>, 2> lists;

    // The copy queue on Unishade's card that moves the model's input and output to and from the other card's heap. It
    // only ever waits for Direct3D 11's input and for results the worker already saw finish, never for the other card,
    // so a card that hangs cannot hold it. bridgeFence follows everything it was given.
    winrt::com_ptr<ID3D12CommandQueue> bridgeQueue;
    winrt::com_ptr<ID3D12CommandAllocator> bridgeAllocator;
    winrt::com_ptr<ID3D12GraphicsCommandList> bridgeList;
    winrt::com_ptr<ID3D12Fence> bridgeFence;
    uint64_t bridgeValue = 0;
    HANDLE otherEvent = nullptr;
    // Timestamps around the copy queue's two copies, where copy queues can take them: before and after sending the
    // input, before and after copying the output back.
    winrt::com_ptr<ID3D12QueryHeap> bridgeTimerHeap;
    winrt::com_ptr<ID3D12Resource> bridgeTimerReadback;
    UINT64 bridgeTimerFrequency = 0;

    // The worker owns the engines, the Direct3D 12 side and the fields below. While busy is set it reads them and writes
    // the model's size and types, and the main thread only touches them while it is clear.
    std::unique_ptr<Engine> engine;
    std::unique_ptr<Engine> loading;
    // Engines a graphics card may still use, kept until it is done. The other card is not used again while one of its
    // engines is here, so there is one of those at most.
    std::vector<std::unique_ptr<Engine>> retired;
    std::atomic<bool> otherRetired = false;
    std::thread worker;
    HANDLE request = nullptr;
    std::atomic<bool> stopping = false;
    std::atomic<bool> busy = false;
    std::atomic<bool> done = false;
    std::atomic<bool> failed = false;
    std::string failure;
    // Whether the model is to run on the other card, which the worker builds it for along with its size, and whether
    // it does. A failure there is not the add-on's: the model comes back to Unishade's card.
    bool requestOther = false;
    std::atomic<bool> runsOnOther = false;
    std::atomic<bool> otherFailed = false;
    bool otherPermanent = false;
    std::string otherFailure;
    // Where the worker is with the estimate in flight, since when, and whether the main thread gave up on it.
    std::atomic<JobState> stage = JobState::Idle;
    std::atomic<double> stageSince = 0;
    std::atomic<bool> cancel = false;
    double cancelledAt = 0;
    bool unresponsive = false;
    // What the worker is asked for: the fence value the input is ready at, or 0 to only build the model for width and
    // height, and the slot the input is in.
    uint64_t inputValue = 0;
    size_t inputSlot = 0;
    // The input value of the estimate in flight as the main thread knows it, which inputValue runs ahead of once the
    // next estimate was handed over.
    uint64_t jobValue = 0;
    // The last value the worker had Unishade's card signal on d3d12OutFence for a finished output.
    uint64_t outputQueued = 0;
    // Goes up whenever the shared textures are made again, with their handles.
    unsigned version = 0;
    int modelWidth = 0;
    int modelHeight = 0;
    bool halfInput = false;
    bool halfOutput = false;
    // The types the shared textures were made for, which a model built again has to match.
    bool sharedHalfInput = false;
    bool sharedHalfOutput = false;

    // The failure UNISHADE_DEPTH_FAULT asks the worker to act out, and its counts of model loads and runs it strikes at.
    std::vector<FaultPlan> faults;
    // Whether Depth times its stages, which UNISHADE_DEPTH_TIMING=0 turns off.
    bool timing = true;
    unsigned loads = 0;
    unsigned runs = 0;
    // Only with UNISHADE_DEPTH_DEBUG=1, for testing: Direct3D's debug layers check every call Depth makes, and what they
    // find goes to the log, since depth_check and Unishade have no debugger to show it. Both threads report.
    bool debug = false;
    std::atomic<unsigned> debugErrors = 0;
    std::atomic<unsigned> debugWarnings = 0;
    std::atomic<unsigned> debugLogged = 0;
    std::string debugSince = "starting"; // the worker's last DebugPoint

    // The worker's times for the run in flight, read once it is done.
    std::atomic<double> awaitMs = 0;
    // When the worker woke for the request in flight, called the model, came back from it and finished, in Seconds().
    // It writes them before it sets done, and the main thread reads them only after it saw done set.
    double wokeAt = 0;
    double runStartAt = 0;
    double runEndAt = 0;
    double workerDoneAt = 0;
    uint64_t jobEngine = 0;     // the engine that ran it, as Engine::serial, written with the times above
    uint64_t engineSerials = 0; // the worker's own count of models built
    // The main thread's side of the cycle: when it last asked for an estimate, and when it last made one DEPTH, which the
    // next request measures from. Negative when there was none, or the request in between came to nothing.
    double requestAt = -1;
    double publishAt = -1;
    int mostEstimates = 10;  // Most estimates a second, 0 for no limit
    double lastJobAt = -1;  // when the last input was handed to the worker
    uint64_t heldBack = 0;  // frames not estimated because the limit had not passed
    double lastFrameAt = -1;
    double frameInterval = 0; // seconds between frames lately
    // When the first and the last result of the latest stretch without a pause became DEPTH, and how many did, for the rate the log gives.
    double firstPublishedAt = -1;
    double lastPublishedAt = -1;
    uint64_t stretchCount = 0;
    // What the worker measured of a run, kept for the estimate in flight once the next one is handed over.
    struct WorkerTimes
    {
        double wokeAt = 0;
        double runStartAt = 0;
        double runEndAt = 0;
        double doneAt = 0;
        double workerMs = 0;
        uint64_t engine = 0;
    };
    // The next estimate, handed to the worker while the one in flight is still on the graphics card, as QueueNext says.
    struct Queued
    {
        JobKey key;
        uint64_t value = 0;
        size_t slot = 0;
        uint64_t number = 0;
        double requestAt = -1;
        Clock::time_point requestedAt{};
        double shownAt = 0;
        WorkerTimes before;
    };
    std::optional<Queued> queued;
    uint64_t jobNumber = 0; // the estimate in flight's place among them, which numbers its check
    int pipeline = 0;       // UNISHADE_DEPTH_PIPELINE: 0 for none, 1 to queue the next estimate just in time, 2 at once
    uint64_t pipelined = 0; // estimates handed over while the one before was still on the card
    WorkerTimes CaptureWorker() const;
    double observedAt = -1;   // when the main thread saw the last output done
    double lastOutputAt = -1; // when the model's card finished the last output, on the processor's clock
    uint64_t lastOutputSerial = 0;
    double usableAt = -1; // when the last estimate its check found usable was made DEPTH

    // What Depth measures, for the log line every half minute and for since it started. Only the main thread uses them.
    Clock::time_point statisticsSince = Clock::now();
    // The card the results in interval came from, so a line never puts one card's results under another's name.
    std::string intervalCard;
    std::vector<Series> interval = MakeFigures();
    std::vector<Series> total = MakeFigures();
    std::array<FrameTimer, 6> frameTimers;
    size_t frameTimer = 0;
    bool timed = false;
    unsigned long long timersMissed = 0;

    // For the controls: averages since the model last moved, and counts since the add-on started.
    double latencyAverage = 0;
    double modelAverage = 0;
    unsigned latencyCount = 0;
    unsigned modelCount = 0;
    double publishedAt = -1;   // when the last result became DEPTH
    double publishedFrom = -1; // when the frame it came from arrived
    uint64_t publishedPicture = 0;
    double publishedShownAt = 0; // when DEPTH's picture was last shown
    // The result these describe, by its place among all results made into DEPTH, 0 for none. They describe the latest
    // result until its check finds it unusable, and then the one before it again, since DEPTH kept that.
    uint64_t publishedSerial = 0;
    double jobShownAt = 0;       // and the estimate in flight's
    double rateSince = 0;
    unsigned rateCount = 0;
    double updateRate = 0;
    unsigned long long discarded = 0;
    unsigned long long skipped = 0;
    unsigned long long otherFailures = 0;
    // What the GPU decided about each estimate, as Check says. An unusable estimate leaves DEPTH as it was, whether or
    // not its record is read; the records only tell the log, the controls and the choice of card about it.
    std::array<Check, 4> checks;
    size_t nextCheck = 0;
    unsigned long long unusable = 0;
    unsigned long long checksMissed = 0;
    unsigned long long usableChecked = 0;
    unsigned long long checksLost = 0; // pending when their device was lost
    UnusableStreak streak;
    uint64_t scaleGeneration = UINT64_MAX; // the images and textures the depth scale was last logged for
    unsigned scaleVersion = 0;
    uint64_t jobs = 0;          // requests with an input, which number the checks
    uint64_t latestEngine = 0;  // the engine of the last job the worker finished, as the main thread knows it
    std::string lastFailure;
    std::optional<uint64_t> lastSeen;
};

void Depth::Log(UnishadeLogLevel level, const char* format, ...)
{
    char text[1024];
    va_list args;
    va_start(args, format);
    std::vsnprintf(text, sizeof(text), format, args);
    va_end(args);
    host.log(&host, level, text);
}

Depth::Depth(const UnishadeHost& unishade) : host(unishade), directory(Wide(unishade.folder))
{
    if (GetFileAttributesW((directory + kModelFile).c_str()) == INVALID_FILE_ATTRIBUTES)
        throw std::runtime_error("The model is missing: " + Narrow(directory + kModelFile) + ".");
    winrt::com_ptr<IDXGIFactory4> factory;
    winrt::check_hresult(CreateDXGIFactory1(IID_PPV_ARGS(factory.put())));
    LUID luid;
    std::memcpy(&luid, host.adapter, sizeof(luid));
    if (FAILED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(adapter.put()))))
        throw std::runtime_error("Direct3D does not know the graphics card Unishade draws with.");
    // The Direct3D 12 debug layer only covers devices made after it is on, so it goes on before ListAdapters makes any.
    char debugValue[2] = "";
    debug = GetEnvironmentVariableA("UNISHADE_DEPTH_DEBUG", debugValue, sizeof(debugValue)) == 1 && debugValue[0] == '1';
    if (debug)
    {
        if (winrt::com_ptr<ID3D12Debug> layer; SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(layer.put()))))
        {
            layer->EnableDebugLayer();
            // Device Removed Extended Data records how far each command list got and which memory a page fault hit, which
            // LogRemoval writes out once a device is removed.
            if (winrt::com_ptr<ID3D12DeviceRemovedExtendedDataSettings> dred; SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(dred.put()))))
            {
                dred->SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                dred->SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            }
            Log(UNISHADE_LOG_INFO, "UNISHADE_DEPTH_DEBUG is 1, so Direct3D's debug layers check what Depth does, for testing.");
        }
        else
        {
            debug = false;
            Log(UNISHADE_LOG_WARNING, "UNISHADE_DEPTH_DEBUG is 1, but Direct3D's debug layers are not installed. Windows installs them as the "
                                      "optional feature Graphics Tools.");
        }
    }
    ListAdapters(factory.get(), luid);
    if (FILE* file = nullptr; _wfopen_s(&file, PickedFile().c_str(), L"r") == 0 && file)
    {
        char line[64] = "";
        if (std::fgets(line, sizeof(line), file))
            picked.assign(line, std::strcspn(line, "\r\n"));
        std::fclose(file);
    }

    winrt::com_ptr<ID3D11Device> created;
    winrt::com_ptr<ID3D11DeviceContext> createdContext;
    winrt::check_hresult(D3D11CreateDevice(adapter.get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, debug ? D3D11_CREATE_DEVICE_DEBUG : 0, nullptr, 0,
                                           D3D11_SDK_VERSION, created.put(), nullptr, createdContext.put()));
    device = created.as<ID3D11Device5>();
    context = createdContext.as<ID3D11DeviceContext4>();
    const std::string source = std::string("#define CONSTANT static const\n") + kShaderShared + kShaders;
    for (size_t i = 0; i < std::size(kEntryPoints); ++i)
    {
        winrt::com_ptr<ID3DBlob> code, errors;
        if (FAILED(D3DCompile(source.data(), source.size(), "depth", nullptr, nullptr, kEntryPoints[i], "cs_5_0", 0, 0, code.put(), errors.put())))
            throw std::runtime_error(errors ? static_cast<const char*>(errors->GetBufferPointer()) : "Compute shaders are unavailable on this graphics card.");
        winrt::check_hresult(device->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, shaders[i].put()));
    }
    D3D11_BUFFER_DESC desc{};
    desc.ByteWidth = sizeof(sizeValues);
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    winrt::check_hresult(device->CreateBuffer(&desc, nullptr, sizes.put()));
    CreateChecks();
    // For depth_check, which compares Depth with and without measuring its stages.
    char off[2] = "";
    timing = !(GetEnvironmentVariableA("UNISHADE_DEPTH_TIMING", off, sizeof(off)) == 1 && off[0] == '0');
    if (!timing)
        Log(UNISHADE_LOG_INFO, "UNISHADE_DEPTH_TIMING is 0, so Depth does not time its stages.");
    CreateFrameTimers();
    // A prototype: depth follows the picture's motion between estimates, as Track says.
    if (char mode[8] = ""; GetEnvironmentVariableA("UNISHADE_DEPTH_MOTION", mode, sizeof(mode)) > 0)
    {
        const std::string_view value = mode;
        if (value == "1" || value == "global")
        {
            motion = true;
            Log(UNISHADE_LOG_INFO, "UNISHADE_DEPTH_MOTION is %s, so depth follows how far the whole picture moved since its estimate, for testing.", mode);
        }
        else if (value == "local")
        {
            motion = blocks = true;
            Log(UNISHADE_LOG_INFO, "UNISHADE_DEPTH_MOTION is local, so depth follows how far each part of the picture moved since its estimate, "
                                   "for testing.");
        }
        else
            Log(UNISHADE_LOG_WARNING, "UNISHADE_DEPTH_MOTION is %s, which is none of 1, global and local, so depth does not follow motion.", mode);
    }
    if (char search[8] = ""; motion && GetEnvironmentVariableA("UNISHADE_DEPTH_SEARCH", search, sizeof(search)) > 0 && std::string_view(search) == "full")
    {
        fullSearch = true;
        Log(UNISHADE_LOG_INFO, "UNISHADE_DEPTH_SEARCH is full, so motion is found by trying every shift at the luminance's size, for testing.");
    }
    // Experimental: the next estimate waits behind the one in flight on Unishade's card, as QueueNext says.
    if (char mode[2] = ""; GetEnvironmentVariableA("UNISHADE_DEPTH_PIPELINE", mode, sizeof(mode)) == 1 && (mode[0] == '1' || mode[0] == '2'))
    {
        pipeline = mode[0] - '0';
        Log(UNISHADE_LOG_INFO, "UNISHADE_DEPTH_PIPELINE is %d, so the next estimate is handed over %s, for testing.", pipeline,
            pipeline == 1 ? "just before the one in flight is expected to be done" : "as soon as the one in flight is on the graphics card");
    }

    // For depth_check, which runs the paths a failing card takes on cards that work, as depth_fault.h says.
    char plan[256] = "";
    const DWORD length = GetEnvironmentVariableA("UNISHADE_DEPTH_FAULT", plan, sizeof(plan));
    if (length > 0 && length < sizeof(plan))
    {
        if (ParseFaults(plan, faults))
            Log(UNISHADE_LOG_WARNING, "UNISHADE_DEPTH_FAULT is set, so Depth acts out the failure %s, for testing.", plan);
        else
            Log(UNISHADE_LOG_WARNING, "UNISHADE_DEPTH_FAULT holds %s, which is no failure Depth can act out, so it is ignored.", plan);
    }

    request = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    otherEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!request || !otherEvent)
        throw std::runtime_error("Windows could not make the events the add-on waits with.");
    worker = std::thread(&Depth::Worker, this);
    Log(UNISHADE_LOG_INFO, "Started with %ls%ls.", directory.c_str(), kModelFile);
}

// Waits for the worker, which finishes with the graphics cards before it returns. A worker stuck inside a graphics driver
// holds this up too: there is no safe way to leave a thread that is inside one.
Depth::~Depth()
{
    if (worker.joinable())
    {
        stopping = true;
        cancel = true;
        SetEvent(request);
        worker.join();
    }
    CollectFrameTimers(true);
    CollectChecks(true);
    LogFigures();
    if (debug)
    {
        DrainDebug(device.get());
        DebugPoint("Depth stopped");
        Log(debugErrors ? UNISHADE_LOG_ERROR : UNISHADE_LOG_INFO, "Direct3D's debug layers found %u errors and %u warnings.", debugErrors.load(),
            debugWarnings.load());
    }
    ReleaseD3D12();
    for (HANDLE handle : { slots[0].inputHandle, slots[0].outputHandle, slots[1].inputHandle, slots[1].outputHandle, request, otherEvent })
        if (handle)
            CloseHandle(handle);
}

// Lists the graphics cards and what each is. A card can run the model when Direct3D 12 can make a device on it; the
// device made here only asks whether the card shares memory with the processor, as one built into it does, and goes
// again at once. Whether DirectML and sharing across cards work there shows only when the model is built on it, and a
// card that lacks them is not tried again. ChooseOther then picks the card the model moves to.
void Depth::ListAdapters(IDXGIFactory4* factory, const LUID& unishade)
{
    for (UINT i = 0;; ++i)
    {
        winrt::com_ptr<IDXGIAdapter1> candidate;
        if (factory->EnumAdapters1(i, candidate.put()) == DXGI_ERROR_NOT_FOUND)
            break;
        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(candidate->GetDesc1(&desc)))
            continue;
        Adapter listed;
        listed.name = Narrow(desc.Description);
        listed.vendorId = desc.VendorId;
        listed.deviceId = desc.DeviceId;
        listed.subsystemId = desc.SubSysId;
        listed.dedicatedMemory = desc.DedicatedVideoMemory;
        listed.sharedMemory = desc.SharedSystemMemory;
        listed.unishade = desc.AdapterLuid.LowPart == unishade.LowPart && desc.AdapterLuid.HighPart == unishade.HighPart;
        listed.software = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
        bool coherent = false;
        if (winrt::com_ptr<ID3D12Device> probe;
            !listed.software && SUCCEEDED(D3D12CreateDevice(candidate.get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(probe.put()))))
        {
            listed.usable = true;
            D3D12_FEATURE_DATA_ARCHITECTURE1 architecture{};
            if (SUCCEEDED(probe->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &architecture, sizeof(architecture))))
            {
                listed.integrated = architecture.UMA;
                coherent = architecture.CacheCoherentUMA;
            }
        }
        Log(UNISHADE_LOG_INFO, "Graphics card: %s, %s, LUID %08lX:%08lX, %llu MB of its own and %llu MB shared%s%s%s%s.", listed.name.c_str(),
            AdapterId(listed).c_str(), static_cast<unsigned long>(desc.AdapterLuid.HighPart), desc.AdapterLuid.LowPart,
            static_cast<unsigned long long>(listed.dedicatedMemory >> 20), static_cast<unsigned long long>(listed.sharedMemory >> 20),
            listed.unishade ? ", Unishade draws with it" : "", listed.software ? ", software" : "", !listed.usable && !listed.software ? ", no Direct3D 12" : "",
            !listed.usable    ? ""
            : coherent        ? ", built into the processor, with memory coherent with it"
            : listed.integrated ? ", built into the processor"
                              : ", dedicated");
        adapters.push_back(listed);
        adapterObjects.push_back(candidate);
    }
    const int other = PickOther(adapters, OtherKind::Automatic, "", otherUnavailable);
    // For depth_check on a computer with one graphics card: the same card stands in for the other one. Direct3D 12 makes
    // one device per card, so this runs every copy, fence and heap of the path between two cards, though not its speed,
    // and it cannot show what a second card's own driver does.
    // For depth_check too: UNISHADE_DEPTH_OTHER=software takes the processor's Direct3D 12 adapter, WARP, for the other
    // card. It is a device apart from Unishade's card's, so removing one leaves the other working, as with two cards, and
    // it shares memory and fences with a graphics card. It only tests that path and its failures: it takes seconds for
    // an estimate, and DirectML's model on it returns zeros, so its depth stays at the far plane.
    char software[9] = "";
    if (GetEnvironmentVariableA("UNISHADE_DEPTH_OTHER", software, sizeof(software)) == 8 && std::strcmp(software, "software") == 0)
        for (size_t i = 0; i < adapters.size(); ++i)
            if (adapters[i].software && SUCCEEDED(D3D12CreateDevice(adapterObjects[i].get(), D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), nullptr)))
            {
                otherAdapter = adapterObjects[i];
                otherName = adapters[i].name + " (software, for testing)";
                otherUnavailable.clear();
                testedOther = true;
                knownZeros = true;
                Log(UNISHADE_LOG_INFO, "UNISHADE_DEPTH_OTHER is software, so the model's other card is %s.", adapters[i].name.c_str());
                return;
            }
    char same[2] = "";
    if (other < 0 && GetEnvironmentVariableA("UNISHADE_DEPTH_SAME_CARD", same, sizeof(same)) == 1 && same[0] == '1')
    {
        otherAdapter = adapter;
        otherName = "Unishade's graphics card as the other one";
        otherUnavailable.clear();
        testedOther = true;
        Log(UNISHADE_LOG_INFO, "UNISHADE_DEPTH_SAME_CARD is set, so the model's other card is Unishade's, as a simulation.");
    }
}

// The file the faster export of the model is kept in for each card, in Unishade's data folder, so it is timed once per
// card and driver rather than each time Unishade starts.
std::wstring PrecisionFile(const UnishadeHost& host)
{
    return Wide(host.dataFolder ? host.dataFolder : "") + L"Depth model precision.txt";
}

// A card's identity, as AdapterId has it, with its driver's version, since a new driver can change which export is
// faster. Empty for a card drawn by the processor, such as WARP, which only tests use and which takes seconds a run.
// It leaves out the LUID, which changes each time Windows starts, so two cards of one model share their choice.
std::string CardKey(IDXGIAdapter1* card)
{
    DXGI_ADAPTER_DESC1 desc{};
    if (!card || FAILED(card->GetDesc1(&desc)) || (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE))
        return {};
    LARGE_INTEGER version{};
    const bool known = SUCCEEDED(card->CheckInterfaceSupport(__uuidof(IDXGIDevice), &version));
    char key[96];
    std::snprintf(key, sizeof(key), "%04X:%04X:%08X %u.%u.%u.%u", desc.VendorId, desc.DeviceId, desc.SubSysId,
                  known ? HIWORD(version.HighPart) : 0, known ? LOWORD(version.HighPart) : 0, known ? HIWORD(version.LowPart) : 0,
                  known ? LOWORD(version.LowPart) : 0);
    return key;
}

std::unique_ptr<DepthModel> Depth::LoadExport(Engine& made, Precision precision)
{
    auto model = std::make_unique<DepthModel>();
    model->Load(directory, precision == Precision::Full ? kFullModelFile : kModelFile, width, height, made.device.get());
    model->Queue()->SetName(made.other ? L"Depth: the model's queue on the other card" : L"Depth: the model's queue on Unishade's card");
    return model;
}

// How much of a card's memory this process uses, in megabytes: its own and the memory it shares with the processor.
// Negative when the card does not say.
double MemoryInUse(IDXGIAdapter1* card)
{
    winrt::com_ptr<IDXGIAdapter3> memory;
    if (card)
        card->QueryInterface(IID_PPV_ARGS(memory.put()));
    DXGI_QUERY_VIDEO_MEMORY_INFO local{}, shared{};
    if (!memory || FAILED(memory->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local)) ||
        FAILED(memory->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &shared)))
        return -1;
    return static_cast<double>(local.CurrentUsage + shared.CurrentUsage) / (1024 * 1024);
}

// A hash of the files that run the model: each one's size and its first and last 64 KiB, so a new export, ONNX Runtime
// or DirectML is timed again. Reading only the ends keeps it quick, and Unishade checked every file whole when it
// downloaded it.
std::string Depth::FilesSignature()
{
    if (!filesSignature.empty())
        return filesSignature;
    uint64_t hash = Fnv1a("");
    std::string bytes(65536, '\0');
    for (const wchar_t* name : { kModelFile, kFullModelFile, L"onnxruntime.dll", L"DirectML.dll" })
    {
        FILE* file = nullptr;
        if (_wfopen_s(&file, (directory + name).c_str(), L"rb") != 0 || !file)
        {
            hash = Fnv1a("missing", hash);
            continue;
        }
        _fseeki64(file, 0, SEEK_END);
        const long long length = _ftelli64(file);
        hash = Fnv1a(std::string_view(reinterpret_cast<const char*>(&length), sizeof(length)), hash);
        for (const long long at : { 0LL, std::max(0LL, length - static_cast<long long>(bytes.size())) })
        {
            _fseeki64(file, at, SEEK_SET);
            hash = Fnv1a(std::string_view(bytes.data(), std::fread(bytes.data(), 1, bytes.size(), file)), hash);
        }
        std::fclose(file);
    }
    char text[17];
    std::snprintf(text, sizeof(text), "%016llX", static_cast<unsigned long long>(hash));
    return filesSignature = text;
}

// How long the model takes on its card, in milliseconds: the middle of five runs, after two that let DirectML settle,
// each from handing it over to its queue's fence. Its input is a gradient of colors rather than one color, and usable
// says whether the last run's output is depth that can be used: every value a number and some above 0. The buffers are
// only for this; the run path binds its own. Negative when the card never finished, which leaves the buffers to the
// system rather than freeing them under it.
double Depth::TimeModel(DepthModel& model, Engine& made, bool& usable)
{
    usable = false;
    ID3D12Device* timedDevice = made.device.get();
    const UINT64 pixels = static_cast<UINT64>(width) * height;
    const UINT64 inputBytes = 3 * pixels * (model.HalfInput() ? 2 : 4);
    const UINT64 outputBytes = pixels * (model.HalfOutput() ? 2 : 4);
    winrt::com_ptr<ID3D12Resource> timedInput = CreateD3D12Buffer(timedDevice, inputBytes);
    winrt::com_ptr<ID3D12Resource> timedOutput = CreateD3D12Buffer(timedDevice, outputBytes);
    const D3D12_HEAP_PROPERTIES uploadHeap{ D3D12_HEAP_TYPE_UPLOAD };
    const D3D12_HEAP_PROPERTIES readbackHeap{ D3D12_HEAP_TYPE_READBACK };
    const D3D12_RESOURCE_DESC uploadDesc = BufferDesc(inputBytes, D3D12_RESOURCE_FLAG_NONE);
    const D3D12_RESOURCE_DESC readbackDesc = BufferDesc(outputBytes, D3D12_RESOURCE_FLAG_NONE);
    winrt::com_ptr<ID3D12Resource> upload, readback;
    winrt::check_hresult(timedDevice->CreateCommittedResource(&uploadHeap, D3D12_HEAP_FLAG_NONE, &uploadDesc, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                         IID_PPV_ARGS(upload.put())));
    winrt::check_hresult(timedDevice->CreateCommittedResource(&readbackHeap, D3D12_HEAP_FLAG_NONE, &readbackDesc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                         IID_PPV_ARGS(readback.put())));
    // Planar red, green and blue, normalized as the model expects: brightness rising to the right and down, with the
    // colors apart, so the model sees something like a scene.
    void* mapped = nullptr;
    winrt::check_hresult(upload->Map(0, nullptr, &mapped));
    const float mean[3] = { 0.485f, 0.456f, 0.406f };
    const float deviation[3] = { 0.229f, 0.224f, 0.225f };
    for (UINT64 channel = 0; channel < 3; ++channel)
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
            {
                const float ramp = channel == 0 ? static_cast<float>(x) / width : channel == 1 ? static_cast<float>(y) / height : 0.5f * (x + y) / (width + height);
                const float value = (ramp - mean[channel]) / deviation[channel];
                const UINT64 at = channel * pixels + static_cast<UINT64>(y) * width + x;
                if (model.HalfInput())
                    static_cast<DirectX::PackedVector::HALF*>(mapped)[at] = DirectX::PackedVector::XMConvertFloatToHalf(value);
                else
                    static_cast<float*>(mapped)[at] = value;
            }
    upload->Unmap(0, nullptr);

    winrt::com_ptr<ID3D12CommandAllocator> timedAllocator;
    winrt::com_ptr<ID3D12GraphicsCommandList> timedList;
    CreateLists(timedDevice, D3D12_COMMAND_LIST_TYPE_DIRECT, timedAllocator, timedList, L"Depth: timing the model");
    winrt::com_ptr<ID3D12Fence> finished;
    winrt::check_hresult(timedDevice->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(finished.put())));
    ID3D12CommandQueue* queue = model.Queue();
    winrt::check_hresult(timedList->Reset(timedAllocator.get(), nullptr));
    timedList->CopyBufferRegion(timedInput.get(), 0, upload.get(), 0, inputBytes);
    Execute(queue, timedList.get());
    model.Bind(timedInput.get(), timedOutput.get());

    const auto abandon = [&] {
        static_cast<void>(timedInput.detach());
        static_cast<void>(timedOutput.detach());
        static_cast<void>(upload.detach());
        static_cast<void>(readback.detach());
        static_cast<void>(timedList.detach());
        static_cast<void>(timedAllocator.detach());
        return -1.0;
    };
    std::vector<double> times;
    for (uint64_t run = 1; run <= 7; ++run)
    {
        const double started = Seconds();
        model.Run();
        winrt::check_hresult(queue->Signal(finished.get(), run));
        if (!WaitFor(finished.get(), run, 10000))
            return abandon();
        // A removed device's fence reads as reached, which would time nothing.
        if (made.Removed())
            throw std::runtime_error("The graphics card stopped working while the model was timed.");
        if (run > 2)
            times.push_back((Seconds() - started) * 1000);
    }

    // The allocator's list finished before the first run, so it can record again.
    winrt::check_hresult(timedAllocator->Reset());
    winrt::check_hresult(timedList->Reset(timedAllocator.get(), nullptr));
    timedList->CopyBufferRegion(readback.get(), 0, timedOutput.get(), 0, outputBytes);
    Execute(queue, timedList.get());
    winrt::check_hresult(queue->Signal(finished.get(), 8));
    if (!WaitFor(finished.get(), 8, 10000))
        return abandon();
    if (made.Removed())
        throw std::runtime_error("The graphics card stopped working while the model was timed.");
    const D3D12_RANGE range{ 0, static_cast<SIZE_T>(outputBytes) };
    winrt::check_hresult(readback->Map(0, &range, &mapped));
    bool finite = true;
    float peak = 0;
    for (UINT64 at = 0; at < pixels; ++at)
    {
        const float value = model.HalfOutput() ? DirectX::PackedVector::XMConvertHalfToFloat(static_cast<const DirectX::PackedVector::HALF*>(mapped)[at])
                                               : static_cast<const float*>(mapped)[at];
        finite = finite && std::isfinite(value);
        peak = std::max(peak, value);
    }
    const D3D12_RANGE written{ 0, 0 };
    readback->Unmap(0, &written);
    usable = finite && peak > 0;
    return MedianOf(times);
}

// Builds one export and times it, keeping it in kept with memoryMb how much more of the card's memory the process used
// with it built and run. A failure of the export, such as a file that does not load, only makes it unusable, and kept
// empty. A card that stopped working or never finished fails the build, as it would for any model.
PrecisionTrial Depth::TryExport(Engine& made, IDXGIAdapter1* card, Precision precision, std::unique_ptr<DepthModel>& kept, double& memoryMb)
{
    const char* name = precision == Precision::Full ? "full-precision" : "half-precision";
    PrecisionTrial trial;
    const double before = MemoryInUse(card);
    std::string problem;
    try
    {
        kept = LoadExport(made, precision);
        trial.ms = TimeModel(*kept, made, trial.usable);
    }
    catch (const std::exception& e)
    {
        problem = e.what();
    }
    catch (const winrt::hresult_error& e)
    {
        problem = winrt::to_string(e.message()) + " (" + Hex(e.code()) + ")";
    }
    if (!problem.empty())
    {
        if (made.Removed())
            throw std::runtime_error(problem);
        Log(UNISHADE_LOG_WARNING, "The model with %s weights could not be timed, so it is not used: %s", name, problem.c_str());
        kept.reset();
        return {};
    }
    if (trial.ms < 0)
    {
        // Whatever the card still runs keeps the model, which Retire holds until the card is done.
        made.model = std::move(kept);
        throw std::runtime_error("The graphics card did not finish timing the model.");
    }
    const double after = MemoryInUse(card);
    memoryMb = before >= 0 && after >= 0 ? after - before : -1;
    if (!trial.usable)
        Log(UNISHADE_LOG_WARNING, "The model with %s weights returned depth that cannot be used, so it is not used.", name);
    return trial;
}

// Builds the model with the export Model precision asks for. Automatic takes the export that ran faster on this card
// before, with the same driver, size and files; otherwise it times both, one after the other so only one is in the
// card's memory at a time, and remembers the faster. UNISHADE_DEPTH_PRECISION, half or full, sets the export for tests.
std::unique_ptr<DepthModel> Depth::LoadModel(Engine& made, IDXGIAdapter1* card)
{
    made.precisionSetting = wantedPrecision;
    precisionTimed = false;
    const bool hasFull = GetFileAttributesW((directory + kFullModelFile).c_str()) != INVALID_FILE_ATTRIBUTES;
    const auto use = [&](Precision precision) {
        modelPrecision = static_cast<int>(precision);
        return LoadExport(made, precision);
    };
    char forced[5] = "";
    const DWORD forcedLength = GetEnvironmentVariableA("UNISHADE_DEPTH_PRECISION", forced, sizeof(forced));
    if (forcedLength == 4 && (std::strcmp(forced, "half") == 0 || std::strcmp(forced, "full") == 0))
    {
        Log(UNISHADE_LOG_INFO, "UNISHADE_DEPTH_PRECISION is %s, so the model runs at that precision, for testing.", forced);
        return use(std::strcmp(forced, "full") == 0 ? Precision::Full : Precision::Half);
    }
    const auto setting = static_cast<PrecisionSetting>(made.precisionSetting);
    if (setting == PrecisionSetting::Half)
        return use(Precision::Half);
    if (setting == PrecisionSetting::Full)
    {
        if (hasFull)
            return use(Precision::Full);
        Log(UNISHADE_LOG_WARNING, "Model precision is Full, but the model with full-precision weights is not in Depth's folder, so it runs with "
                                  "half-precision ones. Installing Depth again downloads it.");
        return use(Precision::Half);
    }
    const std::string identity = CardKey(card);
    if (identity.empty() || !hasFull)
        return use(Precision::Half);
    const std::string key = identity + " " + std::to_string(width) + "x" + std::to_string(height) + " " + FilesSignature();
    if (!precisionChoicesRead)
    {
        precisionChoicesRead = true;
        if (FILE* file = nullptr; _wfopen_s(&file, PrecisionFile(host).c_str(), L"rb") == 0 && file)
        {
            std::string text;
            char chunk[512];
            for (size_t read; (read = std::fread(chunk, 1, sizeof(chunk), file)) > 0 && text.size() < 65536;)
                text.append(chunk, read);
            std::fclose(file);
            precisionChoices = ParsePrecisionChoices(text);
        }
    }
    if (const PrecisionChoice* known = FindPrecisionChoice(precisionChoices, key))
    {
        precisionTimed = true;
        return use(known->precision);
    }

    const double started = Seconds();
    std::unique_ptr<DepthModel> half, full;
    double halfMb = -1, fullMb = -1;
    const PrecisionTrial halfTrial = TryExport(made, card, Precision::Half, half, halfMb);
    half.reset();
    const PrecisionTrial fullTrial = TryExport(made, card, Precision::Full, full, fullMb);
    const Precision faster = PickPrecision(halfTrial, fullTrial);
    // A card on which neither works is timed again next time, as it may have been a passing failure.
    if (halfTrial.usable || fullTrial.usable)
    {
        RememberPrecision(precisionChoices, key, faster);
        if (FILE* file = nullptr; _wfopen_s(&file, PrecisionFile(host).c_str(), L"wb") == 0 && file)
        {
            const std::string text = FormatPrecisionChoices(precisionChoices);
            std::fwrite(text.data(), 1, text.size(), file);
            std::fclose(file);
        }
    }
    Log(UNISHADE_LOG_INFO, "On %s at %dx%d, the model took %.1f ms and %.0f MB more of the card's memory with half-precision weights%s, and %.1f ms "
                           "and %.0f MB with full-precision ones%s, so it runs with %s ones, which Depth remembers for this card, driver, size and "
                           "files. Timing both took %.0f ms.",
        made.other ? otherName.c_str() : "Unishade's graphics card", width, height, halfTrial.ms, halfMb, halfTrial.usable ? "" : ", which did not work",
        fullTrial.ms, fullMb, fullTrial.usable ? "" : ", which did not work", faster == Precision::Full ? "full-precision" : "half-precision",
        (Seconds() - started) * 1000);
    modelPrecision = static_cast<int>(faster);
    precisionTimed = true;
    if (faster == Precision::Full && full)
        return full;
    full.reset();
    return LoadExport(made, Precision::Half);
}

// The file a card picked under Depth's settings is kept in, in Unishade's data folder: Unishade keeps only the settings
// add-ons list, and a card can only be picked from the cards this computer has.
std::wstring Depth::PickedFile() const
{
    return Wide(host.dataFolder ? host.dataFolder : "") + L"Depth graphics card.txt";
}

// Picks the card the model moves to, as the Other graphics card setting says. Only between runs: an engine on another
// card than the one picked goes the next time the worker is asked for the model. A new card starts with no failures
// and no measurements, since the old card's said nothing about it.
void Depth::ChooseOther(OtherKind kind)
{
    // The worker reads the other card and its name while it is busy, so a new pick waits for a later frame.
    if (testedOther || busy || (kind == otherKind && pickedChanged == false && chosen))
        return;
    const bool first = !chosen;
    otherKind = kind;
    pickedChanged = false;
    chosen = true;
    std::string reason;
    const int index = PickOther(adapters, kind, picked, reason);
    winrt::com_ptr<IDXGIAdapter1> next = index >= 0 ? adapterObjects[index] : nullptr;
    const bool changed = next != otherAdapter;
    // The log says what was picked the first time and whenever that changes, which is what reports of problems need.
    if (!first && !changed && reason == otherUnavailable)
        return;
    otherUnavailable = reason;
    if (index >= 0)
        Log(UNISHADE_LOG_INFO, "The other graphics card is %s.", adapters[index].name.c_str());
    else
        Log(UNISHADE_LOG_INFO, "There is no other graphics card for the model: %s", reason.c_str());
    if (!changed)
        return;
    otherAdapter = next;
    otherName = index >= 0 ? adapters[index].name : std::string();
    placement = Placement();
    if (requestOther)
    {
        modelWidth = modelHeight = 0;
        lastInput.reset();
    }
}

double Depth::Seconds() const
{
    return std::chrono::duration<double>(Clock::now() - startedAt).count();
}

const char* Depth::ModelCard() const
{
    return runsOnOther ? otherName.c_str() : "Unishade's graphics card";
}

// Makes the device the model runs on, the fence shared with the Direct3D 11 device, and what copies the model's input
// and output. Runs on the worker thread.
void Depth::CreateD3D12()
{
    if (FAILED(D3D12CreateDevice(adapter.get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(d3d12.put()))))
        throw std::runtime_error("DirectX 12 is unavailable on this graphics card.");
    winrt::check_hresult(d3d12->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(d3d12Fence.put())));
    winrt::check_hresult(d3d12->CreateSharedHandle(d3d12Fence.get(), nullptr, GENERIC_ALL, nullptr, &fenceHandle));
    winrt::check_hresult(d3d12->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(d3d12OutFence.put())));
    winrt::check_hresult(d3d12->CreateSharedHandle(d3d12OutFence.get(), nullptr, GENERIC_ALL, nullptr, &outFenceHandle));
    d3d12Fence->SetName(L"Depth: inputs made");
    d3d12OutFence->SetName(L"Depth: outputs made");
    CreateLists(d3d12.get(), D3D12_COMMAND_LIST_TYPE_DIRECT, allocators[0], lists[0], L"Depth: copies for the model on Unishade's card, first slot");
    CreateLists(d3d12.get(), D3D12_COMMAND_LIST_TYPE_DIRECT, allocators[1], lists[1], L"Depth: copies for the model on Unishade's card, second slot");
    outputQueued = 0;
}

// Releases what CreateD3D12 and CreateBridge made. The engines go first, by Retire. A copy queue that is still busy on
// a card that is not removed keeps what it uses, since releasing it under the queue would let the card write freed
// memory.
void Depth::ReleaseD3D12()
{
    if (bridgeFence && !WaitFor(bridgeFence.get(), bridgeValue, 1000) && !D3D12Removed())
    {
        Log(UNISHADE_LOG_WARNING, "Unishade's graphics card did not finish copying for the model, so what it copies with is left to the system.");
        static_cast<void>(bridgeQueue.detach());
        static_cast<void>(bridgeAllocator.detach());
        static_cast<void>(bridgeList.detach());
        static_cast<void>(bridgeFence.detach());
        // The queue may still write its timestamps.
        static_cast<void>(bridgeTimerHeap.detach());
        static_cast<void>(bridgeTimerReadback.detach());
    }
    bridgeList = nullptr;
    bridgeAllocator = nullptr;
    bridgeQueue = nullptr;
    bridgeFence = nullptr;
    bridgeValue = 0;
    bridgeTimerHeap = nullptr;
    bridgeTimerReadback = nullptr;
    bridgeTimerFrequency = 0;
    lists = {};
    allocators = {};
    d3d12Fence = nullptr;
    d3d12OutFence = nullptr;
    for (HANDLE* handle : { &fenceHandle, &outFenceHandle })
        if (*handle)
            CloseHandle(std::exchange(*handle, nullptr));
    d3d12 = nullptr;
}

// True once a GPU reset or driver update removed the model's device. Call from the worker, or from the main thread
// while the worker is idle.
bool Depth::D3D12Removed() const
{
    return d3d12 && FAILED(d3d12->GetDeviceRemovedReason());
}

D3D12_RESOURCE_DESC BufferDesc(UINT64 bytes, D3D12_RESOURCE_FLAGS flags)
{
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc = { 1, 0 };
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    desc.Flags = flags;
    return desc;
}

winrt::com_ptr<ID3D12Resource> CreateD3D12Buffer(ID3D12Device* device, UINT64 bytes)
{
    const D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };
    const D3D12_RESOURCE_DESC desc = BufferDesc(bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    winrt::com_ptr<ID3D12Resource> buffer;
    winrt::check_hresult(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(buffer.put())));
    return buffer;
}

void CreateLists(ID3D12Device* device, D3D12_COMMAND_LIST_TYPE type, winrt::com_ptr<ID3D12CommandAllocator>& allocator,
                 winrt::com_ptr<ID3D12GraphicsCommandList>& list, const wchar_t* name)
{
    winrt::check_hresult(device->CreateCommandAllocator(type, IID_PPV_ARGS(allocator.put())));
    winrt::check_hresult(device->CreateCommandList(0, type, allocator.get(), nullptr, IID_PPV_ARGS(list.put())));
    winrt::check_hresult(list->Close());
    // Names only show in the debug layer's messages and in tools such as PIX, which say which list a problem is in.
    list->SetName(name);
    allocator->SetName(name);
}

void Execute(ID3D12CommandQueue* queue, ID3D12GraphicsCommandList* list)
{
    winrt::check_hresult(list->Close());
    ID3D12CommandList* lists[] = { list };
    queue->ExecuteCommandLists(1, lists);
}

// Records a copy of the values of a shared texture into a buffer, packed, or back.
void RecordCopy(ID3D12GraphicsCommandList* list, ID3D12Resource* texture, ID3D12Resource* buffer, bool toBuffer)
{
    const D3D12_RESOURCE_DESC desc = texture->GetDesc();
    D3D12_TEXTURE_COPY_LOCATION textureLocation{ texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
    textureLocation.SubresourceIndex = 0;
    D3D12_TEXTURE_COPY_LOCATION bufferLocation{ buffer, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
    bufferLocation.PlacedFootprint = { 0, { desc.Format, static_cast<UINT>(desc.Width), desc.Height, 1, kRowBytes } };
    if (toBuffer)
        list->CopyTextureRegion(&bufferLocation, 0, 0, 0, &textureLocation, nullptr);
    else
    {
        list->CopyTextureRegion(&textureLocation, 0, 0, 0, &bufferLocation, nullptr);
        // Direct3D 11 reads it next, which needs it back in the common state. Read-only states return there on their own.
        D3D12_RESOURCE_BARRIER barrier{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
        barrier.Transition = { texture, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON };
        list->ResourceBarrier(1, &barrier);
    }
}

// Shares a fence made on one device with another, for the other card. Throws Incompatible where they cannot share it.
winrt::com_ptr<ID3D12Fence> ShareFence(ID3D12Device* from, ID3D12Fence* fence, ID3D12Device* to, const std::string& failure)
{
    HANDLE handle = nullptr;
    if (FAILED(from->CreateSharedHandle(fence, nullptr, GENERIC_ALL, nullptr, &handle)))
        throw Incompatible(failure);
    winrt::com_ptr<ID3D12Fence> opened;
    const HRESULT result = to->OpenSharedHandle(handle, IID_PPV_ARGS(opened.put()));
    CloseHandle(handle);
    if (FAILED(result))
        throw Incompatible(failure + " (" + Hex(result) + ")");
    return opened;
}

// Unishade's copy queue for the other card, made with the first engine there and kept with the Direct3D 12 device.
void Depth::CreateBridge()
{
    const D3D12_COMMAND_QUEUE_DESC copy{ D3D12_COMMAND_LIST_TYPE_COPY };
    winrt::check_hresult(d3d12->CreateCommandQueue(&copy, IID_PPV_ARGS(bridgeQueue.put())));
    bridgeQueue->SetName(L"Depth: Unishade's copy queue for the other card");
    CreateLists(d3d12.get(), D3D12_COMMAND_LIST_TYPE_COPY, bridgeAllocator, bridgeList, L"Depth: copies between the cards");
    winrt::check_hresult(d3d12->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(bridgeFence.put())));
    bridgeValue = 0;
    CreateBridgeTimer();
}

// Timestamps on the copy queue, which only some cards take. Timing is only for the log and the controls, so copies run
// without it.
void Depth::CreateBridgeTimer()
{
    bridgeTimerHeap = nullptr;
    bridgeTimerReadback = nullptr;
    bridgeTimerFrequency = 0;
    D3D12_FEATURE_DATA_D3D12_OPTIONS3 options{};
    if (!timing || FAILED(d3d12->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, &options, sizeof(options))) || !options.CopyQueueTimestampQueriesSupported)
        return;
    D3D12_QUERY_HEAP_DESC queries{};
    queries.Type = D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP;
    // Four for each slot, as the run of one slot may still be on the card while the next is recorded.
    queries.Count = 8;
    const D3D12_HEAP_PROPERTIES readback{ D3D12_HEAP_TYPE_READBACK };
    const D3D12_RESOURCE_DESC desc = BufferDesc(8 * sizeof(UINT64), D3D12_RESOURCE_FLAG_NONE);
    if (FAILED(bridgeQueue->GetTimestampFrequency(&bridgeTimerFrequency)) ||
        FAILED(d3d12->CreateQueryHeap(&queries, IID_PPV_ARGS(bridgeTimerHeap.put()))) ||
        FAILED(d3d12->CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                              IID_PPV_ARGS(bridgeTimerReadback.put()))))
    {
        bridgeTimerHeap = nullptr;
        bridgeTimerReadback = nullptr;
        bridgeTimerFrequency = 0;
        return;
    }
    bridgeTimerHeap->SetName(L"Depth: timer of the copies between the cards");
    bridgeTimerReadback->SetName(L"Depth: times of the copies between the cards");
}

// Readies the copy queue's list for new commands. Its allocator can only be reset once the queue finished what it was
// given, which takes a copy's time; a queue that does not finish in a second is a card in trouble.
void Depth::PrepareBridge()
{
    if (!WaitFor(bridgeFence.get(), bridgeValue, 1000))
        throw std::runtime_error("Unishade's graphics card did not finish copying for the model.");
    winrt::check_hresult(bridgeAllocator->Reset());
    winrt::check_hresult(bridgeList->Reset(bridgeAllocator.get(), nullptr));
}

// Makes the other card's device and what links it to Unishade's: a fence in each direction, each made on the card that
// signals it. Runs on the worker thread.
std::unique_ptr<Engine> Depth::CreateOtherEngine()
{
    if (!otherAdapter)
        throw Incompatible("There is no other graphics card.");
    auto made = std::make_unique<Engine>();
    made->other = true;
    made->adapter = otherAdapter.get();
    Act(Fault::OtherDevice, loads, "DirectX 12 is unavailable on the other graphics card.");
    if (FAILED(D3D12CreateDevice(otherAdapter.get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(made->device.put()))))
        throw Incompatible("DirectX 12 is unavailable on " + otherName + ".");
    CreateLists(made->device.get(), D3D12_COMMAND_LIST_TYPE_DIRECT, made->allocator, made->list, L"Depth: copies for the model on the other card");
    if (!bridgeQueue)
        CreateBridge();
    if (Plans(faults, Fault::OtherLate) || Plans(faults, Fault::OtherHang))
        winrt::check_hresult(made->device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(made->gate.put())));
    Act(Fault::OtherFence, loads, "Unishade's graphics card cannot share a fence with another one.");
    constexpr D3D12_FENCE_FLAGS shared = D3D12_FENCE_FLAG_SHARED | D3D12_FENCE_FLAG_SHARED_CROSS_ADAPTER;
    if (FAILED(d3d12->CreateFence(0, shared, IID_PPV_ARGS(made->toOther.put()))))
        throw Incompatible("Unishade's graphics card cannot share a fence with another one.");
    made->toOtherThere = ShareFence(d3d12.get(), made->toOther.get(), made->device.get(), otherName + " cannot open a fence of Unishade's graphics card");
    if (FAILED(made->device->CreateFence(0, shared, IID_PPV_ARGS(made->fromOther.put()))))
        throw Incompatible(otherName + " cannot share a fence with another graphics card.");
    made->fromOtherHere = ShareFence(made->device.get(), made->fromOther.get(), d3d12.get(), "Unishade's graphics card cannot open a fence of " + otherName);
    return made;
}

// The buffers the model's input and output cross in, one heap on Unishade's card that the other card opens. Buffers
// rather than textures, since every Direct3D 12 card shares buffers across adapters and only some share textures. The
// heap's size and the buffers' places come from both devices, which can align them differently.
void Depth::CreateCrossBuffers(Engine& made, UINT64 inputSize, UINT64 outputSize)
{
    made.crossInput = made.crossOutput = made.thereInput = made.thereOutput = nullptr;
    made.heap = made.heapThere = nullptr;
    const D3D12_RESOURCE_DESC inputDesc = BufferDesc(inputSize, D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER);
    const D3D12_RESOURCE_DESC outputDesc = BufferDesc(outputSize, D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER);
    UINT64 align = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT, inputSpace = 0, outputSpace = 0;
    for (ID3D12Device* each : { d3d12.get(), made.device.get() })
    {
        const D3D12_RESOURCE_ALLOCATION_INFO in = each->GetResourceAllocationInfo(0, 1, &inputDesc);
        const D3D12_RESOURCE_ALLOCATION_INFO out = each->GetResourceAllocationInfo(0, 1, &outputDesc);
        if (in.SizeInBytes == UINT64_MAX || out.SizeInBytes == UINT64_MAX)
            throw Incompatible("A graphics card cannot place buffers shared across cards.");
        align = std::max({ align, in.Alignment, out.Alignment });
        inputSpace = std::max(inputSpace, in.SizeInBytes);
        outputSpace = std::max(outputSpace, out.SizeInBytes);
    }
    const UINT64 outputOffset = (inputSpace + align - 1) / align * align;
    D3D12_HEAP_DESC heap{};
    heap.SizeInBytes = outputOffset + (outputSpace + align - 1) / align * align;
    heap.Properties.Type = D3D12_HEAP_TYPE_DEFAULT;
    heap.Alignment = align;
    // D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS would fit, but drivers refuse it with E_INVALIDARG on a heap shared across
    // adapters, as an NVIDIA GTX 1660 SUPER did.
    heap.Flags = D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER;
    Act(Fault::OtherMemory, loads, "Unishade's graphics card cannot share memory with another one.");
    if (const HRESULT created = d3d12->CreateHeap(&heap, IID_PPV_ARGS(made.heap.put())); FAILED(created))
        throw Incompatible("Unishade's graphics card cannot share memory with another one (" + Hex(created) + ").");
    HANDLE handle = nullptr;
    winrt::check_hresult(d3d12->CreateSharedHandle(made.heap.get(), nullptr, GENERIC_ALL, nullptr, &handle));
    const HRESULT opened = made.device->OpenSharedHandle(handle, IID_PPV_ARGS(made.heapThere.put()));
    CloseHandle(handle);
    if (FAILED(opened))
        throw Incompatible(otherName + " cannot open memory shared by Unishade's graphics card (" + Hex(opened) + ").");
    winrt::check_hresult(d3d12->CreatePlacedResource(made.heap.get(), 0, &inputDesc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(made.crossInput.put())));
    winrt::check_hresult(
        d3d12->CreatePlacedResource(made.heap.get(), outputOffset, &outputDesc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(made.crossOutput.put())));
    winrt::check_hresult(
        made.device->CreatePlacedResource(made.heapThere.get(), 0, &inputDesc, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(made.thereInput.put())));
    winrt::check_hresult(made.device->CreatePlacedResource(made.heapThere.get(), outputOffset, &outputDesc, D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                           IID_PPV_ARGS(made.thereOutput.put())));
    made.crossInput->SetName(L"Depth: the input between the cards, on Unishade's card");
    made.crossOutput->SetName(L"Depth: the output between the cards, on Unishade's card");
    made.thereInput->SetName(L"Depth: the input between the cards, on the other card");
    made.thereOutput->SetName(L"Depth: the output between the cards, on the other card");
    made.inputBytes = inputSize;
    made.outputBytes = outputSize;
}

// Timestamps on the queue the model runs on, around copying its input in, the model and copying its output out.
void Depth::CreateTimer(Engine& made)
{
    if (!timing)
        return;
    D3D12_QUERY_HEAP_DESC queries{};
    queries.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    // Four for each slot, as the run of one slot may still be on the card while the next is recorded.
    queries.Count = 8;
    const D3D12_HEAP_PROPERTIES readback{ D3D12_HEAP_TYPE_READBACK };
    const D3D12_RESOURCE_DESC desc = BufferDesc(8 * sizeof(UINT64), D3D12_RESOURCE_FLAG_NONE);
    // Timing is only for the controls and the log, so depth runs without it.
    if (FAILED(made.model->Queue()->GetTimestampFrequency(&made.timerFrequency)) ||
        FAILED(made.device->CreateQueryHeap(&queries, IID_PPV_ARGS(made.timerHeap.put()))) ||
        FAILED(made.device->CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                    IID_PPV_ARGS(made.timerReadback.put()))))
    {
        made.timerHeap = nullptr;
        made.timerReadback = nullptr;
        made.timerFrequency = 0;
        return;
    }
    made.timerHeap->SetName(made.other ? L"Depth: model timer, other card" : L"Depth: model timer, Unishade's card");
    made.timerReadback->SetName(made.other ? L"Depth: model times, other card" : L"Depth: model times, Unishade's card");
}

// Reads four timestamps a queue resolved into a readback buffer, and the milliseconds between each and the next. A
// time that is not known, such as on a queue that wrapped its clock, is negative.
std::array<double, 3> ReadTimes(ID3D12Resource* readback, UINT64 frequency, size_t slot = 0, std::array<UINT64, 4>* raw = nullptr)
{
    std::array<double, 3> times{ -1, -1, -1 };
    void* data = nullptr;
    const D3D12_RANGE range{ slot * 4 * sizeof(UINT64), (slot + 1) * 4 * sizeof(UINT64) };
    if (!readback || !frequency || FAILED(readback->Map(0, &range, &data)))
        return times;
    std::array<UINT64, 4> ticks;
    std::memcpy(ticks.data(), static_cast<const UINT64*>(data) + slot * 4, sizeof(ticks));
    const D3D12_RANGE written{ 0, 0 };
    readback->Unmap(0, &written);
    for (size_t i = 0; i < times.size(); ++i)
        if (ticks[i + 1] >= ticks[i])
            times[i] = static_cast<double>(ticks[i + 1] - ticks[i]) * 1000.0 / static_cast<double>(frequency);
    if (raw)
        *raw = ticks;
    return times;
}

// Records the times of the run in a slot that just finished: of each stage on the model's queue, and of the copy queue's
// copies when the model ran on the other card. Each pair of timestamps is on one queue, so they share a clock. Call once
// the run finished, while the worker is not running the model on the other card.
void Depth::RecordRunTimes(size_t slot, double submitMs)
{
    if (!engine)
        return;
    std::array<UINT64, 4> ticks{};
    const std::array<double, 3> model = ReadTimes(engine->timerReadback.get(), engine->timerFrequency, slot, &ticks);
    // The queue says which processor time one of its timestamps was taken at, so the first and last can be put on the
    // clock Seconds() reads, which counts the same ticks. Converting through the time since now keeps the numbers small.
    UINT64 gpuNow = 0, cpuNow = 0;
    LARGE_INTEGER qpcFrequency{}, qpcNow{};
    if (model[0] >= 0 && model[2] >= 0 && SUCCEEDED(engine->model->Queue()->GetClockCalibration(&gpuNow, &cpuNow)) &&
        QueryPerformanceFrequency(&qpcFrequency) && QueryPerformanceCounter(&qpcNow))
    {
        const double now = Seconds();
        const auto at = [&](UINT64 tick) {
            const double sinceCalibration = (static_cast<double>(tick) - static_cast<double>(gpuNow)) / static_cast<double>(engine->timerFrequency);
            const double calibrationAgo = (static_cast<double>(qpcNow.QuadPart) - static_cast<double>(cpuNow)) / static_cast<double>(qpcFrequency.QuadPart);
            return now - calibrationAgo + sinceCalibration;
        };
        const double inputAt = at(ticks[0]), outputAt = at(ticks[3]);
        if (requestAt >= 0)
            Record(kInputStart, (inputAt - requestAt) * 1000);
        Record(kOutputSeen, (observedAt - outputAt) * 1000);
        if (lastOutputAt >= 0 && lastOutputSerial == engine->serial)
            Record(kModelIdle, (inputAt - lastOutputAt) * 1000);
        lastOutputAt = outputAt;
        lastOutputSerial = engine->serial;
    }
    Record(kCopyIn, model[0]);
    Record(kModel, model[1]);
    Record(kCopyOut, model[2]);
    if (model[1] >= 0)
        modelAverage = modelCount++ ? modelAverage + (model[1] - modelAverage) * Placement::kSmoothing : model[1];
    if (engine->other)
    {
        // The middle pair spans the other card's turn and the worker's wait, which are measured apart.
        const std::array<double, 3> bridge = ReadTimes(bridgeTimerReadback.get(), bridgeTimerFrequency);
        Record(kSend, bridge[0]);
        Record(kReturn, bridge[2]);
        Record(kAwait, awaitMs.load());
    }
    Record(kSubmit, submitMs - (engine->other ? awaitMs.load() : 0));
}

// Throws as the failure would, when UNISHADE_DEPTH_FAULT asks for it at this count of loads or runs. What the other card
// lacks counts as lasting, as the real failure would.
void Depth::Act(Fault fault, unsigned count, const char* what)
{
    if (!Strikes(faults, fault, count))
        return;
    const std::string text = std::string(what) + " This failure was acted out, as UNISHADE_DEPTH_FAULT asks.";
    if (fault == Fault::OtherDevice || fault == Fault::OtherFence || fault == Fault::OtherMemory)
        throw Incompatible(text);
    throw std::runtime_error(text);
}

// Removes a device as a driver that restarts would, which Direct3D 12 can do for testing.
void Depth::RemoveDevice(ID3D12Device* removed)
{
    winrt::com_ptr<ID3D12Device5> testable;
    if (removed && SUCCEEDED(removed->QueryInterface(IID_PPV_ARGS(testable.put()))))
    {
        Log(UNISHADE_LOG_WARNING, "Removing a Direct3D 12 device, as UNISHADE_DEPTH_FAULT asks.");
        testable->RemoveDevice();
    }
}

// Lets the other card start the run UNISHADE_DEPTH_FAULT held back, once its time comes. The worker calls this while it
// waits for the other card and whenever it drains what was retired, so a run given up on still finishes later, as a
// slow card's would.
void Depth::OpenGate(Engine& held)
{
    // A gate that cannot be opened stays shut, as a card that hangs would.
    if (held.gate && !held.Removed() && held.gate->GetCompletedValue() < held.gateValue && Seconds() >= held.opensAt)
        static_cast<void>(held.gate->Signal(held.gateValue));
}

// Hands an engine over to be released once no graphics card uses it. Most are done already, or within the second this
// waits. One that is not, such as on a card that hangs without being removed, is kept, and the other card is not used
// again until it is released, so at most one such engine is kept. Releasing it any earlier could let the card write
// memory that was freed.
void Depth::Retire(std::unique_ptr<Engine> old)
{
    if (!old)
        return;
    if (old->model && !old->Removed())
    {
        if (FAILED(old->device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(old->idle.put()))) ||
            FAILED(old->model->Queue()->Signal(old->idle.get(), 1)))
        {
            old->idle = nullptr;
            old->idleUnknown = true;
        }
    }
    if (old->other && bridgeFence)
    {
        old->bridge = bridgeFence;
        old->bridgeValue = bridgeValue;
    }
    if (old->idle)
        WaitFor(old->idle.get(), 1, 1000);
    if (old->bridge)
        WaitFor(old->bridge.get(), old->bridgeValue, 1000);
    if (old->Finished())
    {
        // With debug set, the device outlives the engine for a moment, so what releasing the engine set off is reported
        // too, even where the engine held the last reference to the device.
        const winrt::com_ptr<ID3D12Device> held = debug ? old->device : nullptr;
        if (held)
            DrainDebug(held.get(), "before releasing an engine");
        DebugPoint("releasing an engine");
        old.reset();
        if (held)
            DrainDebug(held.get(), "while releasing an engine");
        DebugPoint("after releasing an engine");
        return;
    }
    old->ReleaseUnishadeSide();
    Log(UNISHADE_LOG_WARNING, "%s still has work it was given, so what that work uses is kept until it is done.",
        old->other ? otherName.c_str() : "Unishade's graphics card");
    if (old->other)
        otherRetired = true;
    retired.push_back(std::move(old));
}

void Depth::DrainRetired()
{
    for (const std::unique_ptr<Engine>& old : retired)
    {
        OpenGate(*old);
        old->ReleaseUnishadeSide();
    }
    const size_t kept = retired.size();
    std::erase_if(retired, [](const std::unique_ptr<Engine>& old) { return old->Finished(); });
    if (retired.size() < kept)
        Log(UNISHADE_LOG_INFO, "A graphics card finished the work it was given, so what that work used is released.");
    otherRetired = std::any_of(retired.begin(), retired.end(), [](const std::unique_ptr<Engine>& old) { return old->other; });
}

void Depth::SetStage(JobState next)
{
    stageSince = Seconds();
    stage = next;
}

// Runs the model on Unishade's card, behind the input on the same queue, with the slot's textures, list and timestamps.
// Returns before the graphics card is done. The queue runs one run after another, so the run of the next slot can be
// handed over while this one is still on the card: it waits for its own input, then for nothing else.
void Depth::RunHere(Engine& here, ID3D12Resource* inputTexture, ID3D12Resource* outputTexture, size_t slot)
{
    ID3D12CommandQueue* queue = here.model->Queue();
    ID3D12CommandAllocator* allocator = allocators[slot].get();
    ID3D12GraphicsCommandList* list = lists[slot].get();
    const UINT first = static_cast<UINT>(slot * 4);
    winrt::check_hresult(queue->Wait(d3d12Fence.get(), inputValue));
    // The main thread only hands a slot over again once the output it last held was seen done, so nothing the card
    // still runs was recorded with this allocator.
    winrt::check_hresult(allocator->Reset());
    winrt::check_hresult(list->Reset(allocator, nullptr));
    if (here.timerHeap)
        list->EndQuery(here.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, first);
    RecordCopy(list, inputTexture, here.inputBuffer.get(), true);
    if (here.timerHeap)
        list->EndQuery(here.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, first + 1);
    Execute(queue, list);
    runStartAt = Seconds();
    here.model->Run();
    runEndAt = Seconds();
    winrt::check_hresult(list->Reset(allocator, nullptr));
    if (here.timerHeap)
        list->EndQuery(here.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, first + 2);
    RecordCopy(list, outputTexture, here.outputBuffer.get(), false);
    if (here.timerHeap)
    {
        list->EndQuery(here.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, first + 3);
        list->ResolveQueryData(here.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, first, 4, here.timerReadback.get(), first * sizeof(UINT64));
    }
    Execute(queue, list);
    if (Strikes(faults, Fault::Removed, runs))
        RemoveDevice(d3d12.get());
    winrt::check_hresult(queue->Signal(d3d12OutFence.get(), inputValue + 1));
    outputQueued = inputValue + 1;
}
// Waits on the processor for the other card's output, checking every few milliseconds whether the main thread gave up
// on it or the card was removed. False then: the output never goes to Unishade's card. Waiting here rather than on
// Unishade's copy queue keeps that queue free of the other card, and costs the time the worker takes to wake, which
// the log's frame-to-result times include.
bool Depth::AwaitOther(Engine& other)
{
    // A run that was given up on can still set the event once its fence arrives, so the event is cleared first and the
    // fence read again after every wake.
    ResetEvent(otherEvent);
    winrt::check_hresult(other.fromOtherHere->SetEventOnCompletion(other.returned, otherEvent));
    for (;;)
    {
        OpenGate(other);
        if (WaitForSingleObject(otherEvent, 20) == WAIT_OBJECT_0 && other.fromOtherHere->GetCompletedValue() >= other.returned)
            break;
        if (cancel || other.Removed())
            return false;
    }
    // A removed card's fence reads as reached, which is not a finished output.
    return !other.Removed();
}

// Runs the model on the other card, in three steps that each wait for the one before. Unishade's copy queue puts the
// input in the shared heap once Direct3D 11 made it; the other card copies it into its own memory, runs the model and
// puts the output in the heap; once the worker saw that finish, the copy queue moves the output to the texture Direct3D
// 11 reads and signals the fence Direct3D 11 waits for. False when the output was given up on.
bool Depth::RunOnOther(Engine& other, ID3D12Resource* inputTexture, ID3D12Resource* outputTexture, size_t slot)
{
    const UINT first = static_cast<UINT>(slot * 4);
    PrepareBridge();
    winrt::check_hresult(bridgeQueue->Wait(d3d12Fence.get(), inputValue));
    ID3D12QueryHeap* bridgeTimer = bridgeTimerHeap.get();
    if (bridgeTimer)
        bridgeList->EndQuery(bridgeTimer, D3D12_QUERY_TYPE_TIMESTAMP, 0);
    RecordCopy(bridgeList.get(), inputTexture, other.crossInput.get(), true);
    if (bridgeTimer)
    {
        bridgeList->EndQuery(bridgeTimer, D3D12_QUERY_TYPE_TIMESTAMP, 1);
        bridgeList->ResolveQueryData(bridgeTimer, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, bridgeTimerReadback.get(), 0);
    }
    Execute(bridgeQueue.get(), bridgeList.get());
    winrt::check_hresult(bridgeQueue->Signal(other.toOther.get(), ++other.sent));
    winrt::check_hresult(bridgeQueue->Signal(bridgeFence.get(), ++bridgeValue));

    // The model's queue finished the run before this one, since the worker saw its output, so its allocator is free.
    ID3D12CommandQueue* queue = other.model->Queue();
    winrt::check_hresult(queue->Wait(other.toOtherThere.get(), other.sent));
    const FaultPlan* late = Strikes(faults, Fault::OtherLate, runs);
    if (other.gate && (late || Strikes(faults, Fault::OtherHang, runs)))
    {
        other.opensAt = late ? Seconds() + late->delayMs / 1000 : std::numeric_limits<double>::infinity();
        winrt::check_hresult(queue->Wait(other.gate.get(), ++other.gateValue));
        Log(UNISHADE_LOG_WARNING, "Holding %s back, as UNISHADE_DEPTH_FAULT asks.", otherName.c_str());
    }
    winrt::check_hresult(other.allocator->Reset());
    winrt::check_hresult(other.list->Reset(other.allocator.get(), nullptr));
    if (other.timerHeap)
        other.list->EndQuery(other.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, first);
    other.list->CopyBufferRegion(other.inputBuffer.get(), 0, other.thereInput.get(), 0, other.inputBytes);
    if (other.timerHeap)
        other.list->EndQuery(other.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, first + 1);
    Execute(queue, other.list.get());
    runStartAt = Seconds();
    other.model->Run();
    runEndAt = Seconds();
    winrt::check_hresult(other.list->Reset(other.allocator.get(), nullptr));
    if (other.timerHeap)
        other.list->EndQuery(other.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, first + 2);
    other.list->CopyBufferRegion(other.thereOutput.get(), 0, other.outputBuffer.get(), 0, other.outputBytes);
    if (other.timerHeap)
    {
        other.list->EndQuery(other.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, first + 3);
        other.list->ResolveQueryData(other.timerHeap.get(), D3D12_QUERY_TYPE_TIMESTAMP, first, 4, other.timerReadback.get(), first * sizeof(UINT64));
    }
    Execute(queue, other.list.get());
    winrt::check_hresult(queue->Signal(other.fromOther.get(), ++other.returned));
    const bool removeOther = Strikes(faults, Fault::OtherRemoved, runs);
    const bool removeHere = Strikes(faults, Fault::Removed, runs);
    if (removeOther || removeHere)
        // Read before the removal, after which a removed device's fences all read UINT64_MAX: how much of what was just
        // handed over had finished, which the debug layer reports about if released unfinished.
        Log(UNISHADE_LOG_INFO, "Before the removal, Unishade's copy queue had finished %llu of %llu, the other card had taken %llu of %llu "
                               "inputs and returned %llu of %llu outputs.",
            static_cast<unsigned long long>(bridgeFence->GetCompletedValue()), static_cast<unsigned long long>(bridgeValue),
            static_cast<unsigned long long>(other.toOtherThere->GetCompletedValue()), static_cast<unsigned long long>(other.sent),
            static_cast<unsigned long long>(other.fromOther->GetCompletedValue()), static_cast<unsigned long long>(other.returned));
    if (removeOther)
        RemoveDevice(other.device.get());
    if (removeHere)
        RemoveDevice(d3d12.get());

    SetStage(JobState::WaitingForOther);
    const auto waited = Clock::now();
    const bool arrived = AwaitOther(other);
    awaitMs = std::chrono::duration<double, std::milli>(Clock::now() - waited).count();
    if (!arrived)
        return false;

    SetStage(JobState::Returning);
    PrepareBridge();
    // Already reached, so the copy queue does not wait; it orders the copy after the other card's writes to the heap.
    winrt::check_hresult(bridgeQueue->Wait(other.fromOtherHere.get(), other.returned));
    if (bridgeTimer)
        bridgeList->EndQuery(bridgeTimer, D3D12_QUERY_TYPE_TIMESTAMP, 2);
    RecordCopy(bridgeList.get(), outputTexture, other.crossOutput.get(), false);
    if (bridgeTimer)
    {
        bridgeList->EndQuery(bridgeTimer, D3D12_QUERY_TYPE_TIMESTAMP, 3);
        bridgeList->ResolveQueryData(bridgeTimer, D3D12_QUERY_TYPE_TIMESTAMP, 2, 2, bridgeTimerReadback.get(), 2 * sizeof(UINT64));
    }
    Execute(bridgeQueue.get(), bridgeList.get());
    winrt::check_hresult(bridgeQueue->Signal(d3d12OutFence.get(), inputValue + 1));
    winrt::check_hresult(bridgeQueue->Signal(bridgeFence.get(), ++bridgeValue));
    outputQueued = inputValue + 1;
    return true;
}

// The worker's last task. A result already queued on Unishade's card is waited for briefly, since its textures go next.
// Engines go as Retire says; one a card still uses after two seconds is left to the system rather than freed under it,
// which keeps its memory until Unishade exits.
void Depth::Stop()
{
    if (outputQueued && d3d12OutFence)
        WaitFor(d3d12OutFence.get(), outputQueued, 1000);
    Retire(std::move(loading));
    Retire(std::move(engine));
    const auto deadline = Clock::now() + std::chrono::seconds(2);
    for (DrainRetired(); !retired.empty() && Clock::now() < deadline; DrainRetired())
        if (retired.front()->idle)
            WaitFor(retired.front()->idle.get(), 1, 100);
        else
            Sleep(50);
    if (!retired.empty())
    {
        Log(UNISHADE_LOG_WARNING, "A graphics card still had work when Depth stopped, so the memory that work uses is left to the system.");
        for (std::unique_ptr<Engine>& old : retired)
            static_cast<void>(old.release());
        retired.clear();
    }
}

void Depth::Worker()
{
    // Each slot's textures as the Direct3D 12 device opened them.
    std::array<winrt::com_ptr<ID3D12Resource>, 2> inputTextures, outputTextures;
    for (;;)
    {
        WaitForSingleObject(request, INFINITE);
        if (stopping)
        {
            Stop();
            return;
        }
        // A removed device doesn't stop depth. Update notices it and asks for a new one. Neither does a failure on the
        // other card, which sends the model back to Unishade's.
        const auto fail = [&](const std::string& text, bool permanent) {
            if (D3D12Removed())
                Log(UNISHADE_LOG_INFO, "A run failed on a removed Direct3D 12 device: %s", text.c_str());
            else if (requestOther || (engine && engine->other))
            {
                otherFailure = text;
                otherPermanent = permanent;
                otherFailed = true;
            }
            else
            {
                failure = text;
                failed = true;
            }
            DebugPoint("giving up the run");
            if (engine && engine->Removed())
                LogRemoval(engine->device.get(), engine->other ? otherName.c_str() : "Unishade's graphics card");
            // Whatever a card was given may still run, so what it uses waits in Retire.
            Retire(std::move(loading));
            if (engine && engine->other)
            {
                Retire(std::move(engine));
                runsOnOther = false;
            }
        };
        try
        {
            const auto started = Clock::now();
            wokeAt = Seconds();
            runStartAt = runEndAt = 0;
            DebugPoint("a job");
            DrainRetired();
            DebugPoint("releasing what was retired");
            // While anything holds a removed device, every D3D12CreateDevice in this process fails. Release it, then
            // make a new one. Only on requests without input, because the main thread reads the fence during those.
            if (!inputValue && d3d12 && (!lists[0] || D3D12Removed()))
            {
                Log(UNISHADE_LOG_INFO, "Releasing the Direct3D 12 device: removed_reason=0x%08X.", static_cast<unsigned>(d3d12->GetDeviceRemovedReason()));
                LogRemoval(d3d12.get(), "Unishade's graphics card");
                Retire(std::move(engine));
                DebugPoint("releasing the Direct3D 12 device");
                inputTextures = outputTextures = {};
                ReleaseD3D12();
            }
            if (!d3d12)
                CreateD3D12();
            // An engine on the wrong card, a removed one or for another size goes before the model is built again.
            if (!inputValue && engine &&
                (engine->other != requestOther || (engine->other && engine->adapter != otherAdapter.get()) || engine->Removed() ||
                 engine->width != width || engine->height != height || engine->precisionSetting != wantedPrecision))
            {
                Retire(std::move(engine));
                runsOnOther = false;
            }
            if (!engine)
            {
                SetStage(JobState::Loading);
                ++loads;
                loading = requestOther ? CreateOtherEngine() : std::make_unique<Engine>();
                if (!loading->other)
                    loading->device = d3d12;
                Act(Fault::ModelLoad, loads, "The model could not be built.");
                loading->model = LoadModel(*loading, loading->other ? otherAdapter.get() : adapter.get());
                CreateTimer(*loading);
                loading->width = width;
                loading->serial = ++engineSerials;
                loading->height = height;
                engine = std::move(loading);
                runsOnOther = engine->other;
                modelWidth = width;
                modelHeight = height;
                halfInput = engine->model->HalfInput();
                halfOutput = engine->model->HalfOutput();
                Log(UNISHADE_LOG_INFO, "Model loaded on %s in %.0f ms: input=%dx%d, half_input=%d, half_output=%d.", ModelCard(),
                    std::chrono::duration<double, std::milli>(Clock::now() - started).count(), width, height, halfInput, halfOutput);
            }
            if (inputValue)
            {
                SetStage(JobState::Submitting);
                ++runs;
                Act(Fault::Submit, runs, "The graphics card did not take the model's run.");
                if (engine->boundVersion != version)
                {
                    inputTextures = outputTextures = {};
                    for (size_t slot = 0; slot < SlotsInUse(); ++slot)
                    {
                        winrt::check_hresult(d3d12->OpenSharedHandle(slots[slot].inputHandle, IID_PPV_ARGS(inputTextures[slot].put())));
                        winrt::check_hresult(d3d12->OpenSharedHandle(slots[slot].outputHandle, IID_PPV_ARGS(outputTextures[slot].put())));
                    }
                    const UINT64 inputSize = inputTextures[0]->GetDesc().Height * kRowBytes;
                    const UINT64 outputSize = outputTextures[0]->GetDesc().Height * kRowBytes;
                    engine->inputBuffer = CreateD3D12Buffer(engine->device.get(), inputSize);
                    engine->outputBuffer = CreateD3D12Buffer(engine->device.get(), outputSize);
                    engine->inputBuffer->SetName(L"Depth: the model's input");
                    engine->outputBuffer->SetName(L"Depth: the model's output");
                    if (engine->other)
                        CreateCrossBuffers(*engine, inputSize, outputSize);
                    engine->model->Bind(engine->inputBuffer.get(), engine->outputBuffer.get());
                    engine->boundVersion = version;
                }
                // Returns before Unishade's card is done. The main thread waits for the fence.
                DebugPoint("the run");
                if (!engine->other)
                    RunHere(*engine, inputTextures[inputSlot].get(), outputTextures[inputSlot].get(), inputSlot);
                else if (!RunOnOther(*engine, inputTextures[inputSlot].get(), outputTextures[inputSlot].get(), inputSlot))
                    fail(engine->Removed() ? otherName + " stopped working, such as when its driver restarts."
                                           : otherName + " took too long to estimate depth, so its result was given up on.",
                         false);
            }
            workerMs = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
        }
        catch (const Incompatible& e)
        {
            fail(e.what(), true);
        }
        catch (const std::exception& e)
        {
            fail(e.what(), false);
        }
        catch (const winrt::hresult_error& e)
        {
            fail(winrt::to_string(e.message()) + " (" + Hex(e.code()) + ")", false);
        }
        DebugPoint("the end of a job");
        SetStage(JobState::Idle);
        workerDoneAt = Seconds();
        jobEngine = engine ? engine->serial : 0;
        done = true;
    }
}

// Hands the worker a model size to build, or with value, an input that is ready once the fence reaches it.
void Depth::Request(uint64_t value, size_t slot)
{
    const double now = Seconds();
    if (value && publishAt >= 0)
    {
        Record(kGap, (now - publishAt) * 1000);
        if (requestAt >= 0)
            Record(kCycle, (now - requestAt) * 1000);
    }
    requestAt = value ? now : -1;
    if (value)
    {
        jobNumber = ++jobs;
        lastJobAt = now;
    }
    publishAt = -1;
    inputValue = value;
    inputSlot = slot;
    jobValue = value;
    jobSlot = slot;
    requestedAt = Clock::now();
    slowRequestLogged = false;
    cancel = false;
    unresponsive = false;
    busy = true;
    SetEvent(request);
}

// Runs a shader with views in their registers, t0 to t7 and u0 to u7, and unbinds them after.
void Depth::Dispatch(Shader shader, std::array<ID3D11ShaderResourceView*, 8> views, std::array<ID3D11UnorderedAccessView*, 8> targets, UINT x, UINT y)
{
    ID3D11Buffer* constants[] = { sizes.get() };
    context->CSSetShader(shaders[static_cast<size_t>(shader)].get(), nullptr, 0);
    context->CSSetConstantBuffers(0, 1, constants);
    context->CSSetShaderResources(0, static_cast<UINT>(views.size()), views.data());
    context->CSSetUnorderedAccessViews(0, static_cast<UINT>(targets.size()), targets.data(), nullptr);
    context->Dispatch(x, y, 1);
    views.fill(nullptr);
    targets.fill(nullptr);
    context->CSSetShaderResources(0, static_cast<UINT>(views.size()), views.data());
    context->CSSetUnorderedAccessViews(0, static_cast<UINT>(targets.size()), targets.data(), nullptr);
}

// Releases what is made for each frame and model size.
void Depth::ReleaseShared()
{
    stateView = nullptr;
    stateTarget = nullptr;
    state = nullptr;
    keysTarget = nullptr;
    keys = nullptr;
    anchorOffered = false;
    anchorView = nullptr;
    anchorTarget = nullptr;
    anchor = nullptr;
    lumaViews = {};
    lumaTargets = {};
    lumas = {};
    coarseViews = {};
    coarseTargets = {};
    coarse = {};
    scoresTarget = nullptr;
    scores = nullptr;
    motionView = nullptr;
    motionTarget = nullptr;
    for (MotionRead& read : motionReads)
    {
        read.staging = nullptr;
        read.pending = false;
    }
    motionBuffer = nullptr;
    currentView = nullptr;
    currentCopy = nullptr;
    for (Slot& slot : slots)
    {
        slot.outputView = nullptr;
        slot.output = nullptr;
        slot.guideView = nullptr;
        slot.guideTarget = nullptr;
        slot.guide = nullptr;
        slot.inputTarget = nullptr;
        slot.input = nullptr;
        for (HANDLE* handle : { &slot.inputHandle, &slot.outputHandle })
            if (*handle)
                CloseHandle(std::exchange(*handle, nullptr));
    }
}

// Sizes the model to the frame's aspect ratio. What follows the model's size is made again once the model is built for
// it.
void Depth::Resize(const D3D11_TEXTURE2D_DESC& frame, int longest)
{
    size = longest;
    const ModelSize model = ModelSizeFor(frame.Width, frame.Height, longest);
    width = model.width;
    height = model.height;
    sourceWidth = frame.Width;
    sourceHeight = frame.Height;
    lastInput.reset();
    Log(UNISHADE_LOG_INFO, "Resized: source=%ux%u, model=%dx%d.", frame.Width, frame.Height, width, height);
    ReleaseShared();

    D3D11_TEXTURE2D_DESC copy = frame;
    copy.MipLevels = 1;
    copy.ArraySize = 1;
    copy.SampleDesc = { 1, 0 };
    copy.Usage = D3D11_USAGE_DEFAULT;
    copy.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    copy.CPUAccessFlags = 0;
    copy.MiscFlags = 0;
    for (size_t i = 0; i < SlotsInUse(); ++i)
    {
        Slot& slot = slots[i];
        slot.frameCopy = nullptr;
        slot.frameView = nullptr;
        winrt::check_hresult(device->CreateTexture2D(&copy, nullptr, slot.frameCopy.put()));
        winrt::check_hresult(device->CreateShaderResourceView(slot.frameCopy.get(), nullptr, slot.frameView.put()));
    }
}

// A texture the Direct3D 12 device opens, holding count values of the model's type in rows of kRowBytes.
void Depth::CreateSharedTexture(size_t count, bool half, UINT bind, winrt::com_ptr<ID3D11Texture2D>& texture, HANDLE& handle)
{
    const UINT rowWidth = kRowBytes / (half ? 2 : 4);
    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = rowWidth;
    desc.Height = static_cast<UINT>((count + rowWidth - 1) / rowWidth);
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = half ? DXGI_FORMAT_R16_FLOAT : DXGI_FORMAT_R32_FLOAT;
    desc.SampleDesc = { 1, 0 };
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = bind;
    desc.MiscFlags = D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE;
    winrt::check_hresult(device->CreateTexture2D(&desc, nullptr, texture.put()));
    winrt::check_hresult(texture.as<IDXGIResource1>()->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &handle));
}

// Makes what follows the model's size, once the model is built for it. DEPTH starts out at the far plane until the
// first estimate arrives.
void Depth::CreateShared()
{
    const size_t pixels = static_cast<size_t>(width) * height;
    for (size_t i = 0; i < SlotsInUse(); ++i)
    {
        Slot& slot = slots[i];
        CreateSharedTexture(3 * pixels, halfInput, D3D11_BIND_UNORDERED_ACCESS, slot.input, slot.inputHandle);
        CreateSharedTexture(pixels, halfOutput, D3D11_BIND_SHADER_RESOURCE, slot.output, slot.outputHandle);
        winrt::check_hresult(device->CreateUnorderedAccessView(slot.input.get(), nullptr, slot.inputTarget.put()));
        winrt::check_hresult(device->CreateShaderResourceView(slot.output.get(), nullptr, slot.outputView.put()));
    }
    sharedHalfInput = halfInput;
    sharedHalfOutput = halfOutput;
    ++version;
    if (!fence)
    {
        winrt::check_hresult(device->OpenSharedFence(fenceHandle, IID_PPV_ARGS(fence.put())));
        winrt::check_hresult(device->OpenSharedFence(outFenceHandle, IID_PPV_ARGS(outFence.put())));
    }

    // Keys holds the five numbers Peak finds, State the three records Smooth writes, as the shaders say.
    D3D11_BUFFER_DESC buffer{};
    buffer.ByteWidth = 32;
    buffer.Usage = D3D11_USAGE_DEFAULT;
    buffer.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
    buffer.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
    winrt::check_hresult(device->CreateBuffer(&buffer, nullptr, keys.put()));
    D3D11_UNORDERED_ACCESS_VIEW_DESC raw{};
    raw.Format = DXGI_FORMAT_R32_TYPELESS;
    raw.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
    raw.Buffer.NumElements = 8;
    raw.Buffer.Flags = D3D11_BUFFER_UAV_FLAG_RAW;
    winrt::check_hresult(device->CreateUnorderedAccessView(keys.get(), &raw, keysTarget.put()));

    buffer.ByteWidth = kStateBytes;
    buffer.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
    buffer.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    buffer.StructureByteStride = 16;
    winrt::check_hresult(device->CreateBuffer(&buffer, nullptr, state.put()));
    winrt::check_hresult(device->CreateUnorderedAccessView(state.get(), nullptr, stateTarget.put()));
    winrt::check_hresult(device->CreateShaderResourceView(state.get(), nullptr, stateView.put()));
    const UINT zero[4] = {};
    context->ClearUnorderedAccessViewUint(stateTarget.get(), zero);

    D3D11_TEXTURE2D_DESC desc{};
    desc.Width = width;
    desc.Height = height;
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.SampleDesc = { 1, 0 };
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
    for (size_t i = 0; i < SlotsInUse(); ++i)
    {
        Slot& slot = slots[i];
        winrt::check_hresult(device->CreateTexture2D(&desc, nullptr, slot.guide.put()));
        winrt::check_hresult(device->CreateUnorderedAccessView(slot.guide.get(), nullptr, slot.guideTarget.put()));
        winrt::check_hresult(device->CreateShaderResourceView(slot.guide.get(), nullptr, slot.guideView.put()));
    }

    const float farPlane[4] = { 1, 1, 1, 1 };
    context->ClearUnorderedAccessViewFloat(depthTarget.get(), farPlane);
    lumaWidth = std::max(sourceWidth / 8, 1u);
    lumaHeight = std::max(sourceHeight / 8, 1u);
    if (motion)
    {
        // The anchor has DEPTH's size and format, and the frame now is copied as each slot's is.
        D3D11_TEXTURE2D_DESC anchorDesc{};
        depth->GetDesc(&anchorDesc);
        anchorDesc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        anchorDesc.MiscFlags = 0;
        anchorDesc.MipLevels = 1;
        anchorDesc.ArraySize = 1;
        anchorDesc.SampleDesc = { 1, 0 };
        anchorDesc.Usage = D3D11_USAGE_DEFAULT;
        anchorDesc.CPUAccessFlags = 0;
        winrt::check_hresult(device->CreateTexture2D(&anchorDesc, nullptr, anchor.put()));
        winrt::check_hresult(device->CreateUnorderedAccessView(anchor.get(), nullptr, anchorTarget.put()));
        winrt::check_hresult(device->CreateShaderResourceView(anchor.get(), nullptr, anchorView.put()));
        D3D11_TEXTURE2D_DESC lumaDesc{};
        lumaDesc.Width = lumaWidth;
        lumaDesc.Height = lumaHeight;
        lumaDesc.MipLevels = 1;
        lumaDesc.ArraySize = 1;
        lumaDesc.Format = DXGI_FORMAT_R32_FLOAT;
        lumaDesc.SampleDesc = { 1, 0 };
        lumaDesc.Usage = D3D11_USAGE_DEFAULT;
        lumaDesc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
        for (size_t i = 0; i < lumas.size(); ++i)
        {
            winrt::check_hresult(device->CreateTexture2D(&lumaDesc, nullptr, lumas[i].put()));
            winrt::check_hresult(device->CreateUnorderedAccessView(lumas[i].get(), nullptr, lumaTargets[i].put()));
            winrt::check_hresult(device->CreateShaderResourceView(lumas[i].get(), nullptr, lumaViews[i].put()));
        }
        lumaDesc.Width = std::max(lumaWidth / 2, 1u);
        lumaDesc.Height = std::max(lumaHeight / 2, 1u);
        for (size_t i = 0; i < coarse.size(); ++i)
        {
            winrt::check_hresult(device->CreateTexture2D(&lumaDesc, nullptr, coarse[i].put()));
            winrt::check_hresult(device->CreateUnorderedAccessView(coarse[i].get(), nullptr, coarseTargets[i].put()));
            winrt::check_hresult(device->CreateShaderResourceView(coarse[i].get(), nullptr, coarseViews[i].put()));
        }
        D3D11_BUFFER_DESC structured{};
        structured.ByteWidth = (kShifts + kFineShifts) * 4;
        structured.Usage = D3D11_USAGE_DEFAULT;
        structured.BindFlags = D3D11_BIND_UNORDERED_ACCESS;
        structured.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
        structured.StructureByteStride = 4;
        winrt::check_hresult(device->CreateBuffer(&structured, nullptr, scores.put()));
        winrt::check_hresult(device->CreateUnorderedAccessView(scores.get(), nullptr, scoresTarget.put()));
        // The whole picture's motion, the anchor's record, then each block's motion.
        structured.ByteWidth = 16 * (kFirstBlock + Blocks());
        structured.StructureByteStride = 16;
        structured.BindFlags = D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_SHADER_RESOURCE;
        winrt::check_hresult(device->CreateBuffer(&structured, nullptr, motionBuffer.put()));
        winrt::check_hresult(device->CreateUnorderedAccessView(motionBuffer.get(), nullptr, motionTarget.put()));
        winrt::check_hresult(device->CreateShaderResourceView(motionBuffer.get(), nullptr, motionView.put()));
        D3D11_BUFFER_DESC staging{};
        staging.ByteWidth = 16;
        staging.Usage = D3D11_USAGE_STAGING;
        staging.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
        for (MotionRead& read : motionReads)
        {
            read.pending = false;
            winrt::check_hresult(device->CreateBuffer(&staging, nullptr, read.staging.put()));
        }
    }
    ForgetAnchor();
    sizeValues = { sourceWidth, sourceHeight, static_cast<UINT>(width), static_cast<UINT>(height), kRowBytes / (halfInput ? 2 : 4),
                   kRowBytes / (halfOutput ? 2 : 4), lumaWidth, lumaHeight, 0 };
    smoothedAt = -1;
    context->UpdateSubresource(sizes.get(), 0, nullptr, sizeValues.data(), 0, 0);
}

// Takes back what an unusable result's check says DEPTH did not get: if the result is still the one DEPTH's figures
// describe, they go back to the result before it, which DEPTH kept, and a result checked later that took this one for
// the one before it takes that one instead. The picture it came from is estimated again, as kRetries says.
void Depth::Reject(const Check& check)
{
    if (check.generation == generation && lastInput && *lastInput == check.picture)
    {
        if (retriedPicture != check.picture)
        {
            retriedPicture = check.picture;
            retries = 0;
        }
        if (retries < kRetries)
        {
            ++retries;
            lastInput.reset();
        }
    }
    if (publishedSerial == check.serial)
    {
        publishedSerial = check.previousSerial;
        publishedFrom = check.previousFrom;
        publishedPicture = check.previousPicture;
        publishedShownAt = check.previousShownAt;
    }
    for (Check& later : checks)
        if (later.pending && later.previousSerial == check.serial)
        {
            later.previousSerial = check.previousSerial;
            later.previousFrom = check.previousFrom;
            later.previousPicture = check.previousPicture;
            later.previousShownAt = check.previousShownAt;
        }
}

// Reads the copies of Pick's verdicts that are done, oldest first, without waiting, and takes two frames in a row that
// no motion explains as a scene cut, as CutFinder says. The shaders' Unexplained is -3.
void Depth::CollectMotion()
{
    for (size_t n = 0; n < motionReads.size(); ++n)
    {
        MotionRead& read = motionReads[(nextMotionRead + n) % motionReads.size()];
        if (!read.pending)
            continue;
        D3D11_MAPPED_SUBRESOURCE mapped{};
        const HRESULT result = context->Map(read.staging.get(), 0, D3D11_MAP_READ, D3D11_MAP_FLAG_DO_NOT_WAIT, &mapped);
        if (result == DXGI_ERROR_WAS_STILL_DRAWING)
            break;
        read.pending = false;
        if (FAILED(result))
            continue;
        float found[4];
        std::memcpy(found, mapped.pData, sizeof(found));
        context->Unmap(read.staging.get(), 0);
        const int verdict = static_cast<int>(found[2]);
        if (verdict <= 1 && verdict >= -3)
            ++verdicts[static_cast<size_t>(1 - verdict)];
        if (verdict == 1)
        {
            const double across = std::max(0.0, 1 - std::abs(std::round(found[0])) / static_cast<double>(sourceWidth));
            const double down = std::max(0.0, 1 - std::abs(std::round(found[1])) / static_cast<double>(sourceHeight));
            beyondEdge += 1 - across * down;
        }
        if (read.scene == scene && cutFinder.Add(verdict == -3))
            Cut();
    }
}

// A scene cut: the anchor is depth of the scene before, so it is no longer moved, the depth scale starts over, and the
// next estimate starts at once, while any in flight is dropped when done. DEPTH keeps what it last was until then,
// rather than going to the far plane, which would turn effects off for a few frames whenever a flash or a change of
// light is taken for a cut.
void Depth::Cut()
{
    ++scene;
    if (++sceneCuts <= 20)
        Log(UNISHADE_LOG_INFO, "The picture changed in a way no motion explains for %u frames in a row, so Depth takes it as a scene cut and "
                               "estimates the new scene at once.", CutFinder::kRun);
    lastInput.reset();
    publishedFrom = -1;
    publishedSerial = 0;
    usableAt = -1;
    ForgetAnchor();
    if (stateTarget)
    {
        const UINT zero[4] = {};
        context->ClearUnorderedAccessViewUint(stateTarget.get(), zero);
    }
}

// Empties the anchor, so DEPTH stays at the far plane until a usable estimate for these images arrives, as it does
// without motion. The anchor's record goes back to zero with the rest of the motion buffer.
void Depth::ForgetAnchor()
{
    anchorOffered = false;
    anchorChanged = false;
    trackedPicture.reset();
    if (!motionTarget)
        return;
    const UINT zero[4] = {};
    context->ClearUnorderedAccessViewUint(motionTarget.get(), zero);
    const float farPlane[4] = { 1, 1, 1, 1 };
    context->ClearUnorderedAccessViewFloat(anchorTarget.get(), farPlane);
}

// Turns the model's output in the estimate's slot into DEPTH, once the output fence says it is ready. The slot's frame
// copy and guide still hold the frame it was estimated from, since a slot is only written again after this.
void Depth::Publish()
{
    const Slot& slot = slots[jobSlot];
    winrt::check_hresult(context->Wait(outFence.get(), jobValue + 1));
    if (const FaultPlan* fake = Strikes(faults, Fault::Output, ++publishes))
        Fake(fake->output);
    Stamp(kPublishStart);
    const UINT zero[4] = {};
    context->ClearUnorderedAccessViewUint(keysTarget.get(), zero);
    const UINT pixels = static_cast<UINT>(width * height);
    Dispatch(Shader::Peak, { nullptr, slot.outputView.get() }, { nullptr, keysTarget.get() }, (pixels + 255) / 256, 1);
    Stamp(kPeakEnd);
    // A constant buffer is only ever written whole. Over a second, the depth scale has all but reached the new one anyway.
    const double now = Seconds();
    const float elapsed = smoothedAt < 0 ? 0.0f : static_cast<float>(std::min(now - smoothedAt, 1.0));
    smoothedAt = now;
    std::memcpy(&sizeValues[8], &elapsed, sizeof(elapsed));
    context->UpdateSubresource(sizes.get(), 0, nullptr, sizeValues.data(), 0, 0);
    Dispatch(Shader::Smooth, {}, { nullptr, keysTarget.get(), stateTarget.get() }, 1, 1);
    Stamp(kSmoothEnd);
    Dispatch(Shader::Upsample, { slot.frameView.get(), slot.outputView.get(), stateView.get(), slot.guideView.get() },
             { nullptr, nullptr, nullptr, motion ? anchorTarget.get() : depthTarget.get() }, (sourceWidth + 15) / 16, (sourceHeight + 15) / 16);
    Stamp(kUpsampleEnd);
    if (motion)
    {
        // The luminance of the frame the anchor was estimated from, which Track finds the picture's motion against, kept
        // only when the estimate was usable, as the shaders' CommitLuma says.
        Dispatch(Shader::CommitLuma, { slot.frameView.get(), nullptr, stateView.get() },
                 { nullptr, nullptr, nullptr, nullptr, nullptr, lumaTargets[0].get(), nullptr, motionTarget.get() }, (lumaWidth + 15) / 16,
                 (lumaHeight + 15) / 16);
        Stamp(kCommitEnd);
        anchorOffered = anchorChanged = true;
    }
    // Smooth's verdict goes to a free slot for CollectChecks. With none free, this one is not read; DEPTH already
    // followed the verdict either way.
    Check& check = checks[nextCheck];
    if (!check.staging || check.pending)
    {
        ++checksMissed;
        return;
    }
    context->CopyResource(check.staging.get(), state.get());
    // With motion, DEPTH is only made from the anchor by Track later in the frame, so that is when it is finished.
    if (motion)
        unfinished = nextCheck;
    else
        context->End(check.finished.get());
    check.pending = true;
    check.seen = false;
    check.at = Seconds();
    check.fromOther = runsOnOther;
    check.job = jobNumber;
    check.engine = latestEngine;
    check.version = version;
    check.generation = generation;
    check.serial = publishes;
    check.picture = job.picture;
    check.previousSerial = publishedSerial;
    check.previousFrom = publishedFrom;
    check.previousPicture = publishedPicture;
    check.previousShownAt = publishedShownAt;
    nextCheck = (nextCheck + 1) % checks.size();
}

// Replaces the model's output with made-up values, behind the fence wait so after what the model wrote, for depth_check
// to see what the shaders make of output the model should not return. The padding past the output's end gets values
// that are not numbers in every case, which the shaders must leave out.
void Depth::Fake(FakeOutput kind)
{
    ID3D11Texture2D* output = slots[jobSlot].output.get();
    D3D11_TEXTURE2D_DESC desc{};
    output->GetDesc(&desc);
    const size_t count = static_cast<size_t>(width) * height;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float infinity = std::numeric_limits<float>::infinity();
    // Near the largest value each format holds, so a sum or a square of it overflows.
    const float huge = sharedHalfOutput ? 60000.0f : 3.0e38f;
    std::vector<float> values(static_cast<size_t>(desc.Width) * desc.Height, nan);
    for (size_t i = 0; i < count; ++i)
    {
        // Closer toward the bottom of the picture, as the ground usually is.
        const float ramp = 1 + 9 * static_cast<float>(i / width) / std::max(height - 1, 1);
        switch (kind)
        {
        case FakeOutput::Ordinary: values[i] = ramp; break;
        case FakeOutput::Zeros: values[i] = 0; break;
        case FakeOutput::NaN: values[i] = nan; break;
        case FakeOutput::OneNaN: values[i] = i == count / 2 ? nan : ramp; break;
        case FakeOutput::Infinity: values[i] = i == count / 2 ? infinity : ramp; break;
        case FakeOutput::NegativeInfinity: values[i] = i == count / 2 ? -infinity : ramp; break;
        case FakeOutput::Huge: values[i] = huge * (ramp / 10); break;
        case FakeOutput::Negative: values[i] = ramp - 5; break;
        case FakeOutput::AllNegative: values[i] = -ramp; break;
        case FakeOutput::Constant: values[i] = 5; break;
        case FakeOutput::Flat: values[i] = 5 * (1 + 1e-5f * static_cast<float>(i % 7)); break;
        }
    }
    Log(UNISHADE_LOG_WARNING, "Replacing the model's output with %.*s, as UNISHADE_DEPTH_FAULT asks.",
        static_cast<int>(kFakeOutputNames[static_cast<size_t>(kind)].size()), kFakeOutputNames[static_cast<size_t>(kind)].data());
    if (!sharedHalfOutput)
    {
        context->UpdateSubresource(output, 0, nullptr, values.data(), kRowBytes, 0);
        return;
    }
    std::vector<DirectX::PackedVector::HALF> halves(values.size());
    for (size_t i = 0; i < values.size(); ++i)
        halves[i] = DirectX::PackedVector::XMConvertFloatToHalf(values[i]);
    context->UpdateSubresource(output, 0, nullptr, halves.data(), kRowBytes, 0);
}

void Depth::CreateChecks()
{
    D3D11_BUFFER_DESC desc{};
    desc.ByteWidth = kStateBytes;
    desc.Usage = D3D11_USAGE_STAGING;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
    desc.StructureByteStride = 16;
    const D3D11_QUERY_DESC event{ D3D11_QUERY_EVENT };
    for (Check& check : checks)
    {
        winrt::check_hresult(device->CreateBuffer(&desc, nullptr, check.staging.put()));
        winrt::check_hresult(device->CreateQuery(&event, check.finished.put()));
    }
}

// Reads what Smooth decided about the estimates whose copies are done, without waiting for the graphics card unless
// wait is set, as when Depth stops. Unusable estimates in a row from the other card count as its failure, so the model
// goes back to Unishade's card, except on WARP when a test picked it, whose output of zeros is known.
void Depth::CollectChecks(bool wait)
{
    // Oldest first, and no further than the first one Direct3D 11 is not done with, so verdicts are read in the order
    // their results became DEPTH.
    for (size_t i = 0; i < checks.size(); ++i)
    {
        Check& check = checks[(nextCheck + i) % checks.size()];
        if (!check.pending)
            continue;
        // The first frame that finds the event done bounds when Direct3D 11 finished DEPTH, so this is only as fine as
        // the frames are apart.
        if (!check.seen && context->GetData(check.finished.get(), nullptr, 0, D3D11_ASYNC_GETDATA_DONOTFLUSH) == S_OK)
        {
            check.seen = true;
            Record(kPublished, (Seconds() - check.at) * 1000);
        }
        D3D11_MAPPED_SUBRESOURCE mapped{};
        const HRESULT mappedResult = context->Map(check.staging.get(), 0, D3D11_MAP_READ, wait ? 0 : D3D11_MAP_FLAG_DO_NOT_WAIT, &mapped);
        if (mappedResult == DXGI_ERROR_WAS_STILL_DRAWING)
            break;
        check.pending = false;
        // The device is gone, so this verdict and the ones after it never arrive.
        if (FAILED(mappedResult))
        {
            ++checksLost;
            continue;
        }
        float record[12];
        std::memcpy(record, mapped.pData, sizeof(record));
        context->Unmap(check.staging.get(), 0);
        const bool usable = record[7] != 0;
        const Verdict verdict{ check.job, check.engine, check.generation, check.fromOther, usable };
        const bool third = !knownZeros && streak.Add(verdict, latestEngine, generation);
        if (usable)
        {
            ++usableChecked;
            if (check.generation == generation)
                usableAt = std::max(usableAt, check.at);
            // Smooth starts the scale at the first usable estimate's own nearest point once it was cleared, as for new
            // images or textures, so the two match here unless something older blended in.
            if (check.generation == generation && check.version == version && (scaleGeneration != generation || scaleVersion != version))
            {
                scaleGeneration = generation;
                scaleVersion = version;
                Log(UNISHADE_LOG_INFO, "The first usable estimate for these images set the depth scale to %g, and its own nearest point was %g.",
                    record[0], record[9]);
            }
            continue;
        }
        ++unusable;
        Reject(check);
        char reason[256];
        std::snprintf(reason, sizeof(reason), "%s returned depth that cannot be used: of its values, %.0f were not numbers, %.0f were zero "
                      "and the nearest was %g.",
                      check.fromOther ? otherName.c_str() : "Unishade's graphics card", record[5], record[6], record[9]);
        if (unusable <= 20)
            Log(UNISHADE_LOG_WARNING, "%s DEPTH keeps its last usable depth.", reason);
        lastFailure = reason;
        if (third)
        {
            ++otherFailures;
            placement.Fail(reason, Seconds(), false);
            Log(UNISHADE_LOG_WARNING, "The model goes back to Unishade's graphics card, since %u estimates in a row from %s could not be used.",
                UnusableStreak::kLimit, otherName.c_str());
        }
    }
}
void Depth::Record(Figure figure, double value)
{
    interval[figure].Add(value);
    total[figure].Add(value);
}

// Timing is only for the log and the controls, so a card that lacks the queries runs without it.
void Depth::CreateFrameTimers()
{
    if (!timing)
        return;
    D3D11_QUERY_DESC disjoint{ D3D11_QUERY_TIMESTAMP_DISJOINT };
    D3D11_QUERY_DESC stamp{ D3D11_QUERY_TIMESTAMP };
    for (FrameTimer& timer : frameTimers)
    {
        if (FAILED(device->CreateQuery(&disjoint, timer.disjoint.put())))
            return;
        for (winrt::com_ptr<ID3D11Query>& query : timer.stamps)
            if (FAILED(device->CreateQuery(&stamp, query.put())))
                return;
    }
    timed = true;
}

// Takes a timestamp at a point of this frame's work. The frame's timer is started at its first point, so frames with no
// work take none. A timer whose last frame was not read yet is taken over, and that frame goes unmeasured.
void Depth::Stamp(Point point)
{
    if (!timed)
        return;
    FrameTimer& timer = frameTimers[frameTimer];
    if (!timer.open)
    {
        if (timer.pending)
            ++timersMissed;
        timer.pending = false;
        timer.used = 0;
        timer.open = true;
        context->Begin(timer.disjoint.get());
    }
    context->End(timer.stamps[point].get());
    timer.used |= 1u << point;
}

void Depth::EndFrameTimer()
{
    FrameTimer& timer = frameTimers[frameTimer];
    if (!timer.open)
        return;
    context->End(timer.disjoint.get());
    timer.open = false;
    timer.pending = true;
    frameTimer = (frameTimer + 1) % frameTimers.size();
}

// Records the stages of every frame whose timestamps arrived, without waiting for the graphics card, unless wait is set,
// as when Depth stops.
void Depth::CollectFrameTimers(bool wait)
{
    if (!timed)
        return;
    const auto deadline = Clock::now() + std::chrono::milliseconds(200);
    const UINT flags = wait ? 0 : D3D11_ASYNC_GETDATA_DONOTFLUSH;
    static constexpr struct
    {
        Figure figure;
        Point from, to;
    } kStages[] = { { kPeak, kPublishStart, kPeakEnd }, { kSmooth, kPeakEnd, kSmoothEnd }, { kUpsample, kSmoothEnd, kUpsampleEnd },
                    { kCopy, kCopyStart, kCopyEnd }, { kPreprocess, kCopyEnd, kPreprocessEnd }, { kAnchorLuma, kUpsampleEnd, kCommitEnd },
                    { kTrackCopy, kTrackStart, kTrackCopyEnd }, { kTrackLuma, kTrackCopyEnd, kTrackLumaEnd }, { kSearch, kTrackLumaEnd, kSearchEnd },
                    { kPick, kSearchEnd, kPickEnd }, { kBlockSearch, kPickEnd, kBlocksEnd }, { kReproject, kBlocksEnd, kReprojectEnd },
                    { kTrack, kTrackStart, kReprojectEnd } };
    for (FrameTimer& timer : frameTimers)
    {
        if (!timer.pending)
            continue;
        D3D11_QUERY_DATA_TIMESTAMP_DISJOINT clock{};
        HRESULT ready;
        while ((ready = context->GetData(timer.disjoint.get(), &clock, sizeof(clock), flags)) == S_FALSE && wait && Clock::now() < deadline)
            Sleep(1);
        if (ready != S_OK)
            continue;
        std::array<UINT64, kPoints> ticks{};
        bool complete = true;
        for (size_t point = 0; point < kPoints; ++point)
            if (timer.used & (1u << point))
                complete &= context->GetData(timer.stamps[point].get(), &ticks[point], sizeof(UINT64), flags) == S_OK;
        if (!complete)
            continue;
        timer.pending = false;
        // A disjoint frame had its clock change speed, such as when the card changed its clock, so its times say nothing.
        if (clock.Disjoint || !clock.Frequency)
            continue;
        for (const auto& span : kStages)
            if ((timer.used & (1u << span.from)) && (timer.used & (1u << span.to)) && ticks[span.to] >= ticks[span.from])
                Record(span.figure, static_cast<double>(ticks[span.to] - ticks[span.from]) * 1000.0 / static_cast<double>(clock.Frequency));
    }
}

// Writes to the log what Depth measured since the last such line, then starts over. It is written every half minute,
// and sooner when results start to come from another card.
void Depth::LogInterval()
{
    if (const uint64_t estimates = interval[kLatency].Count())
    {
        const auto mean = [&](Figure figure) { return interval[figure].Mean(); };
        Log(UNISHADE_LOG_INFO,
            "%llu estimates in %lld s on %s, %.1f ms each from frame to result (%.1f in 95%%), %.1f ms to hand over, %.1f ms for the model. "
            "On Unishade's card a frame took %.2f ms to copy and shrink, and %.2f ms to make DEPTH. DEPTH's frame was %.0f ms old as effects "
            "read it (%.0f in 95%%). Since starting: %llu frames skipped while the model ran, %llu results dropped as stale, %llu failures "
            "of the other card.",
            static_cast<unsigned long long>(estimates),
            static_cast<long long>(std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - statisticsSince).count()),
            intervalCard.c_str(), mean(kLatency), interval[kLatency].Percentile(0.95), mean(kSubmit), mean(kModel),
            mean(kCopy) + mean(kPreprocess), mean(kPeak) + mean(kSmooth) + mean(kUpsample), mean(kAge), interval[kAge].Percentile(0.95),
            skipped, discarded, otherFailures);
    }
    statisticsSince = Clock::now();
    for (Series& series : interval)
        series.Clear();
}

// Counts what a debug layer found and writes it to the log. Past the first 200 messages only the counts go on, so a
// mistake made every frame cannot flood the log.
void Depth::ReportDebug(const char* api, int severity, int id, const char* where, const char* text)
{
    if (severity <= 1)
        ++debugErrors;
    else if (severity == 2)
        ++debugWarnings;
    else
        return;
    if (debugLogged++ < 200)
        Log(severity <= 1 ? UNISHADE_LOG_ERROR : UNISHADE_LOG_WARNING, "The %s debug layer, message %d, %s: %s", api, id, where, text);
}

void Depth::DrainDebug(ID3D12Device* checked, const char* where)
{
    winrt::com_ptr<ID3D12InfoQueue> queue;
    if (!checked)
        return;
    if (FAILED(checked->QueryInterface(IID_PPV_ARGS(queue.put()))))
    {
        ReportDebug("Direct3D 12", 2, 0, where, "A device has no debug layer, so what it does is not checked.");
        return;
    }
    DrainInfoQueue<ID3D12InfoQueue, D3D12_MESSAGE>(queue.get(), [&](int severity, int id, const char* text) { ReportDebug("Direct3D 12", severity, id, where, text); });
}

void Depth::DrainDebug(ID3D11Device* checked)
{
    winrt::com_ptr<ID3D11InfoQueue> queue;
    if (!checked)
        return;
    if (FAILED(checked->QueryInterface(IID_PPV_ARGS(queue.put()))))
    {
        ReportDebug("Direct3D 11", 2, 0, "on the main thread", "A device has no debug layer, so what it does is not checked.");
        return;
    }
    DrainInfoQueue<ID3D11InfoQueue, D3D11_MESSAGE>(queue.get(), [this](int severity, int id, const char* text) { ReportDebug("Direct3D 11", severity, id, "on the main thread", text); });
}

// Writes out what Device Removed Extended Data recorded on a removed device: each command list it was given that did not
// finish, with its queue and how far it got, and the memory a page fault hit, if one did. Only with debug set.
void Depth::LogRemoval(ID3D12Device* removed, const char* which)
{
    winrt::com_ptr<ID3D12DeviceRemovedExtendedData> dred;
    if (!debug || !removed || FAILED(removed->QueryInterface(IID_PPV_ARGS(dred.put()))))
        return;
    Log(UNISHADE_LOG_INFO, "%s was removed: reason=%s.", which, Hex(removed->GetDeviceRemovedReason()).c_str());
    D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT breadcrumbs{};
    if (SUCCEEDED(dred->GetAutoBreadcrumbsOutput(&breadcrumbs)))
        for (const D3D12_AUTO_BREADCRUMB_NODE* node = breadcrumbs.pHeadAutoBreadcrumbNode; node; node = node->pNext)
        {
            const UINT reached = node->pLastBreadcrumbValue ? *node->pLastBreadcrumbValue : 0;
            if (reached >= node->BreadcrumbCount)
                continue;
            Log(UNISHADE_LOG_INFO, "Unfinished at removal: list '%s' on queue '%s' did %u of its %u operations, next operation %d.",
                node->pCommandListDebugNameA ? node->pCommandListDebugNameA : "unnamed",
                node->pCommandQueueDebugNameA ? node->pCommandQueueDebugNameA : "unnamed", reached, node->BreadcrumbCount,
                node->pCommandHistory ? static_cast<int>(node->pCommandHistory[reached]) : -1);
        }
    D3D12_DRED_PAGE_FAULT_OUTPUT fault{};
    if (SUCCEEDED(dred->GetPageFaultAllocationOutput(&fault)) && fault.PageFaultVA)
        Log(UNISHADE_LOG_INFO, "A page fault at 0x%llX came before the removal.", static_cast<unsigned long long>(fault.PageFaultVA));
}

// Reports what the debug layers found on every Direct3D 12 device the worker holds since the last point, so a message
// says between which two steps of the worker it came. Only the worker calls it, and only with debug set.
void Depth::DebugPoint(const char* point)
{
    if (!debug)
        return;
    const std::string where = "after " + debugSince + ", before " + point;
    DrainDebug(d3d12.get(), where.c_str());
    for (const Engine* held : { engine.get(), loading.get() })
        if (held && held->device != d3d12)
            DrainDebug(held->device.get(), where.c_str());
    for (const std::unique_ptr<Engine>& old : retired)
        if (old->device != d3d12)
            DrainDebug(old->device.get(), where.c_str());
    debugSince = point;
}

// Writes to the log what Depth measured since it started, for depth_check and for reports of problems.
void Depth::LogFigures()
{
    // Every result became DEPTH as its check decided on the graphics card. Only reading the verdicts back can miss some,
    // so those are counted apart and not taken as usable.
    if (motion)
        Log(UNISHADE_LOG_INFO, "Of the frames whose motion was read, %llu were trusted, %llu ambiguous, %llu too flat, %llu moved further than the "
                               "search reaches and %llu matched nothing. On the trusted ones, %.2f%% of the picture had come into view at "
                               "its edge since the last estimate's frame, on average, and took the depth at the edge of that frame's.",
            verdicts[0], verdicts[1], verdicts[2], verdicts[3], verdicts[4], verdicts[0] ? 100 * beyondEdge / verdicts[0] : 0.0);
    if (motion)
        Log(UNISHADE_LOG_INFO, "Depth followed motion on %llu of %llu frames, %s, and found %llu scene cuts.", static_cast<unsigned long long>(tracked),
            static_cast<unsigned long long>(framesSeen), colorView ? "reading Unishade's frame" : "from a copy of Unishade's frame", sceneCuts);
    Log(UNISHADE_LOG_INFO, "Since starting: %llu results were made into DEPTH, of which their checks found %llu usable and %llu unusable, which "
                           "left DEPTH as it was, and %llu checks were not read because all four places for them were in use, and %llu because "
                           "the device was lost. %llu frames were skipped while the model ran, %llu were held back by Most estimates a second, "
                           "%llu results were dropped as stale, %llu failures of the other card, %llu frames went untimed.",
        static_cast<unsigned long long>(total[kLatency].Count()), usableChecked, unusable, checksMissed, checksLost, skipped,
        static_cast<unsigned long long>(heldBack), discarded, otherFailures, timersMissed);
    if (pipeline)
        Log(UNISHADE_LOG_INFO, "%llu estimates were handed over while the one before was still on the graphics card.", static_cast<unsigned long long>(pipelined));
    if (stretchCount > 1 && lastPublishedAt > firstPublishedAt)
        Log(UNISHADE_LOG_INFO, "Results became DEPTH %.2f times a second over the last %llu, which came without a pause of more than 2 s.",
            static_cast<double>(stretchCount - 1) / (lastPublishedAt - firstPublishedAt), static_cast<unsigned long long>(stretchCount));
    for (size_t figure = 0; figure < kFigures; ++figure)
        if (const Series& series = total[figure]; series.Count())
            Log(UNISHADE_LOG_INFO, "Since starting, %s took %.3f ms on average, %.3f ms in the middle, %.3f ms in 95%% and %.3f ms at most, over %llu.",
                kFigureNames[figure], series.Mean(), series.Percentile(0.5), series.Percentile(0.95), series.Max(),
                static_cast<unsigned long long>(series.Count()));
}

void Depth::LogState()
{
    const double pendingMs = busy ? std::chrono::duration<double, std::milli>(Clock::now() - requestedAt).count() : 0;
    // The worker may still be creating its fence during the first model-only request.
    const bool fenceReady = !busy || done || jobValue;
    Log(UNISHADE_LOG_INFO, "State: busy=%d, worker_done=%d, pending_ms=%.2f, worker_submit_ms=%.2f, input_fence=%llu, completed_fence=%llu, "
                           "source=%ux%u, model=%dx%d, resource_version=%u.",
        busy.load(), done.load(), pendingMs, workerMs.load(), jobValue, fenceReady && d3d12OutFence ? d3d12OutFence->GetCompletedValue() : 0,
        sourceWidth, sourceHeight, width, height, version);
}

// Unishade's images and fence, again whenever it makes them again. The textures it made are empty.
void Depth::Open(const UnishadeFrame& frame)
{
    color = nullptr;
    colorView = nullptr;
    depth = nullptr;
    depthTarget = nullptr;
    hostFence = nullptr;
    winrt::check_hresult(device->OpenSharedFence(frame.fence, IID_PPV_ARGS(hostFence.put())));
    winrt::check_hresult(device->OpenSharedResource1(frame.color.handle, IID_PPV_ARGS(color.put())));
    // Unishade makes its textures readable by shaders on Windows, but does not promise it, so Track copies the frame
    // when it cannot read it.
    colorView = nullptr;
    if (motion && FAILED(device->CreateShaderResourceView(color.get(), nullptr, colorView.put())))
        colorView = nullptr;
    winrt::check_hresult(device->OpenSharedResource1(frame.depth.handle, IID_PPV_ARGS(depth.put())));
    winrt::check_hresult(device->CreateUnorderedAccessView(depth.get(), nullptr, depthTarget.put()));
    generation = frame.generation;
    lastInput.reset();
    // DEPTH starts over at the far plane, so it has no frame until the next result, and the nearest point of other
    // images says nothing about these.
    publishedFrom = -1;
    publishedSerial = 0;
    ForgetAnchor();
    // What motion found in the images before says nothing about cuts in these.
    ++scene;
    cutFinder = {};
    usableAt = -1;
    if (stateTarget)
    {
        const UINT zero[4] = {};
        context->ClearUnorderedAccessViewUint(stateTarget.get(), zero);
    }
}

void Depth::Frame(const UnishadeFrame& frame)
{
    if (!frame.color.handle || !frame.depth.handle || !frame.fence)
        throw std::runtime_error("Unishade gave it no picture or no depth to write.");
    const bool opened = frame.generation != generation;
    if (opened)
        Open(frame);
    winrt::check_hresult(context->Wait(hostFence.get(), frame.wait));
    if (opened)
    {
        const float farPlane[4] = { 1, 1, 1, 1 };
        context->ClearUnorderedAccessViewFloat(depthTarget.get(), farPlane);
    }
    CollectFrameTimers(false);
    CollectChecks(false);
    CollectMotion();
    if (debug)
        DrainDebug(device.get());
    wantedKind = static_cast<OtherKind>(std::clamp(static_cast<int>(frame.settings[kOtherGpuSetting][0]), 0, 3));
    const auto choice = static_cast<GpuChoice>(std::clamp(static_cast<int>(frame.settings[kModelGpuSetting][0]), 0, 2));
    // A new precision builds the model again, between runs as a move to another card does.
    if (const int precision = std::clamp(static_cast<int>(frame.settings[kModelPrecisionSetting][0]), 0, 2); precision != wantedPrecision)
    {
        wantedPrecision = precision;
        modelWidth = modelHeight = 0;
        lastInput.reset();
    }
    mostEstimates = std::clamp(static_cast<int>(frame.settings[kMostEstimatesSetting][0]), 0, 60);
    if (const double at = Seconds(); lastFrameAt >= 0)
    {
        // A pause, such as while the game loads, says nothing about the frame rate.
        const double between = std::min(at - lastFrameAt, 0.1);
        frameInterval = frameInterval > 0 ? frameInterval + (between - frameInterval) * 0.1 : between;
        lastFrameAt = at;
    }
    else
        lastFrameAt = at;
    Update(color.get(), frame.picture, LongestSide(frame), choice, frame.settings[kModelGpuWaitSetting][0]);
    if (motion)
    {
        ++framesSeen;
        if (anchorOffered && (anchorChanged || trackedPicture != frame.picture))
        {
            Track();
            trackedPicture = frame.picture;
            anchorChanged = false;
            ++tracked;
        }
        if (unfinished)
        {
            context->End(checks[*unfinished].finished.get());
            unfinished.reset();
        }
    }
    EndFrameTimer();
    // Effects read DEPTH after this, so this is how far it trails the picture when they do: how long ago its picture was
    // last shown, which is none while it still is, however long ago depth was made, as in a still scene.
    const double now = Seconds();
    if (busy && frame.picture == job.picture)
        jobShownAt = now;
    if (queued && frame.picture == queued->key.picture)
        queued->shownAt = now;
    if (publishedFrom >= 0)
    {
        if (frame.picture == publishedPicture)
            publishedShownAt = now;
        Record(kAge, (now - publishedShownAt) * 1000);
    }
    // Known only once the check of the estimate is read, a frame or two after it became DEPTH, so this runs that much
    // high just after each estimate.
    if (usableAt >= 0)
        Record(kSinceEstimate, (now - usableAt) * 1000);
    winrt::check_hresult(context->Signal(hostFence.get(), frame.signal));
    context->Flush();
}

// Notices a stage of the estimate in flight that goes on too long while the worker is inside it. Waiting for the other
// card is cancelled, which the worker sees within milliseconds. A stage inside a call the worker cannot leave, such as
// building the model or a driver that hangs, can only be reported; DEPTH keeps its last result meanwhile.
void Depth::WatchStall()
{
    const double now = Seconds();
    const Stall verdict = CheckStall(stage.load(), now - stageSince.load(), cancel ? now - cancelledAt : -1);
    if (verdict == Stall::Cancel && !cancel)
    {
        cancelledAt = now;
        cancel = true;
        Log(UNISHADE_LOG_INFO, "Giving up on the result %s has had for %.1f s.", otherName.c_str(), now - stageSince.load());
    }
    else if (verdict == Stall::Unresponsive && !unresponsive)
    {
        unresponsive = true;
        lastFailure = "Depth's worker has not come back from the graphics driver, so depth keeps its last result.";
        Log(UNISHADE_LOG_WARNING, "Depth's worker has been stuck for %.0f s in stage %d, inside a call it cannot leave. Depth keeps its last result, "
                                  "and closing Unishade waits for the call too.",
            now - stageSince.load(), static_cast<int>(stage.load()));
    }
}

// Gives up on the other card's run or its setting up, without publishing anything, and keeps the model off that card
// for a while, or for good when the card lacks something the model needs. The worker already retired what the other
// card was using.
void Depth::AbandonOther(const std::string& reason, bool permanent)
{
    done = false;
    busy = false;
    otherFailed = false;
    lastInput.reset();
    ++otherFailures;
    lastFailure = reason;
    placement.Fail(reason, Seconds(), permanent);
    Log(UNISHADE_LOG_WARNING, "%s Depth runs on Unishade's graphics card %s.", reason.c_str(), permanent ? "from now on" : "for now");
}

// Estimates depth for the frame on the worker and publishes the newest result to DEPTH. Frames that arrive while an
// estimate is in progress are skipped. The same picture again still publishes a completed result. A result made for
// other images, sizes or textures than the frame's is dropped, as depth_job.h says.
void Depth::Update(ID3D11Texture2D* source, uint64_t picture, int longest, GpuChoice choice, double limitMs)
{
    D3D11_TEXTURE2D_DESC desc{};
    source->GetDesc(&desc);
    if (busy)
    {
        if (!lastSeen || *lastSeen != picture)
            ++skipped;
        lastSeen = picture;
        if (!slowRequestLogged && Clock::now() - requestedAt >= std::chrono::seconds(2))
        {
            slowRequestLogged = true;
            LogState();
        }
        if (!done)
        {
            WatchStall();
            return;
        }
        if (failed)
            throw std::runtime_error(failure);
        if (otherFailed)
            AbandonOther(otherFailure, otherPermanent);
        // GetCompletedValue returns UINT64_MAX on a removed device. Only Unishade's card is left to finish here: the
        // worker queues the copy back only once it saw the other card's output.
        else if (jobValue && d3d12OutFence->GetCompletedValue() < jobValue + 1)
        {
            QueueNext(source, picture, desc, longest);
            return;
        }
        else
        {
            // With the next estimate handed over, the worker's figures are its, and those of this one were kept.
            const WorkerTimes times = queued ? queued->before : CaptureWorker();
            if (!queued)
            {
                done = false;
                busy = false;
            }
            latestEngine = times.engine;
            // Nothing is left to publish to after the device was lost.
            if (jobValue && slots[0].input && !D3D12Removed())
            {
                const JobKey now{ generation, picture, desc.Width, desc.Height, width, height, version, scene };
                if (!Publishable(job, now))
                {
                    ++discarded;
                    lastInput.reset();
                }
                else
                {
                    observedAt = Seconds();
                    Publish();
                    publishAt = Seconds();
                    // A job that never reached the model, such as one that only loaded it, has no call to split up.
                    if (requestAt >= 0 && times.runStartAt >= times.wokeAt && times.runEndAt >= times.runStartAt)
                    {
                        Record(kWake, (times.wokeAt - requestAt) * 1000);
                        Record(kBeforeRun, (times.runStartAt - times.wokeAt) * 1000);
                        Record(kRunCall, (times.runEndAt - times.runStartAt) * 1000);
                        Record(kAfterRun, (times.doneAt - times.runEndAt) * 1000);
                        Record(kNotice, (observedAt - times.doneAt) * 1000);
                    }
                    const double latency = std::chrono::duration<double, std::milli>(Clock::now() - requestedAt).count();
                    if (intervalCard != ModelCard())
                    {
                        if (!intervalCard.empty())
                            LogInterval();
                        intervalCard = ModelCard();
                    }
                    Record(kLatency, latency);
                    RecordRunTimes(jobSlot, times.workerMs);
                    placement.Observe(latency);
                    latencyAverage = latencyCount++ ? latencyAverage + (latency - latencyAverage) * Placement::kSmoothing : latency;
                    publishedAt = Seconds();
                    // A pause of seconds, such as a still picture, starts the stretch the rate is taken over again.
                    if (firstPublishedAt < 0 || publishedAt - lastPublishedAt > 2)
                    {
                        firstPublishedAt = publishedAt;
                        stretchCount = 0;
                    }
                    ++stretchCount;
                    lastPublishedAt = publishedAt;
                    publishedFrom = publishedAt - latency / 1000;
                    publishedPicture = job.picture;
                    publishedShownAt = jobShownAt;
                    publishedSerial = publishes;
                    ++rateCount;
                    if (publishedAt - rateSince >= 2)
                    {
                        updateRate = rateCount / (publishedAt - rateSince);
                        rateSince = publishedAt;
                        rateCount = 0;
                    }
                }
            }
            if (queued)
            {
                // The next estimate becomes the one in flight, unless the device that ran it was lost.
                if (D3D12Removed())
                {
                    done = false;
                    busy = false;
                }
                else
                {
                    job = queued->key;
                    jobValue = queued->value;
                    jobSlot = queued->slot;
                    jobNumber = queued->number;
                    requestAt = queued->requestAt;
                    requestedAt = queued->requestedAt;
                    jobShownAt = queued->shownAt;
                }
                queued.reset();
                if (busy)
                    return;
            }
        }
    }
    if (Clock::now() - statisticsSince >= kStatisticsInterval)
        LogInterval();

    // The shared textures and fence belong to the removed device. Asking for the model again makes the worker create a
    // new device first. CreateShared opens its fence after that.
    if (D3D12Removed())
    {
        ReleaseShared();
        fence = nullptr;
        outFence = nullptr;
        modelWidth = modelHeight = 0;
    }

    // Only between runs, so a run never has its model moved under it. Building the model again keeps DEPTH as it is
    // meanwhile, so moving it does not flash. While the other card still has work it was given, it is not used again.
    ChooseOther(wantedKind);
    placement.SetUnavailable(otherRetired ? otherName + " is still finishing work it was given." : otherUnavailable);
    const bool available = otherAdapter && !otherRetired;
    const bool other = placement.Decide(choice, limitMs, available, Seconds()) == Where::Other;
    if (other != requestOther)
    {
        Log(UNISHADE_LOG_INFO, "The model moves to %s%s%s", other ? otherName.c_str() : "Unishade's graphics card",
            placement.Reason().empty() ? "." : ": ", placement.Reason().c_str());
        requestOther = other;
        modelWidth = modelHeight = 0;
        lastInput.reset();
        latencyCount = modelCount = 0;
    }

    if (desc.Width != sourceWidth || desc.Height != sourceHeight || size != longest)
    {
        Resize(desc, longest);
        placement.Restart();
        latencyCount = modelCount = 0;
    }
    if (lastInput && *lastInput == picture)
        return;
    // The worker builds the model for each size, which tells what types it takes.
    if (modelWidth != width || modelHeight != height)
    {
        Request(0);
        return;
    }
    // Most estimates a second spaces inputs out from the last one, on the steady clock. A frame that comes too soon is
    // not prepared at all, so the next estimate starts from the newest frame once it may, and nothing waits. Images
    // with no depth yet, such as after a game or capture switch, are estimated at once.
    // Frames only come so often, so a frame within half of one of the limit takes it; otherwise the rate would fall
    // short of the limit by up to a frame each time.
    if (mostEstimates > 0 && publishedFrom >= 0 && lastJobAt >= 0 && Seconds() - lastJobAt < 1.0 / mostEstimates - frameInterval / 2)
    {
        ++heldBack;
        return;
    }
    if (slots[0].input && (halfInput != sharedHalfInput || halfOutput != sharedHalfOutput))
        ReleaseShared();
    if (!slots[0].input)
        CreateShared();

    // Nothing is in flight, so either slot is free; with the pipeline, taking turns keeps the order the same as with
    // one waiting.
    const size_t slot = pipeline ? 1 - jobSlot : 0;
    const uint64_t value = Prepare(source, slot);
    job = JobKey{ generation, picture, desc.Width, desc.Height, width, height, version, scene };
    lastSeen = picture;
    Request(value, slot);
    lastInput = picture;
}

// Moves the anchor into DEPTH by how far the whole picture moved since the anchor's frame: the frame now is shrunk to
// its luminance, compared with the anchor frame's at every shift Search tries, Pick takes the best, and with blocks
// BlockSearch finds each block's own motion around it, all on the graphics card, so nothing waits for it.
void Depth::Track()
{
    Stamp(kTrackStart);
    ID3D11ShaderResourceView* frameView = colorView.get();
    if (!frameView)
    {
        if (!currentCopy)
        {
            D3D11_TEXTURE2D_DESC copy{};
            slots[0].frameCopy->GetDesc(&copy);
            winrt::check_hresult(device->CreateTexture2D(&copy, nullptr, currentCopy.put()));
            winrt::check_hresult(device->CreateShaderResourceView(currentCopy.get(), nullptr, currentView.put()));
        }
        context->CopyResource(currentCopy.get(), color.get());
        frameView = currentView.get();
    }
    Stamp(kTrackCopyEnd);
    Dispatch(Shader::Luma, { frameView }, { nullptr, nullptr, nullptr, nullptr, nullptr, lumaTargets[1].get() }, (lumaWidth + 15) / 16, (lumaHeight + 15) / 16);
    Stamp(kTrackLumaEnd);
    if (fullSearch)
        Dispatch(Shader::Search, { nullptr, nullptr, nullptr, nullptr, lumaViews[0].get(), lumaViews[1].get() },
                 { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, scoresTarget.get() }, kShifts, 1);
    else
    {
        const UINT coarseWidth = std::max(lumaWidth / 2, 1u);
        const UINT coarseHeight = std::max(lumaHeight / 2, 1u);
        for (size_t i = 0; i < coarse.size(); ++i)
            Dispatch(Shader::Halve, { nullptr, nullptr, nullptr, nullptr, lumaViews[i].get() }, { nullptr, nullptr, nullptr, nullptr, nullptr, coarseTargets[i].get() },
                     (coarseWidth + 15) / 16, (coarseHeight + 15) / 16);
        Dispatch(Shader::SearchCoarse, { nullptr, nullptr, nullptr, nullptr, coarseViews[0].get(), coarseViews[1].get() },
                 { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, scoresTarget.get() }, kShifts, 1);
        Dispatch(Shader::SearchFine, { nullptr, nullptr, nullptr, nullptr, lumaViews[0].get(), lumaViews[1].get() },
                 { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, scoresTarget.get() }, kFineShifts, 1);
    }
    Stamp(kSearchEnd);
    Dispatch(fullSearch ? Shader::Pick : Shader::PickLevels, {}, { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, scoresTarget.get(), motionTarget.get() }, 1, 1);
    Stamp(kPickEnd);
    // With every copy still unread, this frame's verdict goes unread, which only delays finding a cut.
    if (MotionRead& read = motionReads[nextMotionRead]; read.staging && !read.pending)
    {
        const D3D11_BOX whole{ 0, 0, 0, 16, 1, 1 };
        context->CopySubresourceRegion(read.staging.get(), 0, 0, 0, 0, motionBuffer.get(), 0, &whole);
        read.pending = true;
        read.scene = scene;
        nextMotionRead = (nextMotionRead + 1) % motionReads.size();
    }
    if (blocks)
        Dispatch(Shader::BlockSearch, { nullptr, nullptr, nullptr, nullptr, lumaViews[0].get(), lumaViews[1].get() }, { nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, motionTarget.get() },
                 Blocks(), 1);
    Stamp(kBlocksEnd);
    Dispatch(blocks ? Shader::Reproject : Shader::ReprojectWhole,
             { nullptr, nullptr, nullptr, nullptr, lumaViews[0].get(), lumaViews[1].get(), motionView.get(), anchorView.get() }, { nullptr, nullptr, nullptr, depthTarget.get() },
             (sourceWidth + 15) / 16, (sourceHeight + 15) / 16);
    Stamp(kReprojectEnd);
}

// Copies the frame into a slot and makes the model's input and the guide from it, and returns the fence value they are
// ready at.
uint64_t Depth::Prepare(ID3D11Texture2D* source, size_t index)
{
    const Slot& slot = slots[index];
    Stamp(kCopyStart);
    context->CopyResource(slot.frameCopy.get(), source);
    Stamp(kCopyEnd);
    Dispatch(Shader::Preprocess, { slot.frameView.get() }, { slot.inputTarget.get(), nullptr, nullptr, nullptr, slot.guideTarget.get() }, (width + 15) / 16,
             (height + 15) / 16);
    Stamp(kPreprocessEnd);
    fenceValue += 2;
    winrt::check_hresult(context->Signal(fence.get(), fenceValue - 1));
    return fenceValue - 1;
}

// Hands the worker the next estimate while the one in flight is still on Unishade's card, so the model starts on it as
// soon as that one is done instead of after the main thread sees it, up to a frame later. One queue runs both, one after
// the other, and only one waits. With UNISHADE_DEPTH_PIPELINE=1 the frame is taken only once the estimate in flight is
// expected to be done before the next frame, so the input is no older than it would be without this; with 2, at once.
// Only on Unishade's card: on the other one the worker itself waits for each output.
void Depth::QueueNext(ID3D11Texture2D* source, uint64_t picture, const D3D11_TEXTURE2D_DESC& desc, int longest)
{
    if (!pipeline || queued || runsOnOther || requestOther || !jobValue || D3D12Removed() || (lastInput && *lastInput == picture))
        return;
    // Anything that would make the textures or the model again waits until nothing is in flight.
    if (desc.Width != sourceWidth || desc.Height != sourceHeight || size != longest || modelWidth != width || modelHeight != height ||
        !slots[0].input || halfInput != sharedHalfInput || halfOutput != sharedHalfOutput || generation != job.generation)
        return;
    const double now = Seconds();
    if (mostEstimates > 0 && now - lastJobAt < 1.0 / mostEstimates - frameInterval / 2)
        return;
    if (pipeline == 1 && (modelCount == 0 || now + frameInterval < requestAt + modelAverage / 1000))
        return;
    Queued next;
    next.before = CaptureWorker();
    next.slot = 1 - jobSlot;
    next.value = Prepare(source, next.slot);
    next.key = JobKey{ generation, picture, desc.Width, desc.Height, width, height, version, scene };
    next.requestAt = now;
    next.requestedAt = Clock::now();
    next.number = ++jobs;
    queued = next;
    ++pipelined;
    lastJobAt = now;
    lastInput = picture;
    lastSeen = picture;
    done = false;
    inputValue = next.value;
    inputSlot = next.slot;
    cancel = false;
    SetEvent(request);
}

Depth::WorkerTimes Depth::CaptureWorker() const
{
    return { wokeAt, runStartAt, runEndAt, workerDoneAt, workerMs.load(), jobEngine };
}

// What the controls under Depth's settings say: the graphics cards, where the model runs and why, and how depth is
// doing. Everything it reads belongs to the main thread or is atomic.
void Depth::Ui(const UnishadeUi& ui)
{
    ui.heading(&ui, "Graphics cards");
    for (size_t i = 0; i < adapters.size(); ++i)
    {
        const Adapter& listed = adapters[i];
        const char* kind = listed.software ? "software" : !listed.usable ? "no DirectX 12" : listed.integrated ? "built into the processor" : "dedicated";
        const char* role = listed.unishade                          ? "Unishade draws with it."
                           : listed.software                        ? "Drawn by the processor, so the model does not run on it."
                           : !listed.usable                         ? "The model cannot run on it."
                           : adapterObjects[i] == otherAdapter      ? "The model can move to it."
                                                                    : "The Other graphics card setting picks another card.";
        // What the system lets it use now, which can be less than it has while other programs hold some.
        char budget[96] = "";
        if (winrt::com_ptr<IDXGIAdapter3> current = adapterObjects[i].try_as<IDXGIAdapter3>())
        {
            DXGI_QUERY_VIDEO_MEMORY_INFO local{};
            if (SUCCEEDED(current->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local)))
                std::snprintf(budget, sizeof(budget), ", %llu of %llu MB in use", static_cast<unsigned long long>(local.CurrentUsage >> 20),
                              static_cast<unsigned long long>(local.Budget >> 20));
        }
        char line[512];
        std::snprintf(line, sizeof(line), "%s (%s%s): %s", listed.name.c_str(), kind, budget, role);
        ui.text(&ui, line);
    }
    // The cards the model can move to, to pick from when the setting asks for a picked one. Picking saves it at once.
    // None comes first, and stands for a saved card this computer no longer has, so the saved pick is only replaced
    // when the user picks another.
    if (otherKind == OtherKind::Picked && !testedOther)
    {
        std::string choices = "None";
        choices += '\0';
        std::vector<std::string> ids;
        int32_t value = 0;
        for (const Adapter& listed : adapters)
            if (!listed.unishade && !listed.software && listed.usable)
            {
                ids.push_back(AdapterId(listed));
                if (ids.back() == picked)
                    value = static_cast<int32_t>(ids.size());
                choices += listed.name + (listed.integrated ? " (built into the processor)" : " (dedicated)");
                choices += '\0';
            }
        choices += '\0';
        if (ids.empty())
            ui.text(&ui, "There is no other graphics card to pick.");
        else if (ui.choice(&ui, "Picked graphics card", &value, choices.c_str()))
        {
            picked = value > 0 ? ids[std::min(static_cast<size_t>(value), ids.size()) - 1] : std::string();
            pickedChanged = true;
            FILE* file = nullptr;
            if (_wfopen_s(&file, PickedFile().c_str(), L"w") == 0 && file)
            {
                std::fprintf(file, "%s\n", picked.c_str());
                std::fclose(file);
            }
            else
                lastFailure = "The graphics card picked could not be saved, so it has to be picked again when Unishade starts.";
        }
    }
    const std::string where = requestOther != runsOnOther
                                  ? "The model is moving to " + (requestOther ? otherName : std::string("Unishade's graphics card")) + "."
                                  : std::string("The model runs on ") + ModelCard() +
                                        (modelPrecision < 0                                   ? std::string(".")
                                         : std::string(modelPrecision == static_cast<int>(Precision::Full) ? ", with full-precision weights"
                                                                                                           : ", with half-precision weights") +
                                               (precisionTimed ? ", the faster on this card." : "."));
    ui.text(&ui, where.c_str());
    if (!placement.Reason().empty())
        ui.text(&ui, placement.Reason().c_str());
    char line[256];
    if (latencyCount)
    {
        if (modelCount)
            std::snprintf(line, sizeof(line), "Depth takes %.0f ms from frame to result, of which the model takes %.1f ms on its graphics card.",
                          latencyAverage, modelAverage);
        else
            std::snprintf(line, sizeof(line), "Depth takes %.0f ms from frame to result.", latencyAverage);
        ui.text(&ui, line);
    }
    if (publishedFrom >= 0)
    {
        std::snprintf(line, sizeof(line), "Depth updates %.1f times a second. The depth shown is from a frame %.0f ms old.", updateRate,
                      (Seconds() - publishedFrom) * 1000);
        ui.text(&ui, line);
    }
    if (total[kAge].Count())
    {
        std::snprintf(line, sizeof(line), "Effects get depth that trails the picture by %.0f ms on average and %.0f ms in 95%% of frames, by none once it stops.",
                      total[kAge].Mean(), total[kAge].Percentile(0.95));
        ui.text(&ui, line);
    }
    if (total[kCopy].Count() || total[kUpsample].Count())
    {
        const auto mean = [&](Figure figure) { return total[figure].Mean(); };
        std::snprintf(line, sizeof(line),
                      "On Unishade's graphics card, a new input takes %.2f ms to copy and %.2f ms to shrink, and a result %.2f ms to become DEPTH.",
                      mean(kCopy), mean(kPreprocess), mean(kPeak) + mean(kSmooth) + mean(kUpsample));
        ui.text(&ui, line);
    }
    if (runsOnOther && total[kAwait].Count())
    {
        if (total[kSend].Count())
            std::snprintf(line, sizeof(line), "The worker waits %.1f ms for the other card's result, and copies take %.2f ms there and %.2f ms back.",
                          total[kAwait].Mean(), total[kSend].Mean(), total[kReturn].Mean());
        else
            std::snprintf(line, sizeof(line), "The worker waits %.1f ms for the other card's result.", total[kAwait].Mean());
        ui.text(&ui, line);
    }
    if (discarded || otherFailures)
    {
        std::snprintf(line, sizeof(line), "Since starting: %llu results dropped as stale, %llu failures of the other card.", discarded, otherFailures);
        ui.text(&ui, line);
    }
    if (!lastFailure.empty())
    {
        const std::string text = "Last problem: " + lastFailure;
        ui.text(&ui, text.c_str());
    }
}

void Fill(char* error, size_t errorSize, const std::string& message)
{
    if (error && errorSize)
        std::snprintf(error, errorSize, "%s", message.c_str());
}

void* Create(const UnishadeHost* host, char* error, size_t errorSize)
{
    try
    {
        return new Depth(*host);
    }
    catch (const std::exception& e)
    {
        Fill(error, errorSize, e.what());
    }
    catch (const winrt::hresult_error& e)
    {
        Fill(error, errorSize, "Direct3D failed: " + winrt::to_string(e.message()));
    }
    return nullptr;
}

bool RunFrame(void* addon, const UnishadeFrame* frame, char* error, size_t errorSize)
{
    try
    {
        static_cast<Depth*>(addon)->Frame(*frame);
        return true;
    }
    catch (const std::exception& e)
    {
        Fill(error, errorSize, e.what());
    }
    catch (const winrt::hresult_error& e)
    {
        Fill(error, errorSize, "Direct3D failed: " + winrt::to_string(e.message()));
    }
    return false;
}

void Destroy(void* addon)
{
    delete static_cast<Depth*>(addon);
}

void RunUi(void* addon, const UnishadeUi* ui)
{
    static_cast<Depth*>(addon)->Ui(*ui);
}

const UnishadeAddon kAddon = {
    sizeof(UnishadeAddon),
    UNISHADE_API_VERSION,
    UNISHADE_WRITES_DEPTH,
    static_cast<uint32_t>(std::size(kSettings)),
    kSettings,
    sizeof(UnishadeSetting),
    Create,
    Destroy,
    RunFrame,
    nullptr,
    nullptr,
    RunUi,
};
} // namespace

extern "C" UNISHADE_ADDON_EXPORT const UnishadeAddon* UnishadeGetAddon(void)
{
    return &kAddon;
}
