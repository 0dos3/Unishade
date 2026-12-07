#pragma once

// What the Depth add-on does the same on every system: its settings, the size depth is estimated at, and the numbers
// and functions its shaders share. depth_addon.cpp is the add-on on Windows, depth_addon_macos.mm on macOS.

#include <unishade_addon.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iterator>

// A macro, so Windows can make a wide string of it.
#define DEPTH_MODEL_FILE "depth-anything-v2-small.onnx"

namespace depth
{
// The longest side of the picture depth is estimated from, for each choice of Detail, in the multiples of 14 Depth
// Anything V2 expects.
constexpr int kSizes[] = { 924, 518, 392, 266 };
// The shortest the other side may be: 16 of the model's patches, which Medium gives a 16:9 frame. With fewer than 14,
// as Low gave one, the model returns a blur that does not follow the picture, and with fewer than 16 the farthest
// things stop short of the far plane. A smaller picture is stretched to it.
constexpr int kShortestSide = 224;
constexpr auto kStatisticsInterval = std::chrono::seconds(30);

inline const UnishadeSetting kSettings[] = {
    { "Detail", "Detail", UNISHADE_SETTING_CHOICE, { 1 }, 0, 3, "Ultra\0High\0Medium\0Low\0",
      "Depth is estimated from a smaller picture. Lower is faster, and effects that use depth lose fine detail." },
#ifdef _WIN32
    // Only Windows can move the model, since Core ML on macOS picks its own hardware. Their order is depth::GpuChoice's.
    { "ModelGpu", "Run the model on", UNISHADE_SETTING_CHOICE, { 0 }, 0, 2,
      "Unishade's graphics card\0Another graphics card when it keeps up\0Another graphics card\0",
      "Another graphics card, such as the one built into the processor, can estimate depth so the one that draws the game "
      "has less to do. Its depth arrives a little later.",
      "Second graphics card" },
    { "ModelGpuWait", "Longest wait for depth", UNISHADE_SETTING_SLIDER, { 250 }, 50, 1000, nullptr,
      "With \"when it keeps up\", the model goes back to Unishade's graphics card when depth takes longer than this from "
      "frame to result on the other one.",
      "Second graphics card", "ms" },
    // Their order is depth::OtherKind's.
    { "OtherGpu", "Other graphics card", UNISHADE_SETTING_CHOICE, { 0 }, 0, 3,
      "Automatic\0The one built into the processor\0A dedicated one\0The one picked below\0",
      "Which card the model moves to. Automatic takes a dedicated card when there is one besides Unishade's, otherwise "
      "the one built into the processor. A card built into the processor costs the game least where Unishade's card is "
      "busiest, but shares the processor's memory and power.",
      "Second graphics card" },
    // Only Windows downloads both exports of the model. Their order is depth::PrecisionSetting's.
    { "ModelPrecision", "Model precision", UNISHADE_SETTING_CHOICE, { 0 }, 0, 2, "Automatic\0Half\0Full\0",
      "Which export of the model runs. Automatic times both the first time the model runs on a graphics card and keeps "
      "the faster. Both estimate the same depth." },
    // Windows only so far, since the add-on on macOS schedules its model apart.
    { "MostEstimates", "Most estimates a second", UNISHADE_SETTING_INTEGER, { 10 }, 0, 60, nullptr,
      "Depth estimates no more often than this, which leaves more of the graphics card to the game. 0 estimates as often "
      "as the model can. A picture that stops changing is never estimated again, whatever this is." },
#endif
};

#ifdef _WIN32
constexpr int kModelGpuSetting = 1;
constexpr int kModelGpuWaitSetting = 2;
constexpr int kOtherGpuSetting = 3;
constexpr int kModelPrecisionSetting = 4;
constexpr int kMostEstimatesSetting = 5;
#endif

// The longest side of the model's input for the frame's Detail setting.
inline int LongestSide(const UnishadeFrame& frame)
{
    return kSizes[std::clamp(static_cast<int>(frame.settings[0][0]), 0, static_cast<int>(std::size(kSizes)) - 1)];
}

// The model's input size for a frame, which follows the frame's aspect ratio.
struct ModelSize
{
    int width = 0;
    int height = 0;
};

inline ModelSize ModelSizeFor(uint32_t frameWidth, uint32_t frameHeight, int longest)
{
    const bool landscape = frameWidth >= frameHeight;
    const float ratio = landscape ? static_cast<float>(frameHeight) / frameWidth : static_cast<float>(frameWidth) / frameHeight;
    const int shortSide = std::max(kShortestSide, static_cast<int>(std::lround(longest * ratio / 14)) * 14);
    return landscape ? ModelSize{ longest, shortSide } : ModelSize{ shortSide, longest };
}

// HLSL and the Metal shading language both take this once CONSTANT is defined: static const in HLSL, constant in Metal.
constexpr char kShaderShared[] = R"(
// ImageNet's mean and deviation, which the model's input is normalized with.
CONSTANT float3 Mean = float3(0.485, 0.456, 0.406);
CONSTANT float3 Std = float3(0.229, 0.224, 0.225);
// How far the depth scale moves towards a new estimate's in PeakSeconds, so the whole image does not pulse when
// something close enters or leaves the view. It follows time rather than estimates, so it settles as fast whether
// estimates come a few or many times a second.
CONSTANT float PeakSmoothing = 0.2;
CONSTANT float PeakSeconds = 0.1;
// Unishade's RESHADE_DEPTH_LINEARIZATION_FAR_PLANE.
CONSTANT float FarPlane = 1000.0;
// The model only knows how far things are relative to each other. The nearest thing in view is put at this fraction
// of the far plane, and anything more than 1 / Nearest times farther than it on the far plane.
CONSTANT float Nearest = 0.01;
// How far, in model pixels and in color, an output value reaches when upsampled.
CONSTANT float SpatialSigma = 1.0;
CONSTANT float ColorSigma = 0.1;

// How much an output value counts in the joint bilateral upsample: by how far it is, in model pixels, and by how close
// the color it was estimated from is to this pixel's, so depth edges follow the frame's edges instead of blurring
// across them. Values that match no color still count a little, by distance alone.
float Weight(float2 offset, float3 difference)
{
    return exp(-dot(offset, offset) / (2 * SpatialSigma * SpatialSigma)) *
           (exp(-dot(difference, difference) / (2 * ColorSigma * ColorSigma)) + 1e-3f);
}

// The share of the way the depth scale moves towards a new estimate's, seconds after the last estimate.
float PeakBlend(float seconds)
{
    return 1 - pow(1 - PeakSmoothing, seconds / PeakSeconds);
}

// DEPTH for an output value divided by the smoothed peak. The output is inverse depth, so distance goes with its
// reciprocal, which also keeps flat surfaces flat. It is stored as the non-linear depth ReShade linearizes by default:
// linear = z / (far - z * (far - 1)), solved for z.
float StoredDepth(float closeness)
{
    float distance01 = Nearest / max(closeness, Nearest);
    // Rounding can leave the far plane a hair above 1, outside what depth holds.
    return min(distance01 * FarPlane / (1 + distance01 * (FarPlane - 1)), 1.0f);
}
)";
} // namespace depth
