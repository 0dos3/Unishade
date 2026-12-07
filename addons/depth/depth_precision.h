#pragma once

// Which of the model's two exports runs faster on a graphics card. Depth downloads the model with half-precision
// weights and with full-precision ones. Which is faster depends on the card and its driver, and the difference can be
// large either way, so Depth times both on a card once and remembers the faster for that card and driver. No graphics
// API, so tests can check it on every system.

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace depth
{
enum class Precision
{
    Half, // the export Depth always had, with float16 weights
    Full, // the float32 export
};

// Model precision under Depth's settings, in their order.
enum class PrecisionSetting
{
    Automatic, // the faster on the card, timed once
    Half,
    Full,
};

// What was measured on one card, as a line of the file Depth keeps it in: the card's identity, its driver's version,
// the model's size and a hash of the files that run it, then = and half or full. Two cards of the same model and driver
// share a line, since they run the model alike.
struct PrecisionChoice
{
    std::string card;
    Precision precision = Precision::Half;
};

// Reads the remembered choices, one a line. Lines that are not one are left out.
inline std::vector<PrecisionChoice> ParsePrecisionChoices(std::string_view text)
{
    std::vector<PrecisionChoice> choices;
    while (!text.empty())
    {
        const size_t end = text.find('\n');
        std::string_view line = text.substr(0, end);
        text = end == std::string_view::npos ? std::string_view() : text.substr(end + 1);
        if (!line.empty() && line.back() == '\r')
            line.remove_suffix(1);
        const size_t equals = line.rfind('=');
        if (equals == std::string_view::npos || equals == 0)
            continue;
        const std::string_view value = line.substr(equals + 1);
        if (value != "half" && value != "full")
            continue;
        choices.push_back({ std::string(line.substr(0, equals)), value == "full" ? Precision::Full : Precision::Half });
    }
    return choices;
}

inline std::string FormatPrecisionChoices(const std::vector<PrecisionChoice>& choices)
{
    std::string text;
    for (const PrecisionChoice& choice : choices)
        text += choice.card + (choice.precision == Precision::Full ? "=full\n" : "=half\n");
    return text;
}

inline const PrecisionChoice* FindPrecisionChoice(const std::vector<PrecisionChoice>& choices, std::string_view card)
{
    for (const PrecisionChoice& choice : choices)
        if (choice.card == card)
            return &choice;
    return nullptr;
}

// The most choices the file keeps. A new driver, model size or set of files makes a new line, so without a limit the
// lines that can no longer match would pile up.
constexpr size_t kMostPrecisionChoices = 32;

// Sets the choice for a card, in place of one it had, and keeps it last. The oldest choices go past the limit.
inline void RememberPrecision(std::vector<PrecisionChoice>& choices, const std::string& card, Precision precision)
{
    choices.erase(std::remove_if(choices.begin(), choices.end(), [&](const PrecisionChoice& choice) { return choice.card == card; }),
                  choices.end());
    choices.push_back({ card, precision });
    if (choices.size() > kMostPrecisionChoices)
        choices.erase(choices.begin(), choices.end() - kMostPrecisionChoices);
}

// FNV-1a over some bytes, carried on from hash, which tells files apart cheaply. It is not a check against tampering:
// Unishade checks every file's SHA-256 when it downloads it.
inline uint64_t Fnv1a(std::string_view bytes, uint64_t hash = 14695981039346656037ull)
{
    for (const char byte : bytes)
    {
        hash ^= static_cast<unsigned char>(byte);
        hash *= 1099511628211ull;
    }
    return hash;
}

// The middle of a set of times.
inline double MedianOf(std::vector<double> times)
{
    if (times.empty())
        return 0;
    std::sort(times.begin(), times.end());
    const size_t middle = times.size() / 2;
    return times.size() % 2 ? times[middle] : (times[middle - 1] + times[middle]) / 2;
}

// Full precision only when it is faster by more than the noise between runs, so a card where both take as long keeps
// the export Depth always ran, whose file is half the size.
inline Precision Faster(double halfMs, double fullMs)
{
    return fullMs < halfMs * 0.95 ? Precision::Full : Precision::Half;
}

// One export as it was timed: whether it built, ran and returned depth that can be used, and how long it took.
struct PrecisionTrial
{
    bool usable = false;
    double ms = 0;
};

// The faster of two exports that both work. When only one works, that one, and half precision when neither does, which
// then fails as it always would.
inline Precision PickPrecision(const PrecisionTrial& half, const PrecisionTrial& full)
{
    if (half.usable && full.usable)
        return Faster(half.ms, full.ms);
    return full.usable ? Precision::Full : Precision::Half;
}
} // namespace depth
