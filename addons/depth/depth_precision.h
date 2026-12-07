#pragma once

// Which of the model's two exports runs faster on a graphics card. Depth downloads the model with half-precision
// weights and with full-precision ones. Which is faster depends on the card and its driver, and the difference can be
// large either way, so Depth times both on a card once and remembers the faster for that card and driver. No graphics
// API, so tests can check it on every system.

#include <algorithm>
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

// What was measured on one card with one driver, as a line of the file Depth keeps it in: the card's identity and driver
// version, then = and half or full.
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

// Sets the choice for a card, in place of one it had.
inline void RememberPrecision(std::vector<PrecisionChoice>& choices, const std::string& card, Precision precision)
{
    for (PrecisionChoice& choice : choices)
        if (choice.card == card)
        {
            choice.precision = precision;
            return;
        }
    choices.push_back({ card, precision });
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
// the export with half the memory.
inline Precision Faster(double halfMs, double fullMs)
{
    return fullMs < halfMs * 0.95 ? Precision::Full : Precision::Half;
}
} // namespace depth
