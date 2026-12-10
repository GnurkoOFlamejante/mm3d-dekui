// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <mutex>

// Controller rumble in the spirit of the N64 Rumble Pak. The 3DS has no motor,
// so MM3D makes no rumble requests; the mod rebuilds them from what it can see:
// damage to Link (from the game's health routine) and the game's camera shakes
// (earthquakes, explosions, boss stomps, Goron pounds). The SDL input thread
// sends the current request to every connected controller.
namespace MM3D::Rumble {
inline std::atomic<bool> enabled{true};
inline std::atomic<float> strength{1.f}; // 0..2

struct Options {
    bool enabled = true;
    float strength = 1.f;
};
inline Options Sanitize(Options o) {
    if (!std::isfinite(o.strength)) o.strength = 1.f;
    o.strength = std::clamp(o.strength, 0.f, 2.f);
    return o;
}
inline void Apply(Options o) {
    o = Sanitize(o);
    enabled = o.enabled;
    strength = o.strength;
}
inline Options Get() { return Sanitize({enabled.load(), strength.load()}); }

inline std::int64_t NowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// What the motors should do now. `serial` changes whenever a new pulse arrives,
// so the input thread knows to send it.
struct Request {
    float low = 0, high = 0;   // 0..1, the heavy and the light motor
    std::int64_t until_ms = 0; // when it stops
    std::uint32_t serial = 0;
};
inline std::mutex mutex;
inline Request current;

// Starts a pulse. A weaker pulse does not cut a stronger one short; a stronger
// one takes over at once.
inline void Pulse(float low, float high, int duration_ms, std::int64_t now = NowMs()) {
    const auto o = Get();
    if (!o.enabled || o.strength <= 0) return;
    low = std::clamp(low * o.strength, 0.f, 1.f);
    high = std::clamp(high * o.strength, 0.f, 1.f);
    if (low <= 0 && high <= 0) return;
    std::scoped_lock lock{mutex};
    const bool running = current.until_ms > now;
    if (running && current.low >= low && current.high >= high) {
        current.until_ms = std::max(current.until_ms, now + duration_ms);
    } else {
        current.low = running ? std::max(current.low, low) : low;
        current.high = running ? std::max(current.high, high) : high;
        current.until_ms = std::max(running ? current.until_ms : 0, now + std::int64_t(duration_ms));
    }
    ++current.serial;
}
inline Request Current() {
    std::scoped_lock lock{mutex};
    return current;
}

// Damage in sixteenths of a heart. Like the N64 game, every hit is felt; bigger
// hits are stronger and longer.
inline void Damage(std::uint32_t sixteenths, std::int64_t now = NowMs()) {
    if (!sixteenths) return;
    const float hearts = float(sixteenths) / 16.f;
    const float power = std::clamp(.55f + .2f * hearts, .55f, 1.f);
    Pulse(power, power * .5f, int(220 + 160 * std::min(hearts, 2.f)), now);
}

// Camera shake: the camera jumping back and forth from one frame to the next.
// Ordinary camera moves keep going the same way; a quake reverses every frame.
class ShakeDetector {
public:
    // The world camera's position, once per guest frame. Returns the shake
    // strength 0..1 seen this frame.
    float Observe(std::uint64_t frame, const std::array<float, 3>& eye, std::int64_t now = NowMs()) {
        if (frame == last_frame) return 0;
        if (frame != last_frame + 1) count = 0; // a gap: start over
        last_frame = frame;
        eyes[2] = eyes[1];
        eyes[1] = eyes[0];
        eyes[0] = eye;
        count = std::min(count + 1, 3u);
        recent = recent << 1;
        if (count < 3) return 0;
        std::array<float, 3> a{}, b{};
        for (unsigned i = 0; i < 3; ++i) {
            a[i] = eyes[0][i] - eyes[1][i];
            b[i] = eyes[1][i] - eyes[2][i];
        }
        const float la = std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        const float lb = std::sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
        const float dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        // Reversal of at least a little, and not a cut to another place.
        const float size = std::min(la, lb);
        const bool reversed = size > 1.f && std::max(la, lb) < 300.f && dot < -.3f * la * lb;
        if (!reversed) return 0;
        recent |= 1u;
        // Two reversals within the last four frames make a shake.
        if (std::popcount(recent & 15u) < 2) return 0;
        const float shake = std::clamp(size / 14.f, .2f, .8f);
        Pulse(shake, shake * .6f, 140, now);
        return shake;
    }

private:
    std::array<std::array<float, 3>, 3> eyes{};
    std::uint64_t last_frame = ~std::uint64_t{0};
    unsigned count = 0;
    unsigned recent = 0;
};
inline ShakeDetector shake;
} // namespace MM3D::Rumble
