// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include "mm3d/camera_midpoint.h"
#include "mm3d/depth_of_field.h"

// Colour grading, sharpening and camera motion blur, applied to the world image
// before the HUD. They need no ray tracing.
namespace MM3D::PostEffects {
struct Options {
    float contrast = 1.f;    // 0.5..1.5
    float saturation = 1.f;  // 0..2
    float warmth = 0.f;      // -1 (cool) .. 1 (warm)
    float vignette = 0.f;    // 0..1
    float sharpen = 0.f;     // 0..1
    float motion_blur = 0.f; // 0..1, share of the camera's motion over one frame
};
inline std::atomic<float> contrast{1.f}, saturation{1.f}, warmth{0.f}, vignette{0.f}, sharpen{0.f},
    motion_blur{0.f};

struct Preset {
    const char* name;
    float contrast, saturation, warmth, vignette;
};
inline constexpr std::array<Preset, 6> Presets{{{"Neutral", 1.f, 1.f, 0.f, 0.f},
                                                {"Vivid", 1.12f, 1.3f, 0.f, .15f},
                                                {"Warm", 1.05f, 1.05f, .35f, .2f},
                                                {"Cool", 1.05f, .95f, -.3f, .2f},
                                                {"Cinematic", 1.18f, .85f, .12f, .4f},
                                                {"Faded", .85f, .75f, .05f, .1f}}};

inline Options Sanitize(Options o) {
    o.contrast = DepthOfField::Bounded(o.contrast, .5f, 1.5f, 1.f);
    o.saturation = DepthOfField::Bounded(o.saturation, 0.f, 2.f, 1.f);
    o.warmth = DepthOfField::Bounded(o.warmth, -1.f, 1.f, 0.f);
    o.vignette = DepthOfField::Bounded(o.vignette, 0.f, 1.f, 0.f);
    o.sharpen = DepthOfField::Bounded(o.sharpen, 0.f, 1.f, 0.f);
    o.motion_blur = DepthOfField::Bounded(o.motion_blur, 0.f, 1.f, 0.f);
    return o;
}
inline void Apply(Options o) {
    o = Sanitize(o);
    contrast = o.contrast;
    saturation = o.saturation;
    warmth = o.warmth;
    vignette = o.vignette;
    sharpen = o.sharpen;
    motion_blur = o.motion_blur;
}
inline Options Get() {
    return Sanitize({contrast.load(), saturation.load(), warmth.load(), vignette.load(),
                     sharpen.load(), motion_blur.load()});
}
// Whether anything would change the image.
inline bool Active(const Options& o) {
    return std::abs(o.contrast - 1.f) > 1e-3f || std::abs(o.saturation - 1.f) > 1e-3f ||
           std::abs(o.warmth) > 1e-3f || o.vignette > 1e-3f || o.sharpen > 1e-3f ||
           o.motion_blur > 1e-3f;
}
inline bool Active() { return Active(Get()); }

// Camera motion over one frame, scaled by the blur strength, as a rotation
// quaternion (x, y, z, w) and a translation, taking this frame's camera space
// to the previous frame's. `now` and `before` are camera-to-world transforms.
struct Motion {
    std::array<float, 4> rotation{0, 0, 0, 1};
    std::array<float, 3> translation{};
};
inline Motion BlurMotion(const CameraMidpoint::Matrix& now, const CameraMidpoint::Matrix& before,
                         float strength) {
    // Relative transform R = before^T * now, t = before^T * (t_now - t_before).
    double r[3][3]{}, t[3]{};
    for (unsigned i = 0; i < 3; ++i) {
        for (unsigned j = 0; j < 3; ++j)
            for (unsigned k = 0; k < 3; ++k) r[i][j] += before[k][i] * now[k][j];
        for (unsigned k = 0; k < 3; ++k) t[i] += before[k][i] * (now[k][3] - before[k][3]);
    }
    // Rotation matrix to quaternion.
    double q[4];
    const double trace = r[0][0] + r[1][1] + r[2][2];
    if (trace > 0) {
        const double s = std::sqrt(trace + 1.0) * 2;
        q[3] = .25 * s;
        q[0] = (r[2][1] - r[1][2]) / s;
        q[1] = (r[0][2] - r[2][0]) / s;
        q[2] = (r[1][0] - r[0][1]) / s;
    } else if (r[0][0] > r[1][1] && r[0][0] > r[2][2]) {
        const double s = std::sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2;
        q[3] = (r[2][1] - r[1][2]) / s;
        q[0] = .25 * s;
        q[1] = (r[0][1] + r[1][0]) / s;
        q[2] = (r[0][2] + r[2][0]) / s;
    } else if (r[1][1] > r[2][2]) {
        const double s = std::sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2;
        q[3] = (r[0][2] - r[2][0]) / s;
        q[0] = (r[0][1] + r[1][0]) / s;
        q[1] = .25 * s;
        q[2] = (r[1][2] + r[2][1]) / s;
    } else {
        const double s = std::sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2;
        q[3] = (r[1][0] - r[0][1]) / s;
        q[0] = (r[0][2] + r[2][0]) / s;
        q[1] = (r[1][2] + r[2][1]) / s;
        q[2] = .25 * s;
    }
    if (q[3] < 0)
        for (auto& c : q) c = -c;
    // Scale the turn's angle and the move by the strength.
    const double half = std::acos(std::clamp(q[3], -1.0, 1.0));
    const double axis = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
    Motion m;
    // A camera cut is not motion: more than 35 degrees or 300 units in one frame.
    if (half > .3054 || t[0] * t[0] + t[1] * t[1] + t[2] * t[2] > 300.0 * 300.0) return m;
    if (axis > 1e-12) {
        const double scaled = half * strength;
        for (unsigned i = 0; i < 3; ++i) m.rotation[i] = float(q[i] / axis * std::sin(scaled));
        m.rotation[3] = float(std::cos(scaled));
    }
    for (unsigned i = 0; i < 3; ++i) m.translation[i] = float(t[i] * strength);
    return m;
}
// Mirror of the shader's rotation, for checks.
inline std::array<float, 3> Rotate(const std::array<float, 4>& q, const std::array<float, 3>& v) {
    const std::array<float, 3> c1{q[1] * v[2] - q[2] * v[1] + q[3] * v[0],
                                  q[2] * v[0] - q[0] * v[2] + q[3] * v[1],
                                  q[0] * v[1] - q[1] * v[0] + q[3] * v[2]};
    return {v[0] + 2 * (q[1] * c1[2] - q[2] * c1[1]), v[1] + 2 * (q[2] * c1[0] - q[0] * c1[2]),
            v[2] + 2 * (q[0] * c1[1] - q[1] * c1[0])};
}
} // namespace MM3D::PostEffects
