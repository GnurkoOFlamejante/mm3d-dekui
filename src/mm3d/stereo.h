// Copyright 2026 MM3D presentation contributors
// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>

// Side-by-side stereoscopic 3D for DekUI.
//
// Majora's Mask 3D renders a real right eye whenever the 3DS 3D slider is
// above zero. Azahar already presents those two eyes side by side; DekUI adds
// its own composition on top (bottom-screen panels, minimap, notebook copy,
// settings GUI). That composition is authored in a single "mono" coordinate
// space. These helpers map that space into each eye of the final frame so
// every DekUI layer is drawn once per eye, at screen depth.
namespace MM3D::Stereo {

// Player-facing modes. Values match Settings::StereoRenderOption for the
// supported subset, so they are stored directly in Azahar's render_3d setting.
enum class Mode : int {
    Off = 0,
    HalfSideBySide = 1, // Each eye squeezed into half the frame (3D TVs, most players).
    FullSideBySide = 2, // Each eye keeps its own aspect in half the frame (VR / viewers).
};

inline constexpr int DefaultDepth = 50; // Percent of the 3DS 3D slider.
inline constexpr int MinDepth = 5;
inline constexpr int MaxDepth = 100;

inline constexpr bool Supported(int mode) {
    return mode == int(Mode::HalfSideBySide) || mode == int(Mode::FullSideBySide);
}
inline constexpr int ClampDepth(int depth) {
    return std::clamp(depth, MinDepth, MaxDepth);
}
// Azahar stores the slider in factor_3d, which defaults to 0. DekUI treats 0
// as "never chosen" so turning 3D on starts at a comfortable depth.
inline constexpr int EffectiveDepth(unsigned factor_3d) {
    return factor_3d == 0 ? DefaultDepth : ClampDepth(int(std::min(factor_3d, 100u)));
}
// 3D slider percentage reported to the game. Outside a supported side-by-side
// mode the slider stays at zero, so the game keeps its native mono path (and its
// 2x supersampled 480x400 top render) instead of drawing an eye nobody sees.
inline constexpr unsigned SliderFactor(int mode, unsigned factor_3d) {
    return Supported(mode) ? unsigned(EffectiveDepth(factor_3d)) : 0u;
}

// Stereo mode of the composition the Vulkan presenter drew most recently.
// Written by the presenter, read by the host GUI to place itself in both eyes.
inline std::atomic<int> presented{int(Mode::Off)};

struct Eye {
    float scale_x = 1.f;
    float offset_x = 0.f;
};

inline constexpr unsigned EyeCount(int mode) {
    return Supported(mode) ? 2u : 1u;
}
// frame_width is the full output width (FramebufferLayout::width) in both
// side-by-side modes. Azahar lays out half SBS across the whole frame and halves
// it while drawing; full SBS is laid out in half the frame and copied across.
inline constexpr Eye EyeTransform(int mode, unsigned frame_width, unsigned eye) {
    if (!Supported(mode)) return {};
    return {mode == int(Mode::HalfSideBySide) ? .5f : 1.f,
            eye ? float(frame_width) * .5f : 0.f};
}
// Width of the mono composition space for a frame.
inline constexpr unsigned MonoWidth(int mode, unsigned frame_width) {
    return mode == int(Mode::FullSideBySide) ? frame_width / 2 : frame_width;
}
inline constexpr float ToEye(const Eye& eye, float x) {
    return x * eye.scale_x + eye.offset_x;
}
// Map a host pointer position in frame pixels back to mono space, whichever eye
// it falls in, so both copies of the GUI respond to the mouse.
inline float FromFrame(int mode, unsigned frame_width, float x) {
    if (!Supported(mode) || frame_width < 2) return x;
    const float half = float(frame_width) * .5f;
    const Eye eye = EyeTransform(mode, frame_width, x >= half ? 1u : 0u);
    return (x - eye.offset_x) / eye.scale_x;
}

// Horizontal span [left, left+width) in mono pixels mapped to eye pixels and
// clipped to that eye's half of the frame. Returns {left, width}.
inline std::array<int, 2> SpanToEye(int mode, unsigned frame_width, unsigned eye_index,
                                    int left, int width) {
    if (!Supported(mode)) return {left, std::max(0, width)};
    const Eye eye = EyeTransform(mode, frame_width, eye_index);
    const float half = float(frame_width) * .5f;
    const float lo = eye.offset_x, hi = eye.offset_x + half;
    const float l = std::clamp(ToEye(eye, float(left)), lo, hi);
    const float r = std::clamp(ToEye(eye, float(left + std::max(0, width))), l, hi);
    const int out_left = int(std::floor(l));
    return {out_left, std::max(0, int(std::ceil(r)) - out_left)};
}

// Row-major orthographic projection used by the Vulkan present shaders, with
// the eye mapping folded in. Eye{} reproduces MakeOrthographicMatrix exactly.
inline constexpr std::array<float, 16> Orthographic(unsigned width, unsigned height,
                                                     const Eye& eye) {
    // clang-format off
    return {2.f * eye.scale_x / float(width), 0.f, 0.f, -1.f + 2.f * eye.offset_x / float(width),
            0.f,                              2.f / float(height), 0.f, -1.f,
            0.f,                              0.f, 1.f, 0.f,
            0.f,                              0.f, 0.f, 1.f};
    // clang-format on
}

} // namespace MM3D::Stereo
