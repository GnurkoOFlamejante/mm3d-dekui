// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>

// The game draws its own character shadows as dark, see-through patches lying
// flat on the ground. With ray-traced shadows on they double up, so the renderer
// can leave them out. These helpers decide from a draw's state whether it is one:
// the draw's texture combiner is evaluated on the CPU at a few points of the
// patch, and the patch must be small, flat and lying roughly level.
namespace MM3D::GroundShadows {

using Color = std::array<float, 4>;

// One PICA texture-combiner stage, raw registers (hardware bit layout).
struct Stage {
    std::uint32_t sources = 0, modifiers = 0, ops = 0, constant = 0, scales = 0;
};

// Values the combiner reads. Anything that cannot be known is left white, so an
// unknown input never makes a draw look darker than it is.
struct Inputs {
    Color primary{1, 1, 1, 1};            // interpolated vertex colour
    Color lighting_primary{1, 1, 1, 1};   // fragment lighting
    Color lighting_secondary{1, 1, 1, 1};
    std::array<Color, 4> textures{{{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}};
    Color buffer{0, 0, 0, 0};             // initial combiner buffer colour
    unsigned buffer_update_rgb = 0;       // stages 0..3 writing the buffer, bit per stage
    unsigned buffer_update_alpha = 0;
};

inline float Byte(std::uint32_t packed, unsigned shift) {
    return float((packed >> shift) & 255u) / 255.f;
}
inline unsigned Field(std::uint32_t packed, unsigned shift, unsigned bits) {
    return (packed >> shift) & ((1u << bits) - 1u);
}
inline float Luma(const Color& c) {
    return c[0] * .299f + c[1] * .587f + c[2] * .114f;
}

inline Color Evaluate(const std::array<Stage, 6>& stages, const Inputs& in) {
    Color output{0, 0, 0, 0}, buffer{0, 0, 0, 0}, next = in.buffer;
    for (unsigned i = 0; i < stages.size(); ++i) {
        const Stage& s = stages[i];
        const Color constant{Byte(s.constant, 0), Byte(s.constant, 8), Byte(s.constant, 16),
                             Byte(s.constant, 24)};
        const auto source = [&](unsigned id) -> Color {
            switch (id) {
            case 0x0: return in.primary;
            case 0x1: return in.lighting_primary;
            case 0x2: return in.lighting_secondary;
            case 0x3: case 0x4: case 0x5: case 0x6: return in.textures[id - 3];
            case 0xd: return buffer;
            case 0xe: return constant;
            case 0xf: return output;
            default: return {0, 0, 0, 0};
            }
        };
        const auto color_modified = [](unsigned m, const Color& v) -> std::array<float, 3> {
            switch (m) {
            case 0x1: return {1 - v[0], 1 - v[1], 1 - v[2]};
            case 0x2: return {v[3], v[3], v[3]};
            case 0x3: return {1 - v[3], 1 - v[3], 1 - v[3]};
            case 0x4: return {v[0], v[0], v[0]};
            case 0x5: return {1 - v[0], 1 - v[0], 1 - v[0]};
            case 0x8: return {v[1], v[1], v[1]};
            case 0x9: return {1 - v[1], 1 - v[1], 1 - v[1]};
            case 0xc: return {v[2], v[2], v[2]};
            case 0xd: return {1 - v[2], 1 - v[2], 1 - v[2]};
            default: return {v[0], v[1], v[2]};
            }
        };
        const auto alpha_modified = [](unsigned m, const Color& v) -> float {
            switch (m) {
            case 0x1: return 1 - v[3];
            case 0x2: return v[0];
            case 0x3: return 1 - v[0];
            case 0x4: return v[1];
            case 0x5: return 1 - v[1];
            case 0x6: return v[2];
            case 0x7: return 1 - v[2];
            default: return v[3];
            }
        };
        const auto combine = [](unsigned op, float a, float b, float c) -> float {
            switch (op) {
            case 0: return a;
            case 1: return a * b;
            case 2: return std::min(a + b, 1.f);
            case 3: return std::clamp(a + b - 128.f / 255.f, 0.f, 1.f);
            case 4: return a * c + b * (1 - c);
            case 5: return std::max(a - b, 0.f);
            case 8: return std::min(a * b + c, 1.f);
            case 9: return std::min(a + b, 1.f) * c;
            default: return a;
            }
        };
        // On the first stage, "previous" colour inputs read the third source.
        unsigned c1 = Field(s.sources, 0, 4), c2 = Field(s.sources, 4, 4);
        const unsigned c3 = Field(s.sources, 8, 4);
        if (i == 0 && c1 == 0xf) c1 = c3;
        if (i == 0 && c2 == 0xf) c2 = c3;
        const auto a = color_modified(Field(s.modifiers, 0, 4), source(c1));
        const auto b = color_modified(Field(s.modifiers, 4, 4), source(c2));
        const auto c = color_modified(Field(s.modifiers, 8, 4), source(c3));
        const unsigned color_op = Field(s.ops, 0, 4), alpha_op = Field(s.ops, 16, 4);
        std::array<float, 3> rgb{};
        if (color_op == 6 || color_op == 7) {
            float dot = 0;
            for (unsigned k = 0; k < 3; ++k) dot += (a[k] - .5f) * (b[k] - .5f);
            rgb.fill(std::clamp(4 * dot, 0.f, 1.f));
        } else {
            for (unsigned k = 0; k < 3; ++k) rgb[k] = combine(color_op, a[k], b[k], c[k]);
        }
        float alpha;
        if (color_op == 7) {
            alpha = rgb[0];
        } else {
            alpha = combine(alpha_op,
                            alpha_modified(Field(s.modifiers, 12, 3), source(Field(s.sources, 16, 4))),
                            alpha_modified(Field(s.modifiers, 16, 3), source(Field(s.sources, 20, 4))),
                            alpha_modified(Field(s.modifiers, 20, 3), source(Field(s.sources, 24, 4))));
        }
        const unsigned cs = Field(s.scales, 0, 2), as = Field(s.scales, 16, 2);
        const float color_scale = cs < 3 ? float(1u << cs) : 1.f;
        const float alpha_scale = as < 3 ? float(1u << as) : 1.f;
        for (unsigned k = 0; k < 3; ++k) output[k] = std::min(1.f, rgb[k] * color_scale);
        output[3] = std::min(1.f, alpha * alpha_scale);
        buffer = next;
        if (i < 4 && (in.buffer_update_rgb >> i & 1u))
            for (unsigned k = 0; k < 3; ++k) next[k] = output[k];
        if (i < 4 && (in.buffer_update_alpha >> i & 1u)) next[3] = output[3];
    }
    return output;
}

// Dark wherever it shows, and clearly showing somewhere: drawing it darkens the
// ground under it.
inline bool Darkens(std::span<const Color> samples) {
    bool shows = false;
    for (const auto& s : samples) {
        if (s[3] <= .05f) continue;
        if (Luma(s) > .2f) return false;
        if (s[3] > .15f) shows = true;
    }
    return shows;
}

inline constexpr std::size_t MaxVertices = 48;
inline constexpr float MaxExtent = 800.f; // world units

// A small, flat patch whose face points roughly along the world up (camera space).
inline bool FlatLevelPatch(std::span<const std::array<float, 3>> p, std::array<float, 3> up) {
    if (p.size() < 3 || p.size() > MaxVertices) return false;
    const auto sub = [](const std::array<float, 3>& a, const std::array<float, 3>& b) {
        return std::array<float, 3>{a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    };
    const auto dot = [](const std::array<float, 3>& a, const std::array<float, 3>& b) {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    };
    std::array<float, 3> normal{};
    float best = 0;
    for (std::size_t t = 0; t + 2 < p.size(); t += 3) {
        const auto e1 = sub(p[t + 1], p[t]), e2 = sub(p[t + 2], p[t]);
        const std::array<float, 3> n{e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2],
                                     e1[0] * e2[1] - e1[1] * e2[0]};
        const float area = std::sqrt(dot(n, n));
        if (area > best) {
            best = area;
            normal = {n[0] / area, n[1] / area, n[2] / area};
        }
    }
    if (!(best > 1e-6f)) return false;
    float extent = 0;
    for (const auto& v : p) {
        const auto d = sub(v, p[0]);
        extent = std::max(extent, std::sqrt(dot(d, d)));
    }
    if (!(extent >= 1.f) || extent > MaxExtent) return false;
    for (const auto& v : p)
        if (std::abs(dot(sub(v, p[0]), normal)) > .03f * extent + .5f) return false;
    const float up_length = std::sqrt(dot(up, up));
    if (!(up_length > 1e-6f)) return false;
    return std::abs(dot(normal, up)) / up_length >= .6f;
}

} // namespace MM3D::GroundShadows
