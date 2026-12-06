// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <array>
#include <atomic>
#include <cmath>
#include "mm3d/depth_of_field.h"

// Screen-space reflections. Rays are marched against the world depth buffer
// that depth of field and ambient occlusion already use, so only surfaces that
// are on screen can be reflected. The 3DS gives no material information:
// shininess comes from the Fresnel angle and, by default, from facing upward.
namespace MM3D::Reflections {
struct Options {
    bool enabled = false;
    float strength = .5f;      // 0..1 blend at grazing angles
    float distance = 1500.f;   // world units a ray may travel
    bool floors_only = true;   // only upward-facing surfaces (floors, water)
};
inline std::atomic<bool> enabled{false}, floors_only{true};
inline std::atomic<float> strength{.5f}, distance{1500.f};

inline Options Sanitize(Options o) {
    o.strength = DepthOfField::Bounded(o.strength, 0.f, 1.f, .5f);
    o.distance = DepthOfField::Bounded(o.distance, 200.f, 6000.f, 1500.f);
    return o;
}
inline void Apply(Options o) {
    o = Sanitize(o);
    strength = o.strength;
    distance = o.distance;
    floors_only = o.floors_only;
    enabled = o.enabled;
}
inline Options Get() {
    return Sanitize({enabled.load(), strength.load(), distance.load(), floors_only.load()});
}

// CPU mirrors of the shader's camera-space reconstruction, for tests. The top
// screen is rotated: attachment x follows camera y and attachment y camera x.
// projection is {p01, p10, p02, p12} as decoded by DepthOfField::Decode.
using Vec3 = std::array<float, 3>;
inline Vec3 Unproject(std::array<float, 2> ndc, float distance, const std::array<float, 4>& p) {
    return {(ndc[1] + p[3]) / p[1] * distance, (ndc[0] + p[2]) / p[0] * distance, -distance};
}
// Returns {ndc_x, ndc_y, distance}; distance <= 0 means behind the camera.
inline Vec3 Project(const Vec3& v, const std::array<float, 4>& p) {
    const float d = -v[2];
    return {v[1] / d * p[0] - p[2], v[0] / d * p[1] - p[3], d};
}
inline Vec3 Reflect(const Vec3& i, const Vec3& n) {
    const float k = 2.f * (i[0] * n[0] + i[1] * n[1] + i[2] * n[2]);
    return {i[0] - k * n[0], i[1] - k * n[1], i[2] - k * n[2]};
}
// Blend weight before screen-edge and hit fades: Schlick-style Fresnel, so
// surfaces seen at a grazing angle reflect most, as wet floors and water do.
inline float Weight(const Vec3& view_dir, const Vec3& normal, float up, const Options& o) {
    const float c = std::clamp(-(view_dir[0] * normal[0] + view_dir[1] * normal[1] +
                                 view_dir[2] * normal[2]), 0.f, 1.f);
    const float fresnel = .04f + .96f * std::pow(1.f - c, 5.f);
    const float facing = o.floors_only ? std::clamp((up - .55f) / .3f, 0.f, 1.f) : 1.f;
    return std::clamp(o.strength * (.25f + .75f * fresnel) * facing, 0.f, 1.f);
}
} // namespace MM3D::Reflections
