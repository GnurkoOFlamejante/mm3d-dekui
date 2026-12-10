// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string_view>
#include <vector>
#include "mm3d/camera_midpoint.h"
#include "mm3d/depth_of_field.h"

// Hardware ray-traced lighting (experimental). Each world pass, the camera-space
// triangles of every opaque 3D draw are collected from the CPU vertex path and
// built into a Vulkan acceleration structure. A compute pass then traces real
// rays from each on-screen pixel: one toward the game's directional light for
// shadows, and a few around the surface for ambient occlusion. Unlike the
// screen-space effects, off-screen and hidden geometry can cast shadows.
namespace MM3D::RayTracing {
struct Options {
    bool enabled = false;
    float shadows = .6f;    // shadow darkening, 0..1
    float occlusion = .4f;  // ambient occlusion darkening, 0..1
    float radius = 80.f;    // occlusion ray length in world units
    float bounce = .5f;     // one-bounce global illumination, 0..1
    float water = .7f;      // water reflections, 0..1
    float fire = 1.f;       // light cast by fire, torches and lamps, 0..2
    bool path_tracing = false; // multi-bounce path-traced indirect light instead of one bounce
    int path_samples = 1;      // paths per pixel, 1..4
    int path_bounces = 2;      // bounces per path, 1..4
    bool hide_game_shadows = true; // leave out the game's own drop shadows while ray-traced shadows are on
    float fairies = 1.f;    // light cast by fairies and other glows that move around, 0..2
    float glows = 1.f;      // light cast by other glowing effects (sparkles, magic, lamps of other colours), 0..2
    bool fairy_shadows = false; // whether moving lights cast shadows (they swing around as the light moves)
    bool temporal = true;   // blend each frame with the previous ones (less noise)
    float softness = .35f;  // shadow edge softness, 0 (sharp) ..1
    float shafts = .4f;     // light shafts through fog, 0..1
    bool reflections = true; // trace floor reflections instead of screen-space ones
    bool cutouts = true;     // leaves, grass and fences (alpha-tested) cast shadows
    float sky_tint = .5f;    // shadows outdoors take the sky's colour, 0..1
    float glints = .5f;      // sun highlights on water and shiny floors, 0..1
    float water_depth = .5f; // deep water gets darker, 0..1
    float ripples = .3f;     // what is seen through water wavers, 0..1
    float emissive = .5f;    // bright surfaces (lit windows, lava) cast extra bounce light, 0..2
    float halos = .5f;       // glow around fire and fairies in the air, 0..1
};
inline std::atomic<bool> enabled{false};
inline std::atomic<float> shadows{.6f}, occlusion{.4f}, radius{80.f}, bounce{.5f}, water{.7f},
    fire{1.f}, fairies{1.f}, glows{1.f};
inline std::atomic<bool> fairy_shadows{false};
inline std::atomic<bool> temporal{true}, traced_reflections{true};
inline std::atomic<float> softness{.35f}, shafts{.4f};
inline std::atomic<bool> cutouts{true};
inline std::atomic<float> sky_tint{.5f}, glints{.5f}, water_depth{.5f}, ripples{.3f}, emissive{.5f},
    halos{.5f};
inline std::atomic<bool> path_tracing{false};
inline std::atomic<int> path_samples{1}, path_bounces{2};
inline std::atomic<bool> hide_game_shadows{true};

// Status for the settings menu, written by the renderer.
inline std::atomic<bool> supported{false};       // device has acceleration structures + ray queries
inline std::atomic<unsigned> last_triangles{0};  // triangles in the latest scene
inline std::atomic<bool> last_light{false};      // a directional light was found for shadows
inline std::atomic<unsigned> last_emitters{0};   // glowing effects lighting the scene
inline std::atomic<unsigned> last_fire{0}, last_fairies{0}, last_glows{0}; // the same, by kind
inline std::atomic<unsigned> last_water{0};      // water triangles in the latest scene
inline std::atomic<unsigned> last_hidden_shadows{0}; // game drop shadows left out of the latest frame
inline std::atomic<unsigned> last_cutouts{0};        // leaf, grass and fence triangles in the latest scene

inline Options Sanitize(Options o) {
    o.shadows = DepthOfField::Bounded(o.shadows, 0.f, 1.f, .6f);
    o.occlusion = DepthOfField::Bounded(o.occlusion, 0.f, 1.f, .4f);
    o.radius = DepthOfField::Bounded(o.radius, 10.f, 400.f, 80.f);
    o.bounce = DepthOfField::Bounded(o.bounce, 0.f, 1.f, .5f);
    o.water = DepthOfField::Bounded(o.water, 0.f, 1.f, .7f);
    o.fire = DepthOfField::Bounded(o.fire, 0.f, 2.f, 1.f);
    o.fairies = DepthOfField::Bounded(o.fairies, 0.f, 2.f, 1.f);
    o.glows = DepthOfField::Bounded(o.glows, 0.f, 2.f, 1.f);
    o.softness = DepthOfField::Bounded(o.softness, 0.f, 1.f, .35f);
    o.shafts = DepthOfField::Bounded(o.shafts, 0.f, 1.f, .4f);
    o.sky_tint = DepthOfField::Bounded(o.sky_tint, 0.f, 1.f, .5f);
    o.glints = DepthOfField::Bounded(o.glints, 0.f, 1.f, .5f);
    o.water_depth = DepthOfField::Bounded(o.water_depth, 0.f, 1.f, .5f);
    o.ripples = DepthOfField::Bounded(o.ripples, 0.f, 1.f, .3f);
    o.emissive = DepthOfField::Bounded(o.emissive, 0.f, 2.f, .5f);
    o.halos = DepthOfField::Bounded(o.halos, 0.f, 1.f, .5f);
    o.path_samples = std::clamp(o.path_samples, 1, 4);
    o.path_bounces = std::clamp(o.path_bounces, 1, 4);
    return o;
}
inline void Apply(Options o) {
    o = Sanitize(o);
    shadows = o.shadows;
    occlusion = o.occlusion;
    radius = o.radius;
    bounce = o.bounce;
    water = o.water;
    fire = o.fire;
    fairies = o.fairies;
    glows = o.glows;
    fairy_shadows = o.fairy_shadows;
    temporal = o.temporal;
    softness = o.softness;
    shafts = o.shafts;
    traced_reflections = o.reflections;
    cutouts = o.cutouts;
    sky_tint = o.sky_tint;
    glints = o.glints;
    water_depth = o.water_depth;
    ripples = o.ripples;
    emissive = o.emissive;
    halos = o.halos;
    path_tracing = o.path_tracing;
    path_samples = o.path_samples;
    path_bounces = o.path_bounces;
    hide_game_shadows = o.hide_game_shadows;
    enabled = o.enabled;
}
inline Options Get() {
    return Sanitize({enabled.load(), shadows.load(), occlusion.load(), radius.load(),
                     bounce.load(), water.load(), fire.load(), path_tracing.load(),
                     path_samples.load(), path_bounces.load(), hide_game_shadows.load(),
                     fairies.load(), glows.load(), fairy_shadows.load(), temporal.load(),
                     softness.load(), shafts.load(), traced_reflections.load(), cutouts.load(),
                     sky_tint.load(), glints.load(), water_depth.load(), ripples.load(),
                     emissive.load(), halos.load()});
}

// Whether presentation.json asks for ray tracing. The Vulkan device is created
// before the GUI loads its settings, and enabling the ray tracing extensions can
// cost scarce host-visible GPU memory on some systems, so they are only enabled
// when the player has turned ray tracing on (takes effect after a restart).
inline bool RequestedIn(std::string_view json) {
    const auto key = json.find("\"ray_tracing\"");
    if (key == std::string_view::npos) return false;
    auto at = json.find(':', key);
    if (at == std::string_view::npos) return false;
    ++at;
    while (at < json.size() && (json[at] == ' ' || json[at] == '\t' || json[at] == '\r' ||
                                json[at] == '\n'))
        ++at;
    return json.substr(at, 4) == "true";
}
inline std::atomic<bool> device_requested{false}; // ray tracing was on when the device was made

// Upper bound on scene size; larger scenes keep their first triangles.
inline constexpr std::size_t MaxVertices = 3 * 400'000;
inline constexpr std::size_t MaxWaterVertices = 3 * 50'000;
inline constexpr unsigned MaxEmitters = 8;
// Largest distance, in normalized screen units, from an effect's centre to one of
// its vertices for it to count as a light.
inline constexpr float MaxEmitterExtent = 0.35f;
inline constexpr std::size_t MaxRawEmitters = 512;
inline constexpr std::size_t MaxGlowCandidates = 32;
inline constexpr std::size_t MaxCutoutVertices = 600000;
inline constexpr std::size_t MaxCutoutMaskBytes = 4u << 20;
inline constexpr unsigned CutoutMaskSize = 64; // largest mask side, texels
inline constexpr unsigned CutoutRecordWords = 8;

// A cut-out texture's alpha, shrunk to at most CutoutMaskSize a side, rows in
// the texture's memory order (the same order as the shader's lookup).
struct CutoutMask {
    unsigned width = 0, height = 0;
    std::vector<std::uint8_t> alpha;
};
// How a cut-out triangle samples its mask and tests alpha (PICA compare function).
struct CutoutTest {
    unsigned wrap_s = 0, wrap_t = 0; // 0 clamp, 1 repeat, 2 mirrored repeat
    unsigned func = 7, ref = 0;      // PICA alpha test: function and reference 0..255
};
inline std::uint32_t PackCutoutInfo(unsigned w, unsigned h, const CutoutTest& t) {
    return ((w - 1) & 63u) | (((h - 1) & 63u) << 6) | ((t.wrap_s & 3u) << 12) |
           ((t.wrap_t & 3u) << 14) | ((t.ref & 255u) << 16) | ((t.func & 7u) << 24);
}
// Mirror of the shader's test, for checks: whether the texel at (u, v) is solid.
inline bool CutoutSolid(const CutoutMask& m, const CutoutTest& t, float u, float v) {
    const auto wrap = [](int x, int size, unsigned mode) {
        if (mode == 1) return ((x % size) + size) % size;
        if (mode == 2) {
            const int period = ((x % (2 * size)) + 2 * size) % (2 * size);
            return period < size ? period : 2 * size - 1 - period;
        }
        return std::clamp(x, 0, size - 1);
    };
    const int w = int(m.width), h = int(m.height);
    const int s = wrap(int(std::floor(u * float(w))), w, t.wrap_s);
    const int r = h - 1 - wrap(int(std::floor(v * float(h))), h, t.wrap_t);
    const unsigned a = m.alpha[std::size_t(r) * m.width + std::size_t(s)];
    switch (t.func) {
    case 0: return false;
    case 1: return true;
    case 2: return a == t.ref;
    case 3: return a != t.ref;
    case 4: return a < t.ref;
    case 5: return a <= t.ref;
    case 6: return a > t.ref;
    default: return a >= t.ref;
    }
}

// What kind of glow a light comes from; each has its own strength slider.
enum class Glow : std::uint8_t { Fire, Fairy, Other };

// A glowing effect (fire, fairy, lamp glow) used as a point light.
struct Emitter {
    std::array<float, 3> position{}; // camera space
    std::array<float, 3> color{};
    float weight = 0;                // how much of the effect was drawn here
    float radius = 0;                // world units the light reaches
    Glow kind = Glow::Other;
    float strength = 1;              // the kind's slider, times fade in and out
    bool shadows = true;             // traces shadow rays toward it
};

// Surface normals travel octahedral-packed, one uint per vertex (two 16-bit snorm).
// Unlit draws carry no normal: the game sends none for them.
inline constexpr std::uint32_t NoNormal = 0x80008000u; // never produced by PackNormal
inline std::uint32_t PackNormal(std::array<float, 3> n) {
    const float sum = std::abs(n[0]) + std::abs(n[1]) + std::abs(n[2]);
    if (!(sum > 1e-6f) || !std::isfinite(sum)) return NoNormal;
    float x = n[0] / sum, y = n[1] / sum;
    if (n[2] < 0) {
        const float ox = (1 - std::abs(y)) * (x >= 0 ? 1.f : -1.f);
        const float oy = (1 - std::abs(x)) * (y >= 0 ? 1.f : -1.f);
        x = ox, y = oy;
    }
    const auto snorm = [](float v) {
        return std::uint32_t(std::int32_t(std::lround(std::clamp(v, -1.f, 1.f) * 32767.f)) & 0xFFFF);
    };
    return snorm(x) | (snorm(y) << 16);
}
// Mirror of the shader's decoder, for tests.
inline std::array<float, 3> UnpackNormal(std::uint32_t v) {
    const auto f = [](std::uint32_t h) {
        return std::max(float(std::int16_t(std::uint16_t(h))) / 32767.f, -1.f);
    };
    float x = f(v & 0xFFFF), y = f(v >> 16);
    const float z = 1 - std::abs(x) - std::abs(y);
    if (z < 0) {
        const float ox = (1 - std::abs(y)) * (x >= 0 ? 1.f : -1.f);
        const float oy = (1 - std::abs(x)) * (y >= 0 ? 1.f : -1.f);
        x = ox, y = oy;
    }
    const float l = std::sqrt(x * x + y * y + z * z);
    return {x / l, y / l, z / l};
}
// The PICA lights with a quaternion per vertex that turns +z onto the normal.
inline std::array<float, 3> NormalFromQuaternion(std::array<float, 4> q) {
    const float l = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (!(l > 1e-6f) || !std::isfinite(l)) return {0, 0, 0};
    for (auto& c : q) c /= l;
    // v + 2 * cross(q.xyz, cross(q.xyz, v) + q.w * v), v = (0, 0, 1)
    const std::array<float, 3> inner{q[1] + 0.f, -q[0], q[3]};
    const std::array<float, 3> c{q[1] * inner[2] - q[2] * inner[1], q[2] * inner[0] - q[0] * inner[2],
                                 q[0] * inner[1] - q[1] * inner[0]};
    return {2 * c[0], 2 * c[1], 1 + 2 * c[2]};
}

// Fire and lamps glow orange to red and strongly coloured. Tatl and most other
// glows are white, pale or other hues.
inline bool Warm(const std::array<float, 3>& c) {
    const float high = std::max({c[0], c[1], c[2]}), low = std::min({c[0], c[1], c[2]});
    if (!(high > .05f) || (high - low) / high < .45f || c[0] < high) return false;
    // Red is the highest channel: hue = 60 * (g - b) / (high - low), here within 0..45 degrees.
    const float hue = 60.f * (c[1] - c[2]) / (high - low);
    return hue >= -15.f && hue <= 45.f;
}

using Matrix = CameraMidpoint::Matrix;
inline std::optional<Matrix> Inverse(const Matrix& m) {
    std::array<std::array<double, 8>, 4> a{};
    for (unsigned r = 0; r < 4; ++r)
        for (unsigned c = 0; c < 4; ++c) {
            a[r][c] = m[r][c];
            a[r][c + 4] = r == c ? 1. : 0.;
        }
    for (unsigned c = 0; c < 4; ++c) {
        unsigned pivot = c;
        for (unsigned r = c + 1; r < 4; ++r)
            if (std::abs(a[r][c]) > std::abs(a[pivot][c])) pivot = r;
        if (!(std::abs(a[pivot][c]) > 1e-12)) return {};
        std::swap(a[c], a[pivot]);
        const double inv = 1. / a[c][c];
        for (auto& x : a[c]) x *= inv;
        for (unsigned r = 0; r < 4; ++r) {
            if (r == c) continue;
            const double f = a[r][c];
            for (unsigned k = 0; k < 8; ++k) a[r][k] -= f * a[c][k];
        }
    }
    Matrix out{};
    for (unsigned r = 0; r < 4; ++r)
        for (unsigned c = 0; c < 4; ++c) out[r][c] = a[r][c + 4];
    return out;
}

// HUD and 2D draws have w == 1 everywhere; perspective scene geometry does not.
template <typename Vertices>
inline bool Perspective(const Vertices& vertices) {
    return std::any_of(vertices.begin(), vertices.end(),
                       [](const auto& v) { return std::abs(v.position[3] - 1.f) > 1e-4f; });
}

// Unprojects one clip-space vertex; empty when it cannot be.
inline std::optional<std::array<float, 3>> ToView(const Matrix& inverse, const float* c) {
    std::array<double, 4> v{};
    for (unsigned r = 0; r < 4; ++r)
        v[r] = inverse[r][0] * c[0] + inverse[r][1] * c[1] + inverse[r][2] * c[2] +
               inverse[r][3] * c[3];
    if (!(std::abs(v[3]) > 1e-12)) return {};
    std::array<float, 3> out{float(v[0] / v[3]), float(v[1] / v[3]), float(v[2] / v[3])};
    for (float x : out)
        if (!std::isfinite(x)) return {};
    return out;
}

// Geometry and light collected for one world pass (one eye in stereo 3D).
struct Capture {
    struct RawEmitter {
        std::array<float, 4> clip{};   // centroid of the effect's vertices
        std::array<float, 3> color{};
        float weight = 0;
    };
    std::optional<Matrix> camera;       // camera-to-world of the pass, when the game provides it
    std::uint64_t frame = 0;
    std::uint32_t depth = 0;            // depth buffer address of the pass
    std::vector<float> clip;            // x, y, z, w per vertex; triangle list
    std::vector<std::uint32_t> colors;  // per triangle: average vertex colour, RGBA8
    std::vector<std::uint32_t> normals; // per vertex: packed camera-space normal, or NoNormal
    std::optional<std::array<float, 3>> fog_color; // the game's fog colour this pass
    // Alpha-tested draws (leaves, grass, fences): positions, then per triangle
    // CutoutRecordWords words (three UVs, mask offset, packed size and test), and
    // the masks they use, one byte per texel.
    std::vector<float> cutout_clip;
    std::vector<std::uint32_t> cutout_records;
    std::vector<std::uint8_t> cutout_masks;
    std::vector<std::pair<std::uint64_t, std::uint32_t>> cutout_offsets; // mask key, byte offset
    // Colour of the translucent surfaces that may be water, weighted by coverage.
    std::array<float, 3> water_color_sum{};
    float water_color_weight = 0;
    std::vector<float> water_clip;      // translucent surfaces that may be water
    std::vector<RawEmitter> emitters;   // additive (glowing) effects
    std::optional<Matrix> projection;   // raw world projection (clip = P * view)
    // Directional lights seen this pass, camera space, toward the light.
    struct LightVote {
        std::array<float, 3> direction{};
        double weight = 0; // vertices drawn with this light
        float power = 0;   // brightest diffuse luminance seen for it
    };
    std::vector<LightVote> lights;

    void Reset(std::uint64_t f, std::uint32_t d) {
        frame = f;
        depth = d;
        clip.clear();
        colors.clear();
        normals.clear();
        fog_color.reset();
        cutout_clip.clear();
        cutout_records.clear();
        cutout_masks.clear();
        cutout_offsets.clear();
        water_color_sum = {};
        water_color_weight = 0;
        water_clip.clear();
        emitters.clear();
        projection.reset();
        camera.reset();
        lights.clear();
    }
    // Appends whole triangles; returns how many vertices were taken.
    template <typename Vertices>
    static std::size_t Append(std::vector<float>& out, const Vertices& vertices, std::size_t limit) {
        const std::size_t count = vertices.size() / 3 * 3;
        const std::size_t room = limit - std::min(limit, out.size() / 4);
        const std::size_t take = std::min(count, room / 3 * 3);
        out.reserve(out.size() + take * 4);
        for (std::size_t i = 0; i < take; ++i)
            for (unsigned c = 0; c < 4; ++c) out.push_back(vertices[i].position[c]);
        return take;
    }
    // The vertex colour is the only surface colour the 3DS gives for geometry off
    // screen (textures are not available to the ray tracer); path tracing uses it.
    // `lit`: the draw uses the 3DS lighting, so its vertices carry normals.
    template <typename Vertices>
    void AddTriangles(const Vertices& vertices, bool lit = false) {
        const std::size_t taken = Append(clip, vertices, MaxVertices);
        for (std::size_t i = 0; i < taken; ++i) {
            if (!lit) {
                normals.push_back(NoNormal);
                continue;
            }
            const auto& q = vertices[i].normquat;
            normals.push_back(PackNormal(NormalFromQuaternion({q[0], q[1], q[2], q[3]})));
        }
        for (std::size_t t = 0; t < taken; t += 3) {
            std::uint32_t packed = 0xFF000000u;
            for (unsigned c = 0; c < 3; ++c) {
                float sum = 0;
                for (unsigned k = 0; k < 3; ++k)
                    sum += std::clamp(float(vertices[t + k].color[c]), 0.f, 1.f);
                packed |= std::uint32_t(std::lround(sum / 3.f * 255.f)) << (8 * c);
            }
            colors.push_back(packed);
        }
    }
    // Alpha-blended surfaces: water, but also glass, smoke and decals. Only large
    // horizontal triangles are kept as water when the scene is built.
    template <typename Vertices>
    void AddWater(const Vertices& vertices,
                  std::optional<std::array<float, 3>> color = std::nullopt) {
        const std::size_t taken = Append(water_clip, vertices, MaxWaterVertices);
        if (color && taken) {
            for (unsigned c = 0; c < 3; ++c) water_color_sum[c] += (*color)[c] * float(taken);
            water_color_weight += float(taken);
        }
    }
    std::optional<std::array<float, 3>> WaterColor() const {
        if (!(water_color_weight > 0)) return {};
        return std::array<float, 3>{water_color_sum[0] / water_color_weight,
                                    water_color_sum[1] / water_color_weight,
                                    water_color_sum[2] / water_color_weight};
    }
    // An alpha-tested draw. `key` names its mask (same texture, same key); the
    // mask is copied into this pass once. UVs come from texture coordinate 0.
    template <typename Vertices>
    void AddCutout(const Vertices& vertices, std::uint64_t key, const CutoutMask& mask,
                   const CutoutTest& test) {
        if (!mask.width || !mask.height || mask.width > CutoutMaskSize ||
            mask.height > CutoutMaskSize || mask.alpha.size() != std::size_t(mask.width) * mask.height)
            return;
        std::uint32_t offset = 0;
        auto known = std::find_if(cutout_offsets.begin(), cutout_offsets.end(),
                                  [&](const auto& e) { return e.first == key; });
        if (known != cutout_offsets.end()) {
            offset = known->second;
        } else {
            if (cutout_masks.size() + mask.alpha.size() > MaxCutoutMaskBytes) return;
            offset = std::uint32_t(cutout_masks.size());
            cutout_masks.insert(cutout_masks.end(), mask.alpha.begin(), mask.alpha.end());
            cutout_offsets.push_back({key, offset});
        }
        const std::size_t taken = Append(cutout_clip, vertices, MaxCutoutVertices);
        const std::uint32_t info = PackCutoutInfo(mask.width, mask.height, test);
        const auto bits = [](float f) {
            std::uint32_t u;
            std::memcpy(&u, &f, sizeof u);
            return u;
        };
        for (std::size_t t = 0; t < taken; t += 3) {
            for (unsigned k = 0; k < 3; ++k) {
                cutout_records.push_back(bits(float(vertices[t + k].tex_coord0[0])));
                cutout_records.push_back(bits(float(vertices[t + k].tex_coord0[1])));
            }
            cutout_records.push_back(offset);
            cutout_records.push_back(info);
        }
    }
    // Camera-space cut-out triangles; `records` gets each kept triangle's words.
    std::vector<float> ViewCutouts(std::vector<std::uint32_t>& records) const {
        records.clear();
        if (!projection) return {};
        const auto inverse = Inverse(*projection);
        if (!inverse) return {};
        std::vector<std::size_t> kept;
        auto out = Unproject(cutout_clip, *inverse, &kept);
        records.reserve(kept.size() * CutoutRecordWords);
        for (const auto t : kept)
            for (unsigned w = 0; w < CutoutRecordWords; ++w)
                records.push_back(cutout_records[t * CutoutRecordWords + w]);
        return out;
    }
    // Additive effects glow: each draw becomes a candidate point light at its centre.
    // `effect_color` is the draw's colour with its texture, when the caller could
    // work it out; otherwise the vertex colours are used.
    template <typename Vertices>
    void AddEmitter(const Vertices& vertices,
                    std::optional<std::array<float, 3>> effect_color = std::nullopt) {
        if (vertices.empty() || emitters.size() >= MaxRawEmitters) return;
        RawEmitter e;
        float alpha = 0;
        for (const auto& v : vertices) {
            for (unsigned c = 0; c < 4; ++c) e.clip[c] += v.position[c];
            const float a = std::clamp(float(v.color[3]), 0.f, 1.f);
            for (unsigned c = 0; c < 3; ++c) e.color[c] += std::clamp(float(v.color[c]), 0.f, 1.f) * a;
            alpha += a;
        }
        const float n = float(vertices.size());
        for (auto& c : e.clip) c /= n;
        if (!(alpha > 1e-4f)) return;
        // Glows that cover a large part of the screen are fog, mist or light
        // shafts, not light sources.
        if (e.clip[3] > 1e-4f) {
            const float cx = e.clip[0] / e.clip[3], cy = e.clip[1] / e.clip[3];
            for (const auto& v : vertices) {
                const float w = float(v.position[3]);
                if (!(w > 1e-4f)) continue;
                const float dx = float(v.position[0]) / w - cx, dy = float(v.position[1]) / w - cy;
                if (dx * dx + dy * dy > MaxEmitterExtent * MaxEmitterExtent) return;
            }
        }
        for (auto& c : e.color) c /= alpha;
        if (effect_color)
            for (unsigned c = 0; c < 3; ++c) e.color[c] = std::clamp((*effect_color)[c], 0.f, 1.f);
        e.weight = alpha;
        emitters.push_back(e);
    }
    // Each lit draw votes for its directional lights, weighted by its vertices.
    // The game turns nearby torches and lamps into per-character directional
    // lights, so the brightest light changes from draw to draw and frame to frame;
    // the scene's own light is the one shared by the most geometry.
    void AddLight(std::array<float, 3> direction, float power, double weight = 1) {
        const float length = std::sqrt(direction[0] * direction[0] + direction[1] * direction[1] +
                                       direction[2] * direction[2]);
        if (!(length > 1e-6f) || !std::isfinite(length) || !(power > 0.f) || !(weight > 0))
            return;
        const std::array<float, 3> d{direction[0] / length, direction[1] / length,
                                     direction[2] / length};
        for (auto& v : lights) {
            if (v.direction[0] * d[0] + v.direction[1] * d[1] + v.direction[2] * d[2] > .998f) {
                v.weight += weight;
                v.power = std::max(v.power, power);
                return;
            }
        }
        if (lights.size() < 64) lights.push_back({d, weight, power});
    }
    // The light to shadow with. Sticks with the previous frame's light while it is
    // still present and nearly as strong, so shadows cannot flick between lights.
    std::optional<std::array<float, 3>> ChooseLight(
        const std::optional<std::array<float, 3>>& previous) const {
        const auto score = [](const LightVote& v) { return v.weight * double(v.power); };
        const LightVote* best = nullptr;
        for (const auto& v : lights)
            if (!best || score(v) > score(*best)) best = &v;
        if (!best) return {};
        if (previous) {
            const LightVote* kept = nullptr;
            for (const auto& v : lights) {
                const auto& p = *previous;
                const float d = v.direction[0] * p[0] + v.direction[1] * p[1] + v.direction[2] * p[2];
                if (d > .966f && (!kept || score(v) > score(*kept))) kept = &v;
            }
            if (kept && score(*kept) >= .6 * score(*best)) return kept->direction;
        }
        return best->direction;
    }
    // Camera-space x, y, z per vertex. Geometry behind the camera is kept: it can
    // still shadow what is visible. Triangles that cannot be unprojected are
    // dropped whole so the list stays aligned.
    // `kept` receives the source index of every triangle that was kept.
    static std::vector<float> Unproject(const std::vector<float>& source, const Matrix& inverse,
                                        std::vector<std::size_t>* kept = nullptr) {
        std::vector<float> out;
        out.reserve(source.size() / 4 * 3);
        const std::size_t vertices = source.size() / 4 / 3 * 3;
        for (std::size_t t = 0; t < vertices; t += 3) {
            std::array<float, 9> tri{};
            bool keep = true;
            for (unsigned k = 0; k < 3 && keep; ++k) {
                const auto v = ToView(inverse, &source[(t + k) * 4]);
                if (!v) keep = false;
                else for (unsigned r = 0; r < 3; ++r) tri[k * 3 + r] = (*v)[r];
            }
            if (!keep) continue;
            out.insert(out.end(), tri.begin(), tri.end());
            if (kept) kept->push_back(t / 3);
        }
        return out;
    }
    // Camera-space triangles; `triangle_colors`, when given, gets one colour per
    // returned triangle.
    // `triangle_normals`, when given, gets three packed normals per returned triangle.
    std::vector<float> ViewTriangles(std::vector<std::uint32_t>* triangle_colors = nullptr,
                                     std::vector<std::uint32_t>* triangle_normals = nullptr) const {
        if (!projection) return {};
        const auto inverse = Inverse(*projection);
        if (!inverse) return {};
        std::vector<std::size_t> kept;
        auto out = Unproject(clip, *inverse, triangle_colors || triangle_normals ? &kept : nullptr);
        if (triangle_normals) {
            triangle_normals->clear();
            triangle_normals->reserve(kept.size() * 3);
            for (const auto t : kept)
                for (unsigned k = 0; k < 3; ++k)
                    triangle_normals->push_back(t * 3 + k < normals.size() ? normals[t * 3 + k] : NoNormal);
        }
        if (triangle_colors) {
            triangle_colors->clear();
            triangle_colors->reserve(kept.size());
            for (const auto t : kept)
                triangle_colors->push_back(t < colors.size() ? colors[t] : 0xFF808080u);
        }
        return out;
    }
    // Translucent triangles that face up (along `up`, camera space) and are large
    // enough to be a water surface rather than a particle or decal.
    std::vector<float> ViewWater(const std::array<float, 3>& up) const {
        if (!projection) return {};
        const auto inverse = Inverse(*projection);
        if (!inverse) return {};
        const auto all = Unproject(water_clip, *inverse);
        std::vector<float> out;
        for (std::size_t t = 0; t + 9 <= all.size(); t += 9) {
            const float* v = &all[t];
            const std::array<float, 3> a{v[3] - v[0], v[4] - v[1], v[5] - v[2]};
            const std::array<float, 3> b{v[6] - v[0], v[7] - v[1], v[8] - v[2]};
            const std::array<float, 3> n{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                                         a[0] * b[1] - a[1] * b[0]};
            const float twice_area = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            if (!(twice_area > 2 * 400.f)) continue; // at least 400 square units
            const float facing = std::abs(n[0] * up[0] + n[1] * up[1] + n[2] * up[2]) / twice_area;
            if (facing < .9f) continue;
            out.insert(out.end(), v, v + 9);
        }
        return out;
    }
    // Merges nearby effects (one fire is many particles) and keeps the strongest.
    // Camera-space glows, nearby pieces of one effect merged (fire never merges
    // with other glows), strongest first. Up to MaxGlowCandidates.
    std::vector<Emitter> ViewEmitters() const {
        std::vector<Emitter> merged;
        if (!projection) return merged;
        const auto inverse = Inverse(*projection);
        if (!inverse) return merged;
        constexpr float join = 120.f;
        for (const auto& raw : emitters) {
            const auto p = ToView(*inverse, raw.clip.data());
            if (!p || (*p)[2] > -1.f) continue;
            const Glow kind = Warm(raw.color) ? Glow::Fire : Glow::Other;
            auto near = std::find_if(merged.begin(), merged.end(), [&](const Emitter& e) {
                const float dx = e.position[0] - (*p)[0], dy = e.position[1] - (*p)[1],
                            dz = e.position[2] - (*p)[2];
                return e.kind == kind && dx * dx + dy * dy + dz * dz < join * join;
            });
            if (near == merged.end()) {
                merged.push_back({*p, raw.color, raw.weight, 0, kind});
                continue;
            }
            const float total = near->weight + raw.weight;
            for (unsigned c = 0; c < 3; ++c) {
                near->position[c] = (near->position[c] * near->weight + (*p)[c] * raw.weight) / total;
                near->color[c] = (near->color[c] * near->weight + raw.color[c] * raw.weight) / total;
            }
            near->weight = total;
        }
        const auto strength = [](const Emitter& e) {
            return e.weight * (e.color[0] * .3f + e.color[1] * .59f + e.color[2] * .11f);
        };
        std::sort(merged.begin(), merged.end(),
                  [&](const Emitter& a, const Emitter& b) { return strength(a) > strength(b); });
        if (merged.size() > MaxGlowCandidates) merged.resize(MaxGlowCandidates);
        for (auto& e : merged) e.radius = std::clamp(180.f + 40.f * std::sqrt(e.weight), 180.f, 520.f);
        return merged;
    }
};

// Follows glows from frame to frame in world space (using the game's camera),
// so each light keeps steady: positions are smoothed, lights fade in and out
// instead of popping, and a glow that moves around (Tatl, other fairies) is told
// apart from fire and lamps, which stay put.
class GlowTracker {
public:
    struct Track {
        std::array<float, 3> world{}, smooth{}, color{};
        float weight = 0, speed = 0, presence = 0;
        unsigned missed = 0;
        bool warm = false, moving = false;
    };
    static constexpr float Match = 150.f;       // world units a glow may move between frames
    static constexpr float MovingSpeed = 2.5f;  // world units per frame
    static constexpr float FireJitter = 8.f;    // flames flicker; faster than this is not a fire

    // `seen`: this pass's glows in camera space. `camera`: camera-to-world.
    // Tracks advance once per frame; a second eye in the same frame reuses them.
    std::vector<Emitter> Update(std::uint64_t frame, const std::vector<Emitter>& seen,
                                const std::optional<Matrix>& camera, const Options& o) {
        if (!camera) {
            tracks.clear();
            return Choose(seen, o);
        }
        const auto& m = *camera;
        // After a gap (ray tracing paused, menus) old tracks would match unrelated glows.
        if (frame > last_frame + 5 || frame < last_frame) tracks.clear();
        if (frame != last_frame) {
            last_frame = frame;
            std::vector<bool> taken(tracks.size(), false);
            std::vector<std::size_t> order(seen.size());
            for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
            std::sort(order.begin(), order.end(),
                      [&](std::size_t a, std::size_t b) { return seen[a].weight > seen[b].weight; });
            for (const std::size_t i : order) {
                const auto& e = seen[i];
                std::array<float, 3> w{};
                for (unsigned r = 0; r < 3; ++r)
                    w[r] = float(m[r][0] * e.position[0] + m[r][1] * e.position[1] +
                                 m[r][2] * e.position[2] + m[r][3]);
                const bool warm = e.kind == Glow::Fire;
                std::size_t best = tracks.size();
                float best_distance = Match;
                for (std::size_t t = 0; t < tracks.size(); ++t) {
                    if (taken[t] || tracks[t].warm != warm) continue;
                    const float d = Distance(tracks[t].world, w);
                    if (d < best_distance) best_distance = d, best = t;
                }
                if (best == tracks.size()) {
                    tracks.push_back({w, w, e.color, e.weight, 0, .34f, 0, warm, false});
                    taken.push_back(true);
                    continue;
                }
                auto& t = tracks[best];
                taken[best] = true;
                t.speed += (best_distance - t.speed) * .35f;
                // Once a glow has moved around it stays a moving light.
                if (t.speed > (warm ? FireJitter : MovingSpeed)) t.moving = true;
                t.world = w;
                const float follow = t.moving ? .6f : .25f;
                for (unsigned c = 0; c < 3; ++c) {
                    t.smooth[c] += (w[c] - t.smooth[c]) * follow;
                    t.color[c] += (e.color[c] - t.color[c]) * .3f;
                }
                t.weight += (e.weight - t.weight) * .3f;
                t.presence = std::min(1.f, t.presence + .34f);
                t.missed = 0;
            }
            for (std::size_t t = 0; t < tracks.size(); ++t) {
                if (taken[t]) continue;
                tracks[t].presence -= .25f;
                ++tracks[t].missed;
            }
            std::erase_if(tracks, [](const Track& t) { return t.presence <= 0 || t.missed > 15; });
        }
        std::vector<Emitter> out;
        for (const auto& t : tracks) {
            Emitter e;
            for (unsigned r = 0; r < 3; ++r) {
                const float d0 = t.smooth[0] - float(m[0][3]), d1 = t.smooth[1] - float(m[1][3]),
                            d2 = t.smooth[2] - float(m[2][3]);
                e.position[r] = float(m[0][r] * d0 + m[1][r] * d1 + m[2][r] * d2);
            }
            e.color = t.color;
            e.weight = t.weight;
            e.radius = std::clamp(180.f + 40.f * std::sqrt(t.weight), 180.f, 520.f);
            e.kind = t.moving ? Glow::Fairy : t.warm ? Glow::Fire : Glow::Other;
            e.strength = t.presence;
            if (e.position[2] > -1.f) continue;
            out.push_back(e);
        }
        return Choose(out, o);
    }
    const std::vector<Track>& Tracks() const { return tracks; }

    // Applies each kind's slider and keeps the strongest MaxEmitters.
    static std::vector<Emitter> Choose(std::vector<Emitter> lights, const Options& o) {
        for (auto& e : lights) {
            const float slider = e.kind == Glow::Fire ? o.fire : e.kind == Glow::Fairy ? o.fairies : o.glows;
            e.strength *= slider;
            e.shadows = e.kind != Glow::Fairy || o.fairy_shadows;
        }
        std::erase_if(lights, [](const Emitter& e) { return !(e.strength > 1e-3f); });
        const auto score = [](const Emitter& e) {
            return e.weight * e.strength * (e.color[0] * .3f + e.color[1] * .59f + e.color[2] * .11f);
        };
        std::stable_sort(lights.begin(), lights.end(),
                         [&](const Emitter& a, const Emitter& b) { return score(a) > score(b); });
        if (lights.size() > MaxEmitters) lights.resize(MaxEmitters);
        return lights;
    }

private:
    static float Distance(const std::array<float, 3>& a, const std::array<float, 3>& b) {
        const float x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
        return std::sqrt(x * x + y * y + z * z);
    }
    std::vector<Track> tracks;
    std::uint64_t last_frame = 0;
};
} // namespace MM3D::RayTracing
