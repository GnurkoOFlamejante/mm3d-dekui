// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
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
};
inline std::atomic<bool> enabled{false};
inline std::atomic<float> shadows{.6f}, occlusion{.4f}, radius{80.f};

// Status for the settings menu, written by the renderer.
inline std::atomic<bool> supported{false};       // device has acceleration structures + ray queries
inline std::atomic<unsigned> last_triangles{0};  // triangles in the latest scene
inline std::atomic<bool> last_light{false};      // a directional light was found for shadows

inline Options Sanitize(Options o) {
    o.shadows = DepthOfField::Bounded(o.shadows, 0.f, 1.f, .6f);
    o.occlusion = DepthOfField::Bounded(o.occlusion, 0.f, 1.f, .4f);
    o.radius = DepthOfField::Bounded(o.radius, 10.f, 400.f, 80.f);
    return o;
}
inline void Apply(Options o) {
    o = Sanitize(o);
    shadows = o.shadows;
    occlusion = o.occlusion;
    radius = o.radius;
    enabled = o.enabled;
}
inline Options Get() {
    return Sanitize({enabled.load(), shadows.load(), occlusion.load(), radius.load()});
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

// Geometry and light collected for one world pass (one eye in stereo 3D).
struct Capture {
    std::uint64_t frame = 0;
    std::uint32_t depth = 0;            // depth buffer address of the pass
    std::vector<float> clip;            // x, y, z, w per vertex; triangle list
    std::optional<Matrix> projection;   // raw world projection (clip = P * view)
    std::optional<std::array<float, 3>> light; // camera-space direction toward the light
    float light_power = -1.f;

    void Reset(std::uint64_t f, std::uint32_t d) {
        frame = f;
        depth = d;
        clip.clear();
        projection.reset();
        light.reset();
        light_power = -1.f;
    }
    template <typename Vertices>
    void AddTriangles(const Vertices& vertices) {
        const std::size_t count = vertices.size() / 3 * 3;
        const std::size_t room = MaxVertices - std::min(MaxVertices, clip.size() / 4);
        const std::size_t take = std::min(count, room / 3 * 3);
        clip.reserve(clip.size() + take * 4);
        for (std::size_t i = 0; i < take; ++i)
            for (unsigned c = 0; c < 4; ++c) clip.push_back(vertices[i].position[c]);
    }
    // Keeps the strongest directional light of the pass.
    void AddLight(std::array<float, 3> direction, float power) {
        const float length = std::sqrt(direction[0] * direction[0] + direction[1] * direction[1] +
                                       direction[2] * direction[2]);
        if (!(length > 1e-6f) || !std::isfinite(length) || power <= light_power) return;
        light = std::array<float, 3>{direction[0] / length, direction[1] / length,
                                     direction[2] / length};
        light_power = power;
    }
    // Camera-space x, y, z per vertex. Geometry behind the camera is kept: it can
    // still shadow what is visible. Triangles that cannot be unprojected are
    // dropped whole so the list stays aligned.
    std::vector<float> ViewTriangles() const {
        std::vector<float> out;
        if (!projection) return out;
        const auto inverse = Inverse(*projection);
        if (!inverse) return out;
        out.reserve(clip.size() / 4 * 3);
        const std::size_t vertices = clip.size() / 4 / 3 * 3;
        for (std::size_t t = 0; t < vertices; t += 3) {
            std::array<float, 9> tri{};
            bool keep = true;
            for (unsigned k = 0; k < 3 && keep; ++k) {
                const float* c = &clip[(t + k) * 4];
                std::array<double, 4> v{};
                for (unsigned r = 0; r < 4; ++r)
                    v[r] = (*inverse)[r][0] * c[0] + (*inverse)[r][1] * c[1] +
                           (*inverse)[r][2] * c[2] + (*inverse)[r][3] * c[3];
                if (!(std::abs(v[3]) > 1e-12)) { keep = false; break; }
                for (unsigned r = 0; r < 3; ++r) {
                    tri[k * 3 + r] = float(v[r] / v[3]);
                    keep &= std::isfinite(tri[k * 3 + r]);
                }
            }
            if (keep) out.insert(out.end(), tri.begin(), tri.end());
        }
        return out;
    }
};
} // namespace MM3D::RayTracing
