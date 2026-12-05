// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <algorithm>
#include <cstdint>
#include <type_traits>
#include "mm3d/player_settings.h"
#include "mm3d/stereo.h"

namespace MM3D::PlayerSettings {
// Call on the frontend's settings-owning thread. The renderer only queues
// requests. Platform callbacks apply emulator settings and persist them;
// this bridge does not depend on Qt, JNI or a particular configuration format.
template<class Values, class ApplyRuntime, class Persist>
void ApplyPending(Values& values, ApplyRuntime apply_runtime, Persist persist) {
    bool runtime_changed = false;
    const auto apply = [&](auto& request, auto& setting, auto convert) {
        const int value = request.exchange(-1);
        if (value < 0) return;
        setting.SetGlobal(true);
        setting.SetValue(convert(value));
        runtime_changed = true;
    };
    apply(set_resolution, values.resolution_factor,
          [](int v) { return std::uint32_t(std::clamp(v, 1, 9)); });
    apply(set_volume, values.volume,
          [](int v) { return float(std::clamp(v, 0, 100)) / 100.f; });
    apply(set_vsync, values.use_vsync, [](int v) { return v != 0; });
    apply(set_cache, values.use_disk_shader_cache, [](int v) { return v != 0; });
    apply(set_textures, values.custom_textures, [](int v) { return v != 0; });
    // Stereo modes outside DekUI's supported side-by-side set are stored as Off.
    using StereoOption = std::remove_cvref_t<decltype(values.render_3d.GetValue())>;
    apply(set_stereo_mode, values.render_3d, [](int v) {
        return StereoOption(Stereo::Supported(v) ? v : int(Stereo::Mode::Off));
    });
    if (runtime_changed) apply_runtime();

    // Hardware shaders are read for each PICA batch. Async compilation is
    // captured by the rasterizer at startup. Preserve desktop behavior: save
    // either preference without forcing a renderer restart or ApplySettings.
    bool changed = runtime_changed;
    const auto shader = [&](auto& request, auto& setting) {
        const int value = request.exchange(-1);
        if (value < 0) return;
        setting.SetGlobal(true);
        setting.SetValue(value != 0);
        changed = true;
    };
    shader(set_hardware_shaders, values.use_hw_shader);
    shader(set_async_shaders, values.async_shader_compilation);
    // The 3D slider is read by HID on every pad update and eye order on every
    // presented frame, so depth and swap apply live without ApplySettings.
    const auto live = [&](auto& request, auto& setting, auto convert) {
        const int value = request.exchange(-1);
        if (value < 0) return;
        setting.SetGlobal(true);
        setting.SetValue(convert(value));
        changed = true;
    };
    using StereoFactor = std::remove_cvref_t<decltype(values.factor_3d.GetValue())>;
    live(set_stereo_depth, values.factor_3d,
         [](int v) { return StereoFactor(Stereo::ClampDepth(v)); });
    live(set_stereo_swap_eyes, values.swap_eyes_3d, [](int v) { return v != 0; });
    if (changed) persist();

    resolution.store(values.resolution_factor.GetValue());
    volume.store(int(values.volume.GetValue() * 100.f));
    vsync.store(values.use_vsync.GetValue());
    cache.store(values.use_disk_shader_cache.GetValue());
    textures.store(values.custom_textures.GetValue());
    hardware_shaders.store(values.use_hw_shader.GetValue());
    async_shaders.store(values.async_shader_compilation.GetValue());
    const int render_3d = int(values.render_3d.GetValue());
    stereo_mode.store(Stereo::Supported(render_3d) ? render_3d : int(Stereo::Mode::Off));
    stereo_depth.store(Stereo::EffectiveDepth(unsigned(values.factor_3d.GetValue())));
    stereo_swap_eyes.store(values.swap_eyes_3d.GetValue());
}
} // namespace MM3D::PlayerSettings
