// SPDX-License-Identifier: GPL-2.0-or-later
#include "mm3d/stereo.h"
#include "mm3d/widescreen_probe.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {
void Check(bool pass, const char* message) {
    if (!pass) { std::fprintf(stderr, "FAIL: %s\n", message); std::exit(1); }
}
bool Near(float a, float b) { return std::abs(a - b) <= 1e-3f * std::max(1.f, std::abs(b)); }
// Project mono x through the eye matrix to framebuffer pixels.
float Pixel(const std::array<float, 16>& m, float x, unsigned width) {
    const float ndc = m[0] * x + m[3];
    return (ndc + 1.f) * .5f * float(width);
}
}

int main() {
    using namespace MM3D::Stereo;
    constexpr int off = int(Mode::Off), half = int(Mode::HalfSideBySide),
                  full = int(Mode::FullSideBySide);

    Check(!Supported(off) && Supported(half) && Supported(full) && !Supported(3) &&
              !Supported(6), "only side-by-side modes are supported");
    Check(EyeCount(off) == 1 && EyeCount(half) == 2 && EyeCount(full) == 2, "eye counts");

    Check(SliderFactor(off, 80) == 0, "mono keeps the 3D slider at zero");
    Check(SliderFactor(3, 80) == 0, "unsupported stereo keeps the slider at zero");
    Check(SliderFactor(half, 0) == unsigned(DefaultDepth), "unset depth uses the default");
    Check(SliderFactor(full, 2) == unsigned(MinDepth), "depth has a visible minimum");
    Check(SliderFactor(half, 255) == 100, "depth is capped at the full slider");
    Check(EffectiveDepth(70) == 70, "chosen depth passes through");

    // Off reproduces the original orthographic matrix.
    const auto mono = Orthographic(1920, 1080, EyeTransform(off, 1920, 0));
    Check(Near(mono[0], 2.f / 1920) && Near(mono[3], -1.f) && Near(mono[5], 2.f / 1080) &&
              Near(mono[7], -1.f), "identity eye equals MakeOrthographicMatrix");

    // Half SBS: mono [0,1920] lands in [0,960] and [960,1920].
    for (unsigned eye = 0; eye < 2; ++eye) {
        const auto m = Orthographic(1920, 1080, EyeTransform(half, 1920, eye));
        Check(Near(Pixel(m, 0, 1920), eye * 960.f) && Near(Pixel(m, 1920, 1920), 960.f + eye * 960.f),
              "half side-by-side squeezes each eye into half the frame");
        // Must agree with Azahar's own DrawTopScreen placement (left/2 + eye*width/2).
        Check(Near(Pixel(m, 300, 1920), 150.f + eye * 960.f), "matches Azahar half SBS placement");
    }
    // Full SBS: layout is in half the frame and copied across unscaled.
    Check(MonoWidth(full, 1920) == 960 && MonoWidth(half, 1920) == 1920 && MonoWidth(off, 1920) == 1920,
          "mono composition width");
    for (unsigned eye = 0; eye < 2; ++eye) {
        const auto m = Orthographic(1920, 1080, EyeTransform(full, 1920, eye));
        Check(Near(Pixel(m, 100, 1920), 100.f + eye * 960.f), "full side-by-side offsets the right eye");
    }

    // Scissors stay inside their eye.
    auto s = SpanToEye(half, 1920, 1, 1800, 400);
    Check(s[0] == 1860 && s[1] == 60, "half SBS scissor is mapped and clipped to the right eye");
    s = SpanToEye(half, 1920, 0, 100, 200);
    Check(s[0] == 50 && s[1] == 100, "half SBS scissor for the left eye");
    s = SpanToEye(full, 1920, 1, 100, 200);
    Check(s[0] == 1060 && s[1] == 200, "full SBS scissor for the right eye");
    s = SpanToEye(off, 1920, 0, 100, 200);
    Check(s[0] == 100 && s[1] == 200, "mono scissor unchanged");

    // Pointer positions in either eye map back to the same GUI point.
    Check(Near(FromFrame(half, 1920, 150), 300) && Near(FromFrame(half, 1920, 1110), 300),
          "half SBS pointer maps from both eyes");
    Check(Near(FromFrame(full, 1920, 100), 100) && Near(FromFrame(full, 1920, 1060), 100),
          "full SBS pointer maps from both eyes");
    Check(Near(FromFrame(off, 1920, 1110), 1110), "mono pointer unchanged");

    // Per-eye 240-wide top draws match rules recorded from 480-wide mono draws.
    using namespace MM3D::WidescreenProbe;
    auto eye_draw = TransitionOverlay;
    eye_draw.width = 240;
    Check(Observe(eye_draw, {0, 0, 240, 400}), "built-in widescreen rule matches stereo eye draws");
    Draw saved{1, 2, 4, 480, 400, 0, 0, 0};
    saved_draws = {saved};
    saved.width = 240;
    Check(Observe(saved, {0, 0, 240, 400}), "saved widescreen rule matches stereo eye draws");
    saved.width = 320;
    Check(!Observe(saved, {0, 0, 320, 400}), "other widths still differ");

    std::puts("Stereo checks passed");
}
