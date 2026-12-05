# Side-by-side 3D

DekUI can show Majora's Mask 3D in real stereoscopic 3D, with the left and
right eyes next to each other. Use it with a 3D TV, monitor or projector set to
Side-by-Side, a VR headset, a phone viewer, or cross-eyed free viewing.

## Using it

Open settings (F1), go to **Graphics → 3D**:

- **3D mode**
  - **Side-by-side (half width)**: each eye is squeezed into half the window. This is
    the format 3D TVs and projectors expect. Run DekUI fullscreen and switch the
    display's 3D mode to Side-by-Side.
  - **Side-by-side (full width)**: each eye keeps its own proportions in half the
    window. Use this for VR headsets, phone viewers and free viewing.
- **3D depth**: the 3DS 3D slider. 50% is the default; lower is easier on the eyes.
- **Swap eyes**: use it if depth looks inside-out, or for cross-eyed viewing.

Depth and eye swapping apply immediately. Changing the mode reapplies the
window layout.

While 3D is on:

- The game runs at its original 30 FPS. 60 FPS interpolation replays a single
  eye, so it pauses in 3D and returns with your saved choice when 3D is off.
- HUD panels moved from the bottom screen, the minimap, the notebook copy and the
  settings window are drawn into both eyes at screen depth.
- The 16:9 camera and camera zoom stay available.

## How it works

The 3DS renders a genuine second eye only when its 3D slider is above zero, and
the game then renders each eye at 240×400 instead of its mono 480×400.

- **Slider** (`core/hle/service/hid/hid.cpp`, `core/hle/kernel/shared_page.cpp`):
  the game sees the slider only in a side-by-side mode
  (`MM3D::Stereo::SliderFactor`). In mono it stays at zero, so the game never
  draws a hidden eye.
- **Settings** (`mm3d/player_settings*.h`): mode, depth and eye order are Azahar's
  `render_3d`, `factor_3d` and `swap_eyes_3d`, saved in the normal config. Only
  the mode triggers `System::ApplySettings`; HID and the presenter read depth and
  eye order live. Unsupported modes (anaglyph, interlaced, Cardboard) are stored
  as Off in packaged builds.
- **Presentation** (`video_core/renderer_vulkan/renderer_vulkan.cpp`): Azahar draws
  the two eye images. DekUI's own composition still runs in one mono coordinate
  space and is repeated per eye with an adjusted orthographic matrix and scissor
  (`MM3D::Stereo::Orthographic`, `SpanToEye`). Off runs a single pass with an
  identity eye, so mono output is unchanged.
- **GUI** (`mm3d/overlay.cpp`): ImGui lays out in mono space. Its draw lists are
  mapped into the left eye and a clone into the right eye, then submitted in one
  draw. Pointer input in either eye maps back to the same GUI point.
- **Widescreen** (`mm3d/widescreen_probe.h`): bypass rules recorded from 480-wide
  mono draws also match 240-wide eye draws.

## Testing checklist

Side-by-side 3D has not yet been checked in-game across the whole game. When
something looks wrong, note the mode, depth, resolution and whether 16:9 is on.

- Title screen, file select, Clock Town, a dungeon, and a cutscene.
- Pause menu (items, masks, map, gear), the Bomber's Notebook and song menu.
- Textboxes, minimap and the D-pad items.
- Pictograph Box (first-person view and the saved photo).
- Switching 3D on and off during gameplay, with 60 FPS selected.
- Swap eyes, and depth from 5% to 100%.

Unit checks: `mm3d_stereo_tests` and `mm3d_player_settings_tests`.
