## Unreleased

### Added

- **Side-by-side 3D**
  - Enable under **Graphics → 3D**. Half width for 3D TVs and projectors; full width for VR headsets and viewers.
  - Uses the game's real left and right eyes. Adjustable depth and eye swap apply live.
  - HUD panels, minimap and the settings window are drawn in both eyes. The game runs at 30 FPS while 3D is on.
  - See `docs/mm3d/stereo-3d.md`.
- **Reflections (experimental)**
  - Enable under **Graphics → Reflections**. Screen-space reflections on floors and water, with strength and distance controls.
  - Only what is already on screen can be reflected, so reflections fade near the screen edges.
- **Ray tracing (experimental)**
  - Enable under **Graphics → Ray tracing**. Needs a GPU with Vulkan ray queries (NVIDIA RTX, AMD RX 6000 or newer).
  - Hardware ray-traced shadows from the scene's main directional light, and ray-traced ambient occlusion.
  - Scene geometry comes from CPU vertex processing, so Hardware shaders must be off. Transparent effects cast no shadows.
  - Bounce light (global illumination), light and shadows from fire, fairies and other glowing effects, and water reflections.
  - **Path tracing** option for bounce light: several bounces per path, light from surfaces just off screen, and a denoiser. Off-screen surfaces use their vertex colour, since their textures are unknown.
- Reflections skip grass and rough, textured ground, and use the world's real up direction to find floors.

### Fixed

- Scene effects (depth of field, occlusion, reflections, ray tracing) no longer switch off when a smaller inset draw follows the world. The log now records why scene effects are skipped.
- Ray tracing includes opaque geometry drawn with blending enabled, which was missing from shadows and occlusion.
- Floors seen at a grazing angle no longer get flipped normals, which caused stripes in occlusion, bounce light and reflections.
- Ray-traced water reflections no longer appear on blob shadows and other translucent layers lying on the ground, or on translucent layers overhead.
- Ray-traced shadows fade out in enclosed scenes (forest canopy, interiors) where the scene's light reaches almost nothing, instead of darkening everything. Distant, fogged scenery is no longer darkened.
- Large glowing effects such as fog and light shafts no longer count as light sources. Light from glowing effects wraps more softly around low-poly models.
- Ray-traced shadows no longer flicker between frames. The game turns nearby torches into per-character lights, and the brightest of those changed from frame to frame; the shadow light is now the one shared by the most geometry, and it is kept from frame to frame unless another light clearly takes over.
- **Smooth lighting on characters**: the ray tracer now uses the game's own smooth per-vertex normals (from its lighting quaternions) wherever the screen shows lit geometry, instead of normals from the depth image that are flat per polygon. Shadows, occlusion, glow light and path tracing follow the models' curves.
- **Blend frames** (on by default): shadows, occlusion, glow light, path tracing and light shafts are blended with the previous frames, reprojected with the game's camera, with a separate history per eye and for the 60 FPS midpoint image. Noise now changes every frame and averages out. Pixels whose surface changed are not blended.
- **Shadow softness**: shadow rays aim at a light with a size, so shadow edges soften with distance from what casts them. Glow-light shadows soften too.
- **Light shafts**: beams of light through fog where the light is partly blocked, tinted by the game's fog colour.
- **Trace floor reflections** (on by default): shiny floors are reflected with ray tracing, using the Reflections settings and replacing the screen-space reflections, so off-screen objects show and nothing cuts off at the screen edges.
- Glow lights are split into **fire**, **fairies** and **other glows**, each with its own slider. Glows are followed from frame to frame in the world using the game's camera: positions are smoothed, lights fade in and out instead of popping, and a glow seen moving around (Tatl, other fairies) counts as a fairy. Fire is told apart by its orange-to-red colour, now read from the effect's texture rather than only its vertex colours. Fairy light casts no shadows by default (**Fairies cast shadows** turns them on), since those shadows swing around as the fairy moves.
- New **Hide the game's own shadows** option (on by default): while ray-traced shadows are on, the dark patches the game draws under characters are left out so shadows do not double up. The log notes the first one left out, and a few flat see-through patches that were kept.
- **Shadows from leaves, grass and fences** (on by default): see-through textures such as leaves, grass, railings and grates cast shadows in their own shape, with light passing through the gaps. Each texture's alpha is copied at up to 64×64 and tested on the GPU the way the game's alpha test does.
- **Sky-tinted shadows**: shadowed areas take on the sky or fog colour of the area instead of plain grey.
- **Sun glints**: bright highlights of the sun or main light on water and shiny floors, only where the light reaches.
- **Better water**: reflections now include what is off screen (by vertex colour), deep water darkens and takes on the water's colour (**Water depth tint**), and small moving waves bend reflections and what is seen through the water (**Water ripples**).
- **Light from bright surfaces**: very bright surfaces such as lit windows, lava and glowing crystals add more of their colour to bounce light and path tracing.
- **Glow halos**: a soft haze in the air around torches, fairies and other glows, stronger in fog.
- **Colour and camera** section under **Graphics**, working with or without ray tracing: colour presets (Neutral, Vivid, Warm, Cool, Cinematic, Faded), contrast, saturation, warmth, vignette, **sharpening**, and **camera motion blur** (off by default; camera cuts are not blurred). Applies to the game world only, not the HUD.
- **Rumble** under **Controls**, in the spirit of the N64 Rumble Pak: controllers rumble when Link is hurt (stronger for bigger hits) and when the game shakes the camera, such as earthquakes, explosions, boss stomps and Goron pounds. On by default, with a strength slider and a test button. Uses SDL rumble, so it works with XInput, PlayStation, Switch and other controllers that support it.

### Fixed

- Windows builds now ship `SDL3.dll`, which MSYS2's SDL2 compatibility layer loads at startup.

## 1.1.0

### Added

- **ZL and ZR for item slots I and II**
  - Enable **Use stick-click controls** under Controls.
  - **Right-stick click:** enter first-person view or use the Pictograph Box.
  - **Left-stick click:** toggle the minimap.
  - **ZL:** equip and use Item I.
  - **ZR:** equip and use Item II.

- **Fan translation support**
  - Import a compatible translation pack under **Controls → Fan translation**.
  - Made primarily to allow for the Portuguese translation.

- **Widescreen + HD Pictograph photos**
  - Pictograph photos are now taken in widescreen and at the resolution of the window.

### Improved

- &nbsp;&nbsp;&nbsp;&nbsp;**Numerous 60 FPS interpolation improvements**
  - Expanded coverage for previously missed actor parts, moving objects, water, and particle effects.
  - Brought additional CPU particle-interpolation coverage to GPU mode.
  - Improved recovery from interpolation interruptions when entering water.

  <details>

  <summary><b>&nbsp;Detailed interpolation improvements</b></summary>

  > &nbsp;&nbsp;&nbsp;&nbsp;**Actors, Bosses & Objects**
  >
  > - Horseback bowstring motion, including firing, and Bunny Hood ears.
  > - Burrowed Deku Link's protruding head.
  > - Additional sliding doors in Spider House, Ikana, Pirate Fortress, and Great Bay Temple.
  > - Marine Research Lab fish and Bombchus.
  > - Freezard shrinking during defeat and Snowhead's rising pillar ice sections.
  > - Great Bay Temple's spinning machinery.
  > - Wart's body, eye, and bubbles.
  > - Gekko's small green jelly bubbles and combined jelly.
  > - Deku Princess's eyes following her head and Koume's target.
  > - Cow tails and the ghost balloon.
  > - Eyegore's previously missed meshes.
  > - Giant Link's hands when holding a boulder.
  > - Red and blue Twinmold during punching and swinging.

  > &nbsp;&nbsp;&nbsp;&nbsp;**Particles & Environmental Effects**
  >
  > - More waterfall effects in Great Bay and Zora Hall.
  > - Swimming Zora bubbles and popped-bubble particles.
  > - Mirror-shield reflected light and its animated glow.
  > - Stone Tower's fire rings and updrafts.
  > - Garo Master's sword flames.

  > &nbsp;&nbsp;&nbsp;&nbsp;**GPU Interpolation**
  >
  > - Expanded coverage for bubbles, ice particles, sparks, sword trails, shockwaves, and Garo sword flames.
  > - Added missing handling for fireworks, chest particles, fire impacts, droplets, ripples, and splashes.
  > - Expanded coverage for snow, forest particles, leaves, debris, moths, and torch animation.

  </details>

- **Audio modes**
  - Replaced the previous choices with **Balanced** and **Accurate HLE**.
  - **Balanced** corrects only incorect emulator sounds while maintaining the crispness of standard HLE audio.
  - **Accurate HLE** applies the broader audio-accuracy behavior, can sound more muffled.


### Fixed

- Fixed annoying switches to 30fps when underwater which were especially prevalent in the Great Bay Temple
- Fixed a softlock when striking an owl statue with a Deku Stick while strike activation is enabled.
- Fixed black screen on start up caused by a presentation deadlock when interpolation was on.
- Fixed a GPU-specific interpolation rejection during the day-closing transition.
- Fixed the Gear Pictograph retaining its old centered position after an update.
- Fixed the Moon mask-selection description box retaining its old centered position after an update.

## 1.0.0

### Added
- **New difficulty options**
  - **Fast Time**
    - Use the faster first-cycle clock speed for all cycles
  - **Time Penalty on Death**
    - Dying advances time by six hours.
- **Cutscene FOV slider**
  - Adjustable from 45° to 70°. Values above 49° are not recommended, as it may reveal missing geometry.
- **Disable Fog**
  - Removes atmospheric fog effects. Not recommended, as fog is used for atmospheric effect.

### Improved

- &nbsp;&nbsp;&nbsp;&nbsp;**Extensive 60 FPS interpolation improvements**
  - Improved animations across characters, bosses, objects, particles, environmental effects, cutscenes, HUD elements, and menus.
  - Fixed numerous previously missed animations and visual artifacts.
  - Expanded particle interpolation, particularly in CPU mode.

  <details>
    
  <summary><b>&nbsp;Detailed interpolation improvements</b></summary>
  
  > &nbsp;&nbsp;&nbsp;&nbsp;**Actors, Bosses & Objects**
  >
  > - Postman's cap and bag, Carpenter's carried wood, and Milk Road worker's pickaxe.
  > - Tingle's balloon, Madame Aroma's mesh, and Business Scrub animations.
  > - Captain Keeta's head, Dodongo's body materials, and Gabora's head.
  > - Twinmold's body segments and tails.
  > - Giant Link's skeleton, hands, and arms.
  > - Majora's Mask's hanging strands and Majora's Wrath's whip and tentacle chains.
  > - The four giants' previously missed leg meshes.
  > - Gyorg's smaller fish.

  > &nbsp;&nbsp;&nbsp;&nbsp;**Particles & Environmental Effects**
  >
  > - Falling water droplets, ripples, bubbles, and flowing water.
  > - Waterfall textures, foam, runoff, and pool surfaces.
  > - Great Bay Temple's pipes, water jets, and water-wheel effects.
  > - Gyorg's water deformation and splash effects.
  > - Leaves, snow, moths, dust, sparks, and explosions.

  > &nbsp;&nbsp;&nbsp;&nbsp;**Songs, Cutscenes & Screen Effects**
  >
  > - Epona's Song scrolling effects.
  > - Song of Time's falling sequence.
  > - Lens distortion during time-manipulation songs.
  > - Moon approach effects and swirling purple layers.

  > &nbsp;&nbsp;&nbsp;&nbsp;**HUD, Textboxes & Menus**
  >
  > - Textbox opening and closing animations.
  > - Magic-meter and heart animations.
  > - Location banners and credits scrolling.
  > - Items, Masks, Gear, and world-map transitions.
  > - File-select and confirmation-window animations.

  </details>

- **Menu and interface improvements**
  - Moved the Moon's mask-selection interface onto the main screen, originally left out as an oversight.
  - Improved file-select transitions and file-stone entrance animations.
  - Improved Schedule and Event Notes scrollbar coverage and spacing.

- **Pictograph handling**
  - The "A Choose" prompt now becomes fully opaque when a photo is available to view.

### Fixed
- Fixed game reverting 30fps during day closing in effect when using interpolation.
- Fixed rapid screen flashes while in first-person view in certain outdoor areas.
- Fixed Lens of Truth revealing elements at widescreen edges.
- Fixed some bushes flickering or disappearing after nearby bushes were cut.
- Fixed saved Pictograph photos incorrectly replacing the paused game background when going to Gear screen.
- Fixed newly learned character portrait highlights.
- Fixed Schedule and Event Notes layout inconsistencies, including footer spacing and new-entry badges.

### Other Changes
- Removed the interpolation work-in-progress notice from settings.

Thank you to everyone for enjoying the mod so much! I am planning to 
take an extended break from this mod as I am happy with where it's at. 
That means I will not be working on an Android or a Switch port. 

However, as this repo is open source and LLM's are readily available, I encourage 
anyone interested in ports for these devices to fork this repository 
and submit pull requests to allow the building of them. 

There will likely be one or two smaller updates on the way to continue addressing performance
improvements, crashes, and other issues users run into.

---

## 1.0.0-beta.2

### Added
- **60 FPS interpolation**
  - CPU interpolation (default) and GPU interpolation.
  - Original 30 FPS option available under Graphics.
  - **Note:** Interpolation is a work in progress. Expect visual artifacts, some textures/models still running at 30 FPS, and potential slowdowns on lower-end hardware. These issues will continue to be addressed in future updates.
- **French and Spanish language support**
  - Includes translated button prompts and messages.
- **New toggleable restoration features**
  - **Classic Saving**
    - Closely mimics the original N64 saving system.
    - Saving at an owl statue creates a temporary save.
    - Saving returns to the title screen only if a Song of Time save already exists.
    - A glowing icon appears next to your profile name to indicate a temporary save.
    - Temporary saves are consumed when loaded; permanent Song of Time saves remain.
    - Saving at feather statues is disabled while Classic Saving is enabled.
    - Avoid repeatedly toggling this feature to prevent unexpected behavior.
    - **Default:** Project Restoration saving behavior.
  - **Classic Song of Double Time**
    - Mimics N64 behavior by advancing time only to dawn or night.
  - **Bombers Don't Approach Automatically**
    - Prevents Bombers from automatically running up to you.
  - **Activate Owl Statues with a Sword**
    - Owl statues can only be activated by striking them.
    - Skips Tatl's explanation in Clock Town and automatic activation.
- **Draw-distance sliders**
  - Adjustable draw distance for NPCs and other distant objects.
- **New Quality-of-Life (QoL) tab**
  - Disable Tatl interruptions.
  - Disable low-health beeping.
- **New difficulty options**
  - 3× prices and fees.
  - Double defense (reduces damage by 1/3 instead of 1/2).
- **Customizable HUD elements**
  - Minimap opacity.
  - Location banner positioning.
- **Apple Silicon macOS support**
- **Configurable hotkeys**
  - Fullscreen.
  - Custom textures.

### Improved
- Reduced CPU interpolation overhead and frame-presentation stalls.
- **Reworked Majora-themed sidebars**
  - "Select an Item" no longer uses a background.
  - "Songs" now uses a cleaner, semi-transparent background.
- Menus now adapt to screen shrinking at the end of Days 1 and 2.
- Ocarina prompts remain visible while the song list is open.
- Added a fading backdrop behind the Song of Double Time selector.
- Added an F1 hint at startup to help users locate the settings menu.
- Fullscreen/windowed preference is now remembered.
- Pressing Esc exits fullscreen.

### Fixed
- Removed unused editor profiles accidentally included in previous builds.
- Disabled automatic editor snapshots in release builds.
- Reduced cutscene FOV by 2 degrees to prevent missing geometry from being visible.
- Fixed gyro input failing after controller reconnection.
- Fixed Gear-screen issues, including particles and rain continuing to move while paused.
- Fixed controller mapping incorrectly detecting stick movement when assigning buttons.

### Coming Soon
- Further interpolation optimizations and improvements.
- Android support.

---

## 1.0.0-beta.1 (2026-10-02)

- Initial release.
