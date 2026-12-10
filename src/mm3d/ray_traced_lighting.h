// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <array>
#include <memory>
#include <optional>
#include <span>
#include <vector>
#include "mm3d/ray_tracing.h"
#include "mm3d/scene_effects.h"

namespace MM3D {
// Render-thread owned. Builds bottom-level structures for opaque scene geometry
// and for water, a top-level structure holding both (instance masks 1 and 2),
// then shades the scene colour with ray-queried shadows, occlusion, one bounce
// of indirect light, light from glowing effects and water reflections.
// Host-written buffers and descriptor sets rotate through a few frames guarded
// by scheduler ticks.
class RayTracedLighting {
public:
    RayTracedLighting(const Vulkan::Instance&, Vulkan::Scheduler&, Vulkan::RenderManager&);
    ~RayTracedLighting();
    // Camera-space x, y, z per vertex, triangle lists.
    struct Geometry {
        std::span<const float> opaque;
        std::span<const std::uint32_t> colors;  // one RGBA8 colour per opaque triangle
        std::span<const std::uint32_t> normals; // three packed normals per opaque triangle
        std::span<const float> water;
        std::span<const float> cutout;          // alpha-tested triangles
        std::span<const std::uint32_t> cutout_records; // RayTracing::CutoutRecordWords each
        std::span<const std::uint8_t> cutout_masks;
    };
    // False when nothing was built.
    bool Build(const Geometry&);
    // What Shade needs to know about the frame beyond the image.
    struct Scene {
        std::optional<RayTracing::Matrix> camera; // camera-to-world, for blending frames
        std::uint64_t frame = 0;                  // varies the noise from frame to frame
        std::optional<std::array<float, 3>> fog;  // the game's fog colour, for light shafts
        Reflections::Options reflections;         // traced floor reflections follow these
        std::optional<std::array<float, 3>> water; // the water's own colour
    };
    // Uses the structures from the latest Build in this frame. (No default for
    // `scene`: GCC cannot use Scene's member defaults inside this class.)
    bool Shade(unsigned slot, const SceneEffects::Input&, const DepthOfField::Depth&,
               std::optional<std::array<float, 3>> light,
               std::span<const RayTracing::Emitter> emitters, RayTracing::Options,
               const Scene& scene);
    bool Failed() const { return failed; }

private:
    struct Buffer {
        vk::Buffer buffer{};
        vk::DeviceMemory memory{};
        vk::DeviceSize size{};
        vk::DeviceAddress address{};
        void* mapped{};
    };
    struct Level {
        Buffer vertices, colors, normals, storage;
        vk::AccelerationStructureKHR blas{};
        std::size_t capacity{}; // triangles
        vk::DeviceSize scratch{};
    };
    struct Frame {
        std::uint64_t tick{};
        Level opaque, water, cutout;
        Buffer cutout_records, cutout_masks;
        Buffer instances, scratch, tlas_storage;
        vk::AccelerationStructureKHR tlas{};
        vk::DeviceSize tlas_scratch{};
        std::array<Buffer, 2> extras{};
        std::array<vk::DescriptorSet, 2> sets{};
        std::array<Buffer, 2> stats{}; // per slot: light-facing pixels, blocked ones
        bool built{}, has_water{}, has_cutouts{};
    };
    struct Image {
        vk::Image image{};
        vk::DeviceMemory memory{};
        vk::ImageView view{};
    };
    struct Target {
        Image output, indirect_a, indirect_b; // composite result; path-traced light ping-pong
        unsigned w{}, h{};
    };
    // Each eye (and the 60 FPS midpoint image) keeps its own history of the
    // previous frame, so blending frames never mixes images from different views.
    struct History {
        unsigned slot{};
        VkImage color{};
        int x{}, y{};
        unsigned w{}, h{};
        std::array<Image, 2> light{}, fog{}, indirect{};
        unsigned current{};  // which of each pair this frame writes
        bool valid{};        // the other one holds a usable previous frame
        bool fresh{true};    // images not yet in the general layout
        std::optional<RayTracing::Matrix> camera;
        std::array<float, 4> projection{}, viewport{};
        std::uint64_t used{};
    };
    struct Retired {
        std::vector<Image> images;
        std::uint64_t tick;
    };

    bool Initialize();
    Buffer CreateBuffer(vk::DeviceSize size, vk::BufferUsageFlags usage, bool host,
                        bool device_address = true);
    void Destroy(Buffer&);
    void Destroy(Image&);
    void Destroy(Target&);
    void Retire(Target&);
    void Retire(History&);
    History& HistoryFor(unsigned slot, const SceneEffects::Input&);
    Image CreateImage(unsigned width, unsigned height, vk::Format, vk::ImageUsageFlags);
    void Destroy(Level&);
    void Destroy(Frame&);
    void Reserve(Level&, std::size_t triangles, bool opaque = true);
    void Reserve(Frame&, std::size_t opaque, std::size_t water, std::size_t cutout,
                 std::size_t mask_bytes);
    Frame* Acquire();

    const Vulkan::Instance& instance;
    Vulkan::Scheduler& scheduler;
    Vulkan::RenderManager& manager;
    bool initialized{}, failed{};
    vk::DescriptorSetLayout set_layout{};
    vk::DescriptorPool pool{};
    vk::PipelineLayout layout{};
    vk::Pipeline pipeline{}, trace_pipeline{}, denoise_pipeline{};
    std::array<float, 2> open_scene{1.f, 1.f}; // smoothed share of light-facing pixels that are lit
    float OpenSceneFactor(unsigned slot) const;
    vk::Sampler color_sampler{}, depth_sampler{};
    vk::DeviceSize scratch_alignment{256};
    std::vector<std::unique_ptr<Frame>> frames;
    Frame* current{};
    std::array<Target, 2> targets{};
    std::vector<Retired> retired;
    std::vector<History> histories;
    std::uint64_t shade_calls{};
};
} // namespace MM3D
