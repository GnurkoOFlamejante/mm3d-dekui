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
    // Camera-space x, y, z per vertex, triangle lists, and one RGBA8 colour per
    // opaque triangle. False when nothing was built.
    bool Build(std::span<const float> opaque, std::span<const std::uint32_t> colors,
               std::span<const float> water);
    // Uses the structures from the latest Build in this frame.
    bool Shade(unsigned slot, const SceneEffects::Input&, const DepthOfField::Depth&,
               std::optional<std::array<float, 3>> light,
               std::span<const RayTracing::Emitter> emitters, RayTracing::Options);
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
        Buffer vertices, colors, storage;
        vk::AccelerationStructureKHR blas{};
        std::size_t capacity{}; // triangles
        vk::DeviceSize scratch{};
    };
    struct Frame {
        std::uint64_t tick{};
        Level opaque, water;
        Buffer instances, scratch, tlas_storage;
        vk::AccelerationStructureKHR tlas{};
        vk::DeviceSize tlas_scratch{};
        std::array<Buffer, 2> extras{};
        std::array<vk::DescriptorSet, 2> sets{};
        std::array<Buffer, 2> stats{}; // per slot: light-facing pixels, blocked ones
        bool built{}, has_water{};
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
    struct Retired {
        Target target;
        std::uint64_t tick;
    };

    bool Initialize();
    Buffer CreateBuffer(vk::DeviceSize size, vk::BufferUsageFlags usage, bool host,
                        bool device_address = true);
    void Destroy(Buffer&);
    void Destroy(Image&);
    void Destroy(Target&);
    Image CreateImage(unsigned width, unsigned height, vk::Format, vk::ImageUsageFlags);
    void Destroy(Level&);
    void Destroy(Frame&);
    void Reserve(Level&, std::size_t triangles);
    void Reserve(Frame&, std::size_t opaque, std::size_t water);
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
};
} // namespace MM3D
