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
// Render-thread owned. Builds one bottom- and one top-level acceleration
// structure per world pass from camera-space triangles, then shades the scene
// colour with ray-queried shadows and occlusion. Host-written buffers and
// descriptor sets rotate through a few frames guarded by scheduler ticks.
class RayTracedLighting {
public:
    RayTracedLighting(const Vulkan::Instance&, Vulkan::Scheduler&, Vulkan::RenderManager&);
    ~RayTracedLighting();
    // Camera-space x, y, z per vertex, triangle list. False when nothing was built.
    bool Build(std::span<const float> triangles);
    // Uses the structure from the latest Build in this frame.
    bool Shade(unsigned slot, const SceneEffects::Input&, const DepthOfField::Depth&,
               std::optional<std::array<float, 3>> light, RayTracing::Options);
    bool Failed() const { return failed; }

private:
    struct Buffer {
        vk::Buffer buffer{};
        vk::DeviceMemory memory{};
        vk::DeviceSize size{};
        vk::DeviceAddress address{};
        void* mapped{};
    };
    struct Frame {
        std::uint64_t tick{};
        std::size_t capacity{}; // triangles
        Buffer vertices, instances, scratch, blas_storage, tlas_storage;
        vk::AccelerationStructureKHR blas{}, tlas{};
        std::array<vk::DescriptorSet, 2> sets{};
        bool built{};
    };
    struct Target {
        vk::Image image{};
        vk::DeviceMemory memory{};
        vk::ImageView view{};
        unsigned w{}, h{};
    };
    struct Retired {
        Target target;
        std::uint64_t tick;
    };

    bool Initialize();
    Buffer CreateBuffer(vk::DeviceSize size, vk::BufferUsageFlags usage, bool host);
    void Destroy(Buffer&);
    void Destroy(Target&);
    void DestroyStructures(Frame&);
    bool Reserve(Frame&, std::size_t triangles);
    Frame* Acquire();

    const Vulkan::Instance& instance;
    Vulkan::Scheduler& scheduler;
    Vulkan::RenderManager& manager;
    bool initialized{}, failed{};
    vk::DescriptorSetLayout set_layout{};
    vk::DescriptorPool pool{};
    vk::PipelineLayout layout{};
    vk::Pipeline pipeline{};
    vk::Sampler color_sampler{}, depth_sampler{};
    vk::DeviceSize scratch_alignment{256};
    std::vector<std::unique_ptr<Frame>> frames;
    Frame* current{};
    std::array<Target, 2> targets{};
    std::vector<Retired> retired;
};
} // namespace MM3D
