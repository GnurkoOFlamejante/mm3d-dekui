// SPDX-License-Identifier: GPL-2.0-or-later
#include "mm3d/ray_traced_lighting.h"
#include <cstring>
#include <stdexcept>
#include "common/common_types.h"
#include "common/logging/log.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_render_manager.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"

namespace MM3D {
namespace {
constexpr auto Shader = R"glsl(#version 460
#extension GL_EXT_ray_query : require
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform sampler2D color_image;
layout(binding=1) uniform sampler2D depth_image;
layout(binding=2,rgba8) writeonly uniform image2D output_image;
layout(binding=3) uniform accelerationStructureEXT scene;
layout(push_constant) uniform Params {
    ivec4 rect;
    vec4 depth;      // A, B, W-buffer, clear
    vec4 projection; // rotated PICA perspective: p01, p10, p02, p12
    vec4 viewport;
    vec4 light;      // camera-space direction toward the light; w: present
    vec4 params;     // shadow strength, occlusion strength, occlusion radius, unused
} p;
float distance_at(ivec2 at) {
    float z=texelFetch(depth_image,at,0).r;
    if(abs(z-p.depth.w)<1e-7)return 1e8;
    float d=p.depth.z>0.5?(z-p.depth.y)/p.depth.x:p.depth.y/(z-p.depth.x);
    return (isnan(d)||isinf(d)||d<=0)?1e8:d;
}
vec3 position_at(ivec2 at) {
    vec2 ndc=(vec2(at)-p.viewport.xy+0.5)/p.viewport.zw*2.0-1.0;
    float d=distance_at(at);
    return vec3((ndc.y+p.projection.w)/p.projection.y*d,
                (ndc.x+p.projection.z)/p.projection.x*d,-d);
}
ivec2 bounded(ivec2 at) {return clamp(at,p.rect.xy,p.rect.xy+p.rect.zw-1);}
vec3 normal_at(ivec2 at,vec3 center) {
    vec3 left=center-position_at(bounded(at-ivec2(1,0)));
    vec3 right=position_at(bounded(at+ivec2(1,0)))-center;
    vec3 down=center-position_at(bounded(at-ivec2(0,1)));
    vec3 up=position_at(bounded(at+ivec2(0,1)))-center;
    vec3 dx=abs(left.z)<abs(right.z)?left:right;
    vec3 dy=abs(down.z)<abs(up.z)?down:up;
    vec3 n=cross(dx,dy);
    if(dot(n,n)<1e-12)return vec3(0.0);
    n=normalize(n);if(n.z<0.0)n=-n;
    return n;
}
float rotation_noise(vec2 v) {return fract(52.9829189*fract(dot(v,vec2(0.06711056,0.00583715))));}
bool blocked(vec3 origin,vec3 direction,float tmax) {
    rayQueryEXT query;
    rayQueryInitializeEXT(query,scene,gl_RayFlagsOpaqueEXT|gl_RayFlagsTerminateOnFirstHitEXT,
                          0xFF,origin,0.0,direction,tmax);
    while(rayQueryProceedEXT(query)) {}
    return rayQueryGetIntersectionTypeEXT(query,true)!=gl_RayQueryCommittedIntersectionNoneEXT;
}
void main() {
    ivec2 local=ivec2(gl_GlobalInvocationID.xy);
    if(any(greaterThanEqual(local,p.rect.zw)))return;
    ivec2 at=local+p.rect.xy;
    vec4 color=texelFetch(color_image,at,0);
    float d=distance_at(at);
    float shade=1.0;
    if(d<1e7) {
        vec3 position=position_at(at);
        vec3 n=normal_at(at,position);
        if(n!=vec3(0.0)) {
            // Depth is 24-bit, so start rays slightly off the surface.
            vec3 origin=position+n*max(0.5,d*0.004);
            if(p.light.w>0.5 && p.params.x>0.0) {
                float facing=dot(n,p.light.xyz);
                // Only surfaces the light reaches can be shadowed; the game
                // already shades the ones turned away.
                if(facing>0.0 && blocked(origin,p.light.xyz,20000.0))
                    shade*=1.0-p.params.x*smoothstep(0.0,0.3,facing);
            }
            if(p.params.y>0.0) {
                // Cosine-weighted hemisphere, rotated per pixel.
                vec3 t=normalize(abs(n.x)<0.9?cross(n,vec3(1.0,0.0,0.0)):cross(n,vec3(0.0,1.0,0.0)));
                vec3 b=cross(n,t);
                float spin=rotation_noise(vec2(at))*6.2831853;
                float hits=0.0;
                for(int i=0;i<6;++i) {
                    float u=(float(i)+0.5)/6.0;
                    float phi=float(i)*2.39996323+spin;
                    float r=sqrt(u);
                    vec3 direction=normalize(t*(r*cos(phi))+b*(r*sin(phi))+n*sqrt(1.0-u));
                    hits+=blocked(origin,direction,p.params.z)?1.0:0.0;
                }
                shade*=1.0-p.params.y*hits/6.0;
            }
        }
    }
    imageStore(output_image,at,vec4(color.rgb*shade,color.a));
}
)glsl";
struct Params {
    std::array<int, 4> rect;
    std::array<float, 4> depth, projection, viewport, light, params;
};
static_assert(sizeof(Params) == 96);
constexpr unsigned FrameCount = 4;
vk::DeviceSize AlignUp(vk::DeviceSize x, vk::DeviceSize a) {
    return (x + a - 1) / a * a;
}
// Acceleration-structure inputs use the C structs: their geometry unions are
// plain C unions, independent of vulkan-hpp's constructor settings.
VkAccelerationStructureGeometryKHR TriangleGeometry(VkDeviceAddress vertices, u32 triangles) {
    VkAccelerationStructureGeometryKHR g{};
    g.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    g.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    g.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    auto& t = g.geometry.triangles;
    t.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    t.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    t.vertexData.deviceAddress = vertices;
    t.vertexStride = sizeof(float) * 3;
    t.maxVertex = triangles * 3 - 1;
    t.indexType = VK_INDEX_TYPE_NONE_KHR;
    return g;
}
VkAccelerationStructureGeometryKHR InstanceGeometry(VkDeviceAddress instances) {
    VkAccelerationStructureGeometryKHR g{};
    g.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    g.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    g.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    g.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    g.geometry.instances.arrayOfPointers = VK_FALSE;
    g.geometry.instances.data.deviceAddress = instances;
    return g;
}
VkAccelerationStructureBuildGeometryInfoKHR BuildInfo(const VkAccelerationStructureGeometryKHR& g,
                                                      bool top, VkAccelerationStructureKHR dst,
                                                      VkDeviceAddress scratch) {
    VkAccelerationStructureBuildGeometryInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    info.type = top ? VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
                    : VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    info.flags = top ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
                     : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.dstAccelerationStructure = dst;
    info.geometryCount = 1;
    info.pGeometries = &g;
    info.scratchData.deviceAddress = scratch;
    return info;
}
VkAccelerationStructureBuildSizesInfoKHR BuildSizes(vk::Device device,
                                                    const VkAccelerationStructureGeometryKHR& g,
                                                    bool top, u32 primitives) {
    const auto info = BuildInfo(g, top, VK_NULL_HANDLE, 0);
    VkAccelerationStructureBuildSizesInfoKHR sizes{};
    sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    VULKAN_HPP_DEFAULT_DISPATCHER.vkGetAccelerationStructureBuildSizesKHR(
        static_cast<VkDevice>(device), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info,
        &primitives, &sizes);
    return sizes;
}
} // namespace

RayTracedLighting::RayTracedLighting(const Vulkan::Instance& i, Vulkan::Scheduler& s,
                                     Vulkan::RenderManager& m)
    : instance(i), scheduler(s), manager(m) {}

RayTracedLighting::~RayTracedLighting() {
    if (!initialized) return;
    manager.EndRendering();
    scheduler.Finish();
    const auto d = instance.GetDevice();
    for (auto& f : frames) {
        DestroyStructures(*f);
        Destroy(f->vertices);
        Destroy(f->instances);
    }
    for (auto& t : targets) Destroy(t);
    for (auto& r : retired) Destroy(r.target);
    d.destroyPipeline(pipeline);
    d.destroyPipelineLayout(layout);
    d.destroyDescriptorPool(pool);
    d.destroyDescriptorSetLayout(set_layout);
    d.destroySampler(color_sampler);
    d.destroySampler(depth_sampler);
}

bool RayTracedLighting::Initialize() {
    if (initialized || failed) return initialized;
    if (!instance.IsRayQuerySupported()) {
        failed = true;
        return false;
    }
    const auto d = instance.GetDevice();
    try {
        const auto props = instance.GetPhysicalDevice()
                               .getProperties2<vk::PhysicalDeviceProperties2,
                                               vk::PhysicalDeviceAccelerationStructurePropertiesKHR>();
        scratch_alignment = std::max<vk::DeviceSize>(
            1, props.get<vk::PhysicalDeviceAccelerationStructurePropertiesKHR>()
                   .minAccelerationStructureScratchOffsetAlignment);

        const std::array<vk::DescriptorSetLayoutBinding, 4> bindings{{
            {0, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eCompute},
            {1, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eCompute},
            {2, vk::DescriptorType::eStorageImage, 1, vk::ShaderStageFlagBits::eCompute},
            {3, vk::DescriptorType::eAccelerationStructureKHR, 1, vk::ShaderStageFlagBits::eCompute}}};
        set_layout = d.createDescriptorSetLayout(
            {.bindingCount = u32(bindings.size()), .pBindings = bindings.data()});
        constexpr u32 sets = FrameCount * 2;
        const std::array<vk::DescriptorPoolSize, 3> sizes{{
            {vk::DescriptorType::eCombinedImageSampler, sets * 2},
            {vk::DescriptorType::eStorageImage, sets},
            {vk::DescriptorType::eAccelerationStructureKHR, sets}}};
        pool = d.createDescriptorPool(
            {.maxSets = sets, .poolSizeCount = u32(sizes.size()), .pPoolSizes = sizes.data()});
        const vk::PushConstantRange range{vk::ShaderStageFlagBits::eCompute, 0, sizeof(Params)};
        layout = d.createPipelineLayout({.setLayoutCount = 1,
                                         .pSetLayouts = &set_layout,
                                         .pushConstantRangeCount = 1,
                                         .pPushConstantRanges = &range});
        auto sampler = vk::SamplerCreateInfo{};
        sampler.magFilter = sampler.minFilter = vk::Filter::eNearest;
        sampler.addressModeU = sampler.addressModeV = sampler.addressModeW =
            vk::SamplerAddressMode::eClampToEdge;
        color_sampler = d.createSampler(sampler);
        depth_sampler = d.createSampler(sampler);
        const auto shader =
            Vulkan::Compile(Shader, vk::ShaderStageFlagBits::eCompute, d, "", true);
        if (!shader) throw std::runtime_error("ray query shader did not compile");
        const auto result = d.createComputePipeline(
            {}, vk::ComputePipelineCreateInfo{
                    .stage = {.stage = vk::ShaderStageFlagBits::eCompute,
                              .module = shader,
                              .pName = "main"},
                    .layout = layout});
        d.destroyShaderModule(shader);
        if (result.result != vk::Result::eSuccess)
            throw std::runtime_error("unable to create ray query pipeline");
        pipeline = result.value;
    } catch (const std::exception& e) {
        LOG_ERROR(Render_Vulkan, "Ray-traced lighting disabled: {}", e.what());
        failed = true;
        return false;
    }
    initialized = true;
    LOG_INFO(Render_Vulkan, "Ray-traced lighting ready");
    return true;
}

RayTracedLighting::Buffer RayTracedLighting::CreateBuffer(vk::DeviceSize size,
                                                          vk::BufferUsageFlags usage, bool host) {
    const auto d = instance.GetDevice();
    Buffer b{};
    b.size = std::max<vk::DeviceSize>(size, 256);
    b.buffer = d.createBuffer({.size = b.size,
                               .usage = usage | vk::BufferUsageFlagBits::eShaderDeviceAddress,
                               .sharingMode = vk::SharingMode::eExclusive});
    const auto req = d.getBufferMemoryRequirements(b.buffer);
    const auto props = instance.GetPhysicalDevice().getMemoryProperties();
    const auto wanted = host ? vk::MemoryPropertyFlagBits::eHostVisible |
                                   vk::MemoryPropertyFlagBits::eHostCoherent
                             : vk::MemoryPropertyFlags{vk::MemoryPropertyFlagBits::eDeviceLocal};
    u32 type = 0;
    while (type < props.memoryTypeCount &&
           (!(req.memoryTypeBits & (1u << type)) ||
            (props.memoryTypes[type].propertyFlags & wanted) != wanted))
        ++type;
    if (type == props.memoryTypeCount) {
        d.destroyBuffer(b.buffer);
        throw std::runtime_error("no memory type for ray tracing buffer");
    }
    const vk::StructureChain<vk::MemoryAllocateInfo, vk::MemoryAllocateFlagsInfo> alloc{
        vk::MemoryAllocateInfo{.allocationSize = req.size, .memoryTypeIndex = type},
        vk::MemoryAllocateFlagsInfo{.flags = vk::MemoryAllocateFlagBits::eDeviceAddress}};
    b.memory = d.allocateMemory(alloc.get());
    d.bindBufferMemory(b.buffer, b.memory, 0);
    if (host) b.mapped = d.mapMemory(b.memory, 0, b.size);
    b.address = d.getBufferAddressKHR({.buffer = b.buffer});
    return b;
}

void RayTracedLighting::Destroy(Buffer& b) {
    const auto d = instance.GetDevice();
    if (b.mapped) d.unmapMemory(b.memory);
    d.destroyBuffer(b.buffer);
    d.freeMemory(b.memory);
    b = {};
}

void RayTracedLighting::Destroy(Target& t) {
    const auto d = instance.GetDevice();
    d.destroyImageView(t.view);
    d.destroyImage(t.image);
    d.freeMemory(t.memory);
    t = {};
}

void RayTracedLighting::DestroyStructures(Frame& f) {
    const auto d = instance.GetDevice();
    d.destroyAccelerationStructureKHR(f.blas);
    d.destroyAccelerationStructureKHR(f.tlas);
    f.blas = f.tlas = nullptr;
    Destroy(f.scratch);
    Destroy(f.blas_storage);
    Destroy(f.tlas_storage);
    f.capacity = 0;
    f.built = false;
}

// Sizes every buffer and structure of a free frame for at least `triangles`.
bool RayTracedLighting::Reserve(Frame& f, std::size_t triangles) {
    if (f.capacity >= triangles && f.blas) return true;
    const auto d = instance.GetDevice();
    DestroyStructures(f);
    Destroy(f.vertices);
    const std::size_t capacity = std::max<std::size_t>(triangles + triangles / 2, 4096);

    const auto blas_sizes = BuildSizes(d, TriangleGeometry(0, u32(capacity)), false, u32(capacity));
    const auto tlas_sizes = BuildSizes(d, InstanceGeometry(0), true, 1);

    f.vertices = CreateBuffer(capacity * 9 * sizeof(float),
                              vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR,
                              true);
    if (!f.instances.buffer)
        f.instances = CreateBuffer(sizeof(VkAccelerationStructureInstanceKHR),
                                   vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR,
                                   true);
    f.scratch = CreateBuffer(std::max(blas_sizes.buildScratchSize, tlas_sizes.buildScratchSize) +
                                 scratch_alignment,
                             vk::BufferUsageFlagBits::eStorageBuffer, false);
    f.blas_storage = CreateBuffer(blas_sizes.accelerationStructureSize,
                                  vk::BufferUsageFlagBits::eAccelerationStructureStorageKHR, false);
    f.tlas_storage = CreateBuffer(tlas_sizes.accelerationStructureSize,
                                  vk::BufferUsageFlagBits::eAccelerationStructureStorageKHR, false);
    f.blas = d.createAccelerationStructureKHR({.buffer = f.blas_storage.buffer,
                                               .size = blas_sizes.accelerationStructureSize,
                                               .type = vk::AccelerationStructureTypeKHR::eBottomLevel});
    f.tlas = d.createAccelerationStructureKHR({.buffer = f.tlas_storage.buffer,
                                               .size = tlas_sizes.accelerationStructureSize,
                                               .type = vk::AccelerationStructureTypeKHR::eTopLevel});
    f.capacity = capacity;
    return true;
}

RayTracedLighting::Frame* RayTracedLighting::Acquire() {
    for (auto& f : frames)
        if (scheduler.IsFree(f->tick)) return f.get();
    if (frames.size() < FrameCount) {
        auto f = std::make_unique<Frame>();
        const std::array layouts{set_layout, set_layout};
        const auto sets = instance.GetDevice().allocateDescriptorSets(
            {.descriptorPool = pool, .descriptorSetCount = 2, .pSetLayouts = layouts.data()});
        f->sets = {sets[0], sets[1]};
        frames.push_back(std::move(f));
        return frames.back().get();
    }
    // Every frame is still in flight: wait for the oldest.
    auto oldest = std::min_element(frames.begin(), frames.end(), [](const auto& a, const auto& b) {
        return a->tick < b->tick;
    });
    scheduler.Wait((*oldest)->tick);
    return oldest->get();
}

bool RayTracedLighting::Build(std::span<const float> triangles) {
    current = nullptr;
    const std::size_t count = triangles.size() / 9;
    if (!count || !Initialize()) return false;
    manager.EndRendering();
    scheduler.FlushReplay();
    try {
        Frame* f = Acquire();
        Reserve(*f, count);
        std::memcpy(f->vertices.mapped, triangles.data(), count * 9 * sizeof(float));
        const auto d = instance.GetDevice();
        VkAccelerationStructureInstanceKHR instance_data{};
        instance_data.transform.matrix[0][0] = instance_data.transform.matrix[1][1] =
            instance_data.transform.matrix[2][2] = 1.f;
        instance_data.mask = 0xFF;
        instance_data.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        instance_data.accelerationStructureReference =
            d.getAccelerationStructureAddressKHR({.accelerationStructure = f->blas});
        std::memcpy(f->instances.mapped, &instance_data, sizeof(instance_data));
        f->tick = scheduler.CurrentTick();
        f->built = true;
        current = f;

        const auto scratch = AlignUp(f->scratch.address, scratch_alignment);
        scheduler.Record([blas = static_cast<VkAccelerationStructureKHR>(f->blas),
                          tlas = static_cast<VkAccelerationStructureKHR>(f->tlas),
                          vertices = f->vertices.address, instances = f->instances.address,
                          scratch, count = u32(count)](vk::CommandBuffer cmd) {
            const auto& vk_dispatch = VULKAN_HPP_DEFAULT_DISPATCHER;
            const auto blas_geometry = TriangleGeometry(vertices, count);
            const auto blas_info = BuildInfo(blas_geometry, false, blas, scratch);
            VkAccelerationStructureBuildRangeInfoKHR blas_range{};
            blas_range.primitiveCount = count;
            const VkAccelerationStructureBuildRangeInfoKHR* blas_ranges = &blas_range;
            // Earlier frames may still read the scratch buffer or structures.
            const vk::MemoryBarrier before{
                .srcAccessMask = vk::AccessFlagBits::eAccelerationStructureWriteKHR |
                                 vk::AccessFlagBits::eAccelerationStructureReadKHR |
                                 vk::AccessFlagBits::eShaderRead,
                .dstAccessMask = vk::AccessFlagBits::eAccelerationStructureWriteKHR |
                                 vk::AccessFlagBits::eAccelerationStructureReadKHR};
            cmd.pipelineBarrier(vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR |
                                    vk::PipelineStageFlagBits::eComputeShader,
                                vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR, {},
                                before, {}, {});
            vk_dispatch.vkCmdBuildAccelerationStructuresKHR(static_cast<VkCommandBuffer>(cmd), 1,
                                                            &blas_info, &blas_ranges);
            // The top level reads the bottom level and reuses its scratch memory.
            const vk::MemoryBarrier between{
                .srcAccessMask = vk::AccessFlagBits::eAccelerationStructureWriteKHR,
                .dstAccessMask = vk::AccessFlagBits::eAccelerationStructureReadKHR |
                                 vk::AccessFlagBits::eAccelerationStructureWriteKHR};
            cmd.pipelineBarrier(vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR,
                                vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR, {},
                                between, {}, {});
            const auto tlas_geometry = InstanceGeometry(instances);
            const auto tlas_info = BuildInfo(tlas_geometry, true, tlas, scratch);
            VkAccelerationStructureBuildRangeInfoKHR tlas_range{};
            tlas_range.primitiveCount = 1;
            const VkAccelerationStructureBuildRangeInfoKHR* tlas_ranges = &tlas_range;
            vk_dispatch.vkCmdBuildAccelerationStructuresKHR(static_cast<VkCommandBuffer>(cmd), 1,
                                                            &tlas_info, &tlas_ranges);
            const vk::MemoryBarrier after{
                .srcAccessMask = vk::AccessFlagBits::eAccelerationStructureWriteKHR,
                .dstAccessMask = vk::AccessFlagBits::eAccelerationStructureReadKHR};
            cmd.pipelineBarrier(vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR,
                                vk::PipelineStageFlagBits::eComputeShader, {}, after, {}, {});
        });
    } catch (const std::exception& e) {
        LOG_ERROR(Render_Vulkan, "Ray-traced lighting disabled: {}", e.what());
        failed = true;
        current = nullptr;
        return false;
    }
    return true;
}

bool RayTracedLighting::Shade(unsigned slot, const SceneEffects::Input& in,
                              const DepthOfField::Depth& depth,
                              std::optional<std::array<float, 3>> light,
                              RayTracing::Options options) {
    options = RayTracing::Sanitize(options);
    const bool shadows = light && options.shadows > 0;
    if (!current || !current->built || failed || slot >= targets.size() ||
        (!shadows && options.occlusion <= 0) || !in.color || !in.depth || !in.color_view ||
        !in.depth_view || !in.width || !in.height || in.width > 8192 || in.height > 8192 ||
        in.rect[0] < 0 || in.rect[1] < 0 || in.rect[2] <= 0 || in.rect[3] <= 0 ||
        unsigned(in.rect[0] + in.rect[2]) > in.width ||
        unsigned(in.rect[1] + in.rect[3]) > in.height)
        return false;
    manager.EndRendering();
    scheduler.FlushReplay();
    const auto d = instance.GetDevice();
    for (auto it = retired.begin(); it != retired.end();) {
        if (scheduler.IsFree(it->tick)) {
            Destroy(it->target);
            it = retired.erase(it);
        } else {
            ++it;
        }
    }
    auto& t = targets[slot];
    const bool fresh = !t.image || t.w != in.width || t.h != in.height;
    try {
        if (fresh) {
            if (t.image) retired.push_back({t, scheduler.CurrentTick()});
            t = {};
            t.w = in.width;
            t.h = in.height;
            t.image = d.createImage({.imageType = vk::ImageType::e2D,
                                     .format = vk::Format::eR8G8B8A8Unorm,
                                     .extent = {in.width, in.height, 1},
                                     .mipLevels = 1,
                                     .arrayLayers = 1,
                                     .samples = vk::SampleCountFlagBits::e1,
                                     .tiling = vk::ImageTiling::eOptimal,
                                     .usage = vk::ImageUsageFlagBits::eStorage |
                                              vk::ImageUsageFlagBits::eTransferSrc});
            const auto req = d.getImageMemoryRequirements(t.image);
            const auto props = instance.GetPhysicalDevice().getMemoryProperties();
            u32 type = 0;
            while (type < props.memoryTypeCount &&
                   (!(req.memoryTypeBits & (1u << type)) ||
                    !(props.memoryTypes[type].propertyFlags &
                      vk::MemoryPropertyFlagBits::eDeviceLocal)))
                ++type;
            if (type == props.memoryTypeCount)
                throw std::runtime_error("no memory for ray tracing output");
            t.memory = d.allocateMemory({.allocationSize = req.size, .memoryTypeIndex = type});
            d.bindImageMemory(t.image, t.memory, 0);
            t.view = d.createImageView({.image = t.image,
                                        .viewType = vk::ImageViewType::e2D,
                                        .format = vk::Format::eR8G8B8A8Unorm,
                                        .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1,
                                                             0, 1}});
        }
    } catch (const std::exception& e) {
        LOG_ERROR(Render_Vulkan, "Ray-traced lighting disabled: {}", e.what());
        failed = true;
        return false;
    }

    // The frame was free when built this tick; it stays ours until this tick ends.
    const auto set = current->sets[slot];
    current->tick = scheduler.CurrentTick();
    const vk::DescriptorImageInfo color_info{color_sampler, in.color_view, vk::ImageLayout::eGeneral};
    const vk::DescriptorImageInfo depth_info{depth_sampler, in.depth_view, vk::ImageLayout::eGeneral};
    const vk::DescriptorImageInfo output_info{{}, t.view, vk::ImageLayout::eGeneral};
    const vk::WriteDescriptorSetAccelerationStructureKHR structure_info{
        .accelerationStructureCount = 1, .pAccelerationStructures = &current->tlas};
    const std::array writes{
        vk::WriteDescriptorSet{.dstSet = set, .dstBinding = 0, .descriptorCount = 1,
                               .descriptorType = vk::DescriptorType::eCombinedImageSampler,
                               .pImageInfo = &color_info},
        vk::WriteDescriptorSet{.dstSet = set, .dstBinding = 1, .descriptorCount = 1,
                               .descriptorType = vk::DescriptorType::eCombinedImageSampler,
                               .pImageInfo = &depth_info},
        vk::WriteDescriptorSet{.dstSet = set, .dstBinding = 2, .descriptorCount = 1,
                               .descriptorType = vk::DescriptorType::eStorageImage,
                               .pImageInfo = &output_info},
        vk::WriteDescriptorSet{.pNext = &structure_info, .dstSet = set, .dstBinding = 3,
                               .descriptorCount = 1,
                               .descriptorType = vk::DescriptorType::eAccelerationStructureKHR}};
    d.updateDescriptorSets(writes, {});

    const std::array<float, 3> direction = light.value_or(std::array<float, 3>{0.f, 1.f, 0.f});
    const Params params{
        in.rect,
        {depth.a, depth.b, depth.w_buffer ? 1.f : 0.f, depth.clear},
        depth.projection,
        in.viewport[2] > 0 && in.viewport[3] > 0
            ? in.viewport
            : std::array<float, 4>{float(in.rect[0]), float(in.rect[1]), float(in.rect[2]),
                                   float(in.rect[3])},
        {direction[0], direction[1], direction[2], shadows ? 1.f : 0.f},
        {shadows ? options.shadows : 0.f, options.occlusion, options.radius, 0.f}};
    scheduler.Record([in, params, set, fresh, out = t.image, layout = layout,
                      pipeline = pipeline](vk::CommandBuffer cmd) {
        const auto barrier = [](vk::Image image, vk::ImageAspectFlags aspect, vk::AccessFlags src,
                                vk::AccessFlags dst) {
            return vk::ImageMemoryBarrier{.srcAccessMask = src,
                                          .dstAccessMask = dst,
                                          .oldLayout = vk::ImageLayout::eGeneral,
                                          .newLayout = vk::ImageLayout::eGeneral,
                                          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                          .image = image,
                                          .subresourceRange = {aspect, 0, 1, 0, 1}};
        };
        std::array before{
            barrier(in.color, vk::ImageAspectFlagBits::eColor, vk::AccessFlagBits::eMemoryWrite,
                    vk::AccessFlagBits::eShaderRead),
            barrier(in.depth, in.depth_aspect, vk::AccessFlagBits::eMemoryWrite,
                    vk::AccessFlagBits::eShaderRead),
            barrier(out, vk::ImageAspectFlagBits::eColor, vk::AccessFlagBits::eTransferRead,
                    vk::AccessFlagBits::eShaderWrite)};
        if (fresh) {
            before[2].oldLayout = vk::ImageLayout::eUndefined;
            before[2].srcAccessMask = {};
        }
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                            vk::PipelineStageFlagBits::eComputeShader, {}, {}, {}, before);
        cmd.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, layout, 0, set, {});
        cmd.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(params), &params);
        cmd.dispatch((in.rect[2] + 7) / 8, (in.rect[3] + 7) / 8, 1);
        const std::array copying{
            barrier(out, vk::ImageAspectFlagBits::eColor, vk::AccessFlagBits::eShaderWrite,
                    vk::AccessFlagBits::eTransferRead),
            barrier(in.color, vk::ImageAspectFlagBits::eColor, vk::AccessFlagBits::eShaderRead,
                    vk::AccessFlagBits::eTransferWrite)};
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                            vk::PipelineStageFlagBits::eTransfer, {}, {}, {}, copying);
        const vk::ImageSubresourceLayers layer{vk::ImageAspectFlagBits::eColor, 0, 0, 1};
        const vk::Offset3D offset{in.rect[0], in.rect[1], 0};
        const vk::ImageCopy copy{layer, offset, layer, offset,
                                 {unsigned(in.rect[2]), unsigned(in.rect[3]), 1}};
        cmd.copyImage(out, vk::ImageLayout::eGeneral, in.color, vk::ImageLayout::eGeneral, copy);
        const std::array after{
            barrier(in.color, vk::ImageAspectFlagBits::eColor, vk::AccessFlagBits::eTransferWrite,
                    vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite),
            barrier(in.depth, in.depth_aspect, vk::AccessFlagBits::eShaderRead,
                    vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite)};
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer |
                                vk::PipelineStageFlagBits::eComputeShader,
                            vk::PipelineStageFlagBits::eAllCommands, {}, {}, {}, after);
    });
    return true;
}
} // namespace MM3D
