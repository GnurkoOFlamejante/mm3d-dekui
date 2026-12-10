// SPDX-License-Identifier: GPL-2.0-or-later
#include "mm3d/scene_effects.h"
#include "video_core/renderer_vulkan/vk_descriptor_update_queue.h"
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_render_manager.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_shader_util.h"
#include <stdexcept>
#include <algorithm>
namespace MM3D {
namespace {
// Fixed 16-tap disk; in-focus pixels take the one-sample early exit. A depth
// rejection prevents blurred backgrounds from pulling foreground silhouettes.
constexpr auto Shader=R"glsl(#version 450
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform sampler2D color_image;
layout(binding=1) uniform sampler2D depth_image;
layout(binding=2,rgba8) writeonly uniform image2D output_image;
layout(push_constant) uniform Params {
    ivec4 rect;
    vec4 depth; // A, B, W-buffer, clear
    vec4 lens; // focus distance, transition, radius in target pixels, scale
    vec4 projection; // rotated PICA perspective: p01, p10, p02, p12
    vec4 ao; // strength, world radius, unused, unused
    vec4 viewport;
    vec4 ssr; // strength, max ray distance, floors only, unused
    vec4 up;  // camera-space world up; w: known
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
// Camera-space normal facing the camera, or zero where it cannot be found.
vec3 normal_at(ivec2 at,vec3 center) {
    // Choose the closer-depth derivative on each axis at silhouettes.
    vec3 left=center-position_at(bounded(at-ivec2(1,0)));
    vec3 right=position_at(bounded(at+ivec2(1,0)))-center;
    vec3 down=center-position_at(bounded(at-ivec2(0,1)));
    vec3 up=position_at(bounded(at+ivec2(0,1)))-center;
    vec3 dx=abs(left.z)<abs(right.z)?left:right;
    vec3 dy=abs(down.z)<abs(up.z)?down:up;
    vec3 n=cross(dx,dy);
    if(dot(n,n)<1e-12)return vec3(0.0);
    // Face the camera (at the origin). Testing only n.z flips floors seen
    // edge-on, whose normals are nearly perpendicular to the view axis.
    n=normalize(n);if(dot(n,center)>0.0)n=-n;
    return n;
}
// Inverse of position_at: attachment pixel and distance of a camera-space point.
vec3 project_point(vec3 v) {
    float d=-v.z;
    vec2 ndc=vec2(v.y/d*p.projection.x-p.projection.z,v.x/d*p.projection.y-p.projection.w);
    return vec3((ndc+1.0)*0.5*p.viewport.zw+p.viewport.xy-0.5,d);
}
float march_noise(vec2 v) {return fract(52.9829189*fract(dot(v,vec2(0.06711056,0.00583715))));}
// Screen-space reflection: rgb is the reflected colour, a its blend weight.
vec4 reflection_at(ivec2 at,float d) {
    if(p.ssr.x<=0.0 || d>=1e7)return vec4(0.0);
    vec3 origin=position_at(at);
    vec3 n=normal_at(at,origin);
    if(n==vec3(0.0))return vec4(0.0);
    // Floors and water face the world's up axis, wherever the camera points.
    float up_dot=p.up.w>0.5?dot(n,normalize(p.up.xyz)):n.y;
    float facing=p.ssr.z>0.5?clamp((up_dot-0.7)/0.2,0.0,1.0):1.0;
    if(facing<=0.0)return vec4(0.0);
    // Grass and other rough, textured ground should not shine. Skip green
    // vegetation and surfaces whose texture changes sharply between pixels.
    vec3 base=texelFetch(color_image,at,0).rgb;
    float vegetation=smoothstep(0.03,0.09,base.g-max(base.r,base.b));
    float luma=max(dot(base,vec3(0.299,0.587,0.114)),0.04);
    float contrast=0.0;
    for(int k=0;k<4;++k) {
        ivec2 o=ivec2(k==0?3:(k==1?-3:0),k==2?3:(k==3?-3:0));
        contrast+=abs(dot(texelFetch(color_image,bounded(at+o),0).rgb,vec3(0.299,0.587,0.114))-luma);
    }
    float roughness=smoothstep(0.08,0.3,contrast*0.25/luma);
    facing*=(1.0-vegetation)*(1.0-0.85*roughness);
    if(facing<=0.0)return vec4(0.0);
    vec3 view=normalize(origin);
    float c=clamp(-dot(view,n),0.0,1.0);
    float fresnel=0.04+0.96*pow(1.0-c,5.0);
    float weight=clamp(p.ssr.x*(0.25+0.75*fresnel)*facing,0.0,1.0);
    vec3 ray=reflect(view,n);
    float len=p.ssr.y;
    if(ray.z>0.0)len=min(len,(-1.0-origin.z)/ray.z); // stay in front of the camera
    if(len<=1.0)return vec4(0.0);
    vec3 s0=project_point(origin),s1=project_point(origin+ray*len);
    // Only march the part of the ray that stays inside the scene rectangle.
    vec2 dir=s1.xy-s0.xy;
    vec2 lo=vec2(p.rect.xy),hi=vec2(p.rect.xy+p.rect.zw)-1.0;
    float tmax=1.0;
    if(dir.x>0.0)tmax=min(tmax,(hi.x-s0.x)/dir.x);else if(dir.x<0.0)tmax=min(tmax,(lo.x-s0.x)/dir.x);
    if(dir.y>0.0)tmax=min(tmax,(hi.y-s0.y)/dir.y);else if(dir.y<0.0)tmax=min(tmax,(lo.y-s0.y)/dir.y);
    if(tmax<=0.0 || length(dir)*tmax<2.0)return vec4(0.0);
    const int steps=32;
    float jitter=march_noise(vec2(at));
    float previous=0.0,previous_d=s0.z;
    for(int i=1;i<=steps;++i) {
        float t=tmax*(float(i)-1.0+jitter)/float(steps);
        vec2 xy=mix(s0.xy,s1.xy,t);
        float ray_d=1.0/mix(1.0/s0.z,1.0/s1.z,t);
        if(distance(xy,s0.xy)<1.5){previous=t;previous_d=ray_d;continue;}
        float scene_d=distance_at(ivec2(round(xy)));
        // Accept a hit within the depth this step covered, so long rays don't skip surfaces.
        if(ray_d>scene_d && ray_d-scene_d<max(max(25.0,scene_d*0.03),abs(ray_d-previous_d)*1.5)) {
            float a=previous,b=t;
            for(int j=0;j<4;++j) {
                float m=(a+b)*0.5;
                vec2 mxy=mix(s0.xy,s1.xy,m);
                if(1.0/mix(1.0/s0.z,1.0/s1.z,m)>distance_at(ivec2(round(mxy))))b=m;else a=m;
            }
            vec2 hit=mix(s0.xy,s1.xy,b);
            vec2 rel=(hit-lo)/max(hi-lo,vec2(1.0));
            vec2 edge=smoothstep(0.0,0.08,rel)*smoothstep(0.0,0.08,1.0-rel);
            float fade=edge.x*edge.y*(1.0-smoothstep(0.75,1.0,b));
            vec2 size=vec2(textureSize(color_image,0));
            return vec4(textureLod(color_image,(hit+0.5)/size,0).rgb,weight*fade);
        }
        previous=t;previous_d=ray_d;
    }
    return vec4(0.0);
}
float occlusion_at(ivec2 at,float d) {
    if(p.ao.x<=0.0 || d>=1e7)return 1.0;
    vec3 center=position_at(at);
    vec3 n=normal_at(at,center);
    if(n==vec3(0.0))return 1.0;
    vec2 pixels=min(vec2(32.0*p.lens.w),
        abs(p.projection.xy)*p.viewport.zw*0.5*p.ao.y/max(d,1.0));
    float occlusion=0.0;
    for(int i=0;i<12;++i) {
        float angle=float(i)*2.39996323;
        vec2 offset=vec2(cos(angle),sin(angle))*pixels*sqrt((float(i)+0.5)/12.0);
        ivec2 q=at+ivec2(round(offset));
        if(any(lessThan(q,p.rect.xy))||any(greaterThanEqual(q,p.rect.xy+p.rect.zw)))continue;
        vec3 delta=position_at(q)-center;
        float len=length(delta);
        if(len<0.01||len>=p.ao.y)continue;
        float horizon=max(dot(n,delta/len)-0.08,0.0);
        occlusion+=horizon*(1.0-len/p.ao.y);
    }
    return clamp(1.0-p.ao.x*occlusion*(3.0/12.0),0.15,1.0);
}
void main() {
    ivec2 local=ivec2(gl_GlobalInvocationID.xy);
    if(any(greaterThanEqual(local,p.rect.zw)))return;
    ivec2 at=local+p.rect.xy;
    vec4 center=texelFetch(color_image,at,0);
    float d=distance_at(at);
    float radius=p.lens.z*smoothstep(p.lens.x,p.lens.x+p.lens.y,d);
    float ao=occlusion_at(at,d);
    vec4 reflection=reflection_at(at,d);
    if(radius<0.25) {
        imageStore(output_image,at,vec4(mix(center.rgb,reflection.rgb,reflection.a)*ao,center.a));return;
    }
    vec2 size=vec2(textureSize(color_image,0));
    vec3 sum=center.rgb*2.0;float weight=2.0;
    for(int i=0;i<16;++i) {
        float angle=float(i)*2.39996323;
        float r=sqrt((float(i)+0.5)/16.0)*radius;
        vec2 pos=clamp(vec2(at)+vec2(cos(angle),sin(angle))*r,
                       vec2(p.rect.xy),vec2(p.rect.xy+p.rect.zw-1));
        float other=distance_at(ivec2(round(pos)));
        // Never include a nearer object outside this pixel's focus plane.
        float w=smoothstep(d-max(20.0,d*0.05),d,other);
        sum+=textureLod(color_image,(pos+0.5)/size,0).rgb*w;weight+=w;
    }
    // Out-of-focus reflections fade with the blur rather than staying sharp.
    vec3 blurred=mix(sum/weight,reflection.rgb,reflection.a*(1.0-smoothstep(0.25,2.0,radius)));
    imageStore(output_image,at,vec4(blurred*ao,center.a));
}
)glsl";
struct Params {std::array<int,4> rect;std::array<float,4> depth,lens,projection,ao,viewport,ssr,up;};
static_assert(sizeof(Params)==128); // the push constant minimum every device supports
// Colour grading, sharpening and camera motion blur, after the other effects.
constexpr auto PostShader=R"glsl(#version 450
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform sampler2D color_image;
layout(binding=1) uniform sampler2D depth_image;
layout(binding=2,rgba8) writeonly uniform image2D output_image;
layout(push_constant) uniform Params {
    ivec4 rect;
    vec4 depth;      // A, B, W-buffer, clear
    vec4 projection; // rotated PICA perspective: p01, p10, p02, p12
    vec4 viewport;
    vec4 rotation;   // this frame's camera space to the previous frame's, scaled by the blur
    vec4 motion;     // translation of the same; w: sharpening
    vec4 grade;      // contrast, saturation, warmth, vignette
} p;
float distance_at(ivec2 at) {
    float z=texelFetch(depth_image,at,0).r;
    if(abs(z-p.depth.w)<1e-7)return 1e8;
    float d=p.depth.z>0.5?(z-p.depth.y)/p.depth.x:p.depth.y/(z-p.depth.x);
    return (isnan(d)||isinf(d)||d<=0)?1e8:d;
}
vec3 direction_at(ivec2 at) {
    vec2 ndc=(vec2(at)-p.viewport.xy+0.5)/p.viewport.zw*2.0-1.0;
    return vec3((ndc.y+p.projection.w)/p.projection.y,(ndc.x+p.projection.z)/p.projection.x,-1.0);
}
vec3 project_point(vec3 v) {
    float d=-v.z;
    vec2 ndc=vec2(v.y/d*p.projection.x-p.projection.z,v.x/d*p.projection.y-p.projection.w);
    return vec3((ndc+1.0)*0.5*p.viewport.zw+p.viewport.xy-0.5,d);
}
ivec2 bounded(ivec2 at) {return clamp(at,p.rect.xy,p.rect.xy+p.rect.zw-1);}
vec3 rotate(vec4 q,vec3 v) {return v+2.0*cross(q.xyz,cross(q.xyz,v)+q.w*v);}
float luma(vec3 c) {return dot(c,vec3(0.299,0.587,0.114));}
void main() {
    ivec2 local=ivec2(gl_GlobalInvocationID.xy);
    if(any(greaterThanEqual(local,p.rect.zw)))return;
    ivec2 at=local+p.rect.xy;
    vec4 center=texelFetch(color_image,at,0);
    vec3 c=center.rgb;
    vec2 size=vec2(textureSize(color_image,0));
    // Camera motion blur: smear along where this point moved on screen since the
    // previous frame (only the camera's motion; characters moving on their own
    // are not blurred).
    vec3 view=direction_at(at);
    float d=distance_at(at);
    vec3 here=d<1e7?view*d:normalize(view)*60000.0;
    vec3 before=rotate(p.rotation,here)+p.motion.xyz;
    if(-before.z>1.0) {
        vec2 delta=project_point(before).xy-vec2(at);
        float len=length(delta),longest=float(p.rect.z+p.rect.w)*0.02;
        if(len>longest)delta*=longest/len;
        if(len>0.75) {
            vec2 lo=vec2(p.rect.xy),hi=vec2(p.rect.xy+p.rect.zw)-1.0;
            vec3 sum=c;
            for(int i=1;i<8;++i) {
                vec2 q=clamp(vec2(at)+delta*(float(i)/7.0),lo,hi);
                sum+=textureLod(color_image,(q+0.5)/size,0).rgb;
            }
            c=sum/8.0;
        }
    }
    // Sharpening: push away from the four neighbours' average, limited near
    // strong edges so it does not ring.
    if(p.motion.w>0.0) {
        vec3 a=texelFetch(color_image,bounded(at+ivec2(1,0)),0).rgb;
        vec3 b=texelFetch(color_image,bounded(at-ivec2(1,0)),0).rgb;
        vec3 e=texelFetch(color_image,bounded(at+ivec2(0,1)),0).rgb;
        vec3 f=texelFetch(color_image,bounded(at-ivec2(0,1)),0).rgb;
        vec3 low=min(min(min(a,b),min(e,f)),center.rgb),high=max(max(max(a,b),max(e,f)),center.rgb);
        vec3 room=clamp(min(low,1.0-high)/max(high,vec3(1e-3)),0.0,1.0);
        c=clamp(c+(center.rgb-(a+b+e+f)*0.25)*p.motion.w*1.5*sqrt(room),0.0,1.0);
    }
    // Grading: saturation around brightness, contrast around mid grey, warmth
    // trades blue for red, and a vignette darkens the corners.
    c=mix(vec3(luma(c)),c,p.grade.y);
    c=(c-0.5)*p.grade.x+0.5;
    c*=vec3(1.0+0.12*p.grade.z,1.0+0.02*p.grade.z,1.0-0.12*p.grade.z);
    vec2 uv=(vec2(at)-vec2(p.rect.xy)+0.5)/vec2(p.rect.zw);
    c*=1.0-p.grade.w*0.55*smoothstep(0.3,0.9,length(uv-0.5)*1.41421);
    imageStore(output_image,at,vec4(clamp(c,0.0,1.0),center.a));
}
)glsl";
struct PostParams {std::array<int,4> rect;std::array<float,4> depth,projection,viewport,rotation,motion,grade;};
static_assert(sizeof(PostParams)<=sizeof(Params)); // shares the pipeline layout's range
}
SceneEffects::SceneEffects(const Vulkan::Instance& i,Vulkan::Scheduler& s,
        Vulkan::RenderManager& m,Vulkan::DescriptorUpdateQueue& u):instance(i),scheduler(s),manager(m),updates(u) {}
void SceneEffects::Destroy(Target& t) {
    auto device=instance.GetDevice();device.destroyImageView(t.view);device.destroyImage(t.image);
    device.freeMemory(t.memory);t={};
}
SceneEffects::~SceneEffects() {
    if(!heap)return;
    manager.EndRendering();scheduler.Finish();
    for(auto& t:targets)Destroy(t);
    for(auto& r:retired)Destroy(r.target);
    auto d=instance.GetDevice();d.destroyPipeline(pipeline);d.destroyPipeline(post_pipeline);d.destroyPipelineLayout(layout);
    d.destroySampler(color_sampler);d.destroySampler(depth_sampler);
}
void SceneEffects::Initialize() {
    if(heap)return;
    const std::array<vk::DescriptorSetLayoutBinding,3> bindings{{
        {0,vk::DescriptorType::eCombinedImageSampler,1,vk::ShaderStageFlagBits::eCompute},
        {1,vk::DescriptorType::eCombinedImageSampler,1,vk::ShaderStageFlagBits::eCompute},
        {2,vk::DescriptorType::eStorageImage,1,vk::ShaderStageFlagBits::eCompute}}};
    heap=std::make_unique<Vulkan::DescriptorHeap>(instance,scheduler.GetMasterSemaphore(),bindings,32);
    const auto d=instance.GetDevice();
    const vk::PushConstantRange range{vk::ShaderStageFlagBits::eCompute,0,sizeof(Params)};
    const auto set_layout=heap->Layout();
    layout=d.createPipelineLayout({.setLayoutCount=1,.pSetLayouts=&set_layout,
        .pushConstantRangeCount=1,.pPushConstantRanges=&range});
    auto sampler=vk::SamplerCreateInfo{};
    sampler.magFilter=sampler.minFilter=vk::Filter::eLinear;
    sampler.addressModeU=sampler.addressModeV=sampler.addressModeW=vk::SamplerAddressMode::eClampToEdge;
    color_sampler=d.createSampler(sampler);
    sampler.magFilter=sampler.minFilter=vk::Filter::eNearest;depth_sampler=d.createSampler(sampler);
    const auto shader=Vulkan::Compile(Shader,vk::ShaderStageFlagBits::eCompute,d);
    const auto result=d.createComputePipeline({},vk::ComputePipelineCreateInfo{
         .stage={.stage=vk::ShaderStageFlagBits::eCompute,.module=shader,.pName="main"},.layout=layout});
    d.destroyShaderModule(shader);
    if(result.result!=vk::Result::eSuccess)throw std::runtime_error("Unable to create depth of field pipeline");
    pipeline=result.value;
    const auto post_shader=Vulkan::Compile(PostShader,vk::ShaderStageFlagBits::eCompute,d);
    const auto post_result=d.createComputePipeline({},vk::ComputePipelineCreateInfo{
         .stage={.stage=vk::ShaderStageFlagBits::eCompute,.module=post_shader,.pName="main"},.layout=layout});
    d.destroyShaderModule(post_shader);
    if(post_result.result!=vk::Result::eSuccess)throw std::runtime_error("Unable to create post effects pipeline");
    post_pipeline=post_result.value;
}
// Creates or resizes the slot's scratch image; true when it was just created.
bool SceneEffects::EnsureTarget(unsigned slot,const Input& in) {
    auto& t=targets[slot];const auto device=instance.GetDevice();
    const bool fresh=!t.image||t.w!=in.width||t.h!=in.height;
    if(fresh) {
        // A resize must not submit/retire the current tick: the rasterizer may
        // already hold uploaded vertices for the upcoming HUD draw. Retain old
        // images until their recorded GPU uses have completed instead of waiting.
        if(t.image)retired.push_back({t,scheduler.CurrentTick()});
        t={};t.w=in.width;t.h=in.height;
        t.image=device.createImage({.imageType=vk::ImageType::e2D,.format=vk::Format::eR8G8B8A8Unorm,
            .extent={in.width,in.height,1},.mipLevels=1,.arrayLayers=1,.samples=vk::SampleCountFlagBits::e1,
            .tiling=vk::ImageTiling::eOptimal,.usage=vk::ImageUsageFlagBits::eStorage|vk::ImageUsageFlagBits::eTransferSrc});
        const auto req=device.getImageMemoryRequirements(t.image);
        const auto props=instance.GetPhysicalDevice().getMemoryProperties();
        unsigned type=0;
        while(type<props.memoryTypeCount && (!(req.memoryTypeBits&(1u<<type))||
              !(props.memoryTypes[type].propertyFlags&vk::MemoryPropertyFlagBits::eDeviceLocal)))++type;
        if(type==props.memoryTypeCount)throw std::runtime_error("No depth of field image memory");
        t.memory=device.allocateMemory({.allocationSize=req.size,.memoryTypeIndex=type});device.bindImageMemory(t.image,t.memory,0);
        t.view=device.createImageView({.image=t.image,.viewType=vk::ImageViewType::e2D,
            .format=vk::Format::eR8G8B8A8Unorm,.subresourceRange={vk::ImageAspectFlagBits::eColor,0,1,0,1}});
    }
    return fresh;
}
bool SceneEffects::Process(unsigned slot,const Input& in,const DepthOfField::Depth& depth,
                                 DepthOfField::Options options,AmbientOcclusion::Options ao,
                                 Reflections::Options reflections) {
    options=DepthOfField::Sanitize(options);ao=AmbientOcclusion::Sanitize(ao);
    reflections=Reflections::Sanitize(reflections);
    const bool reflect=reflections.enabled&&reflections.strength>0;
    if(((!options.enabled||options.strength==0)&&(!ao.enabled||ao.strength==0)&&!reflect)||slot>=targets.size()||!in.color||!in.depth||
       !in.color_view||!in.depth_view||!in.width||!in.height||in.width>8192||in.height>8192||
       in.rect[0]<0||in.rect[1]<0||in.rect[2]<=0||in.rect[3]<=0||
       unsigned(in.rect[0]+in.rect[2])>in.width||unsigned(in.rect[1]+in.rect[3])>in.height||
       !std::isfinite(in.scale)||in.scale<=0)return false;
    manager.EndRendering();scheduler.FlushReplay();Initialize();
    for(auto it=retired.begin();it!=retired.end();) {
        if(scheduler.IsFree(it->tick)){Destroy(it->target);it=retired.erase(it);}else ++it;
    }
    auto& t=targets[slot];
    const bool fresh=EnsureTarget(slot,in);
    const auto set=heap->Commit();
    updates.AddImageSampler(set,0,0,in.color_view,color_sampler);
    updates.AddImageSampler(set,1,0,in.depth_view,depth_sampler);
    updates.AddStorageImage(set,2,t.view);
    const Params params{in.rect,{depth.a,depth.b,depth.w_buffer?1.f:0.f,depth.clear},
        {options.focus,options.transition,(options.enabled?options.strength:0.f)*in.scale,in.scale},depth.projection,
        {ao.enabled?ao.strength:0.f,ao.radius,0.f,0.f},
        in.viewport[2]>0&&in.viewport[3]>0?in.viewport:
            std::array<float,4>{float(in.rect[0]),float(in.rect[1]),float(in.rect[2]),float(in.rect[3])},
        {reflect?reflections.strength:0.f,reflections.distance,reflections.floors_only?1.f:0.f,0.f},
        in.up};
    scheduler.Record([in,params,set,fresh,out=t.image,layout=layout,pipeline=pipeline](vk::CommandBuffer cmd) {
        const auto barrier=[](vk::Image image,vk::ImageAspectFlags aspect,vk::AccessFlags src,vk::AccessFlags dst) {
            return vk::ImageMemoryBarrier{.srcAccessMask=src,.dstAccessMask=dst,
                .oldLayout=vk::ImageLayout::eGeneral,.newLayout=vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,
                .image=image,.subresourceRange={aspect,0,1,0,1}};
        };
        std::array before{
            barrier(in.color,vk::ImageAspectFlagBits::eColor,vk::AccessFlagBits::eMemoryWrite,vk::AccessFlagBits::eShaderRead),
            barrier(in.depth,in.depth_aspect,vk::AccessFlagBits::eMemoryWrite,vk::AccessFlagBits::eShaderRead),
            barrier(out,vk::ImageAspectFlagBits::eColor,vk::AccessFlagBits::eTransferRead,vk::AccessFlagBits::eShaderWrite)};
        if(fresh){before[2].oldLayout=vk::ImageLayout::eUndefined;before[2].srcAccessMask={};}
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,vk::PipelineStageFlagBits::eComputeShader,{}, {},{},before);
        cmd.bindPipeline(vk::PipelineBindPoint::eCompute,pipeline);
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute,layout,0,set,{});
        cmd.pushConstants(layout,vk::ShaderStageFlagBits::eCompute,0,sizeof(params),&params);
        cmd.dispatch((in.rect[2]+7)/8,(in.rect[3]+7)/8,1);
        const std::array copying{
            barrier(out,vk::ImageAspectFlagBits::eColor,vk::AccessFlagBits::eShaderWrite,vk::AccessFlagBits::eTransferRead),
            barrier(in.color,vk::ImageAspectFlagBits::eColor,vk::AccessFlagBits::eShaderRead,vk::AccessFlagBits::eTransferWrite)};
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,vk::PipelineStageFlagBits::eTransfer,{}, {},{},copying);
        const vk::ImageSubresourceLayers layer{vk::ImageAspectFlagBits::eColor,0,0,1};
        const vk::Offset3D offset{in.rect[0],in.rect[1],0};
        const vk::ImageCopy copy{layer,offset,layer,offset,{unsigned(in.rect[2]),unsigned(in.rect[3]),1}};
        cmd.copyImage(out,vk::ImageLayout::eGeneral,in.color,vk::ImageLayout::eGeneral,copy);
        const std::array after{
            barrier(in.color,vk::ImageAspectFlagBits::eColor,vk::AccessFlagBits::eTransferWrite,
                vk::AccessFlagBits::eMemoryRead|vk::AccessFlagBits::eMemoryWrite),
            barrier(in.depth,in.depth_aspect,vk::AccessFlagBits::eShaderRead,
                vk::AccessFlagBits::eMemoryRead|vk::AccessFlagBits::eMemoryWrite)};
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer|vk::PipelineStageFlagBits::eComputeShader,
            vk::PipelineStageFlagBits::eAllCommands,{}, {},{},after);
    });
    return true;
}
bool SceneEffects::Post(unsigned slot,const Input& in,const DepthOfField::Depth& depth,
                        const std::optional<CameraMidpoint::Matrix>& camera,PostEffects::Options options) {
    options=PostEffects::Sanitize(options);
    if(!PostEffects::Active(options)||slot>=targets.size()||!in.color||!in.depth||
       !in.color_view||!in.depth_view||!in.width||!in.height||in.width>8192||in.height>8192||
       in.rect[0]<0||in.rect[1]<0||in.rect[2]<=0||in.rect[3]<=0||
       unsigned(in.rect[0]+in.rect[2])>in.width||unsigned(in.rect[1]+in.rect[3])>in.height)return false;
    manager.EndRendering();scheduler.FlushReplay();Initialize();
    for(auto it=retired.begin();it!=retired.end();) {
        if(scheduler.IsFree(it->tick)){Destroy(it->target);it=retired.erase(it);}else ++it;
    }
    auto& t=targets[slot];
    const bool fresh=EnsureTarget(slot,in);
    // Motion since this same image's previous frame.
    PostEffects::Motion motion;
    const VkImage color=static_cast<VkImage>(in.color);
    auto previous=std::find_if(previous_cameras.begin(),previous_cameras.end(),[&](const PreviousCamera& c) {
        return c.slot==slot&&c.color==color&&c.x==in.rect[0]&&c.y==in.rect[1];
    });
    if(camera&&previous!=previous_cameras.end()&&options.motion_blur>0)
        motion=PostEffects::BlurMotion(*camera,previous->camera,options.motion_blur);
    if(camera) {
        if(previous!=previous_cameras.end())previous->camera=*camera;
        else {
            if(previous_cameras.size()>=4)previous_cameras.erase(previous_cameras.begin());
            previous_cameras.push_back({slot,color,in.rect[0],in.rect[1],*camera});
        }
    }
    const auto set=heap->Commit();
    updates.AddImageSampler(set,0,0,in.color_view,color_sampler);
    updates.AddImageSampler(set,1,0,in.depth_view,depth_sampler);
    updates.AddStorageImage(set,2,t.view);
    const PostParams params{in.rect,{depth.a,depth.b,depth.w_buffer?1.f:0.f,depth.clear},depth.projection,
        in.viewport[2]>0&&in.viewport[3]>0?in.viewport:
            std::array<float,4>{float(in.rect[0]),float(in.rect[1]),float(in.rect[2]),float(in.rect[3])},
        motion.rotation,{motion.translation[0],motion.translation[1],motion.translation[2],options.sharpen},
        {options.contrast,options.saturation,options.warmth,options.vignette}};
    scheduler.Record([in,params,set,fresh,out=t.image,layout=layout,pipeline=post_pipeline](vk::CommandBuffer cmd) {
        const auto barrier=[](vk::Image image,vk::ImageAspectFlags aspect,vk::AccessFlags src,vk::AccessFlags dst) {
            return vk::ImageMemoryBarrier{.srcAccessMask=src,.dstAccessMask=dst,
                .oldLayout=vk::ImageLayout::eGeneral,.newLayout=vk::ImageLayout::eGeneral,
                .srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,
                .image=image,.subresourceRange={aspect,0,1,0,1}};
        };
        std::array before{
            barrier(in.color,vk::ImageAspectFlagBits::eColor,vk::AccessFlagBits::eMemoryWrite,vk::AccessFlagBits::eShaderRead),
            barrier(in.depth,in.depth_aspect,vk::AccessFlagBits::eMemoryWrite,vk::AccessFlagBits::eShaderRead),
            barrier(out,vk::ImageAspectFlagBits::eColor,vk::AccessFlagBits::eTransferRead,vk::AccessFlagBits::eShaderWrite)};
        if(fresh){before[2].oldLayout=vk::ImageLayout::eUndefined;before[2].srcAccessMask={};}
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,vk::PipelineStageFlagBits::eComputeShader,{}, {},{},before);
        cmd.bindPipeline(vk::PipelineBindPoint::eCompute,pipeline);
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute,layout,0,set,{});
        cmd.pushConstants(layout,vk::ShaderStageFlagBits::eCompute,0,sizeof(params),&params);
        cmd.dispatch((in.rect[2]+7)/8,(in.rect[3]+7)/8,1);
        const std::array copying{
            barrier(out,vk::ImageAspectFlagBits::eColor,vk::AccessFlagBits::eShaderWrite,vk::AccessFlagBits::eTransferRead),
            barrier(in.color,vk::ImageAspectFlagBits::eColor,vk::AccessFlagBits::eShaderRead,vk::AccessFlagBits::eTransferWrite)};
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,vk::PipelineStageFlagBits::eTransfer,{}, {},{},copying);
        const vk::ImageSubresourceLayers layer{vk::ImageAspectFlagBits::eColor,0,0,1};
        const vk::Offset3D offset{in.rect[0],in.rect[1],0};
        const vk::ImageCopy copy{layer,offset,layer,offset,{unsigned(in.rect[2]),unsigned(in.rect[3]),1}};
        cmd.copyImage(out,vk::ImageLayout::eGeneral,in.color,vk::ImageLayout::eGeneral,copy);
        const std::array after{
            barrier(in.color,vk::ImageAspectFlagBits::eColor,vk::AccessFlagBits::eTransferWrite,
                vk::AccessFlagBits::eMemoryRead|vk::AccessFlagBits::eMemoryWrite),
            barrier(in.depth,in.depth_aspect,vk::AccessFlagBits::eShaderRead,
                vk::AccessFlagBits::eMemoryRead|vk::AccessFlagBits::eMemoryWrite)};
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer|vk::PipelineStageFlagBits::eComputeShader,
            vk::PipelineStageFlagBits::eAllCommands,{}, {},{},after);
    });
    return true;
}
}
