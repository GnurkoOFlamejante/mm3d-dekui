// SPDX-License-Identifier: GPL-2.0-or-later
#include "mm3d/ray_traced_lighting.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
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
layout(binding=4,std140) uniform Extra {
    vec4 up;      // camera-space world up; w: known
    vec4 effects; // bounce strength, water strength, emitter strength, bounce reach
    ivec4 counts; // emitters, water present, paths per pixel, bounces per path
    vec4 emitter_position[8]; // camera space; w: radius, negative when it casts no shadows
    vec4 emitter_color[8];    // w: intensity
} x;
// Path-traced indirect light, ping-ponged by the denoise passes.
layout(binding=5,rgba16f) uniform image2D indirect_a;
layout(binding=6,rgba16f) uniform image2D indirect_b;
// Opaque scene triangles, in the order of the bottom-level structure.
layout(binding=7,std430) readonly buffer TriangleColors {uint triangle_color[];};
layout(binding=8,std430) readonly buffer TriangleVertices {float triangle_vertex[];};
// Light-facing pixels and how many of them the shadow rays found blocked.
layout(binding=9,std430) buffer ShadowStats {uint stats_facing;uint stats_blocked;};
layout(push_constant) uniform Params {
    ivec4 rect;
    vec4 depth;      // A, B, W-buffer, clear
    vec4 projection; // rotated PICA perspective: p01, p10, p02, p12
    vec4 viewport;
    vec4 light;      // camera-space direction toward the light; w: present
    vec4 params;     // shadow strength, occlusion strength, occlusion radius, open-scene factor
    vec4 pass;       // path tracing on, denoise step, denoise reads b, unused
} p;
const uint OPAQUE=1u;
const uint WATER=2u;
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
vec3 position_at(ivec2 at) {return direction_at(at)*distance_at(at);}
// Inverse of position_at: attachment pixel and distance of a camera-space point.
vec3 project_point(vec3 v) {
    float d=-v.z;
    vec2 ndc=vec2(v.y/d*p.projection.x-p.projection.z,v.x/d*p.projection.y-p.projection.w);
    return vec3((ndc+1.0)*0.5*p.viewport.zw+p.viewport.xy-0.5,d);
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
    // Face the camera (at the origin). Testing only n.z flips floors seen
    // edge-on, whose normals are nearly perpendicular to the view axis.
    n=normalize(n);if(dot(n,center)>0.0)n=-n;
    return n;
}
float rotation_noise(vec2 v) {return fract(52.9829189*fract(dot(v,vec2(0.06711056,0.00583715))));}
float luma(vec3 c) {return dot(c,vec3(0.299,0.587,0.114));}
bool blocked(vec3 origin,vec3 direction,float tmax) {
    rayQueryEXT query;
    rayQueryInitializeEXT(query,scene,gl_RayFlagsOpaqueEXT|gl_RayFlagsTerminateOnFirstHitEXT,
                          OPAQUE,origin,0.0,direction,tmax);
    while(rayQueryProceedEXT(query)) {}
    return rayQueryGetIntersectionTypeEXT(query,true)!=gl_RayQueryCommittedIntersectionNoneEXT;
}
// Distance to the nearest hit, or -1.
float closest(vec3 origin,vec3 direction,float tmax,uint mask) {
    rayQueryEXT query;
    rayQueryInitializeEXT(query,scene,gl_RayFlagsOpaqueEXT,mask,origin,0.0,direction,tmax);
    while(rayQueryProceedEXT(query)) {}
    if(rayQueryGetIntersectionTypeEXT(query,true)==gl_RayQueryCommittedIntersectionNoneEXT)return -1.0;
    return rayQueryGetIntersectionTEXT(query,true);
}
// Colour of a camera-space point, when that point is what the screen shows.
bool visible_color(vec3 point,out vec3 c) {
    c=vec3(0.0);
    if(point.z>-1.0)return false;
    vec3 s=project_point(point);
    ivec2 q=ivec2(round(s.xy));
    if(any(lessThan(q,p.rect.xy))||any(greaterThanEqual(q,p.rect.xy+p.rect.zw)))return false;
    if(abs(distance_at(q)-s.z)>max(20.0,s.z*0.03))return false;
    c=texelFetch(color_image,q,0).rgb;
    return true;
}
// The frame is already lit, so its colour mixes surface colour with lighting.
// Normalise brightness so dark surfaces can still pick up added light.
vec3 albedo(vec3 c) {
    float l=max(luma(c),0.08);
    return clamp(c*(0.45/l),0.0,1.0)*min(1.0,l*4.0+0.25);
}
// Light from glowing effects reaching a point, with ray-traced shadows.
vec3 emitter_light(vec3 position,vec3 n,vec3 origin) {
    vec3 added=vec3(0.0);
    for(int i=0;i<x.counts.x;++i) {
        vec3 to=x.emitter_position[i].xyz-position;
        float dist=length(to);
        float radius=abs(x.emitter_position[i].w);
        bool casts=x.emitter_position[i].w>0.0;
        if(dist>=radius || dist<1.0)continue;
        vec3 l=to/dist;
        // Wrapped: normals come from depth and are flat per face, so a plain
        // cosine would light low-poly models face by face.
        float ndl=clamp(dot(n,l)*0.6+0.4,0.0,1.0);
        if(ndl<=0.0)continue;
        float falloff=1.0-(dist*dist)/(radius*radius);
        falloff*=falloff;
        if(casts && blocked(origin,l,max(dist-25.0,1.0)))continue;
        added+=x.emitter_color[i].rgb*(0.6*x.effects.z*x.emitter_color[i].w*ndl*falloff);
    }
    return added;
}
#if PASS==1
// ---- Trace: multi-bounce diffuse paths into indirect_a ----
uint hash_uint(uint v) {
    v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;v^=v>>16;
    return v;
}
float random(inout uint state) {state=hash_uint(state);return float(state>>8)*(1.0/16777216.0);}
vec3 cosine_direction(vec3 n,inout uint state) {
    vec3 t=normalize(abs(n.x)<0.9?cross(n,vec3(1.0,0.0,0.0)):cross(n,vec3(0.0,1.0,0.0)));
    vec3 b=cross(n,t);
    float u=random(state),v=random(state);
    float r=sqrt(u),phi=6.2831853*v;
    return normalize(t*(r*cos(phi))+b*(r*sin(phi))+n*sqrt(max(0.0,1.0-u)));
}
float trace(vec3 origin,vec3 direction,float tmax,out int primitive) {
    rayQueryEXT query;
    rayQueryInitializeEXT(query,scene,gl_RayFlagsOpaqueEXT,OPAQUE,origin,0.0,direction,tmax);
    while(rayQueryProceedEXT(query)) {}
    primitive=-1;
    if(rayQueryGetIntersectionTypeEXT(query,true)==gl_RayQueryCommittedIntersectionNoneEXT)return -1.0;
    primitive=rayQueryGetIntersectionPrimitiveIndexEXT(query,true);
    return rayQueryGetIntersectionTEXT(query,true);
}
// Geometric normal of a scene triangle, facing back along the incoming ray.
vec3 triangle_normal(int primitive,vec3 incoming) {
    int base=primitive*9;
    vec3 a=vec3(triangle_vertex[base],triangle_vertex[base+1],triangle_vertex[base+2]);
    vec3 b=vec3(triangle_vertex[base+3],triangle_vertex[base+4],triangle_vertex[base+5]);
    vec3 c=vec3(triangle_vertex[base+6],triangle_vertex[base+7],triangle_vertex[base+8]);
    vec3 n=cross(b-a,c-a);
    float l=length(n);
    if(l<1e-12)return -incoming;
    n/=l;
    return dot(n,incoming)>0.0?-n:n;
}
// Sky seen along a direction: the screen's sky where it is visible, else a dim blue.
vec3 sky_radiance(vec3 direction) {
    if(direction.z<-0.05) {
        vec3 f=project_point(direction*20000.0);
        ivec2 q=ivec2(round(f.xy));
        if(all(greaterThanEqual(q,p.rect.xy)) && all(lessThan(q,p.rect.xy+p.rect.zw)) && distance_at(q)>=1e7)
            return texelFetch(color_image,q,0).rgb;
    }
    return vec3(0.30,0.34,0.42);
}
void main() {
    ivec2 local=ivec2(gl_GlobalInvocationID.xy);
    if(any(greaterThanEqual(local,p.rect.zw)))return;
    ivec2 at=local+p.rect.xy;
    vec3 result=vec3(0.0);
    float d=distance_at(at);
    if(d<1e7) {
        vec3 position=position_at(at);
        vec3 n=normal_at(at,position);
        if(n!=vec3(0.0)) {
            // Fixed per-pixel seeds: the noise stays still instead of flickering.
            uint state=uint(at.x)*1973u+uint(at.y)*9277u+26699u;
            int samples=clamp(x.counts.z,1,4);
            int bounces=clamp(x.counts.w,1,4);
            for(int s=0;s<samples;++s) {
                vec3 origin=position+n*max(0.5,d*0.004);
                vec3 direction=cosine_direction(n,state);
                vec3 throughput=vec3(1.0);
                for(int k=0;k<bounces;++k) {
                    int primitive;
                    float t=trace(origin,direction,20000.0,primitive);
                    if(t<0.0) {result+=throughput*sky_radiance(direction);break;}
                    vec3 hit=origin+direction*t;
                    vec3 seen;
                    // A surface the screen shows already has its full lighting and texture.
                    if(visible_color(hit,seen)) {result+=throughput*seen;break;}
                    // Off screen: light it here from its vertex colour, sun, glow and a dim ambient.
                    vec3 hn=triangle_normal(primitive,direction);
                    vec3 surface=mix(vec3(0.45),unpackUnorm4x8(triangle_color[primitive]).rgb,0.6)*0.9;
                    vec3 start=hit+hn*max(0.5,t*0.002);
                    vec3 direct=vec3(0.12);
                    if(p.light.w>0.5) {
                        float facing=dot(hn,p.light.xyz);
                        if(facing>0.0 && !blocked(start,p.light.xyz,20000.0))direct+=vec3(1.0,0.95,0.85)*facing;
                    }
                    direct+=emitter_light(hit,hn,start);
                    result+=throughput*surface*direct;
                    throughput*=surface;
                    origin=start;
                    direction=cosine_direction(hn,state);
                }
            }
            result/=float(samples);
        }
    }
    // An invalid value would spread through the denoiser and show as black blotches.
    if(any(isnan(result))||any(isinf(result)))result=vec3(0.0);
    imageStore(indirect_a,at,vec4(min(result,vec3(16.0)),1.0));
}
#elif PASS==2
// ---- Denoise: one a-trous step, kept from blurring across depth edges ----
vec3 indirect_at(ivec2 q,bool from_b) {return (from_b?imageLoad(indirect_b,q):imageLoad(indirect_a,q)).rgb;}
void main() {
    ivec2 local=ivec2(gl_GlobalInvocationID.xy);
    if(any(greaterThanEqual(local,p.rect.zw)))return;
    ivec2 at=local+p.rect.xy;
    bool from_b=p.pass.z>0.5;
    int stride=int(p.pass.y); // not "step": that is a GLSL built-in
    vec3 result=indirect_at(at,from_b);
    float d0=distance_at(at);
    if(d0<1e7) {
        vec3 center=position_at(at);
        vec3 n0=normal_at(at,center);
        vec3 sum=vec3(0.0);
        float total=0.0;
        for(int j=-1;j<=1;++j) {
            for(int i=-1;i<=1;++i) {
                ivec2 q=at+ivec2(i,j)*stride;
                if(any(lessThan(q,p.rect.xy))||any(greaterThanEqual(q,p.rect.xy+p.rect.zw)))continue;
                float dq=distance_at(q);
                if(dq>=1e7)continue;
                float w=(i==0?0.5:0.25)*(j==0?0.5:0.25);
                vec3 point=position_at(q);
                if(dot(n0,n0)>0.5) {
                    // Same plane and facing the same way. A plain depth test would stop
                    // the blur along floors seen at a grazing angle and leave streaks.
                    w*=exp(-abs(dot(point-center,n0))/(d0*0.01+1.0));
                    w*=pow(max(dot(n0,normal_at(q,point)),0.0),3.0);
                } else {
                    w*=exp(-abs(dq-d0)/(d0*0.02+1.0));
                }
                sum+=indirect_at(q,from_b)*w;
                total+=w;
            }
        }
        if(total>0.0)result=sum/total;
    }
    if(from_b)imageStore(indirect_a,at,vec4(result,1.0));
    else imageStore(indirect_b,at,vec4(result,1.0));
}
#else
// ---- Composite: shadows, occlusion, bounce light, glow and water ----
shared uint group_facing,group_blocked;
void composite(ivec2 at) {
    vec4 color=texelFetch(color_image,at,0);
    vec3 rgb=color.rgb;
    float d=distance_at(at);
    if(d<1e7) {
        vec3 position=position_at(at);
        vec3 n=normal_at(at,position);
        if(n!=vec3(0.0)) {
            // Depth is 24-bit, so start rays slightly off the surface.
            vec3 origin=position+n*max(0.5,d*0.004);
            float shade=1.0;
            vec3 added=vec3(0.0);
            if(p.light.w>0.5 && p.params.x>0.0) {
                float facing=dot(n,p.light.xyz);
                // Only surfaces the light reaches can be shadowed; the game
                // already shades the ones turned away.
                if(facing>0.0) {
                    bool dark=blocked(origin,p.light.xyz,20000.0);
                    // Counted so the CPU can tell an enclosed scene (forest canopy,
                    // a room) whose light is not a real sun.
                    atomicAdd(group_facing,1u);
                    if(dark) {
                        atomicAdd(group_blocked,1u);
                        shade*=1.0-p.params.x*p.params.w*smoothstep(0.0,0.3,facing);
                    }
                }
            }
            float bounce_strength=x.effects.x;
            bool path=p.pass.x>0.5;
            bool gather=bounce_strength>0.0 && !path;
            if(p.params.y>0.0 || gather) {
                // Cosine-weighted hemisphere, rotated per pixel. The same rays
                // measure occlusion (short hits) and gather bounced light from
                // the surfaces they reach.
                vec3 t=normalize(abs(n.x)<0.9?cross(n,vec3(1.0,0.0,0.0)):cross(n,vec3(0.0,1.0,0.0)));
                vec3 b=cross(n,t);
                float spin=rotation_noise(vec2(at))*6.2831853;
                float reach=max(p.params.z,gather?x.effects.w:0.0);
                float hits=0.0;
                vec3 gathered=vec3(0.0);
                for(int i=0;i<6;++i) {
                    float u=(float(i)+0.5)/6.0;
                    float phi=float(i)*2.39996323+spin;
                    float r=sqrt(u);
                    vec3 direction=normalize(t*(r*cos(phi))+b*(r*sin(phi))+n*sqrt(1.0-u));
                    if(gather) {
                        float hit=closest(origin,direction,reach,OPAQUE);
                        if(hit>=0.0 && hit<p.params.z)hits+=1.0;
                        vec3 c;
                        if(hit>=0.0 && visible_color(origin+direction*hit,c))
                            gathered+=c*(1.0-hit/reach);
                    } else if(blocked(origin,direction,p.params.z)) {
                        hits+=1.0;
                    }
                }
                shade*=1.0-p.params.y*hits/6.0;
                added+=bounce_strength*gathered/6.0*1.5;
            }
            // Far away the frame is mostly fog, which must not be darkened.
            shade=mix(shade,1.0,smoothstep(3000.0,8000.0,d));
            if(path) {
                vec3 indirect=imageLoad(indirect_a,at).rgb;
                if(!any(isnan(indirect)) && !any(isinf(indirect)))added+=bounce_strength*indirect;
            }
            // Fire, fairies and other glowing effects light what they can see.
            added+=emitter_light(position,n,origin);
            rgb=rgb*shade+albedo(color.rgb)*added;
        }
    }
    // Water: find the water surface along this pixel's view ray, then reflect.
    if(x.counts.y>0 && x.effects.y>0.0) {
        vec3 view=normalize(direction_at(at));
        // Water lets the depth buffer show what lies beneath it. Translucent layers
        // lying on the ground (blob shadows, decals) do not, so the water surface
        // must be clearly in front of what the screen shows.
        float scene_t=d<1e7?d/max(-view.z,1e-3):1e6;
        float limit=d<1e7?scene_t-max(3.0,scene_t*0.006):1e6;
        float tw=limit>1.0?closest(vec3(0.0),view,limit,WATER):-1.0;
        vec3 wn=x.up.w>0.5?normalize(x.up.xyz):vec3(0.0,1.0,0.0);
        // Only water below eye level; translucent layers overhead are not water.
        if(tw>=0.0 && dot(view*tw,wn)>-1.0)tw=-1.0;
        if(tw>=0.0) {
            vec3 surface=view*tw;
            if(dot(wn,view)>0.0)wn=-wn;
            vec3 r=reflect(view,wn);
            float c=clamp(-dot(view,wn),0.0,1.0);
            float fresnel=0.02+0.98*pow(1.0-c,5.0);
            float weight=clamp(x.effects.y*(0.35+0.65*fresnel),0.0,1.0);
            vec3 start=surface+wn*0.5;
            float hit=closest(start,r,20000.0,OPAQUE);
            vec3 reflected;
            if(!(hit>=0.0 && visible_color(start+r*hit,reflected))) {
                // Sky or something off screen: use the screen colour where the
                // reflected direction leaves the view, usually the sky.
                if(r.z<-0.05) {
                    vec3 far=project_point(start+r*20000.0);
                    reflected=texelFetch(color_image,clamp(ivec2(round(far.xy)),p.rect.xy,p.rect.xy+p.rect.zw-1),0).rgb;
                    weight*=hit>=0.0?0.5:0.8;
                } else {
                    reflected=rgb;
                    weight=0.0;
                }
            }
            rgb=mix(rgb,reflected,weight);
        }
    }
    // Keep the game's own colour rather than writing black for an invalid result.
    if(any(isnan(rgb))||any(isinf(rgb)))rgb=color.rgb;
    imageStore(output_image,at,vec4(rgb,color.a));
}
void main() {
    // No early return: every invocation must reach both barriers.
    if(gl_LocalInvocationIndex==0u) {group_facing=0u;group_blocked=0u;}
    barrier();
    ivec2 local=ivec2(gl_GlobalInvocationID.xy);
    if(all(lessThan(local,p.rect.zw)))composite(local+p.rect.xy);
    barrier();
    if(gl_LocalInvocationIndex==0u && group_facing>0u) {
        atomicAdd(stats_facing,group_facing);
        atomicAdd(stats_blocked,group_blocked);
    }
}
#endif
)glsl";
struct Params {
    std::array<int, 4> rect;
    std::array<float, 4> depth, projection, viewport, light, params, pass;
};
static_assert(sizeof(Params) == 112);
constexpr unsigned DenoiseSteps = 4; // a-trous steps 1, 2, 4, 8; ends in indirect_a
struct Extra {
    std::array<float, 4> up, effects;
    std::array<int, 4> counts;
    std::array<std::array<float, 4>, RayTracing::MaxEmitters> emitter_position, emitter_color;
};
static_assert(sizeof(Extra) == 48 + 32 * RayTracing::MaxEmitters); // std140 layout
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
    for (auto& f : frames) Destroy(*f);
    for (auto& t : targets) Destroy(t);
    for (auto& r : retired) Destroy(r.target);
    d.destroyPipeline(pipeline);
    d.destroyPipeline(trace_pipeline);
    d.destroyPipeline(denoise_pipeline);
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

        const std::array<vk::DescriptorSetLayoutBinding, 10> bindings{{
            {0, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eCompute},
            {1, vk::DescriptorType::eCombinedImageSampler, 1, vk::ShaderStageFlagBits::eCompute},
            {2, vk::DescriptorType::eStorageImage, 1, vk::ShaderStageFlagBits::eCompute},
            {3, vk::DescriptorType::eAccelerationStructureKHR, 1, vk::ShaderStageFlagBits::eCompute},
            {4, vk::DescriptorType::eUniformBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {5, vk::DescriptorType::eStorageImage, 1, vk::ShaderStageFlagBits::eCompute},
            {6, vk::DescriptorType::eStorageImage, 1, vk::ShaderStageFlagBits::eCompute},
            {7, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {8, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute},
            {9, vk::DescriptorType::eStorageBuffer, 1, vk::ShaderStageFlagBits::eCompute}}};
        set_layout = d.createDescriptorSetLayout(
            {.bindingCount = u32(bindings.size()), .pBindings = bindings.data()});
        constexpr u32 sets = FrameCount * 2;
        const std::array<vk::DescriptorPoolSize, 5> sizes{{
            {vk::DescriptorType::eCombinedImageSampler, sets * 2},
            {vk::DescriptorType::eStorageImage, sets * 3},
            {vk::DescriptorType::eAccelerationStructureKHR, sets},
            {vk::DescriptorType::eUniformBuffer, sets},
            {vk::DescriptorType::eStorageBuffer, sets * 3}}};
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
        // One source, three passes selected by PASS: composite, trace, denoise.
        const auto build = [&](const char* preamble, const char* name) {
            const auto shader =
                Vulkan::Compile(Shader, vk::ShaderStageFlagBits::eCompute, d, preamble, true);
            if (!shader) throw std::runtime_error(std::string(name) + " shader did not compile");
            const auto result = d.createComputePipeline(
                {}, vk::ComputePipelineCreateInfo{
                        .stage = {.stage = vk::ShaderStageFlagBits::eCompute,
                                  .module = shader,
                                  .pName = "main"},
                        .layout = layout});
            d.destroyShaderModule(shader);
            if (result.result != vk::Result::eSuccess)
                throw std::runtime_error(std::string("unable to create ") + name + " pipeline");
            return result.value;
        };
        pipeline = build("#define PASS 0\n", "ray tracing composite");
        trace_pipeline = build("#define PASS 1\n", "path tracing");
        denoise_pipeline = build("#define PASS 2\n", "path tracing denoise");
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
                                                          vk::BufferUsageFlags usage, bool host,
                                                          bool device_address) {
    const auto d = instance.GetDevice();
    Buffer b{};
    b.size = std::max<vk::DeviceSize>(size, 256);
    if (device_address) usage |= vk::BufferUsageFlagBits::eShaderDeviceAddress;
    b.buffer = d.createBuffer(
        {.size = b.size, .usage = usage, .sharingMode = vk::SharingMode::eExclusive});
    const auto req = d.getBufferMemoryRequirements(b.buffer);
    const auto props = instance.GetPhysicalDevice().getMemoryProperties();
    // Host-written buffers use plain system memory: the device-local host-visible
    // window is small and the stream buffers need it.
    const auto find = [&](vk::MemoryPropertyFlags wanted, vk::MemoryPropertyFlags avoid) {
        for (u32 type = 0; type < props.memoryTypeCount; ++type) {
            const auto flags = props.memoryTypes[type].propertyFlags;
            if ((req.memoryTypeBits & (1u << type)) && (flags & wanted) == wanted &&
                !(flags & avoid))
                return std::optional<u32>{type};
        }
        return std::optional<u32>{};
    };
    std::optional<u32> type;
    if (host) {
        const auto wanted =
            vk::MemoryPropertyFlagBits::eHostVisible | vk::MemoryPropertyFlagBits::eHostCoherent;
        type = find(wanted, vk::MemoryPropertyFlagBits::eDeviceLocal);
        if (!type) type = find(wanted, {});
    } else {
        type = find(vk::MemoryPropertyFlagBits::eDeviceLocal, {});
    }
    if (!type) {
        d.destroyBuffer(b.buffer);
        throw std::runtime_error("no memory type for ray tracing buffer");
    }
    const vk::StructureChain<vk::MemoryAllocateInfo, vk::MemoryAllocateFlagsInfo> alloc{
        vk::MemoryAllocateInfo{.allocationSize = req.size, .memoryTypeIndex = *type},
        vk::MemoryAllocateFlagsInfo{.flags = vk::MemoryAllocateFlagBits::eDeviceAddress}};
    b.memory = device_address
                   ? d.allocateMemory(alloc.get())
                   : d.allocateMemory({.allocationSize = req.size, .memoryTypeIndex = *type});
    d.bindBufferMemory(b.buffer, b.memory, 0);
    if (host) b.mapped = d.mapMemory(b.memory, 0, b.size);
    if (device_address) b.address = d.getBufferAddressKHR({.buffer = b.buffer});
    return b;
}

void RayTracedLighting::Destroy(Buffer& b) {
    const auto d = instance.GetDevice();
    if (b.mapped) d.unmapMemory(b.memory);
    d.destroyBuffer(b.buffer);
    d.freeMemory(b.memory);
    b = {};
}

float RayTracedLighting::OpenSceneFactor(unsigned slot) const {
    // Share of light-facing pixels the light reaches. Under a forest canopy or
    // indoors nearly every shadow ray is blocked: the game's light there is not a
    // sun, and shadowing everything would black the scene out.
    const float lit = slot < open_scene.size() ? open_scene[slot] : 1.f;
    const float t = std::clamp((lit - 0.08f) / (0.3f - 0.08f), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
}

void RayTracedLighting::Destroy(Image& i) {
    const auto d = instance.GetDevice();
    d.destroyImageView(i.view);
    d.destroyImage(i.image);
    d.freeMemory(i.memory);
    i = {};
}

void RayTracedLighting::Destroy(Target& t) {
    Destroy(t.output);
    Destroy(t.indirect_a);
    Destroy(t.indirect_b);
    t = {};
}

RayTracedLighting::Image RayTracedLighting::CreateImage(unsigned width, unsigned height,
                                                        vk::Format format,
                                                        vk::ImageUsageFlags usage) {
    const auto d = instance.GetDevice();
    Image i{};
    i.image = d.createImage({.imageType = vk::ImageType::e2D,
                             .format = format,
                             .extent = {width, height, 1},
                             .mipLevels = 1,
                             .arrayLayers = 1,
                             .samples = vk::SampleCountFlagBits::e1,
                             .tiling = vk::ImageTiling::eOptimal,
                             .usage = usage});
    const auto req = d.getImageMemoryRequirements(i.image);
    const auto props = instance.GetPhysicalDevice().getMemoryProperties();
    u32 type = 0;
    while (type < props.memoryTypeCount &&
           (!(req.memoryTypeBits & (1u << type)) ||
            !(props.memoryTypes[type].propertyFlags & vk::MemoryPropertyFlagBits::eDeviceLocal)))
        ++type;
    if (type == props.memoryTypeCount) {
        d.destroyImage(i.image);
        throw std::runtime_error("no memory for ray tracing image");
    }
    i.memory = d.allocateMemory({.allocationSize = req.size, .memoryTypeIndex = type});
    d.bindImageMemory(i.image, i.memory, 0);
    i.view = d.createImageView({.image = i.image,
                                .viewType = vk::ImageViewType::e2D,
                                .format = format,
                                .subresourceRange = {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}});
    return i;
}

void RayTracedLighting::Destroy(Level& l) {
    instance.GetDevice().destroyAccelerationStructureKHR(l.blas);
    Destroy(l.vertices);
    Destroy(l.colors);
    Destroy(l.storage);
    l = {};
}

void RayTracedLighting::Destroy(Frame& f) {
    Destroy(f.opaque);
    Destroy(f.water);
    instance.GetDevice().destroyAccelerationStructureKHR(f.tlas);
    f.tlas = nullptr;
    Destroy(f.instances);
    Destroy(f.scratch);
    Destroy(f.tlas_storage);
    for (auto& e : f.extras) Destroy(e);
    for (auto& st : f.stats) Destroy(st);
    f.built = false;
}

// Sizes a bottom level of a free frame for at least `triangles`.
void RayTracedLighting::Reserve(Level& l, std::size_t triangles) {
    if (l.capacity >= triangles && l.blas) return;
    Destroy(l);
    const std::size_t capacity = std::max<std::size_t>(triangles + triangles / 2, 1024);
    const auto sizes = BuildSizes(instance.GetDevice(), TriangleGeometry(0, u32(capacity)), false,
                                  u32(capacity));
    // The path tracer also reads the vertices, to find the normal of what it hits.
    l.vertices = CreateBuffer(capacity * 9 * sizeof(float),
                              vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR |
                                  vk::BufferUsageFlagBits::eStorageBuffer,
                              true);
    l.colors = CreateBuffer(capacity * sizeof(std::uint32_t),
                            vk::BufferUsageFlagBits::eStorageBuffer, true, false);
    l.storage = CreateBuffer(sizes.accelerationStructureSize,
                             vk::BufferUsageFlagBits::eAccelerationStructureStorageKHR, false);
    l.blas = instance.GetDevice().createAccelerationStructureKHR(
        {.buffer = l.storage.buffer,
         .size = sizes.accelerationStructureSize,
         .type = vk::AccelerationStructureTypeKHR::eBottomLevel});
    l.capacity = capacity;
    l.scratch = sizes.buildScratchSize;
}

void RayTracedLighting::Reserve(Frame& f, std::size_t opaque, std::size_t water) {
    const auto d = instance.GetDevice();
    Reserve(f.opaque, opaque);
    if (water) Reserve(f.water, water);
    if (!f.tlas) {
        const auto sizes = BuildSizes(d, InstanceGeometry(0), true, 2);
        f.instances = CreateBuffer(2 * sizeof(VkAccelerationStructureInstanceKHR),
                                   vk::BufferUsageFlagBits::eAccelerationStructureBuildInputReadOnlyKHR,
                                   true);
        f.tlas_storage = CreateBuffer(sizes.accelerationStructureSize,
                                      vk::BufferUsageFlagBits::eAccelerationStructureStorageKHR, false);
        f.tlas = d.createAccelerationStructureKHR({.buffer = f.tlas_storage.buffer,
                                                   .size = sizes.accelerationStructureSize,
                                                   .type = vk::AccelerationStructureTypeKHR::eTopLevel});
        f.tlas_scratch = sizes.buildScratchSize;
    }
    // Builds run one after another and share one scratch buffer.
    const vk::DeviceSize scratch =
        std::max({f.opaque.scratch, f.water.scratch, f.tlas_scratch}) + scratch_alignment;
    if (f.scratch.size < scratch) {
        Destroy(f.scratch);
        f.scratch = CreateBuffer(scratch, vk::BufferUsageFlagBits::eStorageBuffer, false);
    }
    for (auto& e : f.extras)
        if (!e.buffer)
            e = CreateBuffer(sizeof(Extra), vk::BufferUsageFlagBits::eUniformBuffer, true, false);
    for (auto& st : f.stats) {
        if (st.buffer) continue;
        st = CreateBuffer(2 * sizeof(u32), vk::BufferUsageFlagBits::eStorageBuffer, true, false);
        std::memset(st.mapped, 0, 2 * sizeof(u32));
    }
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

bool RayTracedLighting::Build(std::span<const float> opaque, std::span<const std::uint32_t> colors,
                              std::span<const float> water) {
    current = nullptr;
    const std::size_t count = opaque.size() / 9;
    const std::size_t water_count = water.size() / 9;
    if (!count || !Initialize()) return false;
    manager.EndRendering();
    scheduler.FlushReplay();
    try {
        Frame* f = Acquire();
        Reserve(*f, count, water_count);
        // The frame is idle, so the shadow counts from its last use are complete.
        for (unsigned slot = 0; slot < f->stats.size(); ++slot) {
            auto* counts = static_cast<u32*>(f->stats[slot].mapped);
            if (counts[0] > 2000) {
                const float lit = 1.f - float(counts[1]) / float(counts[0]);
                open_scene[slot] += (lit - open_scene[slot]) * 0.15f;
            }
            counts[0] = counts[1] = 0;
        }
        std::memcpy(f->opaque.vertices.mapped, opaque.data(), count * 9 * sizeof(float));
        // Missing colours read as mid grey.
        auto* color_out = static_cast<std::uint32_t*>(f->opaque.colors.mapped);
        for (std::size_t i = 0; i < count; ++i)
            color_out[i] = i < colors.size() ? colors[i] : 0xFF808080u;
        if (water_count)
            std::memcpy(f->water.vertices.mapped, water.data(), water_count * 9 * sizeof(float));
        const auto d = instance.GetDevice();
        std::array<VkAccelerationStructureInstanceKHR, 2> instances{};
        const auto place = [&](VkAccelerationStructureInstanceKHR& out,
                               vk::AccelerationStructureKHR blas, u32 mask) {
            out.transform.matrix[0][0] = out.transform.matrix[1][1] = out.transform.matrix[2][2] = 1.f;
            out.mask = mask;
            out.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            out.accelerationStructureReference =
                d.getAccelerationStructureAddressKHR({.accelerationStructure = blas});
        };
        place(instances[0], f->opaque.blas, 0x01);
        if (water_count) place(instances[1], f->water.blas, 0x02);
        const u32 instance_count = water_count ? 2 : 1;
        std::memcpy(f->instances.mapped, instances.data(), sizeof(instances[0]) * instance_count);
        f->tick = scheduler.CurrentTick();
        f->built = true;
        f->has_water = water_count > 0;
        current = f;

        const auto scratch = AlignUp(f->scratch.address, scratch_alignment);
        scheduler.Record([opaque_blas = static_cast<VkAccelerationStructureKHR>(f->opaque.blas),
                          water_blas = static_cast<VkAccelerationStructureKHR>(f->water.blas),
                          tlas = static_cast<VkAccelerationStructureKHR>(f->tlas),
                          opaque_vertices = f->opaque.vertices.address,
                          water_vertices = f->water.vertices.address,
                          instances = f->instances.address, scratch, count = u32(count),
                          water_count = u32(water_count), instance_count](vk::CommandBuffer cmd) {
            const auto& vk_dispatch = VULKAN_HPP_DEFAULT_DISPATCHER;
            const auto command = static_cast<VkCommandBuffer>(cmd);
            // Builds share the scratch buffer: each waits for the previous one.
            const auto serialize = [&](vk::PipelineStageFlags src) {
                const vk::MemoryBarrier barrier{
                    .srcAccessMask = vk::AccessFlagBits::eAccelerationStructureWriteKHR |
                                     vk::AccessFlagBits::eAccelerationStructureReadKHR |
                                     vk::AccessFlagBits::eShaderRead,
                    .dstAccessMask = vk::AccessFlagBits::eAccelerationStructureWriteKHR |
                                     vk::AccessFlagBits::eAccelerationStructureReadKHR};
                cmd.pipelineBarrier(src, vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR,
                                    {}, barrier, {}, {});
            };
            const auto build_bottom = [&](VkAccelerationStructureKHR blas, VkDeviceAddress vertices,
                                          u32 triangles) {
                const auto geometry = TriangleGeometry(vertices, triangles);
                const auto info = BuildInfo(geometry, false, blas, scratch);
                VkAccelerationStructureBuildRangeInfoKHR range{};
                range.primitiveCount = triangles;
                const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
                vk_dispatch.vkCmdBuildAccelerationStructuresKHR(command, 1, &info, &ranges);
            };
            // Earlier frames may still read the scratch buffer or structures.
            serialize(vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR |
                      vk::PipelineStageFlagBits::eComputeShader);
            build_bottom(opaque_blas, opaque_vertices, count);
            if (water_count) {
                serialize(vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR);
                build_bottom(water_blas, water_vertices, water_count);
            }
            serialize(vk::PipelineStageFlagBits::eAccelerationStructureBuildKHR);
            const auto tlas_geometry = InstanceGeometry(instances);
            const auto tlas_info = BuildInfo(tlas_geometry, true, tlas, scratch);
            VkAccelerationStructureBuildRangeInfoKHR tlas_range{};
            tlas_range.primitiveCount = instance_count;
            const VkAccelerationStructureBuildRangeInfoKHR* tlas_ranges = &tlas_range;
            vk_dispatch.vkCmdBuildAccelerationStructuresKHR(command, 1, &tlas_info, &tlas_ranges);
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
                              std::span<const RayTracing::Emitter> emitters,
                              RayTracing::Options options) {
    options = RayTracing::Sanitize(options);
    const bool shadows = light && options.shadows > 0;
    const bool water = current && current->has_water && options.water > 0;
    // Each light carries its own strength (its kind's slider, fading in and out).
    const bool glow = !emitters.empty();
    const bool anything = shadows || options.occlusion > 0 || options.bounce > 0 || water || glow;
    if (!current || !current->built || failed || slot >= targets.size() || !anything ||
        !in.color || !in.depth || !in.color_view || !in.depth_view || !in.width || !in.height ||
        in.width > 8192 || in.height > 8192 || in.rect[0] < 0 || in.rect[1] < 0 ||
        in.rect[2] <= 0 || in.rect[3] <= 0 || unsigned(in.rect[0] + in.rect[2]) > in.width ||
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
    const bool fresh = !t.output.image || t.w != in.width || t.h != in.height;
    try {
        if (fresh) {
            if (t.output.image) retired.push_back({t, scheduler.CurrentTick()});
            t = {};
            t.w = in.width;
            t.h = in.height;
            t.output = CreateImage(in.width, in.height, vk::Format::eR8G8B8A8Unorm,
                                   vk::ImageUsageFlagBits::eStorage |
                                       vk::ImageUsageFlagBits::eTransferSrc);
            t.indirect_a = CreateImage(in.width, in.height, vk::Format::eR16G16B16A16Sfloat,
                                       vk::ImageUsageFlagBits::eStorage);
            t.indirect_b = CreateImage(in.width, in.height, vk::Format::eR16G16B16A16Sfloat,
                                       vk::ImageUsageFlagBits::eStorage);
        }
    } catch (const std::exception& e) {
        LOG_ERROR(Render_Vulkan, "Ray-traced lighting disabled: {}", e.what());
        failed = true;
        return false;
    }

    // Per-slot settings the shader reads from a uniform buffer.
    Extra extra{};
    extra.up = in.up;
    extra.effects = {options.bounce, water ? options.water : 0.f, glow ? 1.f : 0.f,
                     std::max(options.radius * 3.f, 300.f)};
    const unsigned lights =
        glow ? unsigned(std::min<std::size_t>(emitters.size(), RayTracing::MaxEmitters)) : 0u;
    extra.counts = {int(lights), water ? 1 : 0, options.path_samples, options.path_bounces};
    for (unsigned i = 0; i < lights; ++i) {
        const auto& e = emitters[i];
        extra.emitter_position[i] = {e.position[0], e.position[1], e.position[2],
                                     e.shadows ? e.radius : -e.radius};
        // Keep the effect's hue at full brightness; its brightness is the strength.
        const float peak = std::max({e.color[0], e.color[1], e.color[2], .05f});
        extra.emitter_color[i] = {e.color[0] / peak, e.color[1] / peak, e.color[2] / peak,
                                  e.strength};
    }
    std::memcpy(current->extras[slot].mapped, &extra, sizeof(extra));

    // The frame was free when built this tick; it stays ours until this tick ends.
    const auto set = current->sets[slot];
    current->tick = scheduler.CurrentTick();
    const vk::DescriptorImageInfo color_info{color_sampler, in.color_view, vk::ImageLayout::eGeneral};
    const vk::DescriptorImageInfo depth_info{depth_sampler, in.depth_view, vk::ImageLayout::eGeneral};
    const vk::DescriptorImageInfo output_info{{}, t.output.view, vk::ImageLayout::eGeneral};
    const vk::DescriptorImageInfo indirect_a_info{{}, t.indirect_a.view, vk::ImageLayout::eGeneral};
    const vk::DescriptorImageInfo indirect_b_info{{}, t.indirect_b.view, vk::ImageLayout::eGeneral};
    const vk::DescriptorBufferInfo extra_info{current->extras[slot].buffer, 0, sizeof(Extra)};
    const vk::DescriptorBufferInfo colors_info{current->opaque.colors.buffer, 0, VK_WHOLE_SIZE};
    const vk::DescriptorBufferInfo vertices_info{current->opaque.vertices.buffer, 0, VK_WHOLE_SIZE};
    const vk::DescriptorBufferInfo stats_info{current->stats[slot].buffer, 0, 2 * sizeof(u32)};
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
                               .descriptorType = vk::DescriptorType::eAccelerationStructureKHR},
        vk::WriteDescriptorSet{.dstSet = set, .dstBinding = 4, .descriptorCount = 1,
                               .descriptorType = vk::DescriptorType::eUniformBuffer,
                               .pBufferInfo = &extra_info},
        vk::WriteDescriptorSet{.dstSet = set, .dstBinding = 5, .descriptorCount = 1,
                               .descriptorType = vk::DescriptorType::eStorageImage,
                               .pImageInfo = &indirect_a_info},
        vk::WriteDescriptorSet{.dstSet = set, .dstBinding = 6, .descriptorCount = 1,
                               .descriptorType = vk::DescriptorType::eStorageImage,
                               .pImageInfo = &indirect_b_info},
        vk::WriteDescriptorSet{.dstSet = set, .dstBinding = 7, .descriptorCount = 1,
                               .descriptorType = vk::DescriptorType::eStorageBuffer,
                               .pBufferInfo = &colors_info},
        vk::WriteDescriptorSet{.dstSet = set, .dstBinding = 8, .descriptorCount = 1,
                               .descriptorType = vk::DescriptorType::eStorageBuffer,
                               .pBufferInfo = &vertices_info},
        vk::WriteDescriptorSet{.dstSet = set, .dstBinding = 9, .descriptorCount = 1,
                               .descriptorType = vk::DescriptorType::eStorageBuffer,
                               .pBufferInfo = &stats_info}};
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
        {shadows ? options.shadows : 0.f, options.occlusion, options.radius, OpenSceneFactor(slot)},
        {0.f, 0.f, 0.f, 0.f}};
    const bool path = options.path_tracing && options.bounce > 0;
    scheduler.Record([in, params, set, fresh, path, out = t.output.image,
                      indirect_a = t.indirect_a.image, indirect_b = t.indirect_b.image,
                      layout = layout, pipeline = pipeline, trace_pipeline = trace_pipeline,
                      denoise_pipeline = denoise_pipeline](vk::CommandBuffer cmd) {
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
        const auto read_write = vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite;
        std::array before{
            barrier(in.color, vk::ImageAspectFlagBits::eColor, vk::AccessFlagBits::eMemoryWrite,
                    vk::AccessFlagBits::eShaderRead),
            barrier(in.depth, in.depth_aspect, vk::AccessFlagBits::eMemoryWrite,
                    vk::AccessFlagBits::eShaderRead),
            barrier(out, vk::ImageAspectFlagBits::eColor, vk::AccessFlagBits::eTransferRead,
                    vk::AccessFlagBits::eShaderWrite),
            barrier(indirect_a, vk::ImageAspectFlagBits::eColor, read_write, read_write),
            barrier(indirect_b, vk::ImageAspectFlagBits::eColor, read_write, read_write)};
        if (fresh) {
            for (unsigned i = 2; i < before.size(); ++i) {
                before[i].oldLayout = vk::ImageLayout::eUndefined;
                before[i].srcAccessMask = {};
            }
        }
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                            vk::PipelineStageFlagBits::eComputeShader, {}, {}, {}, before);
        cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, layout, 0, set, {});
        const auto groups_x = u32(in.rect[2] + 7) / 8, groups_y = u32(in.rect[3] + 7) / 8;
        const vk::MemoryBarrier between{.srcAccessMask = vk::AccessFlagBits::eShaderWrite,
                                        .dstAccessMask = read_write};
        auto pass_params = params;
        if (path) {
            // Trace paths into indirect_a, then smooth with a-trous steps 1, 2, 4, 8
            // (a to b, b to a, ...) so the result ends back in indirect_a.
            cmd.bindPipeline(vk::PipelineBindPoint::eCompute, trace_pipeline);
            cmd.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pass_params),
                              &pass_params);
            cmd.dispatch(groups_x, groups_y, 1);
            cmd.bindPipeline(vk::PipelineBindPoint::eCompute, denoise_pipeline);
            for (unsigned i = 0; i < DenoiseSteps; ++i) {
                cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                                    vk::PipelineStageFlagBits::eComputeShader, {}, between, {}, {});
                pass_params.pass = {1.f, float(1u << i), (i % 2) ? 1.f : 0.f, 0.f};
                cmd.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0,
                                  sizeof(pass_params), &pass_params);
                cmd.dispatch(groups_x, groups_y, 1);
            }
            cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                                vk::PipelineStageFlagBits::eComputeShader, {}, between, {}, {});
        }
        pass_params.pass = {path ? 1.f : 0.f, 0.f, 0.f, 0.f};
        cmd.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline);
        cmd.pushConstants(layout, vk::ShaderStageFlagBits::eCompute, 0, sizeof(pass_params),
                          &pass_params);
        cmd.dispatch(groups_x, groups_y, 1);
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
        // The CPU reads the shadow counts once this frame is done.
        const vk::MemoryBarrier to_host{.srcAccessMask = vk::AccessFlagBits::eShaderWrite,
                                        .dstAccessMask = vk::AccessFlagBits::eHostRead};
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                            vk::PipelineStageFlagBits::eHost, {}, to_host, {}, {});
    });
    return true;
}
} // namespace MM3D
