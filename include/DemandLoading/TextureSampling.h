#pragma once

/// @file TextureSampling.h
/// @brief Device-side texture sampling functions for demand loading.
/// @note This header requires HIP types. Include <hip/hip_runtime.h> before this header.  
///       Must be compiled with HIP compiler (hipcc) for device code.

#include "DemandLoading/CubicFilter.h"
#include "DemandLoading/DeviceContext.h"
#include "DemandLoading/LinearMipFootprint.h"
#include "ShaderUtil/TextureUtil.h"

#if !defined(HIP_ENABLE_WARP_SYNC_BUILTINS)
#warning "HIP_ENABLE_WARP_SYNC_BUILTINS is not defined; warp-sync builtins may be unavailable"
#endif

namespace hip_demand {

//=============================================================================
// Device-side Helper Functions
//=============================================================================

// Get the current wave (wavefront) size at runtime
// Note: RDNA (gfx10/11/12) uses wave32, older GCN uses wave64
__device__ __forceinline__ int getWaveSize() {
#if defined(__AMDGCN__)
    return __builtin_amdgcn_wavefrontsize();
#else
    return 64;  // Default for unknown architectures
#endif
}

// Get the current lane ID within the wave
__device__ __forceinline__ int getLaneId() {
#if defined(__AMDGCN__)
    return __lane_id();
#else
    return threadIdx.x % 64;
#endif
}

// Get the active lane mask for the current wave
__device__ __forceinline__ uint64_t getActiveMask() {
#if defined(HIP_ENABLE_WARP_SYNC_BUILTINS)
    return __activemask();
#elif defined(__AMDGCN__)
    return __builtin_amdgcn_read_exec();
#else
    return ~0ULL;  // Assume all lanes active
#endif
}

//=============================================================================
// Texture Residency Check
//=============================================================================

__device__ __forceinline__ bool isTextureResident(const DeviceContext& ctx, uint32_t texId) {
    if (texId >= ctx.maxTextures) return false;
    const uint32_t wordIdx = texId >> 5;   // divide by 32
    const uint32_t bitIdx  = texId & 31u;  // modulo 32
    return (ctx.residentFlags[wordIdx] & (1u << bitIdx)) != 0;
}

//=============================================================================
// Request Recording with Wave-Level Deduplication
//=============================================================================

// Record a texture request with wave-level deduplication to reduce atomic contention.
// On AMD GPUs, this uses native wave intrinsics for efficient deduplication.
__device__ __forceinline__ void recordTextureRequest(const DeviceContext& ctx, uint32_t texId) {
    if (texId >= ctx.maxTextures) return;
    // Early-out if overflow already flagged to reduce global memory traffic.
    // Use __atomic_load_n for a true atomic load (no read-modify-write overhead).
    if (__atomic_load_n(ctx.requestOverflow, __ATOMIC_RELAXED) != 0u) return;

    // Each id goes into the list once per launch: the first lane that sets its bit records it.
    uint32_t* const requestedWord = ctx.requestedFlags ? ctx.requestedFlags + (texId >> 5) : nullptr;
    const uint32_t requestedBit = 1u << (texId & 31u);
    if (requestedWord && (__atomic_load_n(requestedWord, __ATOMIC_RELAXED) & requestedBit) != 0u) return;

#if defined(HIP_ENABLE_WARP_SYNC_BUILTINS)
    // Wave-level deduplication: only one lane per unique texId writes to global memory.
    // __match_any_sync returns a mask of lanes that have the same value.
    const uint64_t active = __activemask();
    const uint64_t match = __match_any_sync(active, texId);
    
    // Find the leader lane (lowest active lane with this texId)
    const int leader = __ffsll(static_cast<long long>(match)) - 1;
    const int lane = getLaneId();
    
    // Only the leader lane issues the atomic
    if (lane != leader) return;
#endif

    // Common path: issue atomic (either as leader or when no wave-sync available)
    if (requestedWord && (atomicOr(requestedWord, requestedBit) & requestedBit) != 0u) return;
    const uint32_t idx = atomicAdd(ctx.requestCount, 1u);
    if (idx < ctx.maxRequests) {
        ctx.requests[idx] = texId;
    } else {
        atomicExch(ctx.requestOverflow, 1u);
    }
}

//=============================================================================
// Main Texture Sampling Functions
//=============================================================================
// An id that no texture has is an id at or above ctx.maxTextures, the number of registered
// textures. With an empty context, each id is such an id. For that id, each lookup of this header
// (tex2D, tex2DGrad, tex2DLod, tex2DCubic, tex2DGradLinearMip, and their OptiX Toolkit-style
// templates):
// - returns zero in each channel, alpha too,
// - says "resident", so that the caller does not wait for a texture that cannot come,
// - records no request, and reads nothing through the context.
// The VMM sampler (VmmTextureSampling.h) has the same rule. This is a deliberate difference from
// the OptiX Toolkit, which does not compare the id with a limit.
// The default color of the caller is for a texture that is registered and not resident yet, and
// for nothing else.

// Main texture sampling function
// Returns true if the texture is resident and sampled, and for an id that no texture has.
__device__ inline bool tex2D(const DeviceContext& ctx,
                             uint32_t texId,
                             float u, float v,
                             float4& result,
                             float4 defaultColor = make_float4(1.0f, 0.0f, 1.0f, 1.0f)) {
    // An id that no texture has: zero and resident, with no request (the rule above).
    if (texId >= ctx.maxTextures) {
        result = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return true;
    }
    
    // Now we know texId is valid - check residency
    if (!isTextureResident(ctx, texId)) {
        recordTextureRequest(ctx, texId);
        result = defaultColor;
        return false;
    }
    
    result = ::tex2D<float4>((hipTextureObject_t)ctx.textures[texId], u, v);
    return true;
}

// Gradient-based sampling (for mipmap LOD control)
__device__ inline bool tex2DGrad(const DeviceContext& ctx,
                                  uint32_t texId,
                                  float u, float v,
                                  float2 ddx, float2 ddy,
                                  float4& result,
                                  float4 defaultColor = make_float4(1.0f, 0.0f, 1.0f, 1.0f)) {
    // An id that no texture has: zero and resident, with no request (the rule above).
    if (texId >= ctx.maxTextures) {
        result = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return true;
    }
    
    if (!isTextureResident(ctx, texId)) {
        recordTextureRequest(ctx, texId);
        result = defaultColor;
        return false;
    }
    
    result = ::tex2DGrad<float4>((hipTextureObject_t)ctx.textures[texId], u, v, ddx, ddy);
    return true;
}

// LOD-based sampling
__device__ inline bool tex2DLod(const DeviceContext& ctx,
                                uint32_t texId,
                                float u, float v,
                                float lod,
                                float4& result,
                                float4 defaultColor = make_float4(1.0f, 0.0f, 1.0f, 1.0f)) {
    // An id that no texture has: zero and resident, with no request (the rule above).
    if (texId >= ctx.maxTextures) {
        result = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return true;
    }
    
    if (!isTextureResident(ctx, texId)) {
        recordTextureRequest(ctx, texId);
        result = defaultColor;
        return false;
    }
    
    result = ::tex2DLod<float4>((hipTextureObject_t)ctx.textures[texId], u, v, lod);
    return true;
}

//=============================================================================
// OptiX Toolkit-style Entry Points
//=============================================================================
// These mirror the demandLoading:: device API used by OptiX Toolkit clients, so renderer code can
// keep one call shape for both backends. Deliberate differences from the OptiX Toolkit:
// - Only sampler pages (page < maxTextures) exist. Base-color pages are not published.
//   pagingMapOrRequest() has no sample to return, so for a page at or above maxTextures (an id
//   that no texture has) it returns 0 with *valid == false and records no request. The OptiX
//   Toolkit does not compare the page with a limit.
// - A lookup with an id that no texture has returns zero and says "resident". See the rule at
//   "Main Texture Sampling Functions".
// - A resident sampler means the whole mip chain is resident (mipTailFirstLevel == 0).
// - tex2D(), tex2DLod() and tex2DGrad() filter with the hardware sampler, with the maxAnisotropy
//   of the TextureDescriptor. With linear filtering, HIP on Windows sharpens the blend between
//   mip levels, also for tex2DLod() at a fractional level: a little with a ratio of 1, much more
//   with 4 or more. tex2DCubic() and tex2DGradLinearMip() filter in software.

/// Return the sampler page for a texture, or record a request and return 0 when it is not resident.
/// The returned value is the device address of a TextureSampler, as in demandLoading::pagingMapOrRequest.
__device__ inline unsigned long long pagingMapOrRequest(const DeviceContext& ctx, unsigned int page, bool* valid) {
    if (page >= ctx.maxTextures || !ctx.samplers) {
        *valid = false;
        return 0;
    }
    if (!isTextureResident(ctx, page)) {
        recordTextureRequest(ctx, page);
        *valid = false;
        return 0;
    }
    *valid = true;
    return reinterpret_cast<unsigned long long>(&ctx.samplers[page]);
}

namespace detail {
__device__ __forceinline__ void convertType(const float4& in, float& out) { out = in.x; }
__device__ __forceinline__ void convertType(const float4& in, float2& out) { out = make_float2(in.x, in.y); }
__device__ __forceinline__ void convertType(const float4& in, float4& out) { out = in; }

// OptiX Toolkit returns this value for a sample that is not resident.
__device__ __forceinline__ float4 nonResidentColor() { return make_float4(1.0f, 0.0f, 1.0f, 0.0f); }
}  // namespace detail

/// Sample with explicit gradients. Sample is float, float2, or float4.
/// Sets *isResident and records a request when the texture is not resident.
template <class Sample>
__device__ inline Sample tex2DGrad(const DeviceContext& ctx, unsigned int textureId, float x, float y,
                                   float2 ddx, float2 ddy, bool* isResident) {
    float4 value = detail::nonResidentColor();
    *isResident = tex2DGrad(ctx, textureId, x, y, ddx, ddy, value, value);
    Sample rval;
    detail::convertType(value, rval);
    return rval;
}

/// Sample at an explicit LOD. Sample is float, float2, or float4.
template <class Sample>
__device__ inline Sample tex2DLod(const DeviceContext& ctx, unsigned int textureId, float x, float y,
                                  float lod, bool* isResident) {
    float4 value = detail::nonResidentColor();
    *isResident = tex2DLod(ctx, textureId, x, y, lod, value, value);
    Sample rval;
    detail::convertType(value, rval);
    return rval;
}

/// Sample with implicit LOD. Sample is float, float2, or float4.
template <class Sample>
__device__ inline Sample tex2D(const DeviceContext& ctx, unsigned int textureId, float x, float y,
                               bool* isResident) {
    float4 value = detail::nonResidentColor();
    *isResident = tex2D(ctx, textureId, x, y, value, value);
    Sample rval;
    detail::convertType(value, rval);
    return rval;
}

namespace detail {
__device__ __forceinline__ float getPixelSpanForCubic(float2 ddx, float2 ddy, float width, float height) {
    const float spanX = fmaxf(fabsf(ddx.x), fabsf(ddy.x)) * width;
    const float spanY = fmaxf(fabsf(ddx.y), fabsf(ddy.y)) * height;
    return fmaxf(spanX, spanY) + 1.0e-8f;
}

// Cubic B-spline filter of one mip level from four bilinear fetches.
__device__ __forceinline__ float4 cubicFetch(hipTextureObject_t texture, float s, float t, int mipLevel,
                                             int mipWidth, int mipHeight) {
    const float ts = s * mipWidth - 0.5f;
    const float tt = t * mipHeight - 0.5f;
    const float i = floorf(ts);
    const float j = floorf(tt);
    const float4 wx = cubicWeights(ts - i);
    const float4 wy = cubicWeights(tt - j);

    const float x0 = (i - 0.5f + wx.y / (wx.x + wx.y)) / mipWidth;
    const float x1 = (i + 1.5f + wx.w / (wx.z + wx.w)) / mipWidth;
    const float y0 = (j - 0.5f + wy.y / (wy.x + wy.y)) / mipHeight;
    const float y1 = (j + 1.5f + wy.w / (wy.z + wy.w)) / mipHeight;

    const float4 t0 = ::tex2DLod<float4>(texture, x0, y0, (float)mipLevel);
    const float4 t1 = ::tex2DLod<float4>(texture, x1, y0, (float)mipLevel);
    const float4 t2 = ::tex2DLod<float4>(texture, x0, y1, (float)mipLevel);
    const float4 t3 = ::tex2DLod<float4>(texture, x1, y1, (float)mipLevel);
    return t0 * ((wx.x + wx.y) * (wy.x + wy.y)) + t1 * ((wx.z + wx.w) * (wy.x + wy.y)) +
           t2 * ((wx.x + wx.y) * (wy.z + wy.w)) + t3 * ((wx.z + wx.w) * (wy.z + wy.w));
}

__device__ __forceinline__ float4 lerp4(float4 a, float4 b, float w) {
    return a + (b - a) * w;
}

// Selects the mip level from the footprint and blends the two levels linearly in the fractional LOD.
// For an anisotropic footprint the level only covers the minor axis, so, as the hardware does with
// maxAnisotropy > 1, average several such taps spread along the major axis. One tap would alias.
// Each fetch is at a whole level, so the maxAnisotropy of the texture object does not change it.
__device__ __forceinline__ float4 sampleLinearMip(hipTextureObject_t texture, int width, int height,
                                                  int numMipLevels, bool pointMips, float s, float t,
                                                  float2 ddx, float2 ddy, float maxAnisotropy) {
    const LinearMipFootprint footprint =
        selectLinearMipFootprint(width, height, numMipLevels, pointMips, ddx, ddy, maxAnisotropy);
    const float ml = footprint.mipLevel;
    const float level = floorf(ml);
    const int taps = footprint.taps;
    const float2 axis = footprint.axis;

    float4 result = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = 0; i < taps; ++i) {
        const float offset = (i + 0.5f) / taps - 0.5f;
        const float u = s + axis.x * offset, v = t + axis.y * offset;
        float4 tap = ::tex2DLod<float4>(texture, u, v, level);
        if (ml > level)
            tap = lerp4(tap, ::tex2DLod<float4>(texture, u, v, level + 1.0f), ml - level);
        result = result + tap;
    }
    return result * (1.0f / taps);
}

// The filter of tex2DCubic() on a texture object: the mix of the linear and the cubic filter that
// selectCubicFilter() (CubicFilter.h) selects.
__device__ __forceinline__ float4 sampleCubic(hipTextureObject_t texture, int texWidth, int texHeight,
                                              int numMipLevels, bool pointMips, float s, float t,
                                              float2 ddx, float2 ddy, unsigned int filterMode) {
    const CubicFilter filter =
        selectCubicFilter(texWidth, texHeight, numMipLevels, pointMips, filterMode, ddx, ddy);

    // The footprint is computed for 16:1 anisotropy, the OptiX Toolkit default. The hardware mip
    // blend is not linear, so blend and take the anisotropic taps in software (sampleLinearMip).
    float4 result = sampleLinearMip(texture, texWidth, texHeight, numMipLevels, pointMips, s, t, ddx, ddy,
                                    CUBIC_MAX_ANISOTROPY);
    if (filter.cubicBlend <= 0.0f)
        return result;

    int mipLevel = filter.level;
    float4 cubic = cubicFetch(texture, s, t, mipLevel, max(texWidth >> mipLevel, 1),
                              max(texHeight >> mipLevel, 1));
    result = lerp4(result, cubic, filter.cubicBlend);

    // Blend with the next level for bicubic
    if (!filter.blendNextLevel)
        return result;
    ++mipLevel;
    cubic = cubicFetch(texture, s, t, mipLevel, max(texWidth >> mipLevel, 1),
                       max(texHeight >> mipLevel, 1));
    return lerp4(cubic, result, (float)mipLevel - filter.mipLevel);
}
}  // namespace detail

/// Cubic filtered sample with explicit gradients, as in the OptiX Toolkit's tex2DCubic.
/// filterMode uses the OptiX Toolkit numbering: 2 is bicubic, 3 is smart bicubic (cubic when
/// magnified, bilinear when minified) and anything else is plain bilinear.
/// Sets result and returns true if the texture is resident. Otherwise it records a request.
/// An id that no texture has gives zero and true, with no request (the rule at "Main Texture
/// Sampling Functions"). The comparison of the id comes first: pagingMapOrRequest() gives the
/// same answer for such an id and for a texture that is not resident.
/// A context with textures and with no sampler table is not a context of the loader. This lookup
/// needs the sampler record, so it then returns defaultColor and false, and records no request.
__device__ inline bool tex2DCubic(const DeviceContext& ctx, unsigned int textureId, float s, float t,
                                  float2 ddx, float2 ddy, unsigned int filterMode, float4& result,
                                  float4 defaultColor = make_float4(1.0f, 0.0f, 1.0f, 0.0f)) {
    if (textureId >= ctx.maxTextures) {
        result = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return true;
    }
    bool resident = false;
    const auto* sampler =
        reinterpret_cast<const TextureSampler*>(pagingMapOrRequest(ctx, textureId, &resident));
    if (!resident || !sampler) {
        result = defaultColor;
        return false;
    }

    const hipTextureObject_t texture = (hipTextureObject_t)sampler->texture;
    result = detail::sampleCubic(texture, (int)sampler->width, (int)sampler->height,
                                 max((int)sampler->desc.numMipLevels, 1),
                                 sampler->desc.mipmapFilterMode == 0, s, t, ddx, ddy, filterMode);
    return true;
}

/// Cubic filtered sample. Sample is float, float2, or float4. See the float4 overload.
template <class Sample>
__device__ inline Sample tex2DCubic(const DeviceContext& ctx, unsigned int textureId, float x, float y,
                                    float2 ddx, float2 ddy, unsigned int filterMode, bool* isResident) {
    float4 value = detail::nonResidentColor();
    *isResident = tex2DCubic(ctx, textureId, x, y, ddx, ddy, filterMode, value, value);
    Sample rval;
    detail::convertType(value, rval);
    return rval;
}

/// Gradient sample that selects the mip level in software, as the OptiX Toolkit's footprint does,
/// and blends the two levels linearly in the fractional LOD. The hardware blend is
/// clamp(0.5 + 1.25 (f - 0.5), 0, 1), which has no mixing within 0.1 of a level.
/// maxAnisotropy is the anisotropy the footprint is computed for (1 is isotropic). An anisotropic
/// footprint is filtered with up to maxAnisotropy taps along its major axis, like the hardware.
/// An id that no texture has, and a context with no sampler table: as for tex2DCubic.
__device__ inline bool tex2DGradLinearMip(const DeviceContext& ctx, unsigned int textureId, float s, float t,
                                          float2 ddx, float2 ddy, float maxAnisotropy, float4& result,
                                          float4 defaultColor = make_float4(1.0f, 0.0f, 1.0f, 0.0f)) {
    if (textureId >= ctx.maxTextures) {
        result = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return true;
    }
    bool resident = false;
    const auto* sampler =
        reinterpret_cast<const TextureSampler*>(pagingMapOrRequest(ctx, textureId, &resident));
    if (!resident || !sampler) {
        result = defaultColor;
        return false;
    }

    const hipTextureObject_t texture = (hipTextureObject_t)sampler->texture;
    result = detail::sampleLinearMip(texture, (int)sampler->width, (int)sampler->height,
                                     max((int)sampler->desc.numMipLevels, 1),
                                     sampler->desc.mipmapFilterMode == 0, s, t, ddx, ddy, maxAnisotropy);
    return true;
}

} // namespace hip_demand
