#pragma once

/// @file CubicFilter.h
/// @brief What a cubic lookup filters: the weights of the cubic B-spline, the gradients it accepts, and the mix of
/// the cubic and the linear filter. Shared by tex2DCubic() of TextureSampling.h and of VmmTextureSampling.h, so that
/// a renderer gets the same filter from both loaders. Ported from textureCubic() of the OptiX Toolkit
/// (ShaderUtil/CubicFiltering.h), without the derivative outputs.

#include <hip/hip_runtime.h>

#include "ShaderUtil/TextureUtil.h"

namespace hip_demand {
namespace detail {

/// The filter modes of a cubic lookup. The numbers are those of the OptiX Toolkit.
constexpr unsigned int CUBIC_FILTER_BICUBIC       = 2;
constexpr unsigned int CUBIC_FILTER_SMART_BICUBIC = 3;

/// The anisotropy a cubic lookup selects its mip levels for, and filters its linear part with. The OptiX Toolkit default.
constexpr float CUBIC_MAX_ANISOTROPY = 16.0f;

/// Weights of the cubic B-spline for the four texels around a point that is x past the second of them.
__device__ __forceinline__ float4 cubicWeights( float x )
{
    float4 w;
    w.x = -x * x * x + 3.0f * x * x - 3.0f * x + 1.0f;
    w.y = 3.0f * x * x * x - 6.0f * x * x + 4.0f;
    w.z = -3.0f * x * x * x + 3.0f * x * x + 3.0f * x + 1.0f;
    w.w = x * x * x;
    return w * ( 1.0f / 6.0f );
}

// Keep the gradients usable: not zero, not shorter than a texel and not more anisotropic than 16:1.
__device__ __forceinline__ void fixGradients( float2& ddx, float2& ddy, int width, int height )
{
    const float invAniso2 = 1.0f / ( 16.0f * 16.0f );
    const float minVal    = 0.99f / fmaxf( (float)width, (float)height );

    float ddx2 = ddx.x * ddx.x + ddx.y * ddx.y;
    float ddy2 = ddy.x * ddy.x + ddy.y * ddy.y;
    if( ddx2 > minVal * minVal && ddy2 > minVal * minVal && ddx2 >= invAniso2 * ddy2 && ddy2 >= invAniso2 * ddx2 )
        return;

    if( ddx2 == 0.0f )
        ddx = make_float2( minVal, 0.0f );
    if( ddy2 == 0.0f )
        ddy = make_float2( 0.0f, minVal );

    ddx2 = ddx.x * ddx.x + ddx.y * ddx.y;
    if( ddx2 < minVal * minVal )
    {
        const float scale = minVal / sqrtf( ddx2 );
        ddx               = make_float2( ddx.x * scale, ddx.y * scale );
    }
    ddy2 = ddy.x * ddy.x + ddy.y * ddy.y;
    if( ddy2 < minVal * minVal )
    {
        const float scale = minVal / sqrtf( ddy2 );
        ddy               = make_float2( ddy.x * scale, ddy.y * scale );
    }

    ddx2 = ddx.x * ddx.x + ddx.y * ddx.y;
    ddy2 = ddy.x * ddy.x + ddy.y * ddy.y;
    if( ddx2 * invAniso2 > ddy2 )
    {
        const float scale = sqrtf( ddy2 / ( ddx2 * invAniso2 ) );
        ddx               = make_float2( ddx.x * scale, ddx.y * scale );
    }
    if( ddy2 * invAniso2 > ddx2 )
    {
        const float scale = sqrtf( ddx2 / ( ddy2 * invAniso2 ) );
        ddy               = make_float2( ddy.x * scale, ddy.y * scale );
    }
}

/// What a cubic lookup filters. Its result is
///     lerp( linear, cubic( level ), cubicBlend ),
/// where linear is the linear-mip lookup (selectLinearMipFootprint()) with the fixed gradients for
/// CUBIC_MAX_ANISOTROPY, and cubic( level ) is the cubic B-spline over the 4x4 texels of a mip level. When
/// blendNextLevel is set, that result is blended with the next level: lerp( cubic( level + 1 ), result, level + 1 - mipLevel ).
struct CubicFilter
{
    float cubicBlend;      // Weight of the cubic filter: 0 is the linear filter alone, 1 the cubic filter alone.
    float mipLevel;        // Level of the cubic filter. Fractional when it blends two levels.
    int   level;           // The level of the cubic filter, or the finer one of its two levels.
    bool  blendNextLevel;  // Only for bicubic, where cubicBlend is 1.
};

/// Selects the filter of a cubic lookup and fixes its gradients (fixGradients()), which the linear filter then uses.
/// Bicubic filters every lookup with the cubic filter, on the mip level of the footprint. Smart bicubic uses the cubic
/// filter where the texture is magnified, always on level 0, and fades to the linear filter between a footprint of
/// one texel and one of two. Another filter mode gives the linear filter.
__device__ __forceinline__ CubicFilter
selectCubicFilter( int width, int height, int numMipLevels, bool pointMips, unsigned int filterMode, float2& ddx, float2& ddy )
{
    const float p1 = ( ddx.x * width ) * ( ddx.x * width ) + ( ddx.y * height ) * ( ddx.y * height );
    const float p2 = ( ddy.x * width ) * ( ddy.x * width ) + ( ddy.y * height ) * ( ddy.y * height );
    const float maxGradientLengthInPixels = sqrtf( fmaxf( p1, p2 ) );

    fixGradients( ddx, ddy, width, height );

    CubicFilter  filter;
    const bool   bicubic = filterMode == CUBIC_FILTER_BICUBIC;
    filter.cubicBlend    = bicubic ? 1.0f : 0.0f;
    if( filterMode == CUBIC_FILTER_SMART_BICUBIC && maxGradientLengthInPixels < 2.0f )
        filter.cubicBlend = fminf( 2.0f - maxGradientLengthInPixels, 1.0f );

    // Only bicubic picks a mip level here; smart bicubic cubic-filters the base level.
    float ml       = 0.0f;
    int   mipLevel = 0;
    if( bicubic )
    {
        ml = getMipLevel( ddx, ddy, width, height, 1.0f / CUBIC_MAX_ANISOTROPY );
        if( pointMips )
            ml = fmaxf( 0.0f, ceilf( ml - 0.5f ) );
        ml       = fminf( ml, (float)( numMipLevels - 1 ) );
        mipLevel = max( (int)floorf( ml ), 0 );
    }
    filter.mipLevel       = ml;
    filter.level          = mipLevel;
    filter.blendNextLevel = bicubic && !pointMips && ml != (float)mipLevel && ml > 0.0f;
    return filter;
}

}  // namespace detail
}  // namespace hip_demand
