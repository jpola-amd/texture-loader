// SPDX-License-Identifier: MIT
// Tests for the VMM sampler (VmmTextureSampling.h): its results against a native HIP texture of the same content,
// the requests it records for missing resources, and UDIM grids.

#include "TestUtils.h"
#include "VmmLoaderTestUtils.h"
#include "VmmSamplerTestTypes.h"
#include <DemandLoading/Internal/HipCalls.h>
#include <array>
#include <bitset>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>

#if defined( _WIN32 )
#define NOMINMAX
#include <Windows.h>
#endif

namespace hip_demand::vmm::test {

namespace {

std::filesystem::path executableDirectory()
{
#if defined( _WIN32 )
    std::vector<wchar_t> path( 32768 );
    const DWORD          length = GetModuleFileNameW( nullptr, path.data(), static_cast<DWORD>( path.size() ) );
    return std::filesystem::path( path.data(), path.data() + length ).parent_path();
#else
    return std::filesystem::read_symlink( "/proc/self/exe" ).parent_path();
#endif
}

// A native mipmapped RGBA8 texture with the content of a 4-channel TestImage, sampled with normalized floats.
// With sRGB the hardware decodes the color channels of a texel before it filters.
class NativeTexture
{
  public:
    NativeTexture( TestImage& image, hipTextureAddressMode addressMode, bool sRGB = false )
        : NativeTexture( image, addressMode, addressMode, sRGB )
    {
    }

    NativeTexture( TestImage& image, hipTextureAddressMode addressModeX, hipTextureAddressMode addressModeY, bool sRGB = false )
    {
        const TextureInfo& info = image.getInfo();
        EXPECT_EQ( info.numChannels, 4u );
        const hipChannelFormatDesc channelDesc = hipCreateChannelDesc<uchar4>();
        EXPECT_EQ( hipMallocMipmappedArray( &array_, &channelDesc, make_hipExtent( info.width, info.height, 0 ), info.numMipLevels, 0 ), hipSuccess );
        for( uint32_t level = 0; level < info.numMipLevels; ++level )
        {
            const uint32_t       width  = std::max( info.width >> level, 1u );
            const uint32_t       height = std::max( info.height >> level, 1u );
            std::vector<uint8_t> texels( static_cast<size_t>( width ) * height * 4 );
            EXPECT_TRUE( image.readMipLevel( reinterpret_cast<char*>( texels.data() ), level, width, height, nullptr ) );
            hipArray_t levelArray = nullptr;
            EXPECT_EQ( hipGetMipmappedArrayLevel( &levelArray, array_, level ), hipSuccess );
            EXPECT_EQ( hipMemcpy2DToArray( levelArray, 0, 0, texels.data(), width * 4, width * 4, height, hipMemcpyHostToDevice ), hipSuccess );
        }

        hipResourceDesc resourceDesc{};
        resourceDesc.resType           = hipResourceTypeMipmappedArray;
        resourceDesc.res.mipmap.mipmap = array_;
        hipTextureDesc textureDesc{};
        textureDesc.addressMode[0]      = addressModeX;
        textureDesc.addressMode[1]      = addressModeY;
        textureDesc.filterMode          = hipFilterModeLinear;
        textureDesc.mipmapFilterMode    = hipFilterModeLinear;
        textureDesc.readMode            = hipReadModeNormalizedFloat;
        textureDesc.normalizedCoords    = 1;
        textureDesc.sRGB                = sRGB ? 1 : 0;
        textureDesc.minMipmapLevelClamp = 0.0f;
        textureDesc.maxMipmapLevelClamp = static_cast<float>( info.numMipLevels - 1 );
        EXPECT_EQ( hipCreateTextureObject( &texture_, &resourceDesc, &textureDesc, nullptr ), hipSuccess );
    }

    ~NativeTexture()
    {
        if( texture_ )
            hipDestroyTextureObject( texture_ );
        if( array_ )
            hipFreeMipmappedArray( array_ );
    }

    hipTextureObject_t get() const { return texture_; }

  private:
    hipMipmappedArray_t array_   = nullptr;
    hipTextureObject_t  texture_ = 0;
};

float maxChannelDifference( const float4& a, const float4& b )
{
    return std::max( std::max( std::fabs( a.x - b.x ), std::fabs( a.y - b.y ) ), std::max( std::fabs( a.z - b.z ), std::fabs( a.w - b.w ) ) );
}

// The linear value of an sRGB encoded one, in double precision: the curve of internal::srgbToLinear().
double srgbToLinear( double encoded )
{
    return encoded <= 0.04045 ? encoded / 12.92 : std::pow( ( encoded + 0.055 ) / 1.055, 2.4 );
}

// The values a sampler must return for a Noise TestImage, computed on the host from its texels. Texel coordinates
// are computed in float, as on the device, so that both take the same texels. The weights are exact.
// A channel that the image does not have is zero. With sRGB the first three channels of a texel are decoded to
// linear before the texel is weighted. The fourth channel is alpha and is not decoded.
class ReferenceSampler
{
  public:
    using Value = std::array<double, 4>;

    ReferenceSampler( const TestImage& image, hipTextureAddressMode addressModeX, hipTextureAddressMode addressModeY, bool sRGB = false )
        : width_( image.getInfo().width )
        , height_( image.getInfo().height )
        , numLevels_( image.getInfo().numMipLevels )
        , numChannels_( image.getInfo().numChannels )
        , sRGB_( sRGB )
        , addressModes_{ addressModeX, addressModeY }
    {
    }

    uint32_t levelWidth( uint32_t level ) const { return std::max( width_ >> level, 1u ); }
    uint32_t levelHeight( uint32_t level ) const { return std::max( height_ >> level, 1u ); }

    static Value mix( const Value& a, const Value& b, double t )
    {
        Value value;
        for( size_t c = 0; c < 4; ++c )
            value[c] = a[c] + ( b[c] - a[c] ) * t;
        return value;
    }

    static float4 toFloat4( const Value& value )
    {
        return make_float4( static_cast<float>( value[0] ), static_cast<float>( value[1] ), static_cast<float>( value[2] ),
                            static_cast<float>( value[3] ) );
    }

    // A texel after the address modes. A texel outside the level reads as zero in the border mode.
    Value texel( uint32_t level, int x, int y ) const
    {
        if( !applyAddressMode( x, static_cast<int>( levelWidth( level ) ), addressModes_[0] )
            || !applyAddressMode( y, static_cast<int>( levelHeight( level ) ), addressModes_[1] ) )
            return Value{};
        Value value{};
        for( uint32_t c = 0; c < numChannels_; ++c )
        {
            const double encoded = TestImage::noiseTexel( level, static_cast<uint32_t>( x ), static_cast<uint32_t>( y ), c ) / 255.0;
            value[c] = sRGB_ && c < 3 ? srgbToLinear( encoded ) : encoded;
        }
        return value;
    }

    Value point( uint32_t level, float u, float v ) const
    {
        return texel( level, static_cast<int>( std::floor( u * static_cast<float>( levelWidth( level ) ) ) ),
                      static_cast<int>( std::floor( v * static_cast<float>( levelHeight( level ) ) ) ) );
    }

    Value bilinear( uint32_t level, float u, float v ) const
    {
        const float fx = u * static_cast<float>( levelWidth( level ) ) - 0.5f;
        const float fy = v * static_cast<float>( levelHeight( level ) ) - 0.5f;
        const int   x0 = static_cast<int>( std::floor( fx ) );
        const int   y0 = static_cast<int>( std::floor( fy ) );
        const double wx = static_cast<double>( fx ) - x0;
        const double wy = static_cast<double>( fy ) - y0;
        return mix( mix( texel( level, x0, y0 ), texel( level, x0 + 1, y0 ), wx ),
                    mix( texel( level, x0, y0 + 1 ), texel( level, x0 + 1, y0 + 1 ), wx ), wy );
    }

    // tex2DLod(): the texel filter on one level, or on two levels blended linearly in the fraction of the lod.
    Value lod( float u, float v, float lod, hipTextureFilterMode filter, hipTextureFilterMode mipFilter = hipFilterModeLinear ) const
    {
        lod                    = std::clamp( lod, 0.0f, static_cast<float>( numLevels_ - 1 ) );
        const bool     pointMips = mipFilter == hipFilterModePoint;
        const uint32_t level     = static_cast<uint32_t>( std::floor( pointMips ? lod + 0.5f : lod ) );
        const float    t         = pointMips ? 0.0f : lod - static_cast<float>( level );
        const auto filterLevel = [&]( uint32_t l ) { return filter == hipFilterModePoint ? point( l, u, v ) : bilinear( l, u, v ); };
        if( t == 0.0f || level + 1 >= numLevels_ )
            return filterLevel( level );
        return mix( filterLevel( level ), filterLevel( level + 1 ), t );
    }

    // tex2DGrad() of a texture with normalized coordinates. The number of taps and the lod come from the gradients
    // as in the sampler (sampleTextureGrad() of VmmTextureSampling.h), in float as on the device: the taps are
    // along the long axis of the footprint, up to maxAnisotropy of them, and the result is their mean.
    Value grad( float u, float v, float2 ddx, float2 ddy, hipTextureFilterMode filter, hipTextureFilterMode mipFilter, uint32_t maxAnisotropy ) const
    {
        const float  width          = static_cast<float>( width_ );
        const float  height         = static_cast<float>( height_ );
        const float2 axisX          = make_float2( ddx.x * width, ddx.y * height );
        const float2 axisY          = make_float2( ddy.x * width, ddy.y * height );
        const float  lengthXSquared = axisX.x * axisX.x + axisX.y * axisX.y;
        const float  lengthYSquared = axisY.x * axisY.x + axisY.y * axisY.y;
        const bool   xIsMajor       = lengthXSquared >= lengthYSquared;
        const float  majorSquared   = xIsMajor ? lengthXSquared : lengthYSquared;
        const float  minorSquared   = xIsMajor ? lengthYSquared : lengthXSquared;
        const float2 majorStep      = xIsMajor ? ddx : ddy;

        uint32_t samples = 1;
        if( maxAnisotropy > 1 && majorSquared > 1.0f )
        {
            const float ratio = std::sqrt( majorSquared / std::max( minorSquared, 1e-20f ) );
            samples           = std::clamp( static_cast<uint32_t>( std::ceil( ratio ) ), 1u, maxAnisotropy );
        }
        const float samplesScale = 1.0f / static_cast<float>( samples );
        const float level        = 0.5f * std::log2( std::max( majorSquared * samplesScale * samplesScale, 1.0f ) );

        Value sum{};
        for( uint32_t i = 0; i < samples; ++i )
        {
            const float t   = ( static_cast<float>( i ) + 0.5f ) * samplesScale - 0.5f;
            const Value tap = lod( u + t * majorStep.x, v + t * majorStep.y, level, filter, mipFilter );
            for( size_t c = 0; c < 4; ++c )
                sum[c] += tap[c];
        }
        for( size_t c = 0; c < 4; ++c )
            sum[c] *= static_cast<double>( samplesScale );
        return sum;
    }

    // The mip level that tex2DGrad() reads first for these gradients: the finest one of its lookup.
    uint32_t gradLevel( float2 ddx, float2 ddy, hipTextureFilterMode mipFilter, uint32_t maxAnisotropy ) const
    {
        const float lengthXSquared = ddx.x * ddx.x * static_cast<float>( width_ ) * static_cast<float>( width_ )
                                     + ddx.y * ddx.y * static_cast<float>( height_ ) * static_cast<float>( height_ );
        const float lengthYSquared = ddy.x * ddy.x * static_cast<float>( width_ ) * static_cast<float>( width_ )
                                     + ddy.y * ddy.y * static_cast<float>( height_ ) * static_cast<float>( height_ );
        const float majorSquared = std::max( lengthXSquared, lengthYSquared );
        const float minorSquared = std::min( lengthXSquared, lengthYSquared );
        uint32_t    samples      = 1;
        if( maxAnisotropy > 1 && majorSquared > 1.0f )
            samples = std::clamp( static_cast<uint32_t>( std::ceil( std::sqrt( majorSquared / std::max( minorSquared, 1e-20f ) ) ) ),
                                  1u, maxAnisotropy );
        const float scale = 1.0f / static_cast<float>( samples );
        const float level = std::clamp( 0.5f * std::log2( std::max( majorSquared * scale * scale, 1.0f ) ), 0.0f,
                                        static_cast<float>( numLevels_ - 1 ) );
        return static_cast<uint32_t>( std::floor( mipFilter == hipFilterModePoint ? level + 0.5f : level ) );
    }

    // The cubic B-spline over the 4x4 texels of a level.
    Value cubicLevel( uint32_t level, float u, float v ) const
    {
        const float fx = u * static_cast<float>( levelWidth( level ) ) - 0.5f;
        const float fy = v * static_cast<float>( levelHeight( level ) ) - 0.5f;
        const int   i  = static_cast<int>( std::floor( fx ) );
        const int   j  = static_cast<int>( std::floor( fy ) );
        const std::array<double, 4> wx = splineWeights( static_cast<double>( fx ) - i );
        const std::array<double, 4> wy = splineWeights( static_cast<double>( fy ) - j );
        Value value{};
        for( int row = 0; row < 4; ++row )
        {
            for( int col = 0; col < 4; ++col )
            {
                const Value t = texel( level, i - 1 + col, j - 1 + row );
                for( size_t c = 0; c < 4; ++c )
                    value[c] += wx[col] * wy[row] * t[c];
            }
        }
        return value;
    }

    // tex2DCubic() of a texture with the linear texel filter, for a footprint that is `texels` texels of the finest
    // level long on both axes. The gradients of such a footprint are made 0.99 texels long when they are shorter,
    // and its mip level is the logarithm of its length.
    Value cubic( float u, float v, float texels, uint32_t filterMode, hipTextureFilterMode mipFilter = hipFilterModeLinear ) const
    {
        const bool  pointMips      = mipFilter == hipFilterModePoint;
        const float lastLevel      = static_cast<float>( numLevels_ - 1 );
        const float footprintLevel = std::log2( std::max( texels, 0.99f ) );
        if( filterMode == 2 )
        {
            // Bicubic: the cubic filter on the level of the footprint, or on two levels blended.
            float ml = pointMips ? std::max( 0.0f, std::ceil( footprintLevel - 0.5f ) ) : footprintLevel;
            ml       = std::min( ml, lastLevel );
            const uint32_t level = static_cast<uint32_t>( std::max( std::floor( ml ), 0.0f ) );
            Value          value = cubicLevel( level, u, v );
            if( !pointMips && ml > 0.0f && ml != static_cast<float>( level ) )
                value = mix( cubicLevel( level + 1, u, v ), value, static_cast<double>( level + 1 ) - ml );
            return value;
        }

        // Smart bicubic: the cubic filter on level 0 up to a footprint of one texel, the linear lookup from two
        // texels, and a blend between. Another filter mode: the linear lookup.
        const float linearLevel = std::clamp( pointMips ? std::ceil( footprintLevel - 0.5f ) : footprintLevel, 0.0f, lastLevel );
        const Value linear      = lod( u, v, linearLevel, hipFilterModeLinear, mipFilter );
        const float blend       = filterMode == 3 && texels < 2.0f ? std::min( 2.0f - texels, 1.0f ) : 0.0f;
        return blend > 0.0f ? mix( linear, cubicLevel( 0, u, v ), blend ) : linear;
    }

  private:
    static std::array<double, 4> splineWeights( double x )
    {
        return { ( 1 - x ) * ( 1 - x ) * ( 1 - x ) / 6, ( 3 * x * x * x - 6 * x * x + 4 ) / 6,
                 ( -3 * x * x * x + 3 * x * x + 3 * x + 1 ) / 6, x * x * x / 6 };
    }

    // Returns false for a coordinate outside the level in the border mode.
    static bool applyAddressMode( int& coordinate, int extent, hipTextureAddressMode mode )
    {
        switch( mode )
        {
            case hipAddressModeWrap:
                coordinate = ( ( coordinate % extent ) + extent ) % extent;
                return true;
            case hipAddressModeMirror:
            {
                const int period = 2 * extent;
                coordinate       = ( ( coordinate % period ) + period ) % period;
                coordinate       = coordinate < extent ? coordinate : period - 1 - coordinate;
                return true;
            }
            case hipAddressModeBorder:
                return coordinate >= 0 && coordinate < extent;
            case hipAddressModeClamp:
            default:
                coordinate = std::clamp( coordinate, 0, extent - 1 );
                return true;
        }
    }

    uint32_t              width_;
    uint32_t              height_;
    uint32_t              numLevels_;
    uint32_t              numChannels_;
    bool                  sRGB_;
    hipTextureAddressMode addressModes_[2];
};

SamplePoint lodPoint( float x, float y, float lod, uint32_t textureSize )
{
    const float texels = std::exp2( lod ) / static_cast<float>( textureSize );
    SamplePoint point;
    point.x   = x;
    point.y   = y;
    point.lod = lod;
    point.ddx = { texels, 0.0f };
    point.ddy = { 0.0f, texels };
    return point;
}

// A point with a footprint that is `texels` texels of the finest level long on both axes, in a texture of any shape.
SamplePoint texelPoint( float x, float y, float texels, uint32_t width, uint32_t height )
{
    SamplePoint point;
    point.x   = x;
    point.y   = y;
    point.lod = std::log2( texels );
    point.ddx = { texels / static_cast<float>( width ), 0.0f };
    point.ddy = { 0.0f, texels / static_cast<float>( height ) };
    return point;
}

// Points at the given distances from each edge of the texture and from two of its corners, in texels of the finest
// level. A negative distance is outside the texture.
std::vector<SamplePoint> edgePoints( const std::vector<float>& distances, const std::vector<float>& lods, uint32_t textureSize )
{
    std::vector<SamplePoint> points;
    for( float lod : lods )
    {
        for( float distance : distances )
        {
            const float d = distance / static_cast<float>( textureSize );
            points.push_back( lodPoint( d, 0.37f, lod, textureSize ) );
            points.push_back( lodPoint( 1.0f - d, 0.61f, lod, textureSize ) );
            points.push_back( lodPoint( 0.29f, d, lod, textureSize ) );
            points.push_back( lodPoint( 0.83f, 1.0f - d, lod, textureSize ) );
            points.push_back( lodPoint( d, d, lod, textureSize ) );
            points.push_back( lodPoint( 1.0f - d, d * 0.5f, lod, textureSize ) );
        }
    }
    return points;
}

// A grid of points over [low, high)^2 and the given lods, with isotropic gradients of 2^lod texels.
std::vector<SamplePoint> gridPoints( uint32_t perAxis, float low, float high, const std::vector<float>& lods, uint32_t textureSize )
{
    std::vector<SamplePoint> points;
    for( float lod : lods )
    {
        const float texels = std::exp2( lod ) / static_cast<float>( textureSize );
        for( uint32_t j = 0; j < perAxis; ++j )
        {
            for( uint32_t i = 0; i < perAxis; ++i )
            {
                SamplePoint point;
                point.x   = low + ( high - low ) * ( static_cast<float>( i ) + 0.37f ) / static_cast<float>( perAxis );
                point.y   = low + ( high - low ) * ( static_cast<float>( j ) + 0.61f ) / static_cast<float>( perAxis );
                point.lod = lod;
                point.ddx = { texels, 0.0f };
                point.ddy = { 0.0f, texels };
                points.push_back( point );
            }
        }
    }
    return points;
}

class VmmSamplerTest : public VmmLoaderTest
{
  protected:
    void SetUp() override
    {
        VmmLoaderTest::SetUp();
        if( IsSkipped() )
            return;
        const std::filesystem::path path = executableDirectory() / "vmm_sampler_test_kernel.co";
        if( !std::filesystem::exists( path ) )
            GTEST_SKIP() << "Sampler test kernel not found: " << path;
        ASSERT_EQ( hipModuleLoad( &module_, path.string().c_str() ), hipSuccess );
        ASSERT_EQ( hipModuleGetFunction( &vmmLod_, module_, "sampleVmmLod" ), hipSuccess );
        ASSERT_EQ( hipModuleGetFunction( &vmmGrad_, module_, "sampleVmmGrad" ), hipSuccess );
        ASSERT_EQ( hipModuleGetFunction( &vmmUdim_, module_, "sampleVmmUdim" ), hipSuccess );
        ASSERT_EQ( hipModuleGetFunction( &nativeLod_, module_, "sampleNativeLod" ), hipSuccess );
        ASSERT_EQ( hipModuleGetFunction( &nativeGrad_, module_, "sampleNativeGrad" ), hipSuccess );
        ASSERT_EQ( hipModuleGetFunction( &vmmGradLinearMip_, module_, "sampleVmmGradLinearMip" ), hipSuccess );
        ASSERT_EQ( hipModuleGetFunction( &nativeGradLinearMip_, module_, "sampleNativeGradLinearMip" ), hipSuccess );
        ASSERT_EQ( hipModuleGetFunction( &vmmCubic_, module_, "sampleVmmCubic" ), hipSuccess );
        ASSERT_EQ( hipModuleGetFunction( &nativeCubic_, module_, "sampleNativeCubic" ), hipSuccess );
        ASSERT_EQ( hipModuleGetFunction( &vmmLodTyped_, module_, "sampleVmmLodTyped" ), hipSuccess );
        ASSERT_EQ( hipModuleGetFunction( &vmmGradLinearMipTyped_, module_, "sampleVmmGradLinearMipTyped" ), hipSuccess );
    }

    void TearDown() override
    {
        VmmLoaderTest::TearDown();
        if( module_ )
            hipModuleUnload( module_ );
    }

    // Device copies of the points and results for one launch.
    struct Launch
    {
        SamplePoint*  points  = nullptr;
        SampleResult* results = nullptr;
        uint32_t      count   = 0;

        ~Launch()
        {
            hipFree( points );
            hipFree( results );
        }
    };

    void upload( Launch& launch, const std::vector<SamplePoint>& points )
    {
        launch.count = static_cast<uint32_t>( points.size() );
        ASSERT_EQ( hipMalloc( reinterpret_cast<void**>( &launch.points ), points.size() * sizeof( SamplePoint ) ), hipSuccess );
        ASSERT_EQ( hipMalloc( reinterpret_cast<void**>( &launch.results ), points.size() * sizeof( SampleResult ) ), hipSuccess );
        ASSERT_EQ( hipMemcpy( launch.points, points.data(), points.size() * sizeof( SamplePoint ), hipMemcpyHostToDevice ), hipSuccess );
        ASSERT_EQ( hipMemset( launch.results, 0, points.size() * sizeof( SampleResult ) ), hipSuccess );
    }

    std::vector<SampleResult> download( const Launch& launch )
    {
        std::vector<SampleResult> results( launch.count );
        EXPECT_EQ( hipMemcpy( results.data(), launch.results, results.size() * sizeof( SampleResult ), hipMemcpyDeviceToHost ), hipSuccess );
        return results;
    }

    void launchKernel( hipFunction_t kernel, void** args, uint32_t count )
    {
        const uint32_t blockSize = 64;
        ASSERT_EQ( hipModuleLaunchKernel( kernel, ( count + blockSize - 1 ) / blockSize, 1, 1, blockSize, 1, 1, 0, stream_, args, nullptr ), hipSuccess );
    }

    // The UDIM kernel and the cubic kernel take one more argument than the others: the channel, or the filter mode.
    bool takesArgument( hipFunction_t kernel ) const { return kernel == vmmUdim_ || kernel == vmmCubic_; }

    // One launch of a VMM sampling kernel with the block of the last launchPrepare(), without a request pass. The
    // kernel takes a DeviceContextBlock as its first argument, and takes the typed context out of it.
    std::vector<SampleResult> sampleVmmOnce( hipFunction_t kernel, uint32_t textureId, const std::vector<SamplePoint>& points, uint32_t argument = 0 )
    {
        return sampleBlockOnce( block_, kernel, textureId, points, argument );
    }

    // sampleVmmOnce() with a block that the test gives: the block of a launchPrepare(), or an empty block. Each
    // result starts as 0xEE bytes, so a lookup that writes no result does not look like "zero".
    std::vector<SampleResult> sampleBlockOnce( const DeviceContextBlock&       block,
                                               hipFunction_t                   kernel,
                                               uint32_t                        textureId,
                                               const std::vector<SamplePoint>& points,
                                               uint32_t                        argument = 0 )
    {
        Launch launch;
        upload( launch, points );
        EXPECT_EQ( hipMemset( launch.results, 0xEE, points.size() * sizeof( SampleResult ) ), hipSuccess );
        DeviceContextBlock blockArgument = block;
        void*              plainArgs[] = { &blockArgument, &textureId, &launch.points, &launch.count, &launch.results };
        void*              argumentArgs[] = { &blockArgument, &textureId,    &argument,
                                              &launch.points, &launch.count, &launch.results };
        launchKernel( kernel, takesArgument( kernel ) ? argumentArgs : plainArgs, launch.count );
        EXPECT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        return download( launch );
    }

    // sampleVmmOnce() for a kernel that takes the typed context as its first argument: the host takes that context
    // out of the block of the last launchPrepare().
    std::vector<SampleResult> sampleTypedOnce( hipFunction_t kernel, uint32_t textureId, const std::vector<SamplePoint>& points )
    {
        Launch launch;
        upload( launch, points );
        DeviceContext context = vmm::deviceContext( block_ );
        void*         args[]  = { &context, &textureId, &launch.points, &launch.count, &launch.results };
        launchKernel( kernel, args, launch.count );
        EXPECT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        return download( launch );
    }

    // What a client does, pass after pass, until every point is resident or maxPasses: launchPrepare() fills the
    // block, the client compares it, the kernel takes the typed context out of it and samples, and processRequests()
    // gets the block back and loads what the sampler requested. Returns the results of the last pass and the number
    // of passes in passes.
    std::vector<SampleResult> sampleVmm( hipFunction_t kernel, uint32_t textureId, const std::vector<SamplePoint>& points, uint32_t& passes, uint32_t argument = 0, uint32_t maxPasses = 16 )
    {
        Launch launch;
        upload( launch, points );
        void* plainArgs[]    = { &block_, &textureId, &launch.points, &launch.count, &launch.results };
        void* argumentArgs[] = { &block_, &textureId, &argument, &launch.points, &launch.count, &launch.results };
        std::vector<SampleResult> results;
        for( passes = 1; passes <= maxPasses; ++passes )
        {
            loader_->launchPrepare( stream_, block_ );
            // No launch with a block that is not of this backend.
            if( !matches( block_, Backend::Vmm ) )
            {
                ADD_FAILURE() << "the block of launchPrepare() is not a block of the VMM backend";
                return {};
            }
            launchKernel( kernel, takesArgument( kernel ) ? argumentArgs : plainArgs, launch.count );
            loader_->processRequests( stream_, block_ ).wait();
            EXPECT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
            results = download( launch );
            if( std::all_of( results.begin(), results.end(), []( const SampleResult& r ) { return r.resident != 0; } ) )
                return results;
        }
        return results;
    }

    std::vector<SampleResult> sampleNative( hipFunction_t kernel, hipTextureObject_t texture, const std::vector<SamplePoint>& points )
    {
        Launch launch;
        upload( launch, points );
        void* args[] = { &texture, &launch.points, &launch.count, &launch.results };
        launchKernel( kernel, args, launch.count );
        EXPECT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        return download( launch );
    }

    // A linear mip blend with the hardware filter within each level: two lookups on whole levels, blended on the
    // host. A native texture object is no reference between two levels, because HIP makes it sharpen the blend. The
    // gradients of a point scale with its level, so the kernel can take the lod or the gradients.
    std::vector<SampleResult> sampleNativeLinearMip( hipFunction_t kernel, hipTextureObject_t texture, const std::vector<SamplePoint>& points, uint32_t numLevels )
    {
        const float              lastLevel = static_cast<float>( numLevels - 1 );
        std::vector<SamplePoint> lower     = points;
        std::vector<SamplePoint> upper     = points;
        std::vector<float>       weights( points.size() );
        const auto               moveTo = []( SamplePoint& point, float level ) {
            const float scale = std::exp2( level - point.lod );
            point.ddx         = { point.ddx.x * scale, point.ddx.y * scale };
            point.ddy         = { point.ddy.x * scale, point.ddy.y * scale };
            point.lod         = level;
        };
        for( size_t i = 0; i < points.size(); ++i )
        {
            const float lod   = std::clamp( points[i].lod, 0.0f, lastLevel );
            const float level = std::floor( lod );
            weights[i]        = lod - level;
            moveTo( lower[i], level );
            moveTo( upper[i], std::min( level + 1.0f, lastLevel ) );
        }

        std::vector<SampleResult>       results = sampleNative( kernel, texture, lower );
        const std::vector<SampleResult> next    = sampleNative( kernel, texture, upper );
        for( size_t i = 0; i < results.size(); ++i )
        {
            float4&       value = results[i].value;
            const float4& other = next[i].value;
            value.x += weights[i] * ( other.x - value.x );
            value.y += weights[i] * ( other.y - value.y );
            value.z += weights[i] * ( other.z - value.z );
            value.w += weights[i] * ( other.w - value.w );
        }
        return results;
    }

    // The cubic filter of the hardware-texture loader on a native texture with the content of the image.
    std::vector<SampleResult> sampleNativeCubic( hipTextureObject_t texture, const TestImage& image, uint32_t filterMode, const std::vector<SamplePoint>& points )
    {
        Launch launch;
        upload( launch, points );
        NativeCubicLookup lookup;
        lookup.width        = image.getInfo().width;
        lookup.height       = image.getInfo().height;
        lookup.numMipLevels = image.getInfo().numMipLevels;
        lookup.filterMode   = filterMode;
        void* args[]        = { &texture, &lookup, &launch.points, &launch.count, &launch.results };
        launchKernel( nativeCubic_, args, launch.count );
        EXPECT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        return download( launch );
    }

    // Compares the VMM results with the native ones, reporting the worst point, and returns the largest difference.
    float expectMatch( const std::vector<SamplePoint>& points, const std::vector<SampleResult>& vmm, const std::vector<SampleResult>& native, float tolerance )
    {
        EXPECT_EQ( vmm.size(), native.size() );
        float  worst      = 0.0f;
        size_t worstIndex = 0;
        for( size_t i = 0; i < vmm.size(); ++i )
        {
            EXPECT_EQ( vmm[i].resident, 1u ) << "point " << i;
            const float difference = maxChannelDifference( vmm[i].value, native[i].value );
            if( difference > worst )
            {
                worst      = difference;
                worstIndex = i;
            }
        }
        EXPECT_LE( worst, tolerance ) << "point " << worstIndex << " at (" << points[worstIndex].x << ", " << points[worstIndex].y
                                      << ") lod " << points[worstIndex].lod;
        return worst;
    }

    bool isReferenced( uint32_t resourceId )
    {
        uint32_t word = 0;
        EXPECT_EQ( hipMemcpy( &word, context_.referenceBits.ptr + resourceId / 32, sizeof( word ), hipMemcpyDeviceToHost ), hipSuccess );
        return ( word >> ( resourceId % 32 ) ) & 1u;
    }

    // The number of resources that the launches since the last launchPrepare() referenced: the bits of the
    // reference words of the block. A lookup records a request with such a bit.
    uint32_t numReferencedResources()
    {
        std::vector<uint32_t> words( context_.referenceBits.len );
        EXPECT_EQ( hipMemcpy( words.data(), context_.referenceBits.ptr, words.size() * sizeof( uint32_t ), hipMemcpyDeviceToHost ),
                   hipSuccess );
        uint32_t count = 0;
        for( uint32_t word : words )
            count += static_cast<uint32_t>( std::bitset<32>( word ).count() );
        return count;
    }

    // Each result is zero in each channel and says "resident". A value that is not a number is not zero.
    static testing::AssertionResult areZeroAndResident( const std::vector<SampleResult>& results )
    {
        if( results.empty() )
            return testing::AssertionFailure() << "no result";
        for( size_t i = 0; i < results.size(); ++i )
        {
            const float4 value = results[i].value;
            if( results[i].resident == 1u && value.x == 0.0f && value.y == 0.0f && value.z == 0.0f && value.w == 0.0f )
                continue;
            return testing::AssertionFailure() << "point " << i << ": resident " << results[i].resident << ", value "
                                               << value.x << " " << value.y << " " << value.z << " " << value.w;
        }
        return testing::AssertionSuccess();
    }

    // A public lookup of the sampler through its kernel. The argument is the filter mode of tex2DCubic() or the
    // channel of tex2DGradUdim().
    struct PublicLookup
    {
        const char*   name     = "";
        hipFunction_t kernel   = nullptr;
        uint32_t      argument = 0;
    };
    // Each public lookup, and tex2DCubic() with each filter.
    std::vector<PublicLookup> publicLookups() const;

    // Points inside a texture, at its edge and outside it, with footprints of 1, 8 and 64 texels of a texture of
    // 256 x 256 texels, and one footprint of 16 x 1 texels. The lod of tex2DLod() is 0, 2.5 or 5.
    static std::vector<SamplePoint> pointsOfEachFootprint()
    {
        const std::pair<float, float> positions[] = { { 0.5f, 0.5f }, { 0.01f, 0.99f }, { 1.75f, -0.25f } };
        std::vector<SamplePoint>      points;
        for( float texels : { 1.0f, 8.0f, 64.0f } )
        {
            for( const auto& [x, y] : positions )
            {
                SamplePoint point = pointAt( x, y, texels / 256.0f );
                point.lod         = 2.5f * static_cast<float>( points.size() % 3 );
                points.push_back( point );
            }
        }
        SamplePoint anisotropic = pointAt( 0.3f, 0.7f );
        anisotropic.ddx         = { 16.0f / 256.0f, 0.0f };
        points.push_back( anisotropic );
        return points;
    }

    void expectAnIdThatNoTextureHasIsZeroAndResident( const Options& options );

    // The number of pages of a texture, tiles and mip tail, that the last launch referenced.
    uint32_t numReferencedPages( const DeviceTextureInfo& info )
    {
        uint32_t count = 0;
        for( uint32_t level = info.cascadeLevel; level < info.mipTailFirstLevel(); ++level )
        {
            const DeviceMipLevel mip = info.getMipLevel( level );
            for( uint32_t page = 0; page < mip.pageCount(); ++page )
                count += isReferenced( pageResourceId( mip.startPage + page ) ) ? 1u : 0u;
        }
        if( info.mipTailFirstLevel() < info.mipCount() )
            count += isReferenced( pageResourceId( info.mipTailPage ) ) ? 1u : 0u;
        return count;
    }

    // Results that are resident with the value that valueAt( point ) returns as a ReferenceSampler::Value.
    template <class ValueAt>
    static std::vector<SampleResult> referenceResults( const std::vector<SamplePoint>& points, ValueAt&& valueAt )
    {
        std::vector<SampleResult> results( points.size() );
        for( size_t i = 0; i < points.size(); ++i )
        {
            results[i].value    = ReferenceSampler::toFloat4( valueAt( points[i] ) );
            results[i].resident = 1u;
        }
        return results;
    }

    std::shared_ptr<TestImage> uniformImage( uint8_t value ) { return std::make_shared<TestImage>( 256, 256, 1, true, value, 4 ); }

    // Makes the loader with the fault state of the fixture, for a test that makes a place of the loader fail. The
    // loader takes the state at its creation.
    void createLoaderWithFaults( const Options& options )
    {
        struct Reset
        {
            ~Reset() { internal::setHipFaultState( nullptr ); }
        } reset;
        internal::setHipFaultState( faults_ );
        createLoader( options );
    }

    // One launch of a client and its request pass: launchPrepare(), the kernel, processRequests(), and the wait
    // for its ticket. Returns the results of the launch.
    std::vector<SampleResult> launchWithPass( hipFunction_t kernel, uint32_t textureId, const std::vector<SamplePoint>& points )
    {
        loader_->launchPrepare( stream_, block_ );
        const std::vector<SampleResult> results = sampleVmmOnce( kernel, textureId, points );
        loader_->processRequests( stream_, block_ ).wait();
        EXPECT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        return results;
    }

    static bool allResident( const std::vector<SampleResult>& results )
    {
        return !results.empty()
               && std::all_of( results.begin(), results.end(), []( const SampleResult& r ) { return r.resident != 0; } );
    }

    // Points on a grid inside the texture, each with a footprint of this number of texels of the finest level
    // along x and along y, in a texture of 1024 x 1024 texels.
    static std::vector<SamplePoint> footprintPoints( uint32_t perAxis, float texelsX, float texelsY )
    {
        std::vector<SamplePoint> points = gridPoints( perAxis, 0.0f, 1.0f, { 0.0f }, 1024 );
        for( SamplePoint& point : points )
        {
            point.ddx = { texelsX / 1024.0f, 0.0f };
            point.ddy = { 0.0f, texelsY / 1024.0f };
        }
        return points;
    }

    std::shared_ptr<internal::HipFaultState> faults_ = std::make_shared<internal::HipFaultState>();

    static SamplePoint pointAt( float x, float y, float texels = 1.0f / 256.0f )
    {
        SamplePoint point;
        point.x   = x;
        point.y   = y;
        point.ddx = { texels, 0.0f };
        point.ddy = { 0.0f, texels };
        return point;
    }

    hipModule_t   module_     = nullptr;
    hipFunction_t vmmLod_     = nullptr;
    hipFunction_t vmmGrad_    = nullptr;
    hipFunction_t vmmUdim_    = nullptr;
    hipFunction_t nativeLod_  = nullptr;
    hipFunction_t nativeGrad_ = nullptr;
    hipFunction_t vmmGradLinearMip_    = nullptr;
    hipFunction_t nativeGradLinearMip_ = nullptr;
    hipFunction_t vmmCubic_            = nullptr;
    hipFunction_t nativeCubic_         = nullptr;
    // The kernels that take a DeviceContextBlock.
    hipFunction_t vmmLodTyped_           = nullptr;
    hipFunction_t vmmGradLinearMipTyped_ = nullptr;
};

// Hardware filtering weights have 8 fractional bits; a level blend compounds two of them.
constexpr float filterTolerance = 2.5f / 255.0f;

// The hardware-texture loader takes its cubic filter as four bilinear fetches, whose weights have 8 bits. The
// largest difference measured on gfx1201 is 0.002.
constexpr float cubicHardwareTolerance = 1.0f / 128.0f;

constexpr uint32_t bicubic      = 2;
constexpr uint32_t smartBicubic = 3;

// Footprints of a cubic lookup as the logarithm of their length in texels: magnified, one texel, between one texel
// and two, where smart bicubic fades to the linear filter, two texels, and levels and blends of levels up to the end
// of the chain and past it.
const std::vector<float> cubicLods{ -2.0f, 0.0f, 0.585f, 0.926f, 1.0f, 1.585f, 2.0f, 2.29f, 2.7f, 5.25f, 9.0f, 12.0f };

// The VMM sampler filters in float: against a host reference only rounding is left.
constexpr float referenceTolerance = 1.0e-4f;

// The sampler decodes an sRGB channel by a table that holds the curve rounded to float.
constexpr float srgbTableTolerance = 1.0e-6f;

// The hardware decodes an sRGB texel within 1/512 of the curve (MipRoundingUploadTest of TextureUploadTests.cpp),
// and then filters with its weights of 8 bits.
constexpr float srgbHardwareTolerance = filterTolerance + 1.0f / 512.0f;

// Distances from an edge, in texels of the finest level, that put the taps of a filter inside, across and outside the
// edge on several levels. None of them is on a texel boundary of a level.
const std::vector<float> edgeDistances{ -21.3f, -5.7f, -2.2f, -1.3f, -0.8f, -0.3f, 0.3f, 0.8f, 1.3f, 5.7f };

std::vector<VmmSamplerTest::PublicLookup> VmmSamplerTest::publicLookups() const
{
    return { { "tex2DLod", vmmLod_, 0 },
             { "tex2DGrad", vmmGrad_, 0 },
             { "tex2DGradLinearMip", vmmGradLinearMip_, 0 },
             { "tex2DCubic, bicubic", vmmCubic_, bicubic },
             { "tex2DCubic, smart bicubic", vmmCubic_, smartBicubic },
             { "tex2DCubic, another filter mode", vmmCubic_, 1 },
             { "tex2DGradUdim", vmmUdim_, 0 } };
}

// The rule of the sampler for an id that no texture has: each public lookup returns zero, says "resident" and
// records no request, so that nothing waits for such an id.
// A renderer depends on the rule when it has no loader. Its block is then empty: a block of zeros has no texture.
// So each id is an id that no texture has, and the lookup reads no pointer of the block.
// The ids: one above the last texture, 0xFFFFFFFF and some between, and each of them through an empty block.
void VmmSamplerTest::expectAnIdThatNoTextureHasIsZeroAndResident( const Options& options )
{
    createLoader( options );
    // Two textures: the ids 0 and 1 have a texture, and 2 is one above the last texture.
    const uint32_t first = loader_->createTexture( uniformImage( 255 ), TextureDescriptor{} );
    const uint32_t last  = loader_->createTexture( uniformImage( 200 ), TextureDescriptor{} );
    ASSERT_EQ( first, 0u );
    ASSERT_EQ( last, 1u );
    const std::vector<SamplePoint> points = pointsOfEachFootprint();

    // The block of the launch has the two textures. launchPrepare() cleared the reference bits, and no pass runs
    // between the lookups: a bit that one lookup sets stays until the count below.
    loader_->launchPrepare( stream_, block_ );
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    ASSERT_TRUE( matches( block_, Backend::Vmm ) );
    ASSERT_EQ( context_.textureInfos.len, 2u );
    ASSERT_EQ( numReferencedResources(), 0u );
    const DeviceContextBlock emptyBlock{};
    ASSERT_FALSE( matches( emptyBlock, Backend::Vmm ) );
    ASSERT_EQ( vmm::deviceContext( emptyBlock ).textureInfos.len, 0u );
    ASSERT_EQ( vmm::deviceContext( emptyBlock ).referenceBits.ptr, nullptr );

    for( const PublicLookup& lookup : publicLookups() )
    {
        SCOPED_TRACE( lookup.name );
        for( uint32_t id : { last + 1, last + 2, static_cast<uint32_t>( options.maxTextures ), 0x7FFFFFFFu, 0xFFFFFFFEu, 0xFFFFFFFFu } )
        {
            SCOPED_TRACE( testing::Message() << "id " << id );
            EXPECT_TRUE( areZeroAndResident( sampleBlockOnce( block_, lookup.kernel, id, points, lookup.argument ) ) )
                << "through the block of the loader";
            EXPECT_TRUE( areZeroAndResident( sampleBlockOnce( emptyBlock, lookup.kernel, id, points, lookup.argument ) ) )
                << "through an empty block";
        }
        // An empty block has no texture: there the ids of the two textures are ids that no texture has too.
        for( uint32_t id : { first, last } )
        {
            SCOPED_TRACE( testing::Message() << "id " << id << " through an empty block" );
            EXPECT_TRUE( areZeroAndResident( sampleBlockOnce( emptyBlock, lookup.kernel, id, points, lookup.argument ) ) );
        }
    }
    EXPECT_EQ( numReferencedResources(), 0u ) << "a lookup with an id that no texture has recorded a request";
    Ticket ticket = loader_->processRequests( stream_, block_ );
    ticket.wait();
    EXPECT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_EQ( ticket.numTasksTotal(), 0 ) << "the pass of these launches has a request";

    // The control of the detectors: a lookup with the id of the last texture is not resident, and it records the
    // request for the metadata of that texture.
    for( const PublicLookup& lookup : publicLookups() )
    {
        SCOPED_TRACE( lookup.name );
        loader_->launchPrepare( stream_, block_ );
        ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        const std::vector<SampleResult> results = sampleBlockOnce( block_, lookup.kernel, last, points, lookup.argument );
        for( size_t i = 0; i < results.size(); ++i )
            EXPECT_EQ( results[i].resident, 0u ) << "point " << i;
        EXPECT_EQ( numReferencedResources(), 1u );
        EXPECT_TRUE( isReferenced( textureInfoResourceId( last ) ) );
    }
    ticket = loader_->processRequests( stream_, block_ );
    ticket.wait();
    EXPECT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_EQ( ticket.numTasksTotal(), 1 );
    EXPECT_EQ( loader_->getStatistics().numFailedRequests, 0u );
}

}  // namespace

TEST_F( VmmSamplerTest, Tex2DLodMatchesTheNativeTexture )
{
    createLoader( defaultOptions() );
    const auto image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    NativeTexture native( *image, hipAddressModeClamp );

    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeClamp;
    descriptor.addressMode[1] = hipAddressModeClamp;
    const uint32_t texture    = loader_->createTexture( image, descriptor );

    // Inside the texture, and outside it, where the clamp decides; lods on and between levels, in the tail, and past the chain.
    std::vector<SamplePoint>       points  = gridPoints( 24, 0.0f, 1.0f, { 0.0f, 0.5f, 1.0f, 1.75f, 3.0f, 3.4f, 6.5f, 9.0f, 10.0f, 12.0f }, 1024 );
    const std::vector<SamplePoint> outside = gridPoints( 6, -0.4f, 1.4f, { 0.0f, 2.3f }, 1024 );
    points.insert( points.end(), outside.begin(), outside.end() );

    uint32_t                        passes = 0;
    const std::vector<SampleResult> vmm    = sampleVmm( vmmLod_, texture, points, passes );
    EXPECT_LE( passes, 3u ) << "metadata, then the pages of every level";
    const std::vector<SampleResult> expected = sampleNativeLinearMip( nativeLod_, native.get(), points, 11 );
    expectMatch( points, vmm, expected, filterTolerance );
}

TEST_F( VmmSamplerTest, Tex2DGradMatchesTheNativeTexture )
{
    createLoader( defaultOptions() );
    const auto image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    NativeTexture native( *image, hipAddressModeClamp );

    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeClamp;
    descriptor.addressMode[1] = hipAddressModeClamp;
    const uint32_t texture    = loader_->createTexture( image, descriptor );

    // The lod comes from the gradients: 2^lod texels per pixel.
    const std::vector<SamplePoint> points = gridPoints( 24, 0.0f, 1.0f, { 0.0f, 0.5f, 1.3f, 2.0f, 4.6f, 7.0f }, 1024 );

    uint32_t                        passes = 0;
    const std::vector<SampleResult> vmm    = sampleVmm( vmmGrad_, texture, points, passes );
    EXPECT_LE( passes, 3u );
    const std::vector<SampleResult> expected = sampleNativeLinearMip( nativeGrad_, native.get(), points, 11 );
    expectMatch( points, vmm, expected, filterTolerance );
}

TEST_F( VmmSamplerTest, Tex2DGradLinearMipMatchesTheHardwareTextureLoader )
{
    createLoader( defaultOptions() );
    const auto image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    NativeTexture native( *image, hipAddressModeClamp );

    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeClamp;
    descriptor.addressMode[1] = hipAddressModeClamp;
    const uint32_t texture    = loader_->createTexture( image, descriptor );

    // Fractional levels, where both samplers blend two levels linearly, and whole ones.
    std::vector<SamplePoint> points = gridPoints( 24, 0.0f, 1.0f, { 0.0f, 0.5f, 1.3f, 1.75f, 2.0f, 4.6f, 7.0f, 10.0f }, 1024 );
    // Stretch every other footprint along x or y: 4 and 20 times, for 4 taps and for the limit of 16.
    for( size_t i = 0; i < points.size(); i += 2 )
    {
        const float stretch = ( i % 4 == 0 ) ? 4.0f : 20.0f;
        float2&     axis    = ( i % 8 < 4 ) ? points[i].ddx : points[i].ddy;
        axis.x *= stretch;
        axis.y *= stretch;
    }

    uint32_t                        passes = 0;
    const std::vector<SampleResult> vmm    = sampleVmm( vmmGradLinearMip_, texture, points, passes );
    EXPECT_LE( passes, 3u );
    const std::vector<SampleResult> expected = sampleNative( nativeGradLinearMip_, native.get(), points );
    expectMatch( points, vmm, expected, filterTolerance );
}

// An image with a part of the mip chain: 512 x 512 with 3 of its 10 levels. The texture has exactly the levels of the
// image: the loader builds no level. A lookup beyond the last level reads the last level. The hardware loader gives
// the same levels for such an image (TextureLevelsTest.ImageWithAPartOfTheChainGivesExactlyItsLevels).
TEST_F( VmmSamplerTest, ImageWithAPartOfTheChainGivesExactlyItsLevels )
{
    createLoader( defaultOptions() );
    const auto             image = std::make_shared<TestImage>( 512, 512, 3, TestImage::Pattern::Noise, 0, 4 );
    const ReferenceSampler reference( *image, hipAddressModeClamp, hipAddressModeClamp );

    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeClamp;
    descriptor.addressMode[1] = hipAddressModeClamp;
    const uint32_t texture    = loader_->createTexture( image, descriptor );

    // On each level of the image, between two of them, and beyond the last one: where the full chain of 512 x 512 has
    // its levels 3 to 9, and past that chain.
    const std::vector<SamplePoint> points = gridPoints( 16, 0.0f, 1.0f, { 0.0f, 0.5f, 1.0f, 1.6f, 2.0f, 2.5f, 3.0f, 5.25f, 9.0f, 12.0f }, 512 );
    uint32_t                        passes = 0;
    const std::vector<SampleResult> vmm    = sampleVmm( vmmLod_, texture, points, passes );
    EXPECT_LE( passes, 3u );
    const std::vector<SampleResult> expected =
        referenceResults( points, [&]( const SamplePoint& p ) { return reference.lod( p.x, p.y, p.lod, hipFilterModeLinear ); } );
    expectMatch( points, vmm, expected, referenceTolerance );

    // The record of the texture has the three levels of the image, with their sizes.
    const DeviceTextureInfo info = readTextureInfo( texture );
    EXPECT_EQ( info.mipCount(), 3u );
    for( uint32_t level = 0; level < 3; ++level )
    {
        EXPECT_EQ( info.getMipLevel( level ).width, 512u >> level ) << "level " << level;
        EXPECT_EQ( info.getMipLevel( level ).height, 512u >> level ) << "level " << level;
    }

    // tex2DGradLinearMip(), the lookup of Arnold, takes the number of levels from the record: on the levels of the
    // image, and beyond the last one.
    const std::vector<SamplePoint>  wholeLevels = gridPoints( 16, 0.0f, 1.0f, { 0.0f, 1.0f, 2.0f, 3.0f, 5.25f, 9.0f }, 512 );
    const std::vector<SampleResult> linearMip   = sampleVmm( vmmGradLinearMip_, texture, wholeLevels, passes );
    const std::vector<SampleResult> expectedLinearMip =
        referenceResults( wholeLevels, [&]( const SamplePoint& p ) { return reference.lod( p.x, p.y, p.lod, hipFilterModeLinear ); } );
    expectMatch( wholeLevels, linearMip, expectedLinearMip, referenceTolerance );

    // The image fails the read of a level that it does not have. No read failed: the loader asked for no such level.
    EXPECT_GT( loader_->getStatistics().numTilesRead, 0u );
    EXPECT_EQ( loader_->getStatistics().numFailedReads, 0u );
}

// The two ways of a client to give the context of a launch to its kernel. The kernel takes the block, and takes the
// typed context out of it on the device: each other test of this file does that. Or the host takes the typed context
// out of the block, and the kernel takes that type. Each lookup gives the same texels in both ways.
TEST_F( VmmSamplerTest, LookupsThroughTheBlockMatchTheTypedContext )
{
    createLoader( defaultOptions() );
    const auto             image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    const ReferenceSampler reference( *image, hipAddressModeClamp, hipAddressModeClamp );

    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeClamp;
    descriptor.addressMode[1] = hipAddressModeClamp;
    const uint32_t texture    = loader_->createTexture( image, descriptor );

    // Inside the texture, and outside it, where the clamp decides: lods on and between levels, in the tail, and past
    // the chain.
    std::vector<SamplePoint>       points  = gridPoints( 16, 0.0f, 1.0f, { 0.0f, 0.5f, 1.75f, 3.4f, 6.5f, 10.0f, 12.0f }, 1024 );
    const std::vector<SamplePoint> outside = gridPoints( 6, -0.4f, 1.4f, { 0.0f, 2.3f }, 1024 );
    points.insert( points.end(), outside.begin(), outside.end() );

    const std::pair<hipFunction_t, hipFunction_t> kernels[] = { { vmmLod_, vmmLodTyped_ }, { vmmGradLinearMip_, vmmGradLinearMipTyped_ } };
    for( const auto& [blockKernel, typedKernel] : kernels )
    {
        SCOPED_TRACE( blockKernel == vmmLod_ ? "tex2DLod" : "tex2DGradLinearMip" );

        // The loader gets each request of these launches through the block. The first kernel loads the metadata and
        // then the pages of each level.
        uint32_t                        passes       = 0;
        const std::vector<SampleResult> blockResults = sampleVmm( blockKernel, texture, points, passes );
        ASSERT_EQ( blockResults.size(), points.size() );
        EXPECT_LE( passes, 3u );

        // The same lookups with the typed context that the host takes out of the block of the next launchPrepare().
        // The loader is in the same state.
        loader_->launchPrepare( stream_, block_ );
        ASSERT_TRUE( matches( block_, Backend::Vmm ) );
        const std::vector<SampleResult> typedResults = sampleTypedOnce( typedKernel, texture, points );
        ASSERT_EQ( typedResults.size(), points.size() );
        for( size_t i = 0; i < points.size(); ++i )
        {
            EXPECT_EQ( blockResults[i].resident, 1u ) << "point " << i;
            EXPECT_EQ( typedResults[i].resident, 1u ) << "point " << i;
            // The same bits, not only the same value within a tolerance.
            EXPECT_EQ( std::memcmp( &blockResults[i].value, &typedResults[i].value, sizeof( float4 ) ), 0 )
                << "point " << i << " at (" << points[i].x << ", " << points[i].y << ") lod " << points[i].lod;
        }

        // The texels are those of the image: the block gives the kernel the context of this loader.
        if( blockKernel == vmmLod_ )
        {
            const std::vector<SampleResult> expected =
                referenceResults( points, [&]( const SamplePoint& p ) { return reference.lod( p.x, p.y, p.lod, hipFilterModeLinear ); } );
            expectMatch( points, blockResults, expected, referenceTolerance );
        }
    }
    EXPECT_GT( loader_->getStatistics().numTilesRead, 0u );
}

TEST_F( VmmSamplerTest, WrapAddressModeMatchesTheNativeTexture )
{
    createLoader( defaultOptions() );
    const auto image = std::make_shared<TestImage>( 512, 512, 10, TestImage::Pattern::Noise, 0, 4 );
    NativeTexture native( *image, hipAddressModeWrap );
    const uint32_t texture = loader_->createTexture( image, TextureDescriptor{} );  // Wraps by default.

    const std::vector<SamplePoint> points = gridPoints( 16, -1.3f, 2.3f, { 0.0f, 1.5f, 5.0f }, 512 );
    uint32_t                        passes = 0;
    const std::vector<SampleResult> vmm    = sampleVmm( vmmLod_, texture, points, passes );
    const std::vector<SampleResult> expected = sampleNative( nativeLod_, native.get(), points );
    expectMatch( points, vmm, expected, filterTolerance );
}

TEST_F( VmmSamplerTest, BorderAddressModeReadsZeroOutsideTheTexture )
{
    createLoader( defaultOptions() );
    // 512x512 rgba8: levels 0 to 2 are tiles of 128x128, levels 3 to 9 are the mip tail.
    for( hipTextureFilterMode filter : { hipFilterModePoint, hipFilterModeLinear } )
    {
        SCOPED_TRACE( filter == hipFilterModePoint ? "point filter" : "linear filter" );
        const auto image = std::make_shared<TestImage>( 512, 512, 10, TestImage::Pattern::Noise, 0, 4 );
        const ReferenceSampler reference( *image, hipAddressModeBorder, hipAddressModeBorder );

        TextureDescriptor descriptor{};
        descriptor.addressMode[0] = hipAddressModeBorder;
        descriptor.addressMode[1] = hipAddressModeBorder;
        descriptor.filterMode     = filter;
        const uint32_t texture    = loader_->createTexture( image, descriptor );

        // On a level and between two, in the tiles, in the mip tail and across the two.
        const std::vector<float>       lods{ 0.0f, 0.5f, 1.0f, 1.6f, 2.3f, 5.25f };
        std::vector<SamplePoint>       points = gridPoints( 16, -0.3f, 1.3f, lods, 512 );
        const std::vector<SamplePoint> edges  = edgePoints( edgeDistances, lods, 512 );
        points.insert( points.end(), edges.begin(), edges.end() );

        uint32_t                        passes = 0;
        const std::vector<SampleResult> vmm    = sampleVmm( vmmLod_, texture, points, passes );
        EXPECT_LE( passes, 3u );
        const std::vector<SampleResult> expected =
            referenceResults( points, [&]( const SamplePoint& p ) { return reference.lod( p.x, p.y, p.lod, filter ); } );
        expectMatch( points, vmm, expected, referenceTolerance );
    }
}

TEST_F( VmmSamplerTest, BorderAddressModeIsPerAxis )
{
    createLoader( defaultOptions() );
    const std::pair<hipTextureAddressMode, hipTextureAddressMode> modes[] = {
        { hipAddressModeBorder, hipAddressModeWrap }, { hipAddressModeMirror, hipAddressModeBorder }, { hipAddressModeClamp, hipAddressModeBorder } };
    for( const auto& mode : modes )
    {
        SCOPED_TRACE( ::testing::Message() << "address modes " << mode.first << ", " << mode.second );
        const auto image = std::make_shared<TestImage>( 512, 512, 10, TestImage::Pattern::Noise, 0, 4 );
        const ReferenceSampler reference( *image, mode.first, mode.second );

        TextureDescriptor descriptor{};
        descriptor.addressMode[0] = mode.first;
        descriptor.addressMode[1] = mode.second;
        const uint32_t texture    = loader_->createTexture( image, descriptor );

        const std::vector<float>       lods{ 0.0f, 1.6f, 4.0f };
        std::vector<SamplePoint>       points = gridPoints( 16, -1.3f, 2.3f, lods, 512 );
        const std::vector<SamplePoint> edges  = edgePoints( edgeDistances, lods, 512 );
        points.insert( points.end(), edges.begin(), edges.end() );

        uint32_t                        passes = 0;
        const std::vector<SampleResult> vmm    = sampleVmm( vmmLod_, texture, points, passes );
        const std::vector<SampleResult> expected =
            referenceResults( points, [&]( const SamplePoint& p ) { return reference.lod( p.x, p.y, p.lod, hipFilterModeLinear ); } );
        expectMatch( points, vmm, expected, referenceTolerance );
    }
}

// The native texture is the reference of the tests that compare with the hardware sampler at a border, so its border
// mode is checked first. On whole levels only: the hardware does not blend two levels linearly.
TEST_F( VmmSamplerTest, NativeBorderTextureReadsZeroOutsideTheTexture )
{
    const auto image = std::make_shared<TestImage>( 512, 512, 10, TestImage::Pattern::Noise, 0, 4 );
    NativeTexture          native( *image, hipAddressModeBorder );
    const ReferenceSampler reference( *image, hipAddressModeBorder, hipAddressModeBorder );

    const std::vector<float>       lods{ 0.0f, 2.0f, 5.0f };
    std::vector<SamplePoint>       points = gridPoints( 16, -0.3f, 1.3f, lods, 512 );
    const std::vector<SamplePoint> edges  = edgePoints( edgeDistances, lods, 512 );
    points.insert( points.end(), edges.begin(), edges.end() );

    const std::vector<SampleResult> hardware = sampleNative( nativeLod_, native.get(), points );
    const std::vector<SampleResult> expected =
        referenceResults( points, [&]( const SamplePoint& p ) { return reference.lod( p.x, p.y, p.lod, hipFilterModeLinear ); } );
    expectMatch( points, hardware, expected, filterTolerance );
}

TEST_F( VmmSamplerTest, Tex2DGradLinearMipAtABorderMatchesTheHardwareTextureLoader )
{
    createLoader( defaultOptions() );
    const auto image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    NativeTexture native( *image, hipAddressModeBorder );

    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeBorder;
    descriptor.addressMode[1] = hipAddressModeBorder;
    const uint32_t texture    = loader_->createTexture( image, descriptor );

    // Every other footprint is stretched, so that its taps lie along a line that crosses the edge.
    std::vector<SamplePoint> points = edgePoints( edgeDistances, { 0.0f, 0.5f, 1.3f, 2.0f, 4.6f }, 1024 );
    for( size_t i = 0; i < points.size(); i += 2 )
    {
        const float stretch = ( i % 4 == 0 ) ? 4.0f : 20.0f;
        float2&     axis    = ( i % 8 < 4 ) ? points[i].ddx : points[i].ddy;
        axis.x *= stretch;
        axis.y *= stretch;
    }

    uint32_t                        passes = 0;
    const std::vector<SampleResult> vmm    = sampleVmm( vmmGradLinearMip_, texture, points, passes );
    EXPECT_LE( passes, 3u );
    const std::vector<SampleResult> expected = sampleNative( nativeGradLinearMip_, native.get(), points );
    expectMatch( points, vmm, expected, filterTolerance );
}

TEST_F( VmmSamplerTest, LookupOutsideABorderTextureNeedsNoTile )
{
    createLoader( defaultOptions() );
    const auto image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeBorder;
    descriptor.addressMode[1] = hipAddressModeBorder;
    const uint32_t          texture = loader_->createTexture( image, descriptor );
    const DeviceTextureInfo info    = loadTextureInfo( texture );

    // Every tap is outside the texture on each level that these lookups read: in the tiles, in the tail and across.
    std::vector<SamplePoint> outside;
    for( float lod : { 0.0f, 0.5f, 3.4f, 6.0f } )
    {
        outside.push_back( lodPoint( -0.25f, 0.5f, lod, 1024 ) );
        outside.push_back( lodPoint( 1.25f, 0.5f, lod, 1024 ) );
        outside.push_back( lodPoint( 0.5f, -0.25f, lod, 1024 ) );
        outside.push_back( lodPoint( 0.5f, 1.25f, lod, 1024 ) );
        outside.push_back( lodPoint( -0.5f, 1.5f, lod, 1024 ) );
    }
    for( hipFunction_t kernel : { vmmLod_, vmmGrad_, vmmGradLinearMip_ } )
    {
        loader_->launchPrepare( stream_, block_ );
        const std::vector<SampleResult> results = sampleVmmOnce( kernel, texture, outside );
        for( size_t i = 0; i < results.size(); ++i )
        {
            EXPECT_EQ( results[i].resident, 1u ) << "point " << i;
            EXPECT_EQ( maxChannelDifference( results[i].value, make_float4( 0.0f, 0.0f, 0.0f, 0.0f ) ), 0.0f ) << "point " << i;
        }
        EXPECT_EQ( numReferencedPages( info ), 0u );
    }

    // Through the request passes they are resident at once, and the loader reads nothing for them.
    uint32_t passes = 0;
    sampleVmm( vmmLod_, texture, outside, passes );
    EXPECT_EQ( passes, 1u );
    EXPECT_EQ( image->getNumTilesRead(), 0u );
    EXPECT_TRUE( image->mipTailReads().empty() );
    EXPECT_EQ( loader_->getStatistics().numTilesRead, 0u );

    // One column of taps inside: the lookup waits for the tile of that column, and for no other.
    const std::vector<SamplePoint> across{ lodPoint( -0.25f / 1024.0f, 0.3f, 0.0f, 1024 ) };
    loader_->launchPrepare( stream_, block_ );
    const std::vector<SampleResult> results = sampleVmmOnce( vmmLod_, texture, across );
    EXPECT_EQ( results[0].resident, 0u );
    EXPECT_TRUE( isReferenced( pageResourceId( tilePageId( info, 0, 0, 2 ) ) ) );
    EXPECT_EQ( numReferencedPages( info ), 1u );
}

TEST_F( VmmSamplerTest, LookupOutsideABorderTextureNeedsNoCascade )
{
    Options options            = defaultOptions();
    options.vmm.enableCascades = true;
    createLoader( options );
    const auto image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeBorder;
    descriptor.addressMode[1] = hipAddressModeBorder;
    const uint32_t          texture = loader_->createTexture( image, descriptor );
    const DeviceTextureInfo info    = loadTextureInfo( texture );
    ASSERT_EQ( info.cascadeLevel, 4u ) << "the texture starts with its mip tail only";

    // Level 0 has no pages yet. A lookup outside the texture is zero on every level, so it does not ask for them.
    const std::vector<SamplePoint> outside{ lodPoint( -0.25f, 0.5f, 0.0f, 1024 ), lodPoint( 0.5f, 1.25f, 1.5f, 1024 ) };
    loader_->launchPrepare( stream_, block_ );
    std::vector<SampleResult> results = sampleVmmOnce( vmmLod_, texture, outside );
    for( size_t i = 0; i < results.size(); ++i )
    {
        EXPECT_EQ( results[i].resident, 1u ) << "point " << i;
        EXPECT_EQ( maxChannelDifference( results[i].value, make_float4( 0.0f, 0.0f, 0.0f, 0.0f ) ), 0.0f ) << "point " << i;
    }
    for( uint32_t level = 0; level < MAX_TILED_MIP_LEVELS; ++level )
        EXPECT_FALSE( isReferenced( cascadeResourceId( texture, level ) ) ) << "level " << level;

    // A lookup inside does.
    loader_->launchPrepare( stream_, block_ );
    results = sampleVmmOnce( vmmLod_, texture, { lodPoint( 0.5f, 0.5f, 0.0f, 1024 ) } );
    EXPECT_EQ( results[0].resident, 0u );
    EXPECT_TRUE( isReferenced( cascadeResourceId( texture, 0 ) ) );
}

TEST_F( VmmSamplerTest, Tex2DCubicMatchesTheBSplineReference )
{
    createLoader( defaultOptions() );
    // 512x512 rgba8: levels 0 to 2 are tiles of 128x128, levels 3 to 9 are the mip tail.
    const auto image = std::make_shared<TestImage>( 512, 512, 10, TestImage::Pattern::Noise, 0, 4 );
    const ReferenceSampler reference( *image, hipAddressModeClamp, hipAddressModeClamp );

    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeClamp;
    descriptor.addressMode[1] = hipAddressModeClamp;
    const uint32_t texture    = loader_->createTexture( image, descriptor );

    const std::vector<SamplePoint> points = gridPoints( 12, -0.2f, 1.2f, cubicLods, 512 );
    for( uint32_t filterMode : { bicubic, smartBicubic } )
    {
        SCOPED_TRACE( filterMode == bicubic ? "bicubic" : "smart bicubic" );
        uint32_t                        passes = 0;
        const std::vector<SampleResult> vmm    = sampleVmm( vmmCubic_, texture, points, passes, filterMode );
        EXPECT_LE( passes, 3u ) << "metadata, then the pages of the linear and of the cubic part on every level";
        const std::vector<SampleResult> expected = referenceResults(
            points, [&]( const SamplePoint& p ) { return reference.cubic( p.x, p.y, p.ddx.x * 512.0f, filterMode ); } );
        expectMatch( points, vmm, expected, referenceTolerance );
    }

    // A texture id past the loader's textures is reported resident, as zero, so that nothing waits for it.
    const std::vector<SampleResult> invalid = sampleVmmOnce( vmmCubic_, texture + 1, { points[0] }, bicubic );
    EXPECT_EQ( invalid[0].resident, 1u );
    EXPECT_EQ( maxChannelDifference( invalid[0].value, make_float4( 0.0f, 0.0f, 0.0f, 0.0f ) ), 0.0f );
}

TEST_F( VmmSamplerTest, Tex2DCubicWithPointMipFilterMatchesTheReference )
{
    createLoader( defaultOptions() );
    const auto image = std::make_shared<TestImage>( 512, 512, 10, TestImage::Pattern::Noise, 0, 4 );
    const ReferenceSampler reference( *image, hipAddressModeClamp, hipAddressModeClamp );

    TextureDescriptor descriptor{};
    descriptor.addressMode[0]   = hipAddressModeClamp;
    descriptor.addressMode[1]   = hipAddressModeClamp;
    descriptor.mipmapFilterMode = hipFilterModePoint;
    const uint32_t texture      = loader_->createTexture( image, descriptor );

    // Footprints of 0.25, 1.3, 1.6, 1.9, 3, 5 and 40 texels. A point mip filter takes the nearest level, so none of
    // them is at the middle between two levels.
    const std::vector<SamplePoint> points = gridPoints( 12, -0.2f, 1.2f, { -2.0f, 0.378f, 0.678f, 0.926f, 1.585f, 2.32f, 5.32f }, 512 );
    for( uint32_t filterMode : { bicubic, smartBicubic } )
    {
        SCOPED_TRACE( filterMode == bicubic ? "bicubic" : "smart bicubic" );
        uint32_t                        passes = 0;
        const std::vector<SampleResult> vmm    = sampleVmm( vmmCubic_, texture, points, passes, filterMode );
        EXPECT_LE( passes, 3u );
        const std::vector<SampleResult> expected = referenceResults( points, [&]( const SamplePoint& p ) {
            return reference.cubic( p.x, p.y, p.ddx.x * 512.0f, filterMode, hipFilterModePoint );
        } );
        expectMatch( points, vmm, expected, referenceTolerance );
    }
}

TEST_F( VmmSamplerTest, Tex2DCubicHonoursTheAddressModes )
{
    createLoader( defaultOptions() );
    const std::pair<hipTextureAddressMode, hipTextureAddressMode> modes[] = { { hipAddressModeWrap, hipAddressModeWrap },
                                                                              { hipAddressModeMirror, hipAddressModeMirror },
                                                                              { hipAddressModeBorder, hipAddressModeBorder },
                                                                              { hipAddressModeBorder, hipAddressModeWrap },
                                                                              { hipAddressModeClamp, hipAddressModeMirror } };
    for( const auto& mode : modes )
    {
        const auto image = std::make_shared<TestImage>( 512, 512, 10, TestImage::Pattern::Noise, 0, 4 );
        const ReferenceSampler reference( *image, mode.first, mode.second );

        TextureDescriptor descriptor{};
        descriptor.addressMode[0] = mode.first;
        descriptor.addressMode[1] = mode.second;
        const uint32_t texture    = loader_->createTexture( image, descriptor );

        // Across every edge and far outside: in the tiles, across a tile edge, and in the mip tail.
        const std::vector<float>       lods{ -1.0f, 0.585f, 1.585f, 4.3f };
        std::vector<SamplePoint>       points = gridPoints( 10, -1.3f, 2.3f, lods, 512 );
        const std::vector<SamplePoint> edges  = edgePoints( edgeDistances, lods, 512 );
        points.insert( points.end(), edges.begin(), edges.end() );

        for( uint32_t filterMode : { bicubic, smartBicubic } )
        {
            SCOPED_TRACE( ::testing::Message() << "address modes " << mode.first << ", " << mode.second << ", filter mode " << filterMode );
            uint32_t                        passes = 0;
            const std::vector<SampleResult> vmm    = sampleVmm( vmmCubic_, texture, points, passes, filterMode );
            const std::vector<SampleResult> expected = referenceResults(
                points, [&]( const SamplePoint& p ) { return reference.cubic( p.x, p.y, p.ddx.x * 512.0f, filterMode ); } );
            expectMatch( points, vmm, expected, referenceTolerance );
        }
    }
}

// A level whose last tile is one or two texels wide: 513 texels are four tiles of 128 and one texel, 258 are two tiles
// and two texels. Across that edge a cubic footprint that wraps or mirrors has texels in three tiles on an axis.
TEST_F( VmmSamplerTest, Tex2DCubicReadsEveryTileAcrossANarrowLastTile )
{
    createLoader( defaultOptions() );
    constexpr uint32_t width = 513, height = 258;
    for( hipTextureAddressMode mode : { hipAddressModeWrap, hipAddressModeMirror } )
    {
        SCOPED_TRACE( mode == hipAddressModeWrap ? "wrap" : "mirror" );
        const auto image = std::make_shared<TestImage>( width, height, 10, TestImage::Pattern::Noise, 0, 4 );
        const ReferenceSampler reference( *image, mode, mode );
        TextureDescriptor descriptor{};
        descriptor.addressMode[0] = mode;
        descriptor.addressMode[1] = mode;
        const uint32_t          texture = loader_->createTexture( image, descriptor );
        const DeviceTextureInfo info    = loadTextureInfo( texture );
        ASSERT_EQ( info.getMipLevel( 0 ).tilesX, 5u );
        ASSERT_EQ( info.getMipLevel( 0 ).tilesY, 3u );

        // The columns 511, 512, 0 and 1 of level 0 in the wrap mode: the tiles 3, 4 and 0. The rows are in one tile.
        if( mode == hipAddressModeWrap )
        {
            const std::vector<SamplePoint> across{ texelPoint( 512.7f / width, 76.3f / height, 0.5f, width, height ) };
            loader_->launchPrepare( stream_, block_ );
            const std::vector<SampleResult> results = sampleVmmOnce( vmmCubic_, texture, across, bicubic );
            EXPECT_EQ( results[0].resident, 0u );
            // Stop here when a tile is not asked for: the lookups below would read it.
            ASSERT_EQ( numReferencedPages( info ), 3u );
            for( uint32_t tileX : { 3u, 4u, 0u } )
                EXPECT_TRUE( isReferenced( pageResourceId( tilePageId( info, 0, tileX, 0 ) ) ) ) << "tile " << tileX;
        }

        // Footprints of 1, 2 and 3 texels: on level 0, on level 1 (256x129, a last tile of one row), and between
        // levels 1 and 2.
        std::vector<SamplePoint> points;
        for( float texels : { 1.0f, 2.0f, 3.0f } )
        {
            for( float distance : edgeDistances )
            {
                const float dx = distance / width, dy = distance / height;
                points.push_back( texelPoint( dx, 0.37f, texels, width, height ) );
                points.push_back( texelPoint( 1.0f - dx, 0.61f, texels, width, height ) );
                points.push_back( texelPoint( 0.29f, dy, texels, width, height ) );
                points.push_back( texelPoint( 0.83f, 1.0f - dy, texels, width, height ) );
                points.push_back( texelPoint( 1.0f - dx, 1.0f - dy, texels, width, height ) );
                points.push_back( texelPoint( 2.0f + dx, -1.0f - dy, texels, width, height ) );
            }
        }
        uint32_t                        passes = 0;
        const std::vector<SampleResult> vmm    = sampleVmm( vmmCubic_, texture, points, passes, bicubic );
        EXPECT_LE( passes, 2u ) << "every tile of a footprint is requested in one pass";
        const std::vector<SampleResult> expected = referenceResults(
            points, [&]( const SamplePoint& p ) { return reference.cubic( p.x, p.y, p.ddx.x * width, bicubic ); } );
        expectMatch( points, vmm, expected, referenceTolerance );
    }
}

TEST_F( VmmSamplerTest, Tex2DCubicMatchesTheHardwareTextureLoader )
{
    createLoader( defaultOptions() );
    for( hipTextureAddressMode mode : { hipAddressModeClamp, hipAddressModeBorder, hipAddressModeWrap } )
    {
        const auto image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
        NativeTexture native( *image, mode );

        TextureDescriptor descriptor{};
        descriptor.addressMode[0] = mode;
        descriptor.addressMode[1] = mode;
        const uint32_t texture    = loader_->createTexture( image, descriptor );

        std::vector<SamplePoint>       points = gridPoints( 16, -0.2f, 1.2f, { -2.0f, 0.0f, 0.585f, 0.926f, 1.3f, 2.0f, 4.6f, 7.0f }, 1024 );
        const std::vector<SamplePoint> edges  = edgePoints( edgeDistances, { 0.0f, 0.585f, 1.3f }, 1024 );
        points.insert( points.end(), edges.begin(), edges.end() );
        // Stretch every other footprint along x or y: 4 times, and 20 times, which is past the limit of 16:1 that the
        // cubic lookup gives its gradients.
        for( size_t i = 0; i < points.size(); i += 2 )
        {
            const float stretch = ( i % 4 == 0 ) ? 4.0f : 20.0f;
            float2&     axis    = ( i % 8 < 4 ) ? points[i].ddx : points[i].ddy;
            axis.x *= stretch;
            axis.y *= stretch;
        }

        for( uint32_t filterMode : { bicubic, smartBicubic } )
        {
            SCOPED_TRACE( ::testing::Message() << "address mode " << mode << ", filter mode " << filterMode );
            uint32_t                        passes = 0;
            const std::vector<SampleResult> vmm    = sampleVmm( vmmCubic_, texture, points, passes, filterMode );
            EXPECT_LE( passes, 3u );
            const std::vector<SampleResult> expected = sampleNativeCubic( native.get(), *image, filterMode, points );
            expectMatch( points, vmm, expected, cubicHardwareTolerance );
        }
    }
}

TEST_F( VmmSamplerTest, Tex2DCubicWithAnotherFilterModeIsTheLinearLookup )
{
    createLoader( defaultOptions() );
    const auto     image   = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    const uint32_t texture = loader_->createTexture( image, TextureDescriptor{} );

    // Gradients that the cubic lookup leaves as they are: a texel or longer, and 4:1 at most.
    std::vector<SamplePoint> points = gridPoints( 16, -0.5f, 1.5f, { 0.0f, 0.5f, 1.3f, 2.0f, 4.6f, 7.0f }, 1024 );
    for( size_t i = 0; i < points.size(); i += 2 )
    {
        float2& axis = ( i % 4 == 0 ) ? points[i].ddx : points[i].ddy;
        axis.x *= 4.0f;
        axis.y *= 4.0f;
    }

    uint32_t                        passes = 0;
    const std::vector<SampleResult> linear = sampleVmm( vmmGradLinearMip_, texture, points, passes );
    for( uint32_t filterMode : { 0u, 1u } )
    {
        const std::vector<SampleResult> cubic = sampleVmm( vmmCubic_, texture, points, passes, filterMode );
        EXPECT_EQ( passes, 1u ) << "the same texels";
        expectMatch( points, cubic, linear, referenceTolerance );
    }
}

TEST_F( VmmSamplerTest, Tex2DCubicRequestsEveryTileInOnePass )
{
    createLoader( defaultOptions() );
    const auto image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeClamp;
    descriptor.addressMode[1] = hipAddressModeClamp;
    const uint32_t          texture = loader_->createTexture( image, descriptor );
    const DeviceTextureInfo info    = loadTextureInfo( texture );

    // The 4x4 texels around the corner between four tiles of level 0, which are 128x128 texels.
    const float corner = 128.0f / 1024.0f;

    // Bicubic where the texture is magnified: level 0 only.
    loader_->launchPrepare( stream_, block_ );
    std::vector<SampleResult> results = sampleVmmOnce( vmmCubic_, texture, { lodPoint( corner, corner, -1.0f, 1024 ) }, bicubic );
    EXPECT_EQ( results[0].resident, 0u );
    EXPECT_EQ( numReferencedPages( info ), 4u );
    for( uint32_t tile = 0; tile < 4; ++tile )
        EXPECT_TRUE( isReferenced( pageResourceId( tilePageId( info, 0, tile % 2, tile / 2 ) ) ) ) << "tile " << tile;

    // Bicubic with a footprint of 1.5 texels: the four tiles of level 0 and the one tile under the point on level 1.
    loader_->launchPrepare( stream_, block_ );
    results = sampleVmmOnce( vmmCubic_, texture, { lodPoint( corner, corner, 0.585f, 1024 ) }, bicubic );
    EXPECT_EQ( results[0].resident, 0u );
    EXPECT_EQ( numReferencedPages( info ), 5u );
    EXPECT_TRUE( isReferenced( pageResourceId( tilePageId( info, 1, 0, 0 ) ) ) );

    // Smart bicubic with that footprint: the linear part reads levels 0 and 1, the cubic part level 0.
    loader_->launchPrepare( stream_, block_ );
    results = sampleVmmOnce( vmmCubic_, texture, { lodPoint( corner, corner, 0.585f, 1024 ) }, smartBicubic );
    EXPECT_EQ( results[0].resident, 0u );
    EXPECT_EQ( numReferencedPages( info ), 5u );

    // Smart bicubic where the texture is magnified: the cubic part alone. The linear part has no weight, and the
    // tile of level 1 that it would read is not asked for.
    loader_->launchPrepare( stream_, block_ );
    results = sampleVmmOnce( vmmCubic_, texture, { lodPoint( corner, corner, -1.0f, 1024 ) }, smartBicubic );
    EXPECT_EQ( results[0].resident, 0u );
    EXPECT_EQ( numReferencedPages( info ), 4u );
    EXPECT_FALSE( isReferenced( pageResourceId( tilePageId( info, 1, 0, 0 ) ) ) );

    // One pass brings every tile in.
    uint32_t passes = 0;
    results         = sampleVmm( vmmCubic_, texture, { lodPoint( corner, corner, 0.585f, 1024 ) }, passes, smartBicubic );
    EXPECT_EQ( passes, 2u );
    EXPECT_EQ( results[0].resident, 1u );
    EXPECT_EQ( image->getNumTilesRead(), 5u );
}

TEST_F( VmmSamplerTest, Tex2DCubicExtendsACascadeTexture )
{
    Options options            = defaultOptions();
    options.vmm.enableCascades = true;
    createLoader( options );
    const auto image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    const ReferenceSampler reference( *image, hipAddressModeClamp, hipAddressModeClamp );
    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeClamp;
    descriptor.addressMode[1] = hipAddressModeClamp;
    const uint32_t texture    = loader_->createTexture( image, descriptor );

    // Seen from afar first: the tail serves, and the finer levels have no pages.
    const std::vector<SamplePoint> farPoints = gridPoints( 8, 0.0f, 1.0f, { 7.0f, 7.4f }, 1024 );
    uint32_t                       passes    = 0;
    std::vector<SampleResult>      vmm       = sampleVmm( vmmCubic_, texture, farPoints, passes, bicubic );
    expectMatch( farPoints, vmm, referenceResults( farPoints, [&]( const SamplePoint& p ) {
        return reference.cubic( p.x, p.y, p.ddx.x * 1024.0f, bicubic );
    } ), referenceTolerance );
    EXPECT_EQ( readTextureInfo( texture ).cascadeLevel, 4u );

    // Then close up, where the cubic part reads level 0: one more pass for the cascade, then the tiles.
    const std::vector<SamplePoint> nearPoints = gridPoints( 8, 0.0f, 1.0f, { -1.0f, 0.585f }, 1024 );
    vmm                                       = sampleVmm( vmmCubic_, texture, nearPoints, passes, smartBicubic );
    EXPECT_LE( passes, 3u );
    expectMatch( nearPoints, vmm, referenceResults( nearPoints, [&]( const SamplePoint& p ) {
        return reference.cubic( p.x, p.y, p.ddx.x * 1024.0f, smartBicubic );
    } ), referenceTolerance );
    EXPECT_EQ( readTextureInfo( texture ).cascadeLevel, 0u );
}

TEST_F( VmmSamplerTest, MissingResourcesAreRequestedUntilResident )
{
    createLoader( defaultOptions() );
    const auto     image   = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    const uint32_t texture = loader_->createTexture( image, TextureDescriptor{} );
    const std::vector<SamplePoint> points{ pointAt( 0.1f, 0.1f ) };

    // Before the metadata is loaded: not resident, the metadata requested, no page touched.
    loader_->launchPrepare( stream_, block_ );
    std::vector<SampleResult> results = sampleVmmOnce( vmmLod_, texture, points );
    EXPECT_EQ( results[0].resident, 0u );
    EXPECT_TRUE( isReferenced( textureInfoResourceId( texture ) ) );
    EXPECT_FALSE( isReferenced( pageResourceId( 0 ) ) );
    EXPECT_EQ( image->getNumTilesRead(), 0u );

    // With the metadata: the tile under the point is requested. 1024x1024 rgba8 has 128x128 tiles.
    const DeviceTextureInfo info = loadTextureInfo( texture );
    loader_->launchPrepare( stream_, block_ );
    results = sampleVmmOnce( vmmLod_, texture, points );
    EXPECT_EQ( results[0].resident, 0u );
    EXPECT_TRUE( isReferenced( pageResourceId( tilePageId( info, 0, 0, 0 ) ) ) );
    EXPECT_FALSE( isReferenced( pageResourceId( tilePageId( info, 0, 3, 3 ) ) ) );

    // The request passes bring it in.
    uint32_t passes = 0;
    results         = sampleVmm( vmmLod_, texture, points, passes );
    EXPECT_EQ( results[0].resident, 1u );
    EXPECT_LE( passes, 2u );
    EXPECT_TRUE( isResident( tilePageId( info, 0, 0, 0 ) ) );
    EXPECT_LE( image->getNumTilesRead(), 4u ) << "only the tiles under the point";

    // A texture id past the loader's textures is reported resident, as zero, so that nothing waits for it.
    results = sampleVmmOnce( vmmLod_, texture + 1, points );
    EXPECT_EQ( results[0].resident, 1u );
    EXPECT_EQ( maxChannelDifference( results[0].value, make_float4( 0.0f, 0.0f, 0.0f, 0.0f ) ), 0.0f );
}

TEST_F( VmmSamplerTest, PreloadedTextureIsSampledAtTheFirstLaunch )
{
    Options options             = defaultOptions();
    options.vmm.preloadTextures = true;
    createLoader( options );
    const auto image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    NativeTexture native( *image, hipAddressModeClamp );
    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeClamp;
    descriptor.addressMode[1] = hipAddressModeClamp;
    const uint32_t texture    = loader_->createTexture( image, descriptor );

    // Levels 4 to 10 of 1024x1024 rgba8 are the mip tail, which is there with the metadata.
    const std::vector<SamplePoint> farPoints = gridPoints( 8, 0.0f, 1.0f, { 4.0f, 7.0f, 10.0f }, 1024 );
    uint32_t                       passes    = 0;
    std::vector<SampleResult>      vmm       = sampleVmm( vmmLod_, texture, farPoints, passes );
    EXPECT_EQ( passes, 1u );
    expectMatch( farPoints, vmm, sampleNative( nativeLod_, native.get(), farPoints ), filterTolerance );
    EXPECT_EQ( image->getNumTilesRead(), 0u );

    // The first launch that reads finer levels asks for their tiles, without a pass for the metadata before it.
    const std::vector<SamplePoint> nearPoints = gridPoints( 8, 0.0f, 1.0f, { 0.0f, 2.0f }, 1024 );
    vmm                                       = sampleVmm( vmmLod_, texture, nearPoints, passes );
    EXPECT_EQ( passes, 2u );
    expectMatch( nearPoints, vmm, sampleNative( nativeLod_, native.get(), nearPoints ), filterTolerance );
}

TEST_F( VmmSamplerTest, CascadeTextureIsExtendedBySampling )
{
    Options options            = defaultOptions();
    options.vmm.enableCascades = true;
    createLoader( options );
    const auto image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    NativeTexture native( *image, hipAddressModeClamp );
    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeClamp;
    descriptor.addressMode[1] = hipAddressModeClamp;
    const uint32_t texture    = loader_->createTexture( image, descriptor );

    // Seen from afar first: the tail serves, and the finer levels have no pages.
    const std::vector<SamplePoint> farPoints = gridPoints( 8, 0.0f, 1.0f, { 7.0f }, 1024 );
    uint32_t                       passes = 0;
    std::vector<SampleResult>      vmm    = sampleVmm( vmmLod_, texture, farPoints, passes );
    expectMatch( farPoints, vmm, sampleNative( nativeLod_, native.get(), farPoints ), filterTolerance );
    const uint32_t cascadeLevel = readTextureInfo( texture ).cascadeLevel;
    EXPECT_EQ( cascadeLevel, 4u );

    // Then close up: one more pass for the cascade, then the tiles.
    const std::vector<SamplePoint> nearPoints = gridPoints( 8, 0.0f, 1.0f, { 0.0f, 1.5f }, 1024 );
    vmm                                 = sampleVmm( vmmLod_, texture, nearPoints, passes );
    EXPECT_LE( passes, 3u );
    expectMatch( nearPoints, vmm, sampleNative( nativeLod_, native.get(), nearPoints ), filterTolerance );
    EXPECT_EQ( readTextureInfo( texture ).cascadeLevel, 0u );
}

TEST_F( VmmSamplerTest, UdimCellsSampleTheirTextures )
{
    createLoader( defaultOptions() );
    // A 2x2 grid: white, black, grey and an empty cell.
    const std::vector<std::shared_ptr<ImageSource>> cells{ uniformImage( 255 ), uniformImage( 0 ), uniformImage( 128 ), nullptr };
    const uint32_t entry = impl_->createUdimTexture( cells, std::vector<TextureDescriptor>( 4 ), 2, 2 );

    // Grid coordinates: cell (u, v) spans [u, u + 1) x [v, v + 1); the entry wraps the grid by default.
    const std::vector<SamplePoint> points{ pointAt( 0.5f, 0.5f ), pointAt( 1.5f, 0.5f ), pointAt( 0.5f, 1.5f ),
                                           pointAt( 1.5f, 1.5f ), pointAt( 2.5f, 0.5f ), pointAt( -0.5f, 1.5f ) };
    const float expected[] = { 1.0f, 0.0f, 128.0f / 255.0f, 0.0f, 1.0f, 0.0f };

    uint32_t                        passes = 0;
    const std::vector<SampleResult> vmm    = sampleVmm( vmmUdim_, entry, points, passes );
    EXPECT_LE( passes, 4u ) << "the entry, the cells' metadata, then their pages";
    for( size_t i = 0; i < points.size(); ++i )
    {
        EXPECT_EQ( vmm[i].resident, 1u ) << "point " << i;
        EXPECT_NEAR( vmm[i].value.x, expected[i], 1.0f / 255.0f ) << "point " << i;
        EXPECT_NEAR( vmm[i].value.w, expected[i], 1.0f / 255.0f ) << "point " << i;
    }
    EXPECT_EQ( loader_->getStatistics().numTextures, 3u );
}

TEST_F( VmmSamplerTest, UdimChannelSelectsTheTextureOfTheCell )
{
    createLoader( defaultOptions() );
    // A 2x1 grid of 2 channels: id = entry + cell * 2 + channel.
    const std::vector<std::shared_ptr<ImageSource>> cells{ uniformImage( 255 ), uniformImage( 64 ), uniformImage( 0 ), uniformImage( 192 ) };
    const uint32_t entry = impl_->createUdimTexture( cells, std::vector<TextureDescriptor>( 4 ), 2, 1, 2 );

    const std::vector<SamplePoint> points{ pointAt( 0.5f, 0.5f ), pointAt( 1.5f, 0.5f ) };
    uint32_t                       passes = 0;
    std::vector<SampleResult>      vmm    = sampleVmm( vmmUdim_, entry, points, passes, 0 );
    EXPECT_NEAR( vmm[0].value.x, 1.0f, 1.0f / 255.0f );
    EXPECT_NEAR( vmm[1].value.x, 0.0f, 1.0f / 255.0f );
    vmm = sampleVmm( vmmUdim_, entry, points, passes, 1 );
    EXPECT_NEAR( vmm[0].value.x, 64.0f / 255.0f, 1.0f / 255.0f );
    EXPECT_NEAR( vmm[1].value.x, 192.0f / 255.0f, 1.0f / 255.0f );

    // A channel the grid does not have samples as zero, resident.
    vmm = sampleVmm( vmmUdim_, entry, points, passes, 2 );
    EXPECT_EQ( passes, 1u );
    EXPECT_EQ( vmm[0].resident, 1u );
    EXPECT_EQ( vmm[0].value.x, 0.0f );
}

TEST_F( VmmSamplerTest, UdimSamplerReadsAPlainTextureDirectly )
{
    createLoader( defaultOptions() );
    const uint32_t                 texture = loader_->createTexture( uniformImage( 200 ), TextureDescriptor{} );
    const std::vector<SamplePoint> points{ pointAt( 0.25f, 0.75f ) };
    uint32_t                       passes = 0;
    const std::vector<SampleResult> udim = sampleVmm( vmmUdim_, texture, points, passes, 3 );
    const std::vector<SampleResult> grad = sampleVmm( vmmGrad_, texture, points, passes );
    EXPECT_EQ( udim[0].resident, 1u );
    EXPECT_NEAR( udim[0].value.x, 200.0f / 255.0f, 1.0f / 255.0f );
    EXPECT_EQ( maxChannelDifference( udim[0].value, grad[0].value ), 0.0f );
}

// --- an id that no texture has ---

TEST_F( VmmSamplerTest, ALookupWithAnIdThatNoTextureHasIsZeroAndResident )
{
    expectAnIdThatNoTextureHasIsZeroAndResident( defaultOptions() );
}

// With the eviction on, a lookup of a resident resource records a reference too. A lookup with an id that no
// texture has still records nothing.
TEST_F( VmmSamplerTest, ALookupWithAnIdThatNoTextureHasRecordsNothingWithTheEvictionOn )
{
    Options options             = defaultOptions();
    options.enableEviction      = true;
    options.vmm.maxEvictedPages = 64;
    expectAnIdThatNoTextureHasIsZeroAndResident( options );
    EXPECT_TRUE( context_.requestIfResident );
}

// --- a texture that is loaded and empty ---

// An empty cell of a UDIM grid is a texture that is loaded and empty. A lookup with the id of the cell, through each
// public lookup that takes a texture and no grid, returns zero, says "resident" and records no request. Such a
// texture has no mip level and no page: the lookup must not select a level of it.
// tex2DGradUdim() takes the id as the entry of the grid: UdimCellsSampleTheirTextures has its empty cell.
TEST_F( VmmSamplerTest, ALookupOfAnEmptyTextureIsZeroAndResident )
{
    for( bool eviction : { false, true } )
    {
        SCOPED_TRACE( eviction ? "with the eviction" : "without the eviction" );
        Options options = defaultOptions();
        if( eviction )
        {
            options.enableEviction      = true;
            options.vmm.maxEvictedPages = 64;
        }
        createLoader( options );
        // A grid of 2 x 1 cells. The second cell is empty.
        const uint32_t entry =
            impl_->createUdimTexture( { uniformImage( 255 ), nullptr }, std::vector<TextureDescriptor>( 2 ), 2, 1 );
        const uint32_t                 empty  = entry + 1;
        const std::vector<SamplePoint> points = pointsOfEachFootprint();

        for( const PublicLookup& lookup : publicLookups() )
        {
            if( lookup.kernel == vmmUdim_ )
                continue;
            SCOPED_TRACE( lookup.name );
            // The launches of a client until each lookup is resident. The loop has a limit of 16 launches.
            uint32_t passes = 0;
            const std::vector<SampleResult> results = sampleVmm( lookup.kernel, empty, points, passes, lookup.argument );
            EXPECT_LE( passes, 2u ) << "the metadata of the cell, and then nothing";
            EXPECT_TRUE( areZeroAndResident( results ) );
        }
        const DeviceTextureInfo info = readTextureInfo( empty );
        ASSERT_TRUE( info.isLoaded() );
        ASSERT_TRUE( info.isEmpty() );
        EXPECT_EQ( info.mipCount(), 0u );

        // One launch of each lookup with the cell loaded: no lookup records a request, also not for the record of
        // the texture, which a lookup of a texture with texels references when the eviction is on.
        loader_->launchPrepare( stream_, block_ );
        ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        for( const PublicLookup& lookup : publicLookups() )
        {
            if( lookup.kernel == vmmUdim_ )
                continue;
            SCOPED_TRACE( lookup.name );
            EXPECT_TRUE( areZeroAndResident( sampleBlockOnce( block_, lookup.kernel, empty, points, lookup.argument ) ) );
        }
        EXPECT_EQ( numReferencedResources(), 0u ) << "a lookup of an empty texture recorded a request";
        Ticket ticket = loader_->processRequests( stream_, block_ );
        ticket.wait();
        EXPECT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        EXPECT_EQ( ticket.numTasksTotal(), 0 );
        EXPECT_EQ( loader_->getStatistics().residentTileBytes, 0u ) << "an empty texture has no page";
        // The end of this loader, before the loop makes the next one.
        loader_.reset();
    }
}

// A texture whose image does not open, through each public lookup, also through tex2DGradUdim(), which takes a
// texture outside a grid too. The loop of the test is that of a client: it launches until each lookup is resident,
// with a limit of 16 launches, and it ends at the second launch. Each lookup is zero and says "resident". The launch
// after it records no request. The statistics count one failed open, and the log has one line.
// The image has the value 0x55 in each texel: a lookup that read a texel is not zero.
TEST_F( VmmSamplerTest, ALookupOfATextureWhoseImageDoesNotOpenIsZeroAndResident )
{
    const std::vector<SamplePoint> points = pointsOfEachFootprint();
    for( FailingOpenImage::Failure failure : FailingOpenImage::eachFailure() )
    {
        SCOPED_TRACE( FailingOpenImage::nameOf( failure ) );
        for( const PublicLookup& lookup : publicLookups() )
        {
            SCOPED_TRACE( lookup.name );
            Options options = defaultOptions();
            // The eviction makes a lookup of a resident texture record a reference.
            options.enableEviction      = true;
            options.vmm.maxEvictedPages = 64;
            createLoader( options );
            const uint32_t valid   = loader_->createTexture( uniformImage( 255 ), TextureDescriptor{} );
            const auto     image   = std::make_shared<FailingOpenImage>( failure );
            const uint32_t texture = loader_->createTexture( image, TextureDescriptor{} );

            hip_demand::test::LoaderLogCapture log;
            uint32_t                           passes = 0;
            const std::vector<SampleResult> results = sampleVmm( lookup.kernel, texture, points, passes, lookup.argument );
            const std::string logged = log.stop();
            EXPECT_EQ( passes, 2u ) << "the first launch requests the texture, and the second one finds it resident";
            EXPECT_TRUE( areZeroAndResident( results ) );
            EXPECT_EQ( hip_demand::test::countLines( logged, "the image did not open" ), 1u ) << logged;

            // One more launch: it records no request, and its pass has none.
            loader_->launchPrepare( stream_, block_ );
            ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
            EXPECT_TRUE( areZeroAndResident( sampleBlockOnce( block_, lookup.kernel, texture, points, lookup.argument ) ) );
            // tex2DGradUdim() references the record of its entry, as for each texture: that is no request.
            if( lookup.kernel != vmmUdim_ )
                EXPECT_EQ( numReferencedResources(), 0u );
            Ticket ticket = loader_->processRequests( stream_, block_ );
            ticket.wait();
            EXPECT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
            EXPECT_EQ( ticket.numTasksTotal(), 0 );

            const Statistics stats = loader_->getStatistics();
            EXPECT_EQ( stats.numFailedOpens, 1u );
            EXPECT_EQ( stats.numFailedRequests, 0u );
            EXPECT_EQ( stats.numFailedReads, 0u );
            EXPECT_EQ( stats.residentTileBytes, 0u );
            EXPECT_EQ( image->numOpens(), 1u );
            EXPECT_EQ( image->getNumTilesRead(), 0u );
            EXPECT_FALSE( readTextureInfo( valid ).isLoaded() ) << "the other texture was not sampled";

            // The end of this loader, before the loop makes the next one.
            loader_.reset();
        }
    }
}

// The same with VmmOptions::preloadTextures: launchPrepare() opens the image. The texture is empty at the first
// launch: each lookup is zero and says "resident", and the loop of the client ends at its first launch.
TEST_F( VmmSamplerTest, ALookupOfAPreloadedTextureWhoseImageDoesNotOpenIsZeroAndResidentAtTheFirstLaunch )
{
    const std::vector<SamplePoint> points = pointsOfEachFootprint();
    for( FailingOpenImage::Failure failure : FailingOpenImage::eachFailure() )
    {
        SCOPED_TRACE( FailingOpenImage::nameOf( failure ) );
        Options options             = defaultOptions();
        options.vmm.preloadTextures = true;
        createLoader( options );
        const auto     image   = std::make_shared<FailingOpenImage>( failure );
        const uint32_t texture = loader_->createTexture( image, TextureDescriptor{} );

        hip_demand::test::LoaderLogCapture log;
        for( const PublicLookup& lookup : publicLookups() )
        {
            SCOPED_TRACE( lookup.name );
            uint32_t passes = 0;
            const std::vector<SampleResult> results = sampleVmm( lookup.kernel, texture, points, passes, lookup.argument );
            EXPECT_EQ( passes, 1u ) << "the texture is resident at the first launch";
            EXPECT_TRUE( areZeroAndResident( results ) );
            EXPECT_EQ( numReferencedResources(), 0u );
        }
        const std::string logged = log.stop();
        EXPECT_EQ( hip_demand::test::countLines( logged, "the image did not open" ), 1u ) << logged;
        const Statistics stats = loader_->getStatistics();
        EXPECT_EQ( stats.numFailedOpens, 1u );
        EXPECT_EQ( stats.numFailedRequests, 0u );
        EXPECT_EQ( stats.residentTileBytes, 0u );
        EXPECT_EQ( image->numOpens(), 1u );

        // The end of this loader, before the loop makes the next one.
        loader_.reset();
    }
}

// A cell of a UDIM grid whose image does not open is an empty cell: its record is loaded and empty, and it keeps the
// grid. tex2DGradUdim() returns zero and says "resident" in that cell, and the texels of the other cell beside it.
// The cell that does not open is the second cell, or the first one, which is the entry of the grid.
TEST_F( VmmSamplerTest, AUdimCellWhoseImageDoesNotOpenIsAnEmptyCell )
{
    for( uint32_t brokenCell : { 1u, 0u } )
    {
        SCOPED_TRACE( testing::Message() << "the cell " << brokenCell << " does not open" );
        createLoader( defaultOptions() );
        loader_->createTexture( uniformImage( 7 ), TextureDescriptor{} );  // Texture 0, so the grid does not start at 0.
        const auto image = std::make_shared<FailingOpenImage>( FailingOpenImage::Failure::Throws );
        std::vector<std::shared_ptr<ImageSource>> cells{ uniformImage( 255 ), uniformImage( 255 ) };
        cells[brokenCell]    = image;
        const uint32_t entry = impl_->createUdimTexture( cells, std::vector<TextureDescriptor>( 2 ), 2, 1 );
        ASSERT_EQ( entry, 1u );

        // Two points in each cell of the grid of 2 x 1 cells.
        const std::vector<SamplePoint> points{ pointAt( 0.25f, 0.5f ), pointAt( 0.75f, 0.25f ), pointAt( 1.25f, 0.5f ),
                                               pointAt( 1.75f, 0.75f ) };
        hip_demand::test::LoaderLogCapture log;
        uint32_t                           passes = 0;
        const std::vector<SampleResult>    vmm    = sampleVmm( vmmUdim_, entry, points, passes );
        const std::string                  logged = log.stop();
        EXPECT_LE( passes, 4u ) << "the entry, the records of the cells, then the pages of the cell that opens";
        for( size_t i = 0; i < points.size(); ++i )
        {
            const bool inBrokenCell = ( i / 2 ) == brokenCell;
            EXPECT_EQ( vmm[i].resident, 1u ) << "point " << i;
            if( inBrokenCell )
                EXPECT_EQ( maxChannelDifference( vmm[i].value, make_float4( 0.0f, 0.0f, 0.0f, 0.0f ) ), 0.0f )
                    << "point " << i;
            else
                EXPECT_NEAR( vmm[i].value.x, 1.0f, 1.0f / 255.0f ) << "point " << i;
        }

        const DeviceTextureInfo info = readTextureInfo( entry + brokenCell );
        EXPECT_TRUE( info.isLoaded() );
        EXPECT_TRUE( info.isEmpty() );
        EXPECT_TRUE( info.isUdim() ) << "the record of the cell keeps the grid";
        EXPECT_EQ( info.udimStartTexture, entry );
        EXPECT_EQ( info.udim(), 2u );
        EXPECT_EQ( info.mipCount(), 0u );
        EXPECT_FALSE( readTextureInfo( entry + 1 - brokenCell ).isEmpty() );

        EXPECT_EQ( hip_demand::test::countLines( logged, "the image did not open" ), 1u ) << logged;
        const Statistics stats = loader_->getStatistics();
        EXPECT_EQ( stats.numFailedOpens, 1u );
        EXPECT_EQ( stats.numFailedRequests, 0u );
        EXPECT_EQ( stats.numTextures, 3u ) << "a cell whose image did not open has an image: it is a texture";
        EXPECT_EQ( image->numOpens(), 1u );

        // The end of this loader, before the loop makes the next one.
        loader_.reset();
    }
}

// --- sRGB textures ---

TEST_F( VmmSamplerTest, SrgbTexelsAreDecodedToLinear )
{
    createLoader( defaultOptions() );
    // 256x256 rgba8: levels 0 and 1 are tiles of 128x128, levels 2 to 8 are the mip tail.
    const auto             image = std::make_shared<TestImage>( 256, 256, 9, TestImage::Pattern::Noise, 0, 4 );
    const ReferenceSampler reference( *image, hipAddressModeClamp, hipAddressModeClamp, true );

    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeClamp;
    descriptor.addressMode[1] = hipAddressModeClamp;
    descriptor.filterMode     = hipFilterModePoint;
    descriptor.sRGB           = true;
    const uint32_t texture    = loader_->createTexture( image, descriptor );

    // The center of every texel of level 0, which is tiles, and of level 3, which is in the mip tail.
    std::vector<SamplePoint> points;
    for( uint32_t level : { 0u, 3u } )
    {
        const uint32_t size = 256u >> level;
        for( uint32_t y = 0; y < size; ++y )
        {
            for( uint32_t x = 0; x < size; ++x )
                points.push_back( lodPoint( ( static_cast<float>( x ) + 0.5f ) / static_cast<float>( size ),
                                            ( static_cast<float>( y ) + 0.5f ) / static_cast<float>( size ),
                                            static_cast<float>( level ), 256 ) );
        }
    }

    // Level 0 has every 8-bit code in every channel, so the lookups read all of the curve, and all of alpha.
    for( uint32_t c = 0; c < 4; ++c )
    {
        std::bitset<256> codes;
        for( uint32_t y = 0; y < 256; ++y )
        {
            for( uint32_t x = 0; x < 256; ++x )
                codes.set( TestImage::noiseTexel( 0, x, y, c ) );
        }
        ASSERT_TRUE( codes.all() ) << "channel " << c;
    }

    uint32_t                        passes = 0;
    const std::vector<SampleResult> vmm    = sampleVmm( vmmLod_, texture, points, passes );
    EXPECT_LE( passes, 3u );
    const std::vector<SampleResult> expected = referenceResults( points, [&]( const SamplePoint& p ) {
        return reference.lod( p.x, p.y, p.lod, hipFilterModePoint );
    } );
    expectMatch( points, vmm, expected, srgbTableTolerance );
}

TEST_F( VmmSamplerTest, SrgbTexelsAreDecodedBeforeTheyAreFiltered )
{
    createLoader( defaultOptions() );
    // 512x512 rgba8: levels 0 to 2 are tiles of 128x128, levels 3 to 9 are the mip tail.
    const auto             image = std::make_shared<TestImage>( 512, 512, 10, TestImage::Pattern::Noise, 0, 4 );
    const ReferenceSampler reference( *image, hipAddressModeClamp, hipAddressModeClamp, true );
    const ReferenceSampler encoded( *image, hipAddressModeClamp, hipAddressModeClamp );

    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeClamp;
    descriptor.addressMode[1] = hipAddressModeClamp;
    descriptor.sRGB           = true;
    const uint32_t texture    = loader_->createTexture( image, descriptor );

    // Between texels, on a level and between two: in the tiles, across the tiles and the mip tail, and in the tail.
    const std::vector<SamplePoint> points = gridPoints( 24, 0.0f, 1.0f, { 0.0f, 0.5f, 1.0f, 2.6f, 5.25f }, 512 );

    uint32_t                        passes = 0;
    const std::vector<SampleResult> vmm    = sampleVmm( vmmLod_, texture, points, passes );
    EXPECT_LE( passes, 3u );
    const std::vector<SampleResult> expected = referenceResults( points, [&]( const SamplePoint& p ) {
        return reference.lod( p.x, p.y, p.lod, hipFilterModeLinear );
    } );
    expectMatch( points, vmm, expected, referenceTolerance );

    // A sampler that filters the encoded values and decodes the result is far from the reference at some points:
    // this test tells the two orders apart.
    float wrongOrder = 0.0f;
    for( size_t i = 0; i < points.size(); ++i )
    {
        ReferenceSampler::Value value = encoded.lod( points[i].x, points[i].y, points[i].lod, hipFilterModeLinear );
        for( size_t c = 0; c < 3; ++c )
            value[c] = srgbToLinear( value[c] );
        wrongOrder = std::max( wrongOrder, maxChannelDifference( ReferenceSampler::toFloat4( value ), expected[i].value ) );
    }
    EXPECT_GT( wrongOrder, 0.1f );
}

TEST_F( VmmSamplerTest, SrgbLookupsMatchANativeSrgbTexture )
{
    createLoader( defaultOptions() );
    const auto    image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    NativeTexture native( *image, hipAddressModeClamp, true );

    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeClamp;
    descriptor.addressMode[1] = hipAddressModeClamp;
    descriptor.sRGB           = true;
    const uint32_t texture    = loader_->createTexture( image, descriptor );

    {
        SCOPED_TRACE( "tex2DLod" );
        // On whole levels only: the hardware does not blend two levels linearly.
        std::vector<SamplePoint>       points  = gridPoints( 24, 0.0f, 1.0f, { 0.0f, 1.0f, 3.0f, 6.0f, 10.0f }, 1024 );
        const std::vector<SamplePoint> outside = gridPoints( 6, -0.4f, 1.4f, { 0.0f, 2.0f }, 1024 );
        points.insert( points.end(), outside.begin(), outside.end() );

        uint32_t                        passes = 0;
        const std::vector<SampleResult> vmm    = sampleVmm( vmmLod_, texture, points, passes );
        EXPECT_LE( passes, 3u );
        expectMatch( points, vmm, sampleNative( nativeLod_, native.get(), points ), srgbHardwareTolerance );
    }
    {
        SCOPED_TRACE( "tex2DGradLinearMip" );
        // The hardware-texture loader blends two whole levels of the hardware in software, so fractional levels
        // compare too. Every other footprint is stretched along x or y: 4 and 20 times, for 4 taps and for 16.
        std::vector<SamplePoint> points = gridPoints( 24, 0.0f, 1.0f, { 0.0f, 0.5f, 1.3f, 1.75f, 2.0f, 4.6f, 7.0f, 10.0f }, 1024 );
        for( size_t i = 0; i < points.size(); i += 2 )
        {
            const float stretch = ( i % 4 == 0 ) ? 4.0f : 20.0f;
            float2&     axis    = ( i % 8 < 4 ) ? points[i].ddx : points[i].ddy;
            axis.x *= stretch;
            axis.y *= stretch;
        }

        uint32_t                        passes = 0;
        const std::vector<SampleResult> vmm    = sampleVmm( vmmGradLinearMip_, texture, points, passes );
        EXPECT_LE( passes, 3u );
        expectMatch( points, vmm, sampleNative( nativeGradLinearMip_, native.get(), points ), srgbHardwareTolerance );
    }
}

TEST_F( VmmSamplerTest, SrgbTex2DCubicMatchesTheReference )
{
    createLoader( defaultOptions() );
    const auto             image = std::make_shared<TestImage>( 512, 512, 10, TestImage::Pattern::Noise, 0, 4 );
    const ReferenceSampler reference( *image, hipAddressModeClamp, hipAddressModeClamp, true );

    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeClamp;
    descriptor.addressMode[1] = hipAddressModeClamp;
    descriptor.sRGB           = true;
    const uint32_t texture    = loader_->createTexture( image, descriptor );

    const std::vector<SamplePoint> points = gridPoints( 12, -0.2f, 1.2f, cubicLods, 512 );
    for( uint32_t filterMode : { bicubic, smartBicubic } )
    {
        SCOPED_TRACE( filterMode == bicubic ? "bicubic" : "smart bicubic" );
        uint32_t                        passes = 0;
        const std::vector<SampleResult> vmm    = sampleVmm( vmmCubic_, texture, points, passes, filterMode );
        EXPECT_LE( passes, 3u );
        const std::vector<SampleResult> expected = referenceResults( points, [&]( const SamplePoint& p ) {
            return reference.cubic( p.x, p.y, p.ddx.x * 512.0f, filterMode );
        } );
        expectMatch( points, vmm, expected, referenceTolerance );
    }
}

// The first three channels of a texel are decoded. A texture with one, two or three channels has no alpha.
TEST_F( VmmSamplerTest, SrgbTextureWithFewerChannelsDecodesEveryChannel )
{
    createLoader( defaultOptions() );
    for( uint32_t channels = 1; channels <= 3; ++channels )
    {
        SCOPED_TRACE( ::testing::Message() << channels << " channels" );
        const auto image = std::make_shared<TestImage>( 256, 256, 9, TestImage::Pattern::Noise, 0, channels );
        const ReferenceSampler reference( *image, hipAddressModeWrap, hipAddressModeWrap, true );

        TextureDescriptor descriptor{};
        descriptor.sRGB        = true;
        const uint32_t texture = loader_->createTexture( image, descriptor );

        // On a level and between two, in the tiles and in the mip tail.
        const std::vector<SamplePoint>  points   = gridPoints( 16, 0.0f, 1.0f, { 0.0f, 0.5f, 3.4f }, 256 );
        uint32_t                        passes   = 0;
        const std::vector<SampleResult> vmm      = sampleVmm( vmmLod_, texture, points, passes );
        const std::vector<SampleResult> expected = referenceResults( points, [&]( const SamplePoint& p ) {
            return reference.lod( p.x, p.y, p.lod, hipFilterModeLinear );
        } );
        expectMatch( points, vmm, expected, referenceTolerance );
    }
}

// The sampler decodes 8-bit unsigned channels only. The bytes of this image are signed channels.
TEST_F( VmmSamplerTest, SrgbFlagHasNoEffectOnAnotherFormat )
{
    createLoader( defaultOptions() );
    uint32_t textureIds[2];
    for( bool sRGB : { false, true } )
    {
        const auto image            = std::make_shared<TestImage>( 256, 256, 9, TestImage::Pattern::Noise, 0, 4 );
        image->mutableInfo().format = HIP_AD_FORMAT_SIGNED_INT8;
        TextureDescriptor descriptor{};
        descriptor.sRGB          = sRGB;
        textureIds[sRGB ? 1 : 0] = loader_->createTexture( image, descriptor );
    }

    const std::vector<SamplePoint>  points  = gridPoints( 16, 0.0f, 1.0f, { 0.0f, 0.5f, 3.4f }, 256 );
    uint32_t                        passes  = 0;
    const std::vector<SampleResult> plain   = sampleVmm( vmmLod_, textureIds[0], points, passes );
    const std::vector<SampleResult> flagged = sampleVmm( vmmLod_, textureIds[1], points, passes );

    float difference = 0.0f;
    float lowest     = 0.0f;
    for( size_t i = 0; i < points.size(); ++i )
    {
        EXPECT_EQ( flagged[i].resident, 1u ) << "point " << i;
        difference = std::max( difference, maxChannelDifference( plain[i].value, flagged[i].value ) );
        lowest     = std::min( lowest, plain[i].value.x );
    }
    EXPECT_EQ( difference, 0.0f );
    EXPECT_LT( lowest, -0.5f ) << "the channels are read as signed";
}

TEST_F( VmmSamplerTest, SrgbWhiteAndBlackTilesReadOneAndZero )
{
    createLoader( true );  // White and black tiles share one page for each value.
    TextureDescriptor descriptor{};
    descriptor.sRGB      = true;
    const uint32_t white = loader_->createTexture( uniformImage( 255 ), descriptor );
    const uint32_t black = loader_->createTexture( uniformImage( 0 ), descriptor );

    const std::vector<SamplePoint>   points{ pointAt( 0.25f, 0.75f ), pointAt( 0.5f, 0.5f ), pointAt( 0.99f, 0.01f ) };
    const std::pair<uint32_t, float> textures[] = { { white, 1.0f }, { black, 0.0f } };
    for( const auto& [textureId, value] : textures )
    {
        SCOPED_TRACE( value == 1.0f ? "white" : "black" );
        uint32_t                        passes = 0;
        const std::vector<SampleResult> vmm    = sampleVmm( vmmGrad_, textureId, points, passes );
        for( size_t i = 0; i < points.size(); ++i )
        {
            EXPECT_EQ( vmm[i].resident, 1u ) << "point " << i;
            EXPECT_LE( maxChannelDifference( vmm[i].value, make_float4( value, value, value, value ) ), srgbTableTolerance )
                << "point " << i;
        }
    }
    EXPECT_EQ( impl_->whiteBlackTileCount(), 2u );
}

// --- two ids of one image source ---

// Two ids of one image source share the tiles, and each id samples with its own descriptor. Here one image has an
// id with the wrap mode and an id with the clamp mode, for the point filter and for the linear filter, with sRGB
// and without it: eight ids. The points are inside the texture and outside it. Each id is equal to the host
// reference of its own descriptor, and the ids differ where their descriptors differ. The image is read one time.
TEST_F( VmmSamplerTest, TwoIdsOfOneImageSampleWithTheirOwnDescriptor )
{
    createLoader( defaultOptions() );
    // 512x512 rgba8: levels 0 to 2 are tiles of 128x128, levels 3 to 9 are the mip tail. 22 pages.
    const auto image = std::make_shared<TestImage>( 512, 512, 10, TestImage::Pattern::Noise, 0, 4 );

    struct Id
    {
        hipTextureAddressMode     addressMode;
        hipTextureFilterMode      filter;
        bool                      sRGB;
        uint32_t                  texture;
        std::vector<SampleResult> results;
    };
    std::vector<Id> ids;
    for( hipTextureFilterMode filter : { hipFilterModePoint, hipFilterModeLinear } )
    {
        for( bool sRGB : { false, true } )
        {
            for( hipTextureAddressMode addressMode : { hipAddressModeWrap, hipAddressModeClamp } )
            {
                TextureDescriptor descriptor{};
                descriptor.addressMode[0] = descriptor.addressMode[1] = addressMode;
                descriptor.filterMode                                 = filter;
                descriptor.sRGB                                       = sRGB;
                ids.push_back( { addressMode, filter, sRGB, loader_->createTexture( image, descriptor ), {} } );
            }
        }
    }
    ASSERT_EQ( ids.size(), 8u );
    for( size_t i = 0; i < ids.size(); ++i )
        EXPECT_EQ( ids[i].texture, static_cast<uint32_t>( i ) ) << "each call returns the next id";
    EXPECT_EQ( impl_->sharedIdCount( 0 ), 8u );

    // On a level and between two, in the tiles, in the mip tail and across the two. Inside the texture, at its
    // edges and outside it.
    const std::vector<float>       lods{ 0.0f, 0.5f, 1.6f, 5.25f };
    std::vector<SamplePoint>       points = gridPoints( 16, -1.3f, 2.3f, lods, 512 );
    const std::vector<SamplePoint> edges  = edgePoints( edgeDistances, lods, 512 );
    points.insert( points.end(), edges.begin(), edges.end() );

    for( Id& id : ids )
    {
        SCOPED_TRACE( testing::Message()
                      << "id " << id.texture << ": " << ( id.addressMode == hipAddressModeWrap ? "wrap" : "clamp" ) << ", "
                      << ( id.filter == hipFilterModePoint ? "point" : "linear" ) << ( id.sRGB ? ", sRGB" : "" ) );
        const ReferenceSampler reference( *image, id.addressMode, id.addressMode, id.sRGB );
        uint32_t               passes = 0;
        id.results                    = sampleVmm( vmmLod_, id.texture, points, passes );
        EXPECT_LE( passes, 3u );
        const std::vector<SampleResult> expected =
            referenceResults( points, [&]( const SamplePoint& p ) { return reference.lod( p.x, p.y, p.lod, id.filter ); } );
        expectMatch( points, id.results, expected, referenceTolerance );
    }

    // The ids differ where their descriptors differ: the address mode, the filter, and sRGB.
    const auto largestDifference = [&]( const Id& a, const Id& b ) {
        float difference = 0.0f;
        for( size_t i = 0; i < points.size(); ++i )
            difference = std::max( difference, maxChannelDifference( a.results[i].value, b.results[i].value ) );
        return difference;
    };
    for( size_t i = 0; i < ids.size(); i += 2 )
        EXPECT_GT( largestDifference( ids[i], ids[i + 1] ), 0.5f ) << "wrap and clamp, ids " << i << " and " << i + 1;
    for( size_t i = 0; i < 4; ++i )
        EXPECT_GT( largestDifference( ids[i], ids[i + 4] ), 0.25f ) << "point and linear, ids " << i << " and " << i + 4;
    for( size_t i : { size_t( 0 ), size_t( 1 ), size_t( 4 ), size_t( 5 ) } )
        EXPECT_GT( largestDifference( ids[i], ids[i + 2] ), 0.1f ) << "sRGB off and on, ids " << i << " and " << i + 2;

    // One image: each record has its pages, and it was opened and read as for one texture.
    const DeviceTextureInfo first = readTextureInfo( ids[0].texture );
    for( const Id& id : ids )
    {
        const DeviceTextureInfo info = readTextureInfo( id.texture );
        EXPECT_TRUE( haveTheSameImage( first, info ) ) << "id " << id.texture;
        EXPECT_EQ( info.addressMode( 0 ), static_cast<uint32_t>( id.addressMode ) ) << "id " << id.texture;
        EXPECT_EQ( info.filterMode(), static_cast<uint32_t>( id.filter ) ) << "id " << id.texture;
        EXPECT_EQ( info.sRGB(), id.sRGB ) << "id " << id.texture;
    }
    EXPECT_EQ( image->numOpens(), 1u );
    EXPECT_LE( image->getNumTilesRead(), 21u ) << "a tile was read two times";
    EXPECT_EQ( image->mipTailReads().size(), 1u );
    EXPECT_LE( impl_->physicalPageCount(), 22u );
    EXPECT_EQ( loader_->getStatistics().numImageSources, 1u );
}

// A tile that one id loaded is resident for the other id of its image. Here the first id samples until each lookup
// is resident. The first launch of the second id finds its record not loaded, and it requests the record and no
// tile. The next launch is resident at once, with the texels of the image: the loader reads and maps nothing.
TEST_F( VmmSamplerTest, ATileThatOneIdLoadedIsResidentForTheOther )
{
    createLoader( defaultOptions() );
    // 1024x1024 rgba8: levels 0 to 3 are tiles of 128x128, levels 4 to 10 are the mip tail.
    const auto        image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    TextureDescriptor clamp{};
    clamp.addressMode[0] = clamp.addressMode[1] = hipAddressModeClamp;

    const uint32_t         a = loader_->createTexture( image, TextureDescriptor{} );  // Wraps.
    const uint32_t         b = loader_->createTexture( image, clamp );
    const ReferenceSampler wrapReference( *image, hipAddressModeWrap, hipAddressModeWrap );
    const ReferenceSampler clampReference( *image, hipAddressModeClamp, hipAddressModeClamp );
    const auto resultsOf = [&]( const ReferenceSampler& reference, const std::vector<SamplePoint>& points ) {
        return referenceResults( points, [&]( const SamplePoint& p ) {
            return reference.lod( p.x, p.y, p.lod, hipFilterModeLinear );
        } );
    };

    // In the tiles of three levels, and in the mip tail.
    const std::vector<SamplePoint> points = gridPoints( 8, 0.0f, 1.0f, { 0.0f, 1.5f, 6.0f }, 1024 );
    uint32_t                       passes = 0;
    std::vector<SampleResult>      vmm    = sampleVmm( vmmLod_, a, points, passes );
    expectMatch( points, vmm, resultsOf( wrapReference, points ), referenceTolerance );
    const unsigned long long tilesRead     = image->getNumTilesRead();
    const size_t             mipTailReads  = image->mipTailReads().size();
    const uint32_t           physicalPages = impl_->physicalPageCount();
    const size_t             transferred   = loader_->getStatistics().bytesTransferredToDevice;
    ASSERT_GT( tilesRead, 0u );
    ASSERT_EQ( mipTailReads, 1u );

    // The first launch of the second id: not resident, and the one request is that of its record.
    loader_->launchPrepare( stream_, block_ );
    vmm = sampleVmmOnce( vmmLod_, b, points );
    for( size_t i = 0; i < vmm.size(); ++i )
        EXPECT_EQ( vmm[i].resident, 0u ) << "point " << i;
    EXPECT_EQ( numReferencedResources(), 1u ) << "the launch requested a tile";
    EXPECT_TRUE( isReferenced( textureInfoResourceId( b ) ) );
    Ticket ticket = loader_->processRequests( stream_, block_ );
    ticket.wait();
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_EQ( ticket.numTasksTotal(), 1 );

    // The next launch: each lookup is resident, with the texels of the image and the address mode of the second id.
    loader_->launchPrepare( stream_, block_ );
    vmm = sampleVmmOnce( vmmLod_, b, points );
    expectMatch( points, vmm, resultsOf( clampReference, points ), referenceTolerance );
    ticket = loader_->processRequests( stream_, block_ );
    ticket.wait();
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_EQ( ticket.numTasksTotal(), 0 ) << "the launch of the second id requested a tile that the first id loaded";

    EXPECT_EQ( image->getNumTilesRead(), tilesRead );
    EXPECT_EQ( image->mipTailReads().size(), mipTailReads );
    EXPECT_EQ( impl_->physicalPageCount(), physicalPages );
    EXPECT_EQ( loader_->getStatistics().bytesTransferredToDevice, transferred );
    EXPECT_EQ( image->numOpens(), 1u );
}

// Two ids of one image that sample one tile in one launch give one request: the tile is one page, with one
// reference bit. The pass has one task, the image source has one read, and the tile is resident for both ids.
TEST_F( VmmSamplerTest, TwoIdsInOneLaunchGiveOneRequestForATile )
{
    createLoader( defaultOptions() );
    // 1024x1024 rgba8: the tiles have 128x128 texels.
    const auto        image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    TextureDescriptor clamp{};
    clamp.addressMode[0] = clamp.addressMode[1] = hipAddressModeClamp;

    const uint32_t          a     = loader_->createTexture( image, TextureDescriptor{} );
    const uint32_t          b     = loader_->createTexture( image, clamp );
    const DeviceTextureInfo infoA = loadTextureInfo( a );
    const DeviceTextureInfo infoB = loadTextureInfo( b );
    ASSERT_TRUE( haveTheSameImage( infoA, infoB ) );

    // Points near the middle of the tile 2, 3 of the level 0: each tap of the linear filter is in that tile.
    std::vector<SamplePoint> points;
    for( float offset : { 40.3f, 64.5f, 90.7f } )
        points.push_back( lodPoint( ( 2 * 128 + offset ) / 1024.0f, ( 3 * 128 + offset ) / 1024.0f, 0.0f, 1024 ) );
    const uint32_t page = tilePageId( infoA, 0, 2, 3 );
    ASSERT_EQ( page, tilePageId( infoB, 0, 2, 3 ) );

    // One launch of a client: the lookups of both ids, between one launchPrepare() and one processRequests().
    loader_->launchPrepare( stream_, block_ );
    for( uint32_t texture : { a, b } )
    {
        const std::vector<SampleResult> results = sampleVmmOnce( vmmLod_, texture, points );
        for( size_t i = 0; i < results.size(); ++i )
            EXPECT_EQ( results[i].resident, 0u ) << "id " << texture << ", point " << i;
    }
    EXPECT_EQ( numReferencedResources(), 1u );
    EXPECT_TRUE( isReferenced( pageResourceId( page ) ) );
    Ticket ticket = loader_->processRequests( stream_, block_ );
    ticket.wait();
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_EQ( ticket.numTasksTotal(), 1 ) << "one task for the tile of the two ids";
    EXPECT_EQ( image->getNumTilesRead(), 1u );
    EXPECT_EQ( impl_->physicalPageCount(), 1u );
    EXPECT_EQ( loader_->getStatistics().bytesTransferredToDevice, PageSystem::PAGE_BYTES );

    // The next launch: resident for both ids, with the texels of the image.
    const ReferenceSampler          reference( *image, hipAddressModeClamp, hipAddressModeClamp );
    const std::vector<SampleResult> expected = referenceResults( points, [&]( const SamplePoint& p ) {
        return reference.lod( p.x, p.y, p.lod, hipFilterModeLinear );
    } );
    loader_->launchPrepare( stream_, block_ );
    for( uint32_t texture : { a, b } )
    {
        SCOPED_TRACE( testing::Message() << "id " << texture );
        expectMatch( points, sampleVmmOnce( vmmLod_, texture, points ), expected, referenceTolerance );
    }
    ticket = loader_->processRequests( stream_, block_ );
    ticket.wait();
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_EQ( ticket.numTasksTotal(), 0 );
    EXPECT_EQ( image->getNumTilesRead(), 1u );
}

// --- two ids of one image source, with cascades ---

namespace {

// Two descriptors that differ in each field that selects the mip level and the taps of a lookup, and in the
// address mode. With a footprint of 8 x 1 texels in tex2DGrad(), the first one reads the level 3 with one tap,
// and the second one reads the level 0 with 8 taps.
TextureDescriptor pointMipDescriptor()
{
    TextureDescriptor descriptor{};
    descriptor.filterMode       = hipFilterModePoint;
    descriptor.mipmapFilterMode = hipFilterModePoint;
    descriptor.maxAnisotropy    = 1;
    return descriptor;
}

TextureDescriptor anisotropicDescriptor()
{
    TextureDescriptor descriptor{};
    descriptor.addressMode[0]   = hipAddressModeClamp;
    descriptor.addressMode[1]   = hipAddressModeClamp;
    descriptor.filterMode       = hipFilterModeLinear;
    descriptor.mipmapFilterMode = hipFilterModeLinear;
    descriptor.maxAnisotropy    = 16;
    return descriptor;
}

// The results of tex2DGrad() and of tex2DLod() of a texture with this descriptor, from the host reference.
std::vector<SampleResult> gradReference( const ReferenceSampler&         reference,
                                         const TextureDescriptor&        descriptor,
                                         const std::vector<SamplePoint>& points )
{
    std::vector<SampleResult> results( points.size() );
    for( size_t i = 0; i < points.size(); ++i )
    {
        const SamplePoint& p = points[i];
        results[i].value    = ReferenceSampler::toFloat4( reference.grad( p.x, p.y, p.ddx, p.ddy, descriptor.filterMode,
                                                                          descriptor.mipmapFilterMode, descriptor.maxAnisotropy ) );
        results[i].resident = 1u;
    }
    return results;
}

std::vector<SampleResult> lodReference( const ReferenceSampler&         reference,
                                        const TextureDescriptor&        descriptor,
                                        const std::vector<SamplePoint>& points )
{
    std::vector<SampleResult> results( points.size() );
    for( size_t i = 0; i < points.size(); ++i )
    {
        const SamplePoint& p = points[i];
        results[i].value =
            ReferenceSampler::toFloat4( reference.lod( p.x, p.y, p.lod, descriptor.filterMode, descriptor.mipmapFilterMode ) );
        results[i].resident = 1u;
    }
    return results;
}

float largestDifference( const std::vector<SampleResult>& a, const std::vector<SampleResult>& b )
{
    float difference = 0.0f;
    for( size_t i = 0; i < a.size() && i < b.size(); ++i )
        difference = std::max( difference, maxChannelDifference( a[i].value, b[i].value ) );
    return difference;
}

}  // namespace

// Two ids of one cascade image keep their own descriptor through the extensions of the image. A lookup selects its
// mip level from the mip filter and the anisotropy of its id, and only then compares it with the cascade level.
// So the two ids ask for different levels at one point. An extension uploads the record of each id of the image,
// and each record is built from the descriptor of its own id: a record that got a field of the other id reads
// another level, and the test fails.
// The steps: the first id samples until it is resident, then the second id, then the first id again.
TEST_F( VmmSamplerTest, TwoIdsOfACascadeImageKeepTheirMipFilterAndTheirAnisotropy )
{
    Options options            = defaultOptions();
    options.vmm.enableCascades = true;
    createLoader( options );
    // 1024x1024 rgba8: levels 0 to 3 are tiles of 128x128, levels 4 to 10 are the mip tail.
    const auto              image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    const TextureDescriptor descriptorA = pointMipDescriptor();
    const TextureDescriptor descriptorB = anisotropicDescriptor();
    const uint32_t          a           = loader_->createTexture( image, descriptorA );
    const uint32_t          b           = loader_->createTexture( image, descriptorB );
    const ReferenceSampler  referenceA( *image, descriptorA.addressMode[0], descriptorA.addressMode[1] );
    const ReferenceSampler  referenceB( *image, descriptorB.addressMode[0], descriptorB.addressMode[1] );

    // Each device record has the fields of its own id, and both have the pages of the image.
    const auto expectRecords = [&]( const char* when, uint32_t cascadeLevel ) {
        SCOPED_TRACE( when );
        const DeviceTextureInfo infoA = readTextureInfo( a );
        const DeviceTextureInfo infoB = readTextureInfo( b );
        EXPECT_TRUE( haveTheSameImage( infoA, infoB ) );
        EXPECT_EQ( infoA.cascadeLevel, cascadeLevel );
        EXPECT_EQ( infoB.cascadeLevel, cascadeLevel );
        {
            SCOPED_TRACE( "the record of the first id" );
            expectDescriptor( infoA, descriptorA );
        }
        {
            SCOPED_TRACE( "the record of the second id" );
            expectDescriptor( infoB, descriptorB );
        }
    };

    // From far first: both records are loaded, and the image has its mip tail only.
    const std::vector<SamplePoint> farPoints = gridPoints( 4, 0.0f, 1.0f, { 7.0f }, 1024 );
    uint32_t                       passes    = 0;
    sampleVmm( vmmLod_, a, farPoints, passes, 0, 4 );
    sampleVmm( vmmLod_, b, farPoints, passes, 0, 4 );
    expectRecords( "after the lookups from far", 4 );

    // Footprints of 8 x 1 texels and of 12 x 3 texels. The levels that each id reads there.
    std::vector<SamplePoint>       points = footprintPoints( 8, 8.0f, 1.0f );
    const std::vector<SamplePoint> wide   = footprintPoints( 8, 12.0f, 3.0f );
    points.insert( points.end(), wide.begin(), wide.end() );
    EXPECT_EQ( referenceA.gradLevel( points.front().ddx, points.front().ddy, descriptorA.mipmapFilterMode, descriptorA.maxAnisotropy ),
               3u );
    EXPECT_EQ( referenceB.gradLevel( points.front().ddx, points.front().ddy, descriptorB.mipmapFilterMode, descriptorB.maxAnisotropy ),
               0u );
    EXPECT_EQ( referenceA.gradLevel( wide.front().ddx, wide.front().ddy, descriptorA.mipmapFilterMode, descriptorA.maxAnisotropy ), 4u );
    EXPECT_EQ( referenceB.gradLevel( wide.front().ddx, wide.front().ddy, descriptorB.mipmapFilterMode, descriptorB.maxAnisotropy ), 1u );
    const std::vector<SampleResult> expectedA = gradReference( referenceA, descriptorA, points );
    const std::vector<SampleResult> expectedB = gradReference( referenceB, descriptorB, points );
    // The two references are far apart, so the test tells a record with the fields of the other id.
    EXPECT_GT( largestDifference( expectedA, expectedB ), 0.25f );

    // The first id: its lookups need the level 3.
    std::vector<SampleResult> vmm = sampleVmm( vmmGrad_, a, points, passes, 0, 6 );
    EXPECT_LE( passes, 3u );
    expectMatch( points, vmm, expectedA, referenceTolerance );
    expectRecords( "after the lookups of the first id", 3 );

    // The second id: its lookups need the level 0. Its record got the level 3 from the request of the first id.
    vmm = sampleVmm( vmmGrad_, b, points, passes, 0, 6 );
    EXPECT_LE( passes, 3u );
    expectMatch( points, vmm, expectedB, referenceTolerance );
    expectRecords( "after the lookups of the second id", 0 );

    // The first id again: its record got the levels 0 to 2 from the request of the second id, and it reads the
    // level 3 as before. Each lookup is resident at the first launch.
    vmm = sampleVmm( vmmGrad_, a, points, passes, 0, 6 );
    EXPECT_EQ( passes, 1u );
    expectMatch( points, vmm, expectedA, referenceTolerance );
    vmm = sampleVmm( vmmGrad_, b, points, passes, 0, 6 );
    EXPECT_EQ( passes, 1u );
    expectMatch( points, vmm, expectedB, referenceTolerance );
    expectRecords( "at the end", 0 );
    EXPECT_EQ( image->numOpens(), 1u );
    EXPECT_EQ( loader_->getStatistics().numFailedRequests, 0u );
}

// A copy of a record that fails in an extension of a cascade image, and the lookups that repair it. The image
// has two ids. The lookups of the first id ask for the level 1. The pass gives the levels their pages and copies
// the record of each id, the id that asked first. The test makes one copy fail, at the place before it
// (HipOperation::VmmRecordUpload), so that copy is not queued. The request counts as failed.
//  - The copy of the other id fails: the device has the new record of the first id and the old record of the
//    second one.
//  - The copy of the id that asked fails: the device has no new record.
// Then real lookups do the repair, with no help of the test. A lookup through an old record falls back and sends
// the cascade request of its id. That request finds the level in the layout of the image, gives no page, and
// uploads the record of its id. Each launch loop of the test has a limit.
TEST_F( VmmSamplerTest, AFailureBetweenTwoRecordUploadsIsRepairedByTheLookups )
{
    struct Case
    {
        const char* name;
        size_t      failedCopy;   // The number of the copy of the extension that fails: 1 is the id that asked.
        uint32_t    launchesOfA;  // The most launches until each lookup of the first id is resident.
        uint32_t    launchesOfB;  // The same for the second id, after the first one.
    };
    for( const Case& c : { Case{ "the copy of the record of the other id fails", 2, 3, 2 },
                           Case{ "the copy of the record of the id that asked fails", 1, 4, 2 } } )
    {
        SCOPED_TRACE( c.name );
        Options options            = defaultOptions();
        options.vmm.enableCascades = true;
        createLoaderWithFaults( options );
        ASSERT_NE( impl_, nullptr );
        // 1024x1024 rgba8: levels 0 to 3 are tiles of 128x128, levels 4 to 10 are the mip tail.
        const auto              image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
        const TextureDescriptor descriptorA = pointMipDescriptor();
        const TextureDescriptor descriptorB = anisotropicDescriptor();
        const uint32_t          a           = loader_->createTexture( image, descriptorA );
        const uint32_t          b           = loader_->createTexture( image, descriptorB );
        const ReferenceSampler  referenceA( *image, descriptorA.addressMode[0], descriptorA.addressMode[1] );
        const ReferenceSampler  referenceB( *image, descriptorB.addressMode[0], descriptorB.addressMode[1] );
        const auto              expectDescriptors = [&] {
            {
                SCOPED_TRACE( "the record of the first id" );
                expectDescriptor( readTextureInfo( a ), descriptorA );
            }
            {
                SCOPED_TRACE( "the record of the second id" );
                expectDescriptor( readTextureInfo( b ), descriptorB );
            }
        };

        // From far first: both records are loaded, and the image has its mip tail only.
        const std::vector<SamplePoint> farPoints = gridPoints( 4, 0.0f, 1.0f, { 7.0f }, 1024 );
        uint32_t                       passes    = 0;
        sampleVmm( vmmLod_, a, farPoints, passes, 0, 4 );
        sampleVmm( vmmLod_, b, farPoints, passes, 0, 4 );
        ASSERT_EQ( readTextureInfo( a ).cascadeLevel, 4u );
        ASSERT_EQ( readTextureInfo( b ).cascadeLevel, 4u );
        ASSERT_EQ( loader_->getStatistics().numFailedRequests, 0u );

        // The launch whose pass fails: the first id samples at the lod 1.
        const std::vector<SamplePoint> points      = gridPoints( 8, 0.0f, 1.0f, { 1.0f }, 1024 );
        const uint32_t                 maxLaunches = 8;
        faults_->fail( internal::HipOperation::VmmRecordUpload, hipErrorOutOfMemory, c.failedCopy );
        std::vector<SampleResult> vmm = launchWithPass( vmmLod_, a, points );
        EXPECT_FALSE( allResident( vmm ) );
        EXPECT_EQ( loader_->getStatistics().numFailedRequests, 1u );
        EXPECT_FALSE( isResourceResident( cascadeResourceId( a, 1 ) ) ) << "a request that failed is resident";
        EXPECT_EQ( readTextureInfo( a ).cascadeLevel, c.failedCopy == 1 ? 4u : 1u );
        EXPECT_EQ( readTextureInfo( b ).cascadeLevel, 4u ) << "the device record of the second id has the tail only";
        expectDescriptors();

        // The lookups of the first id, until each one is resident.
        uint32_t launchesOfA = 1;
        while( !allResident( vmm ) && launchesOfA < maxLaunches )
        {
            vmm = launchWithPass( vmmLod_, a, points );
            ++launchesOfA;
        }
        EXPECT_LE( launchesOfA, c.launchesOfA );
        expectMatch( points, vmm, lodReference( referenceA, descriptorA, points ), referenceTolerance );
        EXPECT_EQ( readTextureInfo( a ).cascadeLevel, 1u );

        // The lookups of the second id at the same points. The tiles are resident: its record alone is missing.
        const unsigned long long tilesReadByA = image->getNumTilesRead();
        uint32_t                 launchesOfB  = 0;
        do
        {
            vmm = launchWithPass( vmmLod_, b, points );
            ++launchesOfB;
        } while( !allResident( vmm ) && launchesOfB < maxLaunches );
        EXPECT_LE( launchesOfB, c.launchesOfB );
        expectMatch( points, vmm, lodReference( referenceB, descriptorB, points ), referenceTolerance );
        std::cout << "[ measured ] " << c.name << ": the first id is resident after " << launchesOfA << " launches, the second id after "
                  << launchesOfB << " launches, " << impl_->physicalPageCount() << " pages are mapped" << std::endl;

        // After the repair: the failure counts one time, both records have the pages of the image and the fields
        // of their own id, and no tile was read a second time.
        EXPECT_EQ( loader_->getStatistics().numFailedRequests, 1u );
        const DeviceTextureInfo infoA = readTextureInfo( a );
        const DeviceTextureInfo infoB = readTextureInfo( b );
        EXPECT_TRUE( haveTheSameImage( infoA, infoB ) );
        EXPECT_EQ( infoB.cascadeLevel, 1u );
        expectDescriptors();
        EXPECT_EQ( image->getNumTilesRead(), tilesReadByA ) << "the lookups of the second id read a tile";
        EXPECT_EQ( image->getNumTilesRead() + 1, impl_->physicalPageCount() ) << "each tile one time, and the mip tail";
        EXPECT_EQ( image->mipTailReads().size(), 1u );
        EXPECT_EQ( image->numOpens(), 1u );

        // The levels got their pages one time: the tail, and 21 pages of the levels 1 to 3. The mip tail of the
        // next image is the page right after them.
        const uint32_t next =
            loader_->createTexture( std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 ),
                                    TextureDescriptor{} );
        EXPECT_EQ( loadTextureInfo( next ).mipTailPage, 22u );

        // Each id is equal to the host reference of its own descriptor: at lods on a level and between two, and
        // with tex2DGrad(). No lookup needs a level finer than 1.
        const std::vector<SamplePoint> lodPoints  = gridPoints( 8, 0.0f, 1.0f, { 1.0f, 1.3f, 2.7f, 4.6f }, 1024 );
        std::vector<SamplePoint>       gradPoints = footprintPoints( 8, 2.0f, 2.0f );
        for( const auto& [texelsX, texelsY] : { std::pair<float, float>{ 16.0f, 2.0f }, std::pair<float, float>{ 6.0f, 6.0f } } )
        {
            const std::vector<SamplePoint> more = footprintPoints( 8, texelsX, texelsY );
            gradPoints.insert( gradPoints.end(), more.begin(), more.end() );
        }
        struct Id
        {
            const char*              name;
            uint32_t                 texture;
            const TextureDescriptor& descriptor;
            const ReferenceSampler&  reference;
        };
        for( const Id& id : { Id{ "the first id", a, descriptorA, referenceA }, Id{ "the second id", b, descriptorB, referenceB } } )
        {
            SCOPED_TRACE( id.name );
            vmm = sampleVmm( vmmLod_, id.texture, lodPoints, passes, 0, maxLaunches );
            expectMatch( lodPoints, vmm, lodReference( id.reference, id.descriptor, lodPoints ), referenceTolerance );
            vmm = sampleVmm( vmmGrad_, id.texture, gradPoints, passes, 0, maxLaunches );
            expectMatch( gradPoints, vmm, gradReference( id.reference, id.descriptor, gradPoints ), referenceTolerance );
        }
        EXPECT_EQ( readTextureInfo( a ).cascadeLevel, 1u );
        EXPECT_EQ( readTextureInfo( b ).cascadeLevel, 1u );
        EXPECT_EQ( loader_->getStatistics().numFailedRequests, 1u );
    }
}

}  // namespace hip_demand::vmm::test
