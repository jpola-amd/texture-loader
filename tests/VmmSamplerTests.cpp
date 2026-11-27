// SPDX-License-Identifier: MIT
// Tests for the VMM sampler (VmmTextureSampling.h): its results against a native HIP texture of the same content,
// the requests it records for missing resources, and UDIM grids.

#include "VmmLoaderTestUtils.h"
#include "VmmSamplerTestTypes.h"
#include <array>
#include <cmath>
#include <filesystem>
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
class NativeTexture
{
  public:
    NativeTexture( TestImage& image, hipTextureAddressMode addressMode )
        : NativeTexture( image, addressMode, addressMode )
    {
    }

    NativeTexture( TestImage& image, hipTextureAddressMode addressModeX, hipTextureAddressMode addressModeY )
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

// The values a sampler must return for a 4-channel Noise TestImage, computed on the host from its texels. Texel
// coordinates are computed in float, as on the device, so that both take the same texels. The weights are exact.
class ReferenceSampler
{
  public:
    using Value = std::array<double, 4>;

    ReferenceSampler( const TestImage& image, hipTextureAddressMode addressModeX, hipTextureAddressMode addressModeY )
        : width_( image.getInfo().width )
        , height_( image.getInfo().height )
        , numLevels_( image.getInfo().numMipLevels )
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
        Value value;
        for( uint32_t c = 0; c < 4; ++c )
            value[c] = TestImage::noiseTexel( level, static_cast<uint32_t>( x ), static_cast<uint32_t>( y ), c ) / 255.0;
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

  private:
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

    // One launch of a VMM sampling kernel on the current context, without a request pass.
    std::vector<SampleResult> sampleVmmOnce( hipFunction_t kernel, uint32_t textureId, const std::vector<SamplePoint>& points, uint32_t channel = 0 )
    {
        Launch launch;
        upload( launch, points );
        void* lodArgs[]  = { &context_, &textureId, &launch.points, &launch.count, &launch.results };
        void* udimArgs[] = { &context_, &textureId, &channel, &launch.points, &launch.count, &launch.results };
        launchKernel( kernel, kernel == vmmUdim_ ? udimArgs : lodArgs, launch.count );
        EXPECT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        return download( launch );
    }

    // Samples and processes the requests the sampler records, pass after pass, until every point is resident or
    // maxPasses. Returns the results of the last pass and the number of passes in passes.
    std::vector<SampleResult> sampleVmm( hipFunction_t kernel, uint32_t textureId, const std::vector<SamplePoint>& points, uint32_t& passes, uint32_t channel = 0, uint32_t maxPasses = 16 )
    {
        Launch launch;
        upload( launch, points );
        void* lodArgs[]  = { &context_, &textureId, &launch.points, &launch.count, &launch.results };
        void* udimArgs[] = { &context_, &textureId, &channel, &launch.points, &launch.count, &launch.results };
        std::vector<SampleResult> results;
        for( passes = 1; passes <= maxPasses; ++passes )
        {
            loader_->launchPrepare( stream_, context_ );
            launchKernel( kernel, kernel == vmmUdim_ ? udimArgs : lodArgs, launch.count );
            loader_->processRequests( stream_, context_ ).wait();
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
};

// Hardware filtering weights have 8 fractional bits; a level blend compounds two of them.
constexpr float filterTolerance = 2.5f / 255.0f;

// The VMM sampler filters in float: against a host reference only rounding is left.
constexpr float referenceTolerance = 1.0e-4f;

// Distances from an edge, in texels of the finest level, that put the taps of a filter inside, across and outside the
// edge on several levels. None of them is on a texel boundary of a level.
const std::vector<float> edgeDistances{ -21.3f, -5.7f, -2.2f, -1.3f, -0.8f, -0.3f, 0.3f, 0.8f, 1.3f, 5.7f };

}  // namespace

TEST_F( VmmSamplerTest, Tex2DLodMatchesTheNativeTexture )
{
    createLoader( defaultOptions() );
    const auto image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    NativeTexture native( *image, hipAddressModeClamp );

    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeClamp;
    descriptor.addressMode[1] = hipAddressModeClamp;
    const DemandTexture& texture = loader_->createTexture( image, descriptor );

    // Inside the texture, and outside it, where the clamp decides; lods on and between levels, in the tail, and past the chain.
    std::vector<SamplePoint>       points  = gridPoints( 24, 0.0f, 1.0f, { 0.0f, 0.5f, 1.0f, 1.75f, 3.0f, 3.4f, 6.5f, 9.0f, 10.0f, 12.0f }, 1024 );
    const std::vector<SamplePoint> outside = gridPoints( 6, -0.4f, 1.4f, { 0.0f, 2.3f }, 1024 );
    points.insert( points.end(), outside.begin(), outside.end() );

    uint32_t                        passes = 0;
    const std::vector<SampleResult> vmm    = sampleVmm( vmmLod_, texture.getId(), points, passes );
    EXPECT_LE( passes, 3u ) << "metadata, then the pages of every level";
    const std::vector<SampleResult> expected = sampleNative( nativeLod_, native.get(), points );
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
    const DemandTexture& texture = loader_->createTexture( image, descriptor );

    // The lod comes from the gradients: 2^lod texels per pixel.
    const std::vector<SamplePoint> points = gridPoints( 24, 0.0f, 1.0f, { 0.0f, 0.5f, 1.3f, 2.0f, 4.6f, 7.0f }, 1024 );

    uint32_t                        passes = 0;
    const std::vector<SampleResult> vmm    = sampleVmm( vmmGrad_, texture.getId(), points, passes );
    EXPECT_LE( passes, 3u );
    const std::vector<SampleResult> expected = sampleNative( nativeGrad_, native.get(), points );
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
    const DemandTexture& texture = loader_->createTexture( image, descriptor );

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
    const std::vector<SampleResult> vmm    = sampleVmm( vmmGradLinearMip_, texture.getId(), points, passes );
    EXPECT_LE( passes, 3u );
    const std::vector<SampleResult> expected = sampleNative( nativeGradLinearMip_, native.get(), points );
    expectMatch( points, vmm, expected, filterTolerance );
}

TEST_F( VmmSamplerTest, WrapAddressModeMatchesTheNativeTexture )
{
    createLoader( defaultOptions() );
    const auto image = std::make_shared<TestImage>( 512, 512, 10, TestImage::Pattern::Noise, 0, 4 );
    NativeTexture native( *image, hipAddressModeWrap );
    const DemandTexture& texture = loader_->createTexture( image, TextureDescriptor{} );  // Wraps by default.

    const std::vector<SamplePoint> points = gridPoints( 16, -1.3f, 2.3f, { 0.0f, 1.5f, 5.0f }, 512 );
    uint32_t                        passes = 0;
    const std::vector<SampleResult> vmm    = sampleVmm( vmmLod_, texture.getId(), points, passes );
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
        const DemandTexture& texture = loader_->createTexture( image, descriptor );

        // On a level and between two, in the tiles, in the mip tail and across the two.
        const std::vector<float>       lods{ 0.0f, 0.5f, 1.0f, 1.6f, 2.3f, 5.25f };
        std::vector<SamplePoint>       points = gridPoints( 16, -0.3f, 1.3f, lods, 512 );
        const std::vector<SamplePoint> edges  = edgePoints( edgeDistances, lods, 512 );
        points.insert( points.end(), edges.begin(), edges.end() );

        uint32_t                        passes = 0;
        const std::vector<SampleResult> vmm    = sampleVmm( vmmLod_, texture.getId(), points, passes );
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
        const DemandTexture& texture = loader_->createTexture( image, descriptor );

        const std::vector<float>       lods{ 0.0f, 1.6f, 4.0f };
        std::vector<SamplePoint>       points = gridPoints( 16, -1.3f, 2.3f, lods, 512 );
        const std::vector<SamplePoint> edges  = edgePoints( edgeDistances, lods, 512 );
        points.insert( points.end(), edges.begin(), edges.end() );

        uint32_t                        passes = 0;
        const std::vector<SampleResult> vmm    = sampleVmm( vmmLod_, texture.getId(), points, passes );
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
    const DemandTexture& texture = loader_->createTexture( image, descriptor );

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
    const std::vector<SampleResult> vmm    = sampleVmm( vmmGradLinearMip_, texture.getId(), points, passes );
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
    const DemandTexture&    texture = loader_->createTexture( image, descriptor );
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
        loader_->launchPrepare( stream_, context_ );
        const std::vector<SampleResult> results = sampleVmmOnce( kernel, texture.getId(), outside );
        for( size_t i = 0; i < results.size(); ++i )
        {
            EXPECT_EQ( results[i].resident, 1u ) << "point " << i;
            EXPECT_EQ( maxChannelDifference( results[i].value, make_float4( 0.0f, 0.0f, 0.0f, 0.0f ) ), 0.0f ) << "point " << i;
        }
        EXPECT_EQ( numReferencedPages( info ), 0u );
    }

    // Through the request passes they are resident at once, and the loader reads nothing for them.
    uint32_t passes = 0;
    sampleVmm( vmmLod_, texture.getId(), outside, passes );
    EXPECT_EQ( passes, 1u );
    EXPECT_EQ( image->getNumTilesRead(), 0u );
    EXPECT_TRUE( image->mipTailReads().empty() );
    EXPECT_EQ( loader_->getStatistics().numTilesRead, 0u );

    // One column of taps inside: the lookup waits for the tile of that column, and for no other.
    const std::vector<SamplePoint> across{ lodPoint( -0.25f / 1024.0f, 0.3f, 0.0f, 1024 ) };
    loader_->launchPrepare( stream_, context_ );
    const std::vector<SampleResult> results = sampleVmmOnce( vmmLod_, texture.getId(), across );
    EXPECT_EQ( results[0].resident, 0u );
    EXPECT_TRUE( isReferenced( pageResourceId( tilePageId( info, 0, 0, 2 ) ) ) );
    EXPECT_EQ( numReferencedPages( info ), 1u );
}

TEST_F( VmmSamplerTest, LookupOutsideABorderTextureNeedsNoCascade )
{
    Options options        = defaultOptions();
    options.enableCascades = true;
    createLoader( options );
    const auto image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeBorder;
    descriptor.addressMode[1] = hipAddressModeBorder;
    const DemandTexture&    texture = loader_->createTexture( image, descriptor );
    const DeviceTextureInfo info    = loadTextureInfo( texture );
    ASSERT_EQ( info.cascadeLevel, 4u ) << "the texture starts with its mip tail only";

    // Level 0 has no pages yet. A lookup outside the texture is zero on every level, so it does not ask for them.
    const std::vector<SamplePoint> outside{ lodPoint( -0.25f, 0.5f, 0.0f, 1024 ), lodPoint( 0.5f, 1.25f, 1.5f, 1024 ) };
    loader_->launchPrepare( stream_, context_ );
    std::vector<SampleResult> results = sampleVmmOnce( vmmLod_, texture.getId(), outside );
    for( size_t i = 0; i < results.size(); ++i )
    {
        EXPECT_EQ( results[i].resident, 1u ) << "point " << i;
        EXPECT_EQ( maxChannelDifference( results[i].value, make_float4( 0.0f, 0.0f, 0.0f, 0.0f ) ), 0.0f ) << "point " << i;
    }
    for( uint32_t level = 0; level < MAX_TILED_MIP_LEVELS; ++level )
        EXPECT_FALSE( isReferenced( cascadeResourceId( texture.getId(), level ) ) ) << "level " << level;

    // A lookup inside does.
    loader_->launchPrepare( stream_, context_ );
    results = sampleVmmOnce( vmmLod_, texture.getId(), { lodPoint( 0.5f, 0.5f, 0.0f, 1024 ) } );
    EXPECT_EQ( results[0].resident, 0u );
    EXPECT_TRUE( isReferenced( cascadeResourceId( texture.getId(), 0 ) ) );
}

TEST_F( VmmSamplerTest, MissingResourcesAreRequestedUntilResident )
{
    createLoader( defaultOptions() );
    const auto           image   = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    const DemandTexture& texture = loader_->createTexture( image, TextureDescriptor{} );
    const std::vector<SamplePoint> points{ pointAt( 0.1f, 0.1f ) };

    // Before the metadata is loaded: not resident, the metadata requested, no page touched.
    loader_->launchPrepare( stream_, context_ );
    std::vector<SampleResult> results = sampleVmmOnce( vmmLod_, texture.getId(), points );
    EXPECT_EQ( results[0].resident, 0u );
    EXPECT_TRUE( isReferenced( textureInfoResourceId( texture.getId() ) ) );
    EXPECT_FALSE( isReferenced( pageResourceId( 0 ) ) );
    EXPECT_EQ( image->getNumTilesRead(), 0u );

    // With the metadata: the tile under the point is requested. 1024x1024 rgba8 has 128x128 tiles.
    const DeviceTextureInfo info = loadTextureInfo( texture );
    loader_->launchPrepare( stream_, context_ );
    results = sampleVmmOnce( vmmLod_, texture.getId(), points );
    EXPECT_EQ( results[0].resident, 0u );
    EXPECT_TRUE( isReferenced( pageResourceId( tilePageId( info, 0, 0, 0 ) ) ) );
    EXPECT_FALSE( isReferenced( pageResourceId( tilePageId( info, 0, 3, 3 ) ) ) );

    // The request passes bring it in.
    uint32_t passes = 0;
    results         = sampleVmm( vmmLod_, texture.getId(), points, passes );
    EXPECT_EQ( results[0].resident, 1u );
    EXPECT_LE( passes, 2u );
    EXPECT_TRUE( isResident( tilePageId( info, 0, 0, 0 ) ) );
    EXPECT_LE( image->getNumTilesRead(), 4u ) << "only the tiles under the point";

    // A texture id past the loader's textures is reported resident, as zero, so that nothing waits for it.
    results = sampleVmmOnce( vmmLod_, texture.getId() + 1, points );
    EXPECT_EQ( results[0].resident, 1u );
    EXPECT_EQ( maxChannelDifference( results[0].value, make_float4( 0.0f, 0.0f, 0.0f, 0.0f ) ), 0.0f );
}

TEST_F( VmmSamplerTest, PreloadedTextureIsSampledAtTheFirstLaunch )
{
    Options options         = defaultOptions();
    options.preloadTextures = true;
    createLoader( options );
    const auto image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    NativeTexture native( *image, hipAddressModeClamp );
    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeClamp;
    descriptor.addressMode[1] = hipAddressModeClamp;
    const DemandTexture& texture = loader_->createTexture( image, descriptor );

    // Levels 4 to 10 of 1024x1024 rgba8 are the mip tail, which is there with the metadata.
    const std::vector<SamplePoint> farPoints = gridPoints( 8, 0.0f, 1.0f, { 4.0f, 7.0f, 10.0f }, 1024 );
    uint32_t                       passes    = 0;
    std::vector<SampleResult>      vmm       = sampleVmm( vmmLod_, texture.getId(), farPoints, passes );
    EXPECT_EQ( passes, 1u );
    expectMatch( farPoints, vmm, sampleNative( nativeLod_, native.get(), farPoints ), filterTolerance );
    EXPECT_EQ( image->getNumTilesRead(), 0u );

    // The first launch that reads finer levels asks for their tiles, without a pass for the metadata before it.
    const std::vector<SamplePoint> nearPoints = gridPoints( 8, 0.0f, 1.0f, { 0.0f, 2.0f }, 1024 );
    vmm                                       = sampleVmm( vmmLod_, texture.getId(), nearPoints, passes );
    EXPECT_EQ( passes, 2u );
    expectMatch( nearPoints, vmm, sampleNative( nativeLod_, native.get(), nearPoints ), filterTolerance );
}

TEST_F( VmmSamplerTest, CascadeTextureIsExtendedBySampling )
{
    Options options        = defaultOptions();
    options.enableCascades = true;
    createLoader( options );
    const auto image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Noise, 0, 4 );
    NativeTexture native( *image, hipAddressModeClamp );
    TextureDescriptor descriptor{};
    descriptor.addressMode[0] = hipAddressModeClamp;
    descriptor.addressMode[1] = hipAddressModeClamp;
    const DemandTexture& texture = loader_->createTexture( image, descriptor );

    // Seen from afar first: the tail serves, and the finer levels have no pages.
    const std::vector<SamplePoint> farPoints = gridPoints( 8, 0.0f, 1.0f, { 7.0f }, 1024 );
    uint32_t                       passes = 0;
    std::vector<SampleResult>      vmm    = sampleVmm( vmmLod_, texture.getId(), farPoints, passes );
    expectMatch( farPoints, vmm, sampleNative( nativeLod_, native.get(), farPoints ), filterTolerance );
    const uint32_t cascadeLevel = readTextureInfo( texture.getId() ).cascadeLevel;
    EXPECT_EQ( cascadeLevel, 4u );

    // Then close up: one more pass for the cascade, then the tiles.
    const std::vector<SamplePoint> nearPoints = gridPoints( 8, 0.0f, 1.0f, { 0.0f, 1.5f }, 1024 );
    vmm                                 = sampleVmm( vmmLod_, texture.getId(), nearPoints, passes );
    EXPECT_LE( passes, 3u );
    expectMatch( nearPoints, vmm, sampleNative( nativeLod_, native.get(), nearPoints ), filterTolerance );
    EXPECT_EQ( readTextureInfo( texture.getId() ).cascadeLevel, 0u );
}

TEST_F( VmmSamplerTest, UdimCellsSampleTheirTextures )
{
    createLoader( defaultOptions() );
    // A 2x2 grid: white, black, grey and an empty cell.
    const std::vector<std::shared_ptr<ImageSource>> cells{ uniformImage( 255 ), uniformImage( 0 ), uniformImage( 128 ), nullptr };
    const DemandTexture& entry = loader_->createUdimTexture( cells, std::vector<TextureDescriptor>( 4 ), 2, 2 );

    // Grid coordinates: cell (u, v) spans [u, u + 1) x [v, v + 1); the entry wraps the grid by default.
    const std::vector<SamplePoint> points{ pointAt( 0.5f, 0.5f ), pointAt( 1.5f, 0.5f ), pointAt( 0.5f, 1.5f ),
                                           pointAt( 1.5f, 1.5f ), pointAt( 2.5f, 0.5f ), pointAt( -0.5f, 1.5f ) };
    const float expected[] = { 1.0f, 0.0f, 128.0f / 255.0f, 0.0f, 1.0f, 0.0f };

    uint32_t                        passes = 0;
    const std::vector<SampleResult> vmm    = sampleVmm( vmmUdim_, entry.getId(), points, passes );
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
    const DemandTexture& entry = loader_->createUdimTexture( cells, std::vector<TextureDescriptor>( 4 ), 2, 1, 2 );

    const std::vector<SamplePoint> points{ pointAt( 0.5f, 0.5f ), pointAt( 1.5f, 0.5f ) };
    uint32_t                       passes = 0;
    std::vector<SampleResult>      vmm    = sampleVmm( vmmUdim_, entry.getId(), points, passes, 0 );
    EXPECT_NEAR( vmm[0].value.x, 1.0f, 1.0f / 255.0f );
    EXPECT_NEAR( vmm[1].value.x, 0.0f, 1.0f / 255.0f );
    vmm = sampleVmm( vmmUdim_, entry.getId(), points, passes, 1 );
    EXPECT_NEAR( vmm[0].value.x, 64.0f / 255.0f, 1.0f / 255.0f );
    EXPECT_NEAR( vmm[1].value.x, 192.0f / 255.0f, 1.0f / 255.0f );

    // A channel the grid does not have samples as zero, resident.
    vmm = sampleVmm( vmmUdim_, entry.getId(), points, passes, 2 );
    EXPECT_EQ( passes, 1u );
    EXPECT_EQ( vmm[0].resident, 1u );
    EXPECT_EQ( vmm[0].value.x, 0.0f );
}

TEST_F( VmmSamplerTest, UdimSamplerReadsAPlainTextureDirectly )
{
    createLoader( defaultOptions() );
    const DemandTexture&           texture = loader_->createTexture( uniformImage( 200 ), TextureDescriptor{} );
    const std::vector<SamplePoint> points{ pointAt( 0.25f, 0.75f ) };
    uint32_t                       passes = 0;
    const std::vector<SampleResult> udim = sampleVmm( vmmUdim_, texture.getId(), points, passes, 3 );
    const std::vector<SampleResult> grad = sampleVmm( vmmGrad_, texture.getId(), points, passes );
    EXPECT_EQ( udim[0].resident, 1u );
    EXPECT_NEAR( udim[0].value.x, 200.0f / 255.0f, 1.0f / 255.0f );
    EXPECT_EQ( maxChannelDifference( udim[0].value, grad[0].value ), 0.0f );
}

}  // namespace hip_demand::vmm::test
