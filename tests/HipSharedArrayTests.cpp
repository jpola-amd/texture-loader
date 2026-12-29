// SPDX-License-Identifier: MIT
// What the hardware loader needs from HIP for the ids of one image: more than one texture object on one HIP array,
// each with its own address modes, filters and sRGB flag, and no pixel memory for the second object.
// The tests make HIP calls only, with no loader. They sample through the kernel of the sampling tests, with a
// table of their own objects in a DeviceContext.
// Each test is a guard: if one fails on a runtime, the ids of one image cannot share their pixels there.
#include "TestUtils.h"
#include "TextureSamplingHarness.h"
#include <DemandLoading/SrgbDecoding.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace hip_demand {
namespace test {
namespace {

using Texel = std::array<float, 4>;

constexpr size_t MiB = 1024 * 1024;
// A texel with no filter and no decoding: the float value, or the byte divided by 255.
constexpr float PlainTolerance = 1e-6f;
// A color channel that the hardware decodes from sRGB, against the table of the 256 codes.
constexpr float SrgbTolerance = 1.0f / 512.0f;

testing::AssertionResult hipOk( hipError_t error, const char* what )
{
    if( error == hipSuccess )
        return testing::AssertionSuccess();
    return testing::AssertionFailure() << what << " failed: " << hipGetErrorString( error ) << " ("
                                       << static_cast<int>( error ) << ")";
}

uint32_t hashOf( uint32_t seed, uint32_t level, uint32_t x, uint32_t y, uint32_t channel )
{
    uint32_t hash = seed * 0x9E3779B9u ^ level * 0x7FEB352Du ^ x * 0x85EBCA6Bu ^ y * 0xC2B2AE35u ^ channel * 0x27D4EB2Fu;
    hash ^= hash >> 15;
    hash *= 0x2C1B3C6Du;
    hash ^= hash >> 12;
    return hash;
}

// The texels of one pixel memory on the host: 4 channels of 8 unsigned bits, or 4 float channels. Each level has
// its own texels, so a sample says which level and which texel it is from.
struct Texels
{
    bool                                    floating = false;
    unsigned int                            width    = 0;
    unsigned int                            height   = 0;
    std::vector<std::vector<unsigned char>> levels;

    unsigned int levelWidth( unsigned int level ) const { return std::max( 1u, width >> level ); }
    unsigned int levelHeight( unsigned int level ) const { return std::max( 1u, height >> level ); }
    size_t       texelBytes() const { return floating ? 4 * sizeof( float ) : 4; }
    size_t       rowBytes( unsigned int level ) const { return levelWidth( level ) * texelBytes(); }

    // The 4 bytes of a texel of an 8-bit pixel memory.
    std::array<uint8_t, 4> codes( unsigned int level, unsigned int x, unsigned int y ) const
    {
        std::array<uint8_t, 4> result{};
        std::memcpy( result.data(), levels[level].data() + ( size_t( y ) * levelWidth( level ) + x ) * 4, 4 );
        return result;
    }

    // What a lookup returns for the texel with no filter and no decoding.
    Texel value( unsigned int level, unsigned int x, unsigned int y ) const
    {
        Texel result{};
        if( floating )
        {
            std::memcpy( result.data(), levels[level].data() + ( size_t( y ) * levelWidth( level ) + x ) * sizeof( Texel ),
                         sizeof( Texel ) );
        }
        else
        {
            const auto bytes = codes( level, x, y );
            for( size_t channel = 0; channel < 4; ++channel )
                result[channel] = static_cast<float>( bytes[channel] ) / 255.0f;
        }
        return result;
    }
};

// Texels from a hash. A float channel is a multiple of 1/64 in -2 to 2, so the mean of 2 or of 4 texels is exact.
Texels makeTexels( bool floating, unsigned int side, unsigned int numLevels, uint32_t seed )
{
    Texels texels;
    texels.floating = floating;
    texels.width = texels.height = side;
    for( unsigned int level = 0; level < numLevels; ++level )
    {
        const unsigned int width  = texels.levelWidth( level );
        const unsigned int height = texels.levelHeight( level );
        auto&              bytes  = texels.levels.emplace_back( size_t( width ) * height * texels.texelBytes() );
        for( unsigned int y = 0; y < height; ++y )
        {
            for( unsigned int x = 0; x < width; ++x )
            {
                for( unsigned int channel = 0; channel < 4; ++channel )
                {
                    const uint32_t hash  = hashOf( seed, level, x, y, channel );
                    const size_t   index = ( size_t( y ) * width + x ) * 4 + channel;
                    if( floating )
                    {
                        const float value = static_cast<float>( hash & 0xffu ) / 64.0f - 2.0f;
                        std::memcpy( bytes.data() + index * sizeof( float ), &value, sizeof( float ) );
                    }
                    else
                    {
                        bytes[index] = static_cast<unsigned char>( hash );
                    }
                }
            }
        }
    }
    return texels;
}

// 8-bit texels of 16 x 16: level 0 has each of the 256 codes in each channel, each channel in another order.
Texels makeCodeTexels( unsigned int numLevels )
{
    Texels texels = makeTexels( false, 16, numLevels, 77 );
    for( unsigned int code = 0; code < 256; ++code )
    {
        unsigned char* texel = texels.levels[0].data() + size_t( code ) * 4;
        texel[0]             = static_cast<unsigned char>( code );
        texel[1]             = static_cast<unsigned char>( 255 - code );
        texel[2]             = static_cast<unsigned char>( code * 7 + 3 );
        texel[3]             = static_cast<unsigned char>( code * 13 + 5 );
    }
    return texels;
}

// One HIP array, or one HIP mipmapped array, with its texels on the device. The allocation and the copies are those
// of the hardware loader.
class DeviceArray
{
  public:
    DeviceArray() = default;
    ~DeviceArray() { EXPECT_TRUE( hipOk( release(), "the free of an array at the end of a test" ) ); }
    DeviceArray( const DeviceArray& )            = delete;
    DeviceArray& operator=( const DeviceArray& ) = delete;

    testing::AssertionResult create( const Texels& texels, bool mipmapped )
    {
        const hipChannelFormatDesc channels = texels.floating ? hipCreateChannelDesc<float4>() : hipCreateChannelDesc<uchar4>();
        floating_ = texels.floating;
        if( mipmapped )
        {
            numLevels_ = static_cast<unsigned int>( texels.levels.size() );
            hipError_t error =
                hipMallocMipmappedArray( &mipmap_, &channels, make_hipExtent( texels.width, texels.height, 0 ), numLevels_ );
            if( error != hipSuccess )
                return hipOk( error, "hipMallocMipmappedArray" );
            for( unsigned int level = 0; level < numLevels_; ++level )
            {
                hipArray_t levelArray = nullptr;
                error                 = hipGetMipmappedArrayLevel( &levelArray, mipmap_, level );
                if( error != hipSuccess )
                    return hipOk( error, "hipGetMipmappedArrayLevel" );
                error = hipMemcpy2DToArray( levelArray, 0, 0, texels.levels[level].data(), texels.rowBytes( level ),
                                            texels.rowBytes( level ), texels.levelHeight( level ), hipMemcpyHostToDevice );
                if( error != hipSuccess )
                    return hipOk( error, "hipMemcpy2DToArray of a level" );
            }
            return testing::AssertionSuccess();
        }
        numLevels_       = 1;
        hipError_t error = hipMallocArray( &array_, &channels, texels.width, texels.height );
        if( error != hipSuccess )
            return hipOk( error, "hipMallocArray" );
        return hipOk( hipMemcpy2DToArray( array_, 0, 0, texels.levels[0].data(), texels.rowBytes( 0 ),
                                          texels.rowBytes( 0 ), texels.height, hipMemcpyHostToDevice ),
                      "hipMemcpy2DToArray" );
    }

    // Frees the array. The caller destroyed each object of it before.
    hipError_t release()
    {
        if( mipmap_ )
        {
            const hipError_t error = hipFreeMipmappedArray( mipmap_ );
            if( error != hipSuccess )
                return error;
            mipmap_ = nullptr;
        }
        if( array_ )
        {
            const hipError_t error = hipFreeArray( array_ );
            if( error != hipSuccess )
                return error;
            array_ = nullptr;
        }
        return hipSuccess;
    }

    hipResourceDesc resource() const
    {
        hipResourceDesc resource{};
        if( mipmap_ )
        {
            resource.resType           = hipResourceTypeMipmappedArray;
            resource.res.mipmap.mipmap = mipmap_;
        }
        else
        {
            resource.resType         = hipResourceTypeArray;
            resource.res.array.array = array_;
        }
        return resource;
    }

    bool         mipmapped() const { return mipmap_ != nullptr; }
    bool         floating() const { return floating_; }
    unsigned int numLevels() const { return numLevels_; }
    // The handle of the array, for a comparison with the resource of a texture object.
    const void* handle() const
    {
        return mipmap_ ? static_cast<const void*>( mipmap_ ) : static_cast<const void*>( array_ );
    }

  private:
    hipArray_t          array_     = nullptr;
    hipMipmappedArray_t mipmap_    = nullptr;
    unsigned int        numLevels_ = 0;
    bool                floating_  = false;
};

// The fields of a texture descriptor of the loader that a texture object has.
struct Modes
{
    hipTextureAddressMode address0   = hipAddressModeWrap;
    hipTextureAddressMode address1   = hipAddressModeWrap;
    hipTextureFilterMode  filter     = hipFilterModePoint;
    hipTextureFilterMode  mipFilter  = hipFilterModePoint;
    bool                  normalized = true;
    bool                  sRGB       = false;
    unsigned int          anisotropy = TextureDescriptor{}.maxAnisotropy;
};

Modes modesOf( hipTextureAddressMode address0, hipTextureAddressMode address1, hipTextureFilterMode filter = hipFilterModePoint )
{
    Modes modes;
    modes.address0 = address0;
    modes.address1 = address1;
    modes.filter   = filter;
    return modes;
}

const char* nameOf( hipTextureAddressMode mode )
{
    return mode == hipAddressModeWrap   ? "wrap" :
           mode == hipAddressModeClamp  ? "clamp" :
           mode == hipAddressModeMirror ? "mirror" :
                                          "border";
}

std::string nameOf( const Modes& modes )
{
    std::ostringstream text;
    text << nameOf( modes.address0 ) << '/' << nameOf( modes.address1 )
         << ( modes.filter == hipFilterModePoint ? " point" : " linear" )
         << ( modes.mipFilter == hipFilterModePoint ? " mip-point" : " mip-linear" )
         << ( modes.normalized ? "" : " not-normalized" ) << ( modes.sRGB ? " sRGB" : "" );
    return text.str();
}

// The HIP descriptor of an object, as the hardware loader fills it: the read mode is that of the texels, the sRGB flag
// is for 8-bit texels only, the mip fields are for a mipmapped array only, and the anisotropy is that of the
// descriptor of the client, by default that of TextureDescriptor, 16. The host reference does not depend on it: an
// explicit LOD takes no anisotropy, and the gradient lookups of these tests have an isotropic footprint.
hipTextureDesc textureDescOf( const Modes& modes, const DeviceArray& array )
{
    static_assert( TextureDescriptor{}.maxAnisotropy == 16 );
    hipTextureDesc desc{};
    desc.maxAnisotropy    = modes.anisotropy;
    desc.addressMode[0]   = modes.address0;
    desc.addressMode[1]   = modes.address1;
    desc.filterMode       = modes.filter;
    desc.readMode         = array.floating() ? hipReadModeElementType : hipReadModeNormalizedFloat;
    desc.normalizedCoords = modes.normalized ? 1 : 0;
    desc.sRGB             = modes.sRGB && !array.floating() ? 1 : 0;
    if( array.mipmapped() )
    {
        desc.maxMipmapLevelClamp = static_cast<float>( array.numLevels() - 1 );
        desc.minMipmapLevelClamp = 0;
        desc.mipmapFilterMode    = modes.mipFilter;
    }
    return desc;
}

// The texture objects of a test, and their table on the device. The index of an object is its texture id in a
// lookup. An index with no object has no resident bit, and sample() of the fixture refuses a lookup with it: no
// lookup reads an object that was destroyed.
class ObjectTable
{
  public:
    static constexpr uint32_t RequestCapacity = 16;

    ObjectTable() = default;
    ~ObjectTable() { EXPECT_TRUE( release() ); }
    ObjectTable( const ObjectTable& )            = delete;
    ObjectTable& operator=( const ObjectTable& ) = delete;

    testing::AssertionResult allocate( uint32_t capacity )
    {
        objects_.assign( capacity, hipTextureObject_t{} );
        const size_t words = capacity / 32 + 1;
        hipError_t   error = hipMalloc( &deviceObjects_, capacity * sizeof( TextureObject ) );
        if( error == hipSuccess )
            error = hipMalloc( &deviceFlags_, words * sizeof( uint32_t ) );
        // The request list of a loader: no lookup of these tests writes it, because each lookup names a live object.
        if( error == hipSuccess )
            error = hipMalloc( &deviceRequests_, ( RequestCapacity + 2 ) * sizeof( uint32_t ) );
        if( error == hipSuccess )
            error = hipMemset( deviceRequests_, 0, ( RequestCapacity + 2 ) * sizeof( uint32_t ) );
        if( error != hipSuccess )
            return hipOk( error, "the device memory of the object table" );
        return upload();
    }

    // Makes a texture object on the array and puts it at the index, which must be free. Returns the error of HIP:
    // the entry stays empty for an object that HIP did not make.
    hipError_t tryCreate( const DeviceArray& array, const Modes& modes, uint32_t index )
    {
        const hipResourceDesc resource = array.resource();
        const hipTextureDesc  desc     = textureDescOf( modes, array );
        hipTextureObject_t    object{};
        const hipError_t      error = hipCreateTextureObject( &object, &resource, &desc, nullptr );
        if( error == hipSuccess )
        {
            objects_[index] = object;
            dirty_          = true;
        }
        return error;
    }

    // The same, as an assertion.
    testing::AssertionResult create( const DeviceArray& array, const Modes& modes, uint32_t index )
    {
        if( index >= objects_.size() || objects_[index] )
            return testing::AssertionFailure() << "the index " << index << " is not free";
        const hipError_t error = tryCreate( array, modes, index );
        if( error != hipSuccess )
        {
            return testing::AssertionFailure()
                   << "hipCreateTextureObject failed for the object " << index << " (" << nameOf( modes )
                   << "): " << hipGetErrorString( error ) << " (" << static_cast<int>( error ) << ")";
        }
        return testing::AssertionSuccess();
    }

    // Destroys the object of the index. The entry of the table is empty after it.
    testing::AssertionResult destroy( uint32_t index )
    {
        if( index >= objects_.size() || !objects_[index] )
            return testing::AssertionFailure() << "the index " << index << " has no object";
        const hipError_t error = hipDestroyTextureObject( objects_[index] );
        if( error != hipSuccess )
            return hipOk( error, "hipDestroyTextureObject" );
        objects_[index] = hipTextureObject_t{};
        dirty_          = true;
        return testing::AssertionSuccess();
    }

    // Copies the table and the resident bits to the device.
    testing::AssertionResult upload()
    {
        std::vector<TextureObject> table( objects_.size() );
        std::vector<uint32_t>      flags( objects_.size() / 32 + 1, 0u );
        for( size_t index = 0; index < objects_.size(); ++index )
        {
            table[index] = reinterpret_cast<TextureObject>( objects_[index] );
            if( objects_[index] )
                flags[index / 32] |= 1u << ( index % 32 );
        }
        hipError_t error = hipSuccess;
        if( !table.empty() )
            error = hipMemcpy( deviceObjects_, table.data(), table.size() * sizeof( TextureObject ), hipMemcpyHostToDevice );
        if( error == hipSuccess )
            error = hipMemcpy( deviceFlags_, flags.data(), flags.size() * sizeof( uint32_t ), hipMemcpyHostToDevice );
        if( error != hipSuccess )
            return hipOk( error, "the copy of the object table" );
        dirty_ = false;
        return testing::AssertionSuccess();
    }

    testing::AssertionResult release()
    {
        testing::AssertionResult result = testing::AssertionSuccess();
        for( size_t index = 0; index < objects_.size(); ++index )
        {
            if( !objects_[index] )
                continue;
            const hipError_t error = hipDestroyTextureObject( objects_[index] );
            if( error != hipSuccess && result )
                result = hipOk( error, "hipDestroyTextureObject at the end of a test" );
            objects_[index] = hipTextureObject_t{};
        }
        const auto freeDevice = [&result]( void* pointer ) {
            if( !pointer )
                return;
            const hipError_t error = hipFree( pointer );
            if( error != hipSuccess && result )
                result = hipOk( error, "hipFree of the object table" );
        };
        freeDevice( deviceObjects_ );
        freeDevice( deviceFlags_ );
        freeDevice( deviceRequests_ );
        deviceObjects_  = nullptr;
        deviceFlags_    = nullptr;
        deviceRequests_ = nullptr;
        return result;
    }

    bool               live( uint32_t index ) const { return index < objects_.size() && objects_[index]; }
    bool               dirty() const { return dirty_; }
    hipTextureObject_t object( uint32_t index ) const { return objects_[index]; }
    size_t             liveCount() const
    {
        return static_cast<size_t>( std::count_if( objects_.begin(), objects_.end(), []( hipTextureObject_t object ) {
            return object != hipTextureObject_t{};
        } ) );
    }

    DeviceContextBlock block() const
    {
        DeviceContext context{};
        context.residentFlags   = deviceFlags_;
        context.textures        = deviceObjects_;
        context.requestCount    = deviceRequests_;
        context.requestOverflow = deviceRequests_ + 1;
        context.requests        = deviceRequests_ + 2;
        context.maxTextures     = static_cast<uint32_t>( objects_.size() );
        context.maxRequests     = RequestCapacity;
        return blockWith( context );
    }

  private:
    std::vector<hipTextureObject_t> objects_;
    TextureObject*                  deviceObjects_  = nullptr;
    uint32_t*                       deviceFlags_    = nullptr;
    uint32_t*                       deviceRequests_ = nullptr;
    bool                            dirty_          = false;
};

// False for a coordinate outside the level with the border mode.
bool addressTexel( int& coordinate, int extent, hipTextureAddressMode mode )
{
    switch( mode )
    {
        case hipAddressModeWrap:
            coordinate = ( ( coordinate % extent ) + extent ) % extent;
            return true;
        case hipAddressModeMirror: {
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

// One expected sample, with the tolerance of each channel.
struct Expected
{
    Texel value{};
    Texel tolerance{ PlainTolerance, PlainTolerance, PlainTolerance, PlainTolerance };
};

// The host reference of a lookup at a whole level: the address mode of each axis, the border of zeros, the point or
// the linear filter, and the sRGB table for the color channels of 8-bit texels of an object with the sRGB flag.
// u and v are in texels of the level for an object whose coordinates are not normalized.
Expected referenceOf( const Texels& texels, const Modes& modes, unsigned int level, float u, float v )
{
    const int  width   = static_cast<int>( texels.levelWidth( level ) );
    const int  height  = static_cast<int>( texels.levelHeight( level ) );
    const bool decodes = modes.sRGB && !texels.floating;
    const auto texel   = [&]( int x, int y ) {
        std::array<double, 4> result{};
        if( !addressTexel( x, width, modes.address0 ) || !addressTexel( y, height, modes.address1 ) )
            return result;
        const Texel plain = texels.value( level, static_cast<unsigned int>( x ), static_cast<unsigned int>( y ) );
        for( size_t channel = 0; channel < 4; ++channel )
            result[channel] = plain[channel];
        if( decodes )
        {
            const auto codes = texels.codes( level, static_cast<unsigned int>( x ), static_cast<unsigned int>( y ) );
            for( size_t channel = 0; channel < 3; ++channel )
                result[channel] = detail::SRGB8_TO_LINEAR[codes[channel]];
        }
        return result;
    };
    const double x = modes.normalized ? double( u ) * width : double( u );
    const double y = modes.normalized ? double( v ) * height : double( v );
    Expected     expected;
    if( decodes )
        expected.tolerance = { SrgbTolerance, SrgbTolerance, SrgbTolerance, PlainTolerance };
    std::array<double, 4> value{};
    if( modes.filter == hipFilterModePoint )
    {
        value = texel( static_cast<int>( std::floor( x ) ), static_cast<int>( std::floor( y ) ) );
    }
    else
    {
        const double fx = x - 0.5, fy = y - 0.5;
        const int    ix = static_cast<int>( std::floor( fx ) ), iy = static_cast<int>( std::floor( fy ) );
        const double wx = fx - ix, wy = fy - iy;
        const auto   a = texel( ix, iy ), b = texel( ix + 1, iy ), c = texel( ix, iy + 1 ), d = texel( ix + 1, iy + 1 );
        for( size_t channel = 0; channel < 4; ++channel )
            value[channel] = ( 1 - wy ) * ( ( 1 - wx ) * a[channel] + wx * b[channel] )
                             + wy * ( ( 1 - wx ) * c[channel] + wx * d[channel] );
    }
    for( size_t channel = 0; channel < 4; ++channel )
        expected.value[channel] = static_cast<float>( value[channel] );
    return expected;
}

Texel components( const float4& value )
{
    return { value.x, value.y, value.z, value.w };
}

// A point of a lookup, in the coordinates of the object.
struct Point
{
    float u = 0;
    float v = 0;
};

// Centers of texels of a level, on three widths of the level: inside 0 to 1, and outside it on both sides. Each
// column and each row of the three widths has a point. The offset moves a point off the center, in texels: 0.5 is a
// corner between four texels.
std::vector<Point> pointsOf( const Texels& texels, unsigned int level, bool normalized = true, float offsetX = 0, float offsetY = 0 )
{
    const int          width  = static_cast<int>( texels.levelWidth( level ) );
    const int          height = static_cast<int>( texels.levelHeight( level ) );
    std::vector<Point> points;
    const auto         add = [&]( int x, int y ) {
        const float texelX = static_cast<float>( x ) + 0.5f + offsetX;
        const float texelY = static_cast<float>( y ) + 0.5f + offsetY;
        points.push_back( normalized ? Point{ texelX / static_cast<float>( width ), texelY / static_cast<float>( height ) } :
                                               Point{ texelX, texelY } );
    };
    for( int x = -width; x < 2 * width; ++x )
        add( x, ( ( x + width ) * 5 + 3 ) % ( 3 * height ) - height );
    for( int y = -height; y < 2 * height; ++y )
        add( ( ( y + height ) * 7 + 1 ) % ( 3 * width ) - width, y );
    return points;
}

SamplingInput lodLookup( uint32_t index, Point point, float lod )
{
    SamplingInput input;
    input.textureId = index;
    input.path      = SamplingPath::Lod;
    input.u         = point.u;
    input.v         = point.v;
    input.lod       = lod;
    return input;
}

// A lookup with gradients whose footprint is 2^lod texels of level 0 on each axis.
SamplingInput gradientLookup( uint32_t index, Point point, float lod, const Texels& texels )
{
    SamplingInput input = lodLookup( index, point, lod );
    input.path          = SamplingPath::Gradient;
    input.ddx           = make_float2( std::exp2( lod ) / static_cast<float>( texels.width ), 0 );
    input.ddy           = make_float2( 0, std::exp2( lod ) / static_cast<float>( texels.height ) );
    return input;
}

// The lookups whose sample is not the expected one, with the text of the first ones.
struct Mismatch
{
    size_t      count = 0;
    std::string text;
};

Mismatch compare( const std::vector<SamplingInput>& inputs, const std::vector<SamplingResult>& results, const std::vector<Expected>& expected )
{
    Mismatch           mismatch;
    std::ostringstream text;
    if( results.size() != expected.size() || inputs.size() != expected.size() )
    {
        mismatch.count = std::max( results.size(), expected.size() );
        mismatch.text  = "the number of the samples is not the number of the lookups";
        return mismatch;
    }
    for( size_t i = 0; i < results.size(); ++i )
    {
        const Texel actual = components( results[i].value );
        bool        wrong  = results[i].resident != 1;
        for( size_t channel = 0; channel < 4; ++channel )
            wrong |= !std::isfinite( actual[channel] )
                     || std::fabs( actual[channel] - expected[i].value[channel] ) > expected[i].tolerance[channel];
        if( !wrong )
            continue;
        if( mismatch.count < 4 )
        {
            text << std::setprecision( 9 ) << "\n  lookup " << i << " object " << inputs[i].textureId
                 << " u=" << inputs[i].u << " v=" << inputs[i].v << " lod=" << inputs[i].lod << ": sample (" << actual[0]
                 << ", " << actual[1] << ", " << actual[2] << ", " << actual[3] << "), expected (" << expected[i].value[0]
                 << ", " << expected[i].value[1] << ", " << expected[i].value[2] << ", " << expected[i].value[3] << ")";
        }
        ++mismatch.count;
    }
    mismatch.text = text.str();
    return mismatch;
}

// The number of the lookups whose two samples do not have the same bits.
size_t differentBits( const std::vector<SamplingResult>& a, const std::vector<SamplingResult>& b )
{
    if( a.size() != b.size() )
        return std::max( a.size(), b.size() );
    size_t count = 0;
    for( size_t i = 0; i < a.size(); ++i )
        count += std::memcmp( &a[i].value, &b[i].value, sizeof( float4 ) ) != 0 || a[i].resident != b[i].resident ? 1 : 0;
    return count;
}

// The number of the lookups whose two samples differ by more than the value in a channel.
size_t differentSamples( const std::vector<SamplingResult>& a, const std::vector<SamplingResult>& b, float by = 1e-3f )
{
    size_t count = 0;
    for( size_t i = 0; i < a.size() && i < b.size(); ++i )
    {
        const Texel first = components( a[i].value ), second = components( b[i].value );
        bool        different = false;
        for( size_t channel = 0; channel < 4; ++channel )
            different |= std::fabs( first[channel] - second[channel] ) > by;
        count += different ? 1 : 0;
    }
    return count;
}

const char* kindOf( bool mipmapped, bool floating )
{
    return mipmapped ? ( floating ? "a mipmapped array, float texels" : "a mipmapped array, 8-bit texels" ) :
                       ( floating ? "a plain array, float texels" : "a plain array, 8-bit texels" );
}

// The free memory of the device, after each queued HIP call is done.
testing::AssertionResult freeMemory( size_t& free )
{
    size_t     total = 0;
    hipError_t error = hipDeviceSynchronize();
    if( error == hipSuccess )
        error = hipMemGetInfo( &free, &total );
    return hipOk( error, "hipMemGetInfo" );
}

class HipSharedArrayTest : public HipTestFixture
{
  protected:
    void SetUp() override
    {
        HipTestFixture::SetUp();
        if( HasFatalFailure() )
            return;
        std::filesystem::path path;
        ASSERT_NO_THROW( path = samplingModulePath() );
        ASSERT_EQ( harness_.open( path ), hipSuccess ) << "the HIP module of the sampling tests did not load";
    }
    void TearDown() override
    {
        EXPECT_EQ( harness_.close(), hipSuccess );
        HipTestFixture::TearDown();
    }

    // The lookups through the objects of the table, in launches of 256 lookups at the most. A lookup with an index
    // that has no object is refused on the host.
    testing::AssertionResult sample( ObjectTable& table, const std::vector<SamplingInput>& inputs, std::vector<SamplingResult>& results )
    {
        results.clear();
        for( const SamplingInput& input : inputs )
        {
            if( !table.live( input.textureId ) )
                return testing::AssertionFailure() << "a lookup names the index " << input.textureId << ", which has no object";
        }
        if( table.dirty() )
        {
            const testing::AssertionResult uploaded = table.upload();
            if( !uploaded )
                return uploaded;
        }
        const DeviceContextBlock block = table.block();
        for( size_t begin = 0; begin < inputs.size(); begin += TextureSamplingHarness::MaxSamples )
        {
            const size_t end = std::min( inputs.size(), begin + TextureSamplingHarness::MaxSamples );
            const std::vector<SamplingInput> part( inputs.begin() + begin, inputs.begin() + end );
            std::vector<SamplingResult>      samples;
            const hipError_t                 error = harness_.sample( block, part, samples );
            if( error != hipSuccess )
                return hipOk( error, "the launch of the lookups" );
            results.insert( results.end(), samples.begin(), samples.end() );
        }
        return testing::AssertionSuccess();
    }

    // Lookups of the object at the points, each at a whole level, and what the host reference gives for them.
    static void addLookups( uint32_t                    index,
                            const Texels&               texels,
                            const Modes&                modes,
                            unsigned int                level,
                            const std::vector<Point>&   points,
                            std::vector<SamplingInput>& inputs,
                            std::vector<Expected>&      expected )
    {
        for( const Point& point : points )
        {
            inputs.push_back( lodLookup( index, point, static_cast<float>( level ) ) );
            expected.push_back( referenceOf( texels, modes, level, point.u, point.v ) );
        }
    }

    // Samples the object at centers of texels inside and outside 0 to 1, at the level 0 and for a mipmapped array at
    // the level 1, and compares with the host reference of its modes.
    testing::AssertionResult samplesRight( ObjectTable&                 table,
                                           uint32_t                     index,
                                           const Texels&                texels,
                                           const Modes&                 modes,
                                           bool                         mipmapped,
                                           std::vector<SamplingResult>* samples = nullptr )
    {
        std::vector<SamplingInput> inputs;
        std::vector<Expected>      expected;
        addLookups( index, texels, modes, 0, pointsOf( texels, 0, modes.normalized ), inputs, expected );
        if( mipmapped && modes.normalized )
            addLookups( index, texels, modes, 1, pointsOf( texels, 1 ), inputs, expected );
        std::vector<SamplingResult>    results;
        const testing::AssertionResult sampled = sample( table, inputs, results );
        if( !sampled )
            return sampled;
        if( samples )
            *samples = results;
        const Mismatch mismatch = compare( inputs, results, expected );
        if( mismatch.count )
        {
            return testing::AssertionFailure()
                   << mismatch.count << " of " << inputs.size() << " lookups of the object " << index << " ("
                   << nameOf( modes ) << ") are not the host reference:" << mismatch.text;
        }
        return testing::AssertionSuccess();
    }

    TextureSamplingHarness harness_;
};

// Two objects on one array, alive at one time. Each samples with its own address modes, its own filter and its own
// kind of coordinates, and each is equal to the host reference of its modes.
TEST_F( HipSharedArrayTest, TwoObjectsOnOneArraySampleWithTheirOwnModes )
{
    for( bool mipmapped : { false, true } )
    {
        for( bool floating : { false, true } )
        {
            SCOPED_TRACE( kindOf( mipmapped, floating ) );
            const Texels texels = makeTexels( floating, 8, mipmapped ? 4 : 1, 11 );
            DeviceArray  shared;
            ASSERT_TRUE( shared.create( texels, mipmapped ) );

            // Each pair: the lookups are at centers of texels, but for the pair with the linear filter. Its
            // lookups are a quarter of a texel off the center on each axis: the linear filter has the weights 1/4
            // and 3/4 there, and the point filter is not at the edge of a texel.
            struct Pair
            {
                const char* name;
                Modes       a;
                Modes       b;
                float       offsetX;
                float       offsetY;
            };
            Modes notNormalized      = modesOf( hipAddressModeClamp, hipAddressModeClamp );
            notNormalized.normalized = false;
            const Pair pairs[]       = {
                { "wrap and clamp", modesOf( hipAddressModeWrap, hipAddressModeWrap ),
                        modesOf( hipAddressModeClamp, hipAddressModeClamp ), 0, 0 },
                { "mirror and border", modesOf( hipAddressModeMirror, hipAddressModeMirror ),
                        modesOf( hipAddressModeBorder, hipAddressModeBorder ), 0, 0 },
                { "the linear filter and the point filter", modesOf( hipAddressModeWrap, hipAddressModeWrap, hipFilterModeLinear ),
                        modesOf( hipAddressModeWrap, hipAddressModeWrap ), 0.25f, 0.25f },
                { "coordinates that are not normalized, and normalized ones", notNormalized,
                        modesOf( hipAddressModeClamp, hipAddressModeClamp ), 0, 0 },
            };
            for( const Pair& pair : pairs )
            {
                SCOPED_TRACE( pair.name );
                ObjectTable table;
                ASSERT_TRUE( table.allocate( 2 ) );
                // The object B is made first, so the object A is the second object of the array.
                ASSERT_TRUE( table.create( shared, pair.b, 1 ) );
                if( mipmapped && !pair.a.normalized )
                {
                    // A runtime can refuse an object with coordinates that are not normalized on a mipmapped array.
                    // The test makes the object alone on an array of its own, and then as the second object of the
                    // shared array. HIP must do the same for both. If it refuses both with the same error, that is a
                    // fact of the runtime with and without a shared array: the test prints it and goes on. If HIP
                    // makes both, the test compares the object with its host reference, as for each other pair.
                    DeviceArray alone;
                    ASSERT_TRUE( alone.create( texels, true ) );
                    ObjectTable aloneTable;
                    ASSERT_TRUE( aloneTable.allocate( 1 ) );
                    const hipError_t onAlone  = aloneTable.tryCreate( alone, pair.a, 0 );
                    const hipError_t onShared = table.tryCreate( shared, pair.a, 0 );
                    ASSERT_EQ( onShared, onAlone )
                        << "HIP does not do the same for the object on the shared array (" << hipGetErrorString( onShared )
                        << ") and for the same object alone on an array of its own (" << hipGetErrorString( onAlone ) << ")";
                    if( onShared != hipSuccess )
                    {
                        std::cout << "GATE FACT: HIP refuses an object with coordinates that are not normalized on "
                                  << kindOf( mipmapped, floating )
                                  << ", alone on its array and as the second object of a "
                                     "shared array, with the same error: "
                                  << hipGetErrorString( onShared ) << " (" << static_cast<int>( onShared ) << ")\n";
                        RecordProperty( "not_normalized_on_a_mipmapped_array_refused", static_cast<int>( onShared ) );
                        EXPECT_TRUE( samplesRight( table, 1, texels, pair.b, mipmapped ) )
                            << "the object with normalized coordinates, after HIP refused the other object of its "
                               "array";
                        continue;
                    }
                }
                else
                {
                    ASSERT_TRUE( table.create( shared, pair.a, 0 ) );
                }
                ASSERT_NE( table.object( 0 ), table.object( 1 ) );

                // Both objects get the same numbers as coordinates. A lookup at a level above 0 is for an object
                // with normalized coordinates only.
                std::vector<SamplingInput> inputsA, inputsB;
                std::vector<Expected>      expectedA, expectedB;
                const unsigned int         levels = mipmapped && pair.a.normalized ? 2 : 1;
                for( unsigned int level = 0; level < levels; ++level )
                {
                    const auto points = pointsOf( texels, level, pair.a.normalized, pair.offsetX, pair.offsetY );
                    addLookups( 0, texels, pair.a, level, points, inputsA, expectedA );
                    addLookups( 1, texels, pair.b, level, points, inputsB, expectedB );
                }
                std::vector<SamplingResult> resultsA, resultsB;
                ASSERT_TRUE( sample( table, inputsA, resultsA ) );
                ASSERT_TRUE( sample( table, inputsB, resultsB ) );
                const Mismatch wrongA = compare( inputsA, resultsA, expectedA );
                const Mismatch wrongB = compare( inputsB, resultsB, expectedB );
                EXPECT_EQ( wrongA.count, 0u )
                    << "the object " << nameOf( pair.a ) << " is not its host reference:" << wrongA.text;
                EXPECT_EQ( wrongB.count, 0u )
                    << "the object " << nameOf( pair.b ) << " is not its host reference:" << wrongB.text;
                // The two objects differ where their references differ, and nowhere else.
                size_t referencesDiffer = 0;
                for( size_t i = 0; i < expectedA.size(); ++i )
                {
                    bool different = false;
                    for( size_t channel = 0; channel < 4; ++channel )
                        different |= std::fabs( expectedA[i].value[channel] - expectedB[i].value[channel] ) > 1e-3f;
                    referencesDiffer += different ? 1 : 0;
                }
                const size_t samplesDiffer = differentSamples( resultsA, resultsB );
                EXPECT_GT( samplesDiffer, 0u ) << "the two objects of one array sample the same";
                EXPECT_EQ( samplesDiffer, referencesDiffer );
                std::cout << "GATE two objects, " << kindOf( mipmapped, floating ) << ", " << pair.name << ": "
                          << inputsA.size() << " lookups of each object, wrong " << wrongA.count << " and "
                          << wrongB.count << ", the two differ in " << samplesDiffer << " lookups (the references in "
                          << referencesDiffer << ")\n";
            }

            // Two address modes on the two axes of one object. Each object of the shared array is compared with a
            // standalone object: an object alone on an array of its own with the same texels and the same descriptor.
            // If the two are equal and both differ from the host reference, HIP on this runtime does not obey the two
            // modes with or without a shared array. That is a fact of the runtime, older than the shared arrays, and
            // the test prints it and goes on.
            const Modes twoAxes[] = { modesOf( hipAddressModeWrap, hipAddressModeClamp ),
                                      modesOf( hipAddressModeMirror, hipAddressModeBorder ) };
            DeviceArray alone[2];
            ObjectTable table;
            ASSERT_TRUE( table.allocate( 4 ) );
            for( uint32_t i = 0; i < 2; ++i )
            {
                ASSERT_TRUE( alone[i].create( texels, mipmapped ) );
                ASSERT_TRUE( table.create( shared, twoAxes[i], i ) );
                ASSERT_TRUE( table.create( alone[i], twoAxes[i], 2 + i ) );
            }
            for( uint32_t i = 0; i < 2; ++i )
            {
                SCOPED_TRACE( nameOf( twoAxes[i] ) );
                std::vector<SamplingInput> inputs, inputsAlone;
                std::vector<Expected>      expected, unused;
                for( unsigned int level = 0; level < ( mipmapped ? 2u : 1u ); ++level )
                {
                    addLookups( i, texels, twoAxes[i], level, pointsOf( texels, level ), inputs, expected );
                    addLookups( 2 + i, texels, twoAxes[i], level, pointsOf( texels, level ), inputsAlone, unused );
                }
                std::vector<SamplingResult> results, resultsAlone;
                ASSERT_TRUE( sample( table, inputs, results ) );
                ASSERT_TRUE( sample( table, inputsAlone, resultsAlone ) );
                ASSERT_EQ( differentBits( results, resultsAlone ), 0u )
                    << "the object on the shared array does not sample as the same object alone on an array of its own";
                const Mismatch wrong = compare( inputs, results, expected );
                std::cout << "GATE two address modes on the two axes, " << kindOf( mipmapped, floating ) << ", "
                          << nameOf( twoAxes[i] ) << ": " << inputs.size()
                          << " lookups, bit-equal to the standalone object, not the host reference in " << wrong.count
                          << " lookups\n";
                if( wrong.count )
                {
                    std::cout << "GATE FACT: HIP does not obey two address modes on the two axes on this runtime, with "
                                 "and without a "
                                 "shared array ("
                              << nameOf( twoAxes[i] ) << ", " << kindOf( mipmapped, floating ) << "):" << wrong.text << '\n';
                    RecordProperty( "two_axes_not_the_host_reference", static_cast<int>( wrong.count ) );
                }
            }
            // The two objects of the shared array differ from each other.
            {
                std::vector<SamplingInput> inputsA, inputsB;
                std::vector<Expected>      unused;
                addLookups( 0, texels, twoAxes[0], 0, pointsOf( texels, 0 ), inputsA, unused );
                addLookups( 1, texels, twoAxes[1], 0, pointsOf( texels, 0 ), inputsB, unused );
                std::vector<SamplingResult> resultsA, resultsB;
                ASSERT_TRUE( sample( table, inputsA, resultsA ) );
                ASSERT_TRUE( sample( table, inputsB, resultsB ) );
                EXPECT_GT( differentSamples( resultsA, resultsB ), 0u );
            }
        }
    }
}

// Two objects with other mip filters on one mipmapped array, alive at one time, at a level between two levels. The
// test has no ideal reference: this card does not blend two levels as an ideal filter does. Each object is
// bit-equal to a standalone object with the same descriptor.
// The objects have anisotropy 1: with an anisotropy above 1 and a linear min and mag filter, the driver sharpens the
// blend of two levels, so that at the levels 0.25 and 0.75 the point and the linear mip filter sample the same.
TEST_F( HipSharedArrayTest, TwoObjectsWithOtherMipFiltersOnOneMipmappedArray )
{
    const float lods[] = { 0.25f, 0.5f, 0.75f, 1.5f };
    for( bool floating : { false, true } )
    {
        const Texels texels = makeTexels( floating, 16, 5, 23 );
        DeviceArray  shared, aloneA, aloneB;
        ASSERT_TRUE( shared.create( texels, true ) );
        ASSERT_TRUE( aloneA.create( texels, true ) );
        ASSERT_TRUE( aloneB.create( texels, true ) );
        for( hipTextureFilterMode filter : { hipFilterModeLinear, hipFilterModePoint } )
        {
            SCOPED_TRACE( testing::Message() << kindOf( true, floating ) << ", filter "
                                             << ( filter == hipFilterModePoint ? "point" : "linear" ) );
            Modes a      = modesOf( hipAddressModeWrap, hipAddressModeWrap, filter );
            a.anisotropy = 1;
            Modes b      = a;
            a.mipFilter  = hipFilterModePoint;
            b.mipFilter = hipFilterModeLinear;
            ObjectTable table;
            ASSERT_TRUE( table.allocate( 4 ) );
            ASSERT_TRUE( table.create( shared, a, 0 ) );
            ASSERT_TRUE( table.create( shared, b, 1 ) );
            ASSERT_TRUE( table.create( aloneA, a, 2 ) );
            ASSERT_TRUE( table.create( aloneB, b, 3 ) );

            // For each object: the lookups with a level, and then the lookups with gradients, in the order of lods.
            const std::vector<Point> points  = pointsOf( texels, 1, true, 0.25f, 0.25f );
            const auto               lookups = [&]( uint32_t index ) {
                std::vector<SamplingInput> inputs;
                for( float lod : lods )
                {
                    for( const Point& point : points )
                        inputs.push_back( lodLookup( index, point, lod ) );
                }
                for( float lod : lods )
                {
                    for( const Point& point : points )
                        inputs.push_back( gradientLookup( index, point, lod, texels ) );
                }
                return inputs;
            };
            std::vector<SamplingResult> results[4];
            for( uint32_t index = 0; index < 4; ++index )
                ASSERT_TRUE( sample( table, lookups( index ), results[index] ) );
            EXPECT_EQ( differentBits( results[0], results[2] ), 0u )
                << "the object with the point mip filter on the shared array is not bit-equal to the standalone object";
            EXPECT_EQ( differentBits( results[1], results[3] ), 0u ) << "the object with the linear mip filter on the "
                                                                        "shared array is not bit-equal to the "
                                                                        "standalone object";
            // The two mip filters differ at each of the levels, for the lookups with a level and with gradients.
            const size_t perLod = points.size();
            for( size_t group = 0; group < 2 * std::size( lods ); ++group )
            {
                size_t different = 0;
                for( size_t i = group * perLod; i < ( group + 1 ) * perLod; ++i )
                    different += std::memcmp( &results[0][i].value, &results[1][i].value, sizeof( float4 ) ) != 0 ? 1 : 0;
                EXPECT_GT( different, 0u )
                    << ( group < std::size( lods ) ? "the lookups with the level " : "the lookups with gradients for the level " )
                    << lods[group % std::size( lods )] << ": the point and the linear mip filter sample the same";
                std::cout << "GATE two mip filters, " << kindOf( true, floating ) << ", filter "
                          << ( filter == hipFilterModePoint ? "point" : "linear" ) << ", "
                          << ( group < std::size( lods ) ? "level " : "gradients for the level " )
                          << lods[group % std::size( lods )] << ": " << different << " of " << perLod
                          << " lookups differ between the two mip filters\n";
            }
        }
    }
}

// 256 objects on one array, alive at one time, with the 4 address modes in turn.
TEST_F( HipSharedArrayTest, ManyObjectsOnOneArray )
{
    constexpr uint32_t Count = 256;
    const hipTextureAddressMode modes[] = { hipAddressModeWrap, hipAddressModeClamp, hipAddressModeMirror, hipAddressModeBorder };
    const Texels texels = makeTexels( false, 8, 4, 31 );
    DeviceArray  shared;
    ASSERT_TRUE( shared.create( texels, true ) );
    ObjectTable table;
    ASSERT_TRUE( table.allocate( Count ) );
    for( uint32_t index = 0; index < Count; ++index )
        ASSERT_TRUE( table.create( shared, modesOf( modes[index % 4], modes[index % 4] ), index ) );
    ASSERT_EQ( table.liveCount(), Count );
    size_t lookups = 0;
    for( uint32_t index = 0; index < Count; ++index )
    {
        std::vector<SamplingResult> samples;
        ASSERT_TRUE( samplesRight( table, index, texels, modesOf( modes[index % 4], modes[index % 4] ), true, &samples ) );
        lookups += samples.size();
    }
    std::cout << "GATE " << Count << " objects on one mipmapped array of 8-bit texels: each samples right, " << lookups << " lookups\n";
}

// 4096 objects that live at one time, the number of the ids that Arnold permits: 1024 on each of four arrays.
// The memory and the time of the objects are information. The test stops for an object that HIP does not make, and
// for a wrong lookup.
TEST_F( HipSharedArrayTest, FourThousandObjectsOnAFewArrays )
{
    constexpr uint32_t Count    = 4096;
    constexpr uint32_t PerArray = Count / 4;
    const hipTextureAddressMode address[] = { hipAddressModeWrap, hipAddressModeClamp, hipAddressModeMirror, hipAddressModeBorder };
    // The modes of an object: the 4 address modes and the 2 filters in turn, and for the 8-bit arrays the two sRGB
    // values in turn. The second set of the test gives the index another variant.
    const auto modesFor = [&]( uint32_t index, uint32_t variant ) {
        const uint32_t n = index + variant;
        Modes modes = modesOf( address[n % 4], address[n % 4], ( n / 4 ) % 2 ? hipFilterModeLinear : hipFilterModePoint );
        modes.sRGB = ( n / 8 ) % 2 != 0;
        return modes;
    };
    Texels      texels[4];
    DeviceArray arrays[4];
    for( uint32_t i = 0; i < 4; ++i )
    {
        const bool mipmapped = i % 2 != 0, floating = i >= 2;
        texels[i] = makeTexels( floating, 8, mipmapped ? 4 : 1, 41 + i );
        ASSERT_TRUE( arrays[i].create( texels[i], mipmapped ) );
    }
    ObjectTable table;
    ASSERT_TRUE( table.allocate( Count ) );
    // The variant of the object of each index. An object with the sRGB flag on a float array has no decoding: the
    // descriptor of the object has no flag then, as in the loader.
    std::vector<uint32_t> variant( Count, 0 );
    const auto            right = [&]( uint32_t index ) {
        const uint32_t i = index / PerArray;
        return samplesRight( table, index, texels[i], modesFor( index, variant[index] ), arrays[i].mipmapped() );
    };

    size_t freeBefore = 0, freeAfter = 0;
    ASSERT_TRUE( freeMemory( freeBefore ) );
    const auto start = std::chrono::steady_clock::now();
    for( uint32_t index = 0; index < Count; ++index )
    {
        const testing::AssertionResult made = table.create( arrays[index / PerArray], modesFor( index, 0 ), index );
        ASSERT_TRUE( made ) << "HIP refused the object " << index << ": " << table.liveCount() << " objects are alive";
        if( index % 256 == 255 )
        {
            const double seconds = std::chrono::duration<double>( std::chrono::steady_clock::now() - start ).count();
            size_t       freeNow = 0;
            ASSERT_TRUE( freeMemory( freeNow ) );
            std::cout << "GATE 4096 objects: " << ( index + 1 ) << " objects alive after " << std::fixed
                      << std::setprecision( 3 ) << seconds << " s, free memory " << freeNow << " bytes ("
                      << ( freeBefore > freeNow ? freeBefore - freeNow : 0 ) << " bytes less than before the first object)\n"
                      << std::defaultfloat;
            // A stop for a runtime where the objects take the memory of the adapter, or do not end.
            ASSERT_LT( freeBefore > freeNow ? freeBefore - freeNow : 0, size_t( 4096 ) * MiB )
                << ( index + 1 ) << " objects take more than 4 GiB of device memory";
            ASSERT_LT( seconds, 60.0 ) << ( index + 1 ) << " objects took more than 60 s";
        }
    }
    const double seconds = std::chrono::duration<double>( std::chrono::steady_clock::now() - start ).count();
    ASSERT_TRUE( freeMemory( freeAfter ) );
    ASSERT_EQ( table.liveCount(), Count );
    const size_t taken = freeBefore > freeAfter ? freeBefore - freeAfter : 0;
    std::cout << "GATE 4096 objects: made in " << std::fixed << std::setprecision( 3 ) << seconds << " s ("
              << seconds * 1e6 / Count << " us for each call), free memory before " << freeBefore << " and after " << freeAfter
              << " bytes: " << taken << " bytes, " << static_cast<double>( taken ) / Count << " bytes for each object\n"
              << std::defaultfloat;

    // 64 of the 4096, with the first and the last.
    std::vector<uint32_t> chosen{ 0, Count - 1 };
    for( uint32_t k = 1; k <= 62; ++k )
        chosen.push_back( k * 65 );
    for( uint32_t index : chosen )
        ASSERT_TRUE( right( index ) ) << "with 4096 objects alive";

    // Each second object goes. 64 of the 2048 that stay, with the first and the last of them.
    for( uint32_t index = 1; index < Count; index += 2 )
        ASSERT_TRUE( table.destroy( index ) );
    ASSERT_EQ( table.liveCount(), Count / 2 );
    chosen = { 0, Count - 2 };
    for( uint32_t k = 1; k <= 62; ++k )
        chosen.push_back( 2 * ( ( k * 33 ) % ( Count / 2 ) ) );
    for( uint32_t index : chosen )
        ASSERT_TRUE( right( index ) ) << "after each second object was destroyed";

    // 2048 new objects at the free indices, with other modes than the objects that were there.
    for( uint32_t index = 1; index < Count; index += 2 )
    {
        variant[index]                      = 3;
        const testing::AssertionResult made = table.create( arrays[index / PerArray], modesFor( index, 3 ), index );
        ASSERT_TRUE( made ) << "HIP refused the new object " << index << ": " << table.liveCount() << " objects are alive";
    }
    ASSERT_EQ( table.liveCount(), Count );
    chosen = { 0, 1, Count - 2, Count - 1 };
    for( uint32_t k = 1; k <= 30; ++k )
    {
        chosen.push_back( 2 * ( ( k * 67 ) % ( Count / 2 ) ) );
        chosen.push_back( 2 * ( ( k * 61 ) % ( Count / 2 ) ) + 1 );
    }
    for( uint32_t index : chosen )
        ASSERT_TRUE( right( index ) ) << "after 2048 new objects";

    size_t freeEnd = 0;
    ASSERT_TRUE( table.release() );
    ASSERT_TRUE( freeMemory( freeEnd ) );
    std::cout << "GATE 4096 objects: free memory after each object was destroyed " << freeEnd << " bytes ("
              << ( freeBefore > freeEnd ? freeBefore - freeEnd : 0 ) << " bytes less than before the first object)\n";
}

// An object stays valid when another object of its array is destroyed, and the array is free after its last object.
TEST_F( HipSharedArrayTest, AnObjectLivesWhenAnotherObjectOfItsArrayIsDestroyed )
{
    for( bool mipmapped : { false, true } )
    {
        for( bool floating : { false, true } )
        {
            SCOPED_TRACE( kindOf( mipmapped, floating ) );
            const Texels texels = makeTexels( floating, 8, mipmapped ? 4 : 1, 53 );
            DeviceArray  shared;
            ASSERT_TRUE( shared.create( texels, mipmapped ) );
            const Modes a = modesOf( hipAddressModeWrap, hipAddressModeWrap );
            const Modes b = modesOf( hipAddressModeClamp, hipAddressModeClamp );
            const Modes c = modesOf( hipAddressModeMirror, hipAddressModeMirror, hipFilterModeLinear );
            ObjectTable table;
            ASSERT_TRUE( table.allocate( 3 ) );
            ASSERT_TRUE( table.create( shared, a, 0 ) );
            ASSERT_TRUE( table.create( shared, b, 1 ) );
            ASSERT_TRUE( samplesRight( table, 0, texels, a, mipmapped ) );
            ASSERT_TRUE( samplesRight( table, 1, texels, b, mipmapped ) );
            ASSERT_TRUE( table.destroy( 0 ) );
            EXPECT_TRUE( samplesRight( table, 1, texels, b, mipmapped ) ) << "after the first object of the array was "
                                                                             "destroyed";
            ASSERT_TRUE( table.create( shared, c, 2 ) );
            EXPECT_TRUE( samplesRight( table, 1, texels, b, mipmapped ) ) << "after a third object was made";
            EXPECT_TRUE( samplesRight( table, 2, texels, c, mipmapped ) );
            ASSERT_TRUE( table.destroy( 1 ) );
            EXPECT_TRUE( samplesRight( table, 2, texels, c, mipmapped ) ) << "after the second object of the array was "
                                                                             "destroyed";
            ASSERT_TRUE( table.destroy( 2 ) );
            EXPECT_EQ( shared.release(), hipSuccess ) << "the free of the array after its last object";
            std::cout << "GATE the lifetime, " << kindOf( mipmapped, floating )
                      << ": an object lives when another object of its array is "
                         "destroyed, and the array is free after its last object\n";
        }
    }
}

// The second object of an array takes no pixel memory. A second array of the same size is the control: it shows
// that hipMemGetInfo() sees an allocation of that size.
TEST_F( HipSharedArrayTest, TheSecondObjectTakesNoPixelMemory )
{
    for( bool mipmapped : { false, true } )
    {
        SCOPED_TRACE( kindOf( mipmapped, false ) );
        const Texels texels     = makeTexels( false, 2048, mipmapped ? 12 : 1, 61 );
        size_t       texelBytes = 0;
        for( const auto& level : texels.levels )
            texelBytes += level.size();
        size_t free[5] = {};
        ASSERT_TRUE( freeMemory( free[0] ) );
        DeviceArray first;
        ASSERT_TRUE( first.create( texels, mipmapped ) );
        ObjectTable table;
        ASSERT_TRUE( table.allocate( 3 ) );
        ASSERT_TRUE( freeMemory( free[1] ) );
        ASSERT_TRUE( table.create( first, modesOf( hipAddressModeWrap, hipAddressModeWrap ), 0 ) );
        ASSERT_TRUE( freeMemory( free[2] ) );
        ASSERT_TRUE( table.create( first, modesOf( hipAddressModeClamp, hipAddressModeClamp, hipFilterModeLinear ), 1 ) );
        ASSERT_TRUE( freeMemory( free[3] ) );
        DeviceArray control;
        ASSERT_TRUE( control.create( texels, mipmapped ) );
        ASSERT_TRUE( freeMemory( free[4] ) );
        const auto less = [&]( size_t before, size_t after ) {
            return free[before] > free[after] ? free[before] - free[after] : size_t( 0 );
        };
        std::cout << "GATE the memory, " << kindOf( mipmapped, false ) << " of 2048 x 2048 (" << texelBytes
                  << " bytes of texels): the first object " << less( 1, 2 ) << " bytes, the second object "
                  << less( 2, 3 ) << " bytes, a second array " << less( 3, 4 ) << " bytes\n";
        EXPECT_LT( less( 2, 3 ), MiB ) << "the second object of the array takes device memory";
        EXPECT_GE( less( 3, 4 ), texelBytes ) << "the control: hipMemGetInfo() does not show a second array of this "
                                                 "size";
        EXPECT_LT( less( 3, 4 ), texelBytes + 4 * MiB );

        // The two objects name the same array.
        hipResourceDesc resources[2]{};
        for( uint32_t index = 0; index < 2; ++index )
            ASSERT_EQ( hipGetTextureObjectResourceDesc( &resources[index], table.object( index ) ), hipSuccess );
        if( mipmapped )
        {
            EXPECT_EQ( resources[0].resType, hipResourceTypeMipmappedArray );
            EXPECT_EQ( static_cast<const void*>( resources[0].res.mipmap.mipmap ), first.handle() );
            EXPECT_EQ( resources[0].res.mipmap.mipmap, resources[1].res.mipmap.mipmap );
        }
        else
        {
            EXPECT_EQ( resources[0].resType, hipResourceTypeArray );
            EXPECT_EQ( static_cast<const void*>( resources[0].res.array.array ), first.handle() );
            EXPECT_EQ( resources[0].res.array.array, resources[1].res.array.array );
        }
        EXPECT_EQ( resources[0].resType, resources[1].resType );
        // Both objects sample the texels of the array, each with its modes.
        EXPECT_TRUE( samplesRight( table, 0, texels, modesOf( hipAddressModeWrap, hipAddressModeWrap ), false ) );
        EXPECT_TRUE( samplesRight( table, 1, texels, modesOf( hipAddressModeClamp, hipAddressModeClamp, hipFilterModeLinear ), false ) );
    }
}

// An object with the sRGB flag and an object without it on one 8-bit array, alive at one time: each has its own
// decoding. This is the condition of the rule that an sRGB id and a linear id of an 8-bit image share their pixels.
TEST_F( HipSharedArrayTest, AnSrgbObjectAndALinearObjectOnOneByteArray )
{
    for( bool mipmapped : { false, true } )
    {
        for( bool srgbFirst : { false, true } )
        {
            SCOPED_TRACE( testing::Message() << kindOf( mipmapped, false ) << ", the "
                                             << ( srgbFirst ? "sRGB" : "linear" ) << " object is made first" );
            const Texels texels = makeCodeTexels( mipmapped ? 5 : 1 );
            DeviceArray  shared, alone[4];
            ASSERT_TRUE( shared.create( texels, mipmapped ) );
            // The four objects of the shared array: L and S with the point filter, and L and S with the linear filter.
            // The index of an object with the sRGB flag is odd. The objects 4 to 7 are the standalone objects.
            Modes modes[4];
            for( uint32_t i = 0; i < 4; ++i )
            {
                modes[i] = modesOf( hipAddressModeClamp, hipAddressModeClamp, i >= 2 ? hipFilterModeLinear : hipFilterModePoint );
                modes[i].sRGB = i % 2 != 0;
            }
            ObjectTable table;
            ASSERT_TRUE( table.allocate( 8 ) );
            for( uint32_t pair = 0; pair < 2; ++pair )
            {
                const uint32_t first = 2 * pair + ( srgbFirst ? 1 : 0 ), second = 2 * pair + ( srgbFirst ? 0 : 1 );
                ASSERT_TRUE( table.create( shared, modes[first], first ) );
                ASSERT_TRUE( table.create( shared, modes[second], second ) );
            }
            for( uint32_t i = 0; i < 4; ++i )
            {
                ASSERT_TRUE( alone[i].create( texels, mipmapped ) );
                ASSERT_TRUE( table.create( alone[i], modes[i], 4 + i ) );
            }

            // The point filter at the center of each of the 256 texels of level 0.
            std::vector<Point> centers;
            for( unsigned int y = 0; y < 16; ++y )
            {
                for( unsigned int x = 0; x < 16; ++x )
                    centers.push_back( { ( static_cast<float>( x ) + 0.5f ) / 16.0f, ( static_cast<float>( y ) + 0.5f ) / 16.0f } );
            }
            std::vector<SamplingInput>  inputs[2];
            std::vector<Expected>       expected[2];
            std::vector<SamplingResult> results[2];
            for( uint32_t i = 0; i < 2; ++i )
            {
                addLookups( i, texels, modes[i], 0, centers, inputs[i], expected[i] );
                ASSERT_TRUE( sample( table, inputs[i], results[i] ) );
            }
            const Mismatch wrongLinear = compare( inputs[0], results[0], expected[0] );
            const Mismatch wrongSrgb   = compare( inputs[1], results[1], expected[1] );
            EXPECT_EQ( wrongLinear.count, 0u )
                << "the object without sRGB does not return the bytes divided by 255:" << wrongLinear.text;
            EXPECT_EQ( wrongSrgb.count, 0u )
                << "the object with sRGB does not return the decoded colors and the plain alpha:" << wrongSrgb.text;
            // The decoded value differs from the plain one by more than 1/512 for each code from 1 to 254. Each texel of
            // level 0 has such a code in a color channel.
            const size_t different = differentSamples( results[0], results[1], SrgbTolerance );
            EXPECT_EQ( different, centers.size() ) << "the object with sRGB and the object without it sample the same";
            float largest = 0;
            for( size_t i = 0; i < results[1].size(); ++i )
            {
                const Texel actual = components( results[1][i].value );
                for( size_t channel = 0; channel < 3; ++channel )
                    largest = std::max( largest, std::fabs( actual[channel] - expected[1][i].value[channel] ) );
            }

            // Between texels at level 0, with the weights 1/2 and 1/4 of the linear filter, and at level 1 for a
            // mipmapped array, at centers and between texels: each object of the shared array is bit-equal to its
            // standalone object.
            const std::vector<Point> between  = pointsOf( texels, 0, true, 0.5f, 0.25f );
            size_t                   compared = 0;
            for( uint32_t i = 0; i < 4; ++i )
            {
                std::vector<Expected>      unused;
                std::vector<SamplingInput> onShared, onAlone;
                addLookups( i, texels, modes[i], 0, between, onShared, unused );
                addLookups( 4 + i, texels, modes[i], 0, between, onAlone, unused );
                if( mipmapped )
                {
                    for( float offset : { 0.0f, 0.5f } )
                    {
                        addLookups( i, texels, modes[i], 1, pointsOf( texels, 1, true, offset, offset / 2 ), onShared, unused );
                        addLookups( 4 + i, texels, modes[i], 1, pointsOf( texels, 1, true, offset, offset / 2 ), onAlone, unused );
                    }
                }
                std::vector<SamplingResult> sharedSamples, aloneSamples;
                ASSERT_TRUE( sample( table, onShared, sharedSamples ) );
                ASSERT_TRUE( sample( table, onAlone, aloneSamples ) );
                EXPECT_EQ( differentBits( sharedSamples, aloneSamples ), 0u )
                    << "the object " << nameOf( modes[i] ) << " on the shared array is not bit-equal to its standalone object";
                compared += sharedSamples.size();
            }
            // The linear filter decodes too: the object with sRGB differs from the object without it.
            {
                std::vector<Expected>      unused;
                std::vector<SamplingInput> linearL, linearS;
                addLookups( 2, texels, modes[2], 0, between, linearL, unused );
                addLookups( 3, texels, modes[3], 0, between, linearS, unused );
                std::vector<SamplingResult> samplesL, samplesS;
                ASSERT_TRUE( sample( table, linearL, samplesL ) );
                ASSERT_TRUE( sample( table, linearS, samplesS ) );
                EXPECT_GT( differentSamples( samplesL, samplesS, SrgbTolerance ), samplesL.size() / 2 );
            }

            // Destroy the objects without sRGB: the object with sRGB samples right. Make them again and destroy the
            // objects with sRGB: the object without sRGB samples right.
            ASSERT_TRUE( table.destroy( 0 ) );
            ASSERT_TRUE( table.destroy( 2 ) );
            EXPECT_TRUE( samplesRight( table, 1, texels, modes[1], mipmapped ) ) << "the sRGB object, after the linear "
                                                                                    "objects were destroyed";
            ASSERT_TRUE( table.create( shared, modes[0], 0 ) );
            ASSERT_TRUE( table.create( shared, modes[2], 2 ) );
            ASSERT_TRUE( table.destroy( 1 ) );
            ASSERT_TRUE( table.destroy( 3 ) );
            EXPECT_TRUE( samplesRight( table, 0, texels, modes[0], mipmapped ) ) << "the linear object, after the sRGB "
                                                                                    "objects were destroyed";

            std::cout << "GATE sRGB and linear on one 8-bit array, " << kindOf( mipmapped, false ) << ", the "
                      << ( srgbFirst ? "sRGB" : "linear" ) << " object first: 256 codes, wrong " << wrongLinear.count
                      << " (linear) and " << wrongSrgb.count << " (sRGB), the largest difference of a decoded channel from the table "
                      << std::setprecision( 6 ) << largest << " (limit " << SrgbTolerance << "), the two differ in "
                      << different << " of 256 texels, " << compared << " lookups bit-equal to the standalone objects\n";
        }
    }
}

}  // namespace
}  // namespace test
}  // namespace hip_demand
