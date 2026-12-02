// SPDX-License-Identifier: MIT
// Shared fixture for tests that drive the VMM loader with in-memory images.

#pragma once

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <DemandLoading/DemandTextureLoader.h>
#include <DemandLoading/LoaderTestAccess.h>
#include <DemandLoading/VmmDeviceContext.h>
#include <DemandLoading/vmm/DemandTextureLoaderImpl.h>
#include <ImageSource/ImageSource.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace hip_demand::vmm::test {

// An in-memory 8-bit image. Its texels are one value in every channel (Uniform), or each tile is a byte ramp that
// starts with the marker tileMarker() of the tile (Tiles), or every texel is a hash of its level and position
// (Noise), which is reproduced by readMipLevel() so that a native texture can be built from the same content.
// The part of a tile past the edge of its level is always a byte ramp, as an image source may leave anything there.
class TestImage : public ImageSource
{
  public:
    enum class Pattern
    {
        Uniform,
        Tiles,
        Noise
    };

    // A call of readMipTail().
    struct MipTailRead
    {
        unsigned int       firstLevel = 0;
        unsigned int       numLevels  = 0;
        std::vector<uint2> levelDims;  // Indexed by level, as the loader passes it.
    };

    TestImage( uint32_t width, uint32_t height, uint32_t numMipLevels, bool uniform, uint8_t value, uint32_t numChannels = 1 )
        : TestImage( width, height, numMipLevels, uniform ? Pattern::Uniform : Pattern::Tiles, value, numChannels )
    {
    }

    TestImage( uint32_t width, uint32_t height, uint32_t numMipLevels, Pattern pattern, uint8_t value = 0, uint32_t numChannels = 1 )
        : pattern_( pattern )
        , value_( value )
    {
        info_.width        = width;
        info_.height       = height;
        info_.numChannels  = numChannels;
        info_.format       = HIP_AD_FORMAT_UNSIGNED_INT8;
        info_.numMipLevels = numMipLevels;
        info_.isTiled      = true;
        info_.isValid      = true;
    }

    // The info open() reports, for tests of the loader's validation.
    TextureInfo& mutableInfo() { return info_; }

    // The first bytes of a Tiles tile: its level and position, and a byte no ramp starts with.
    static std::vector<uint8_t> tileMarker( uint32_t mipLevel, uint32_t tileX, uint32_t tileY )
    {
        return { static_cast<uint8_t>( mipLevel ), static_cast<uint8_t>( tileX ), static_cast<uint8_t>( tileY ), 0xA5 };
    }

    // The value of a Noise texel's channel.
    static uint8_t noiseTexel( uint32_t mipLevel, uint32_t x, uint32_t y, uint32_t channel )
    {
        uint32_t hash = mipLevel * 0x9E3779B9u ^ x * 0x85EBCA6Bu ^ y * 0xC2B2AE35u ^ channel * 0x27D4EB2Fu;
        hash ^= hash >> 15;
        hash *= 0x2C1B3C6Du;
        hash ^= hash >> 12;
        return static_cast<uint8_t>( hash );
    }

    void open( TextureInfo* info ) override
    {
        ++numOpens_;
        open_ = true;
        if( info )
            *info = info_;
    }
    void               close() override { open_ = false; }
    bool               isOpen() const override { return open_; }
    const TextureInfo& getInfo() const override { return info_; }
    // The calls of open().
    uint32_t numOpens() const { return numOpens_; }

    bool readMipLevel( char* dest, unsigned int mipLevel, unsigned int width, unsigned int height, hipStream_t ) override
    {
        if( mipLevel >= info_.numMipLevels )
            return false;
        const size_t count = static_cast<size_t>( width ) * height * info_.numChannels;
        switch( pattern_ )
        {
            case Pattern::Uniform:
                std::memset( dest, value_, count );
                break;
            case Pattern::Tiles:
                std::memset( dest, static_cast<int>( mipLevel ), count );
                break;
            case Pattern::Noise:
                fillNoise( dest, mipLevel, 0, 0, width, height, width );
                break;
        }
        numBytesRead_ += count;
        return true;
    }

    bool readTile( char* dest, unsigned int mipLevel, const Tile& tile, hipStream_t ) override
    {
        if( mipLevel >= info_.numMipLevels )
            return false;
        const size_t   rowBytes      = static_cast<size_t>( tile.width ) * info_.numChannels;
        const uint32_t levelWidth    = std::max( info_.width >> mipLevel, 1u );
        const uint32_t levelHeight   = std::max( info_.height >> mipLevel, 1u );
        const uint32_t visibleWidth  = std::min( tile.width, levelWidth - tile.x * tile.width );
        const uint32_t visibleHeight = std::min( tile.height, levelHeight - tile.y * tile.height );

        for( size_t i = 0; i < rowBytes * tile.height; ++i )
            dest[i] = pattern_ == Pattern::Uniform ? static_cast<char>( value_ ) : static_cast<char>( i );
        if( pattern_ == Pattern::Tiles )
        {
            const std::vector<uint8_t> marker = tileMarker( mipLevel, tile.x, tile.y );
            std::memcpy( dest, marker.data(), std::min( marker.size(), rowBytes * tile.height ) );
        }
        else if( pattern_ == Pattern::Noise )
            fillNoise( dest, mipLevel, tile.x * tile.width, tile.y * tile.height, visibleWidth, visibleHeight, tile.width );

        // The ramp past the edge.
        for( uint32_t row = 0; row < tile.height; ++row )
        {
            char*        line   = dest + row * rowBytes;
            const size_t offset = row < visibleHeight ? visibleWidth * info_.numChannels : 0;
            for( size_t i = offset; i < rowBytes; ++i )
                line[i] = static_cast<char>( row + i );
        }
        numTilesRead_++;
        numBytesRead_ += rowBytes * tile.height;
        return true;
    }

    bool readMipTail( char* dest, unsigned int mipTailFirstLevel, unsigned int numMipLevels, const uint2* mipLevelDims, hipStream_t stream ) override
    {
        {
            std::lock_guard<std::mutex> lock( mutex_ );
            mipTailReads_.push_back( { mipTailFirstLevel, numMipLevels, std::vector<uint2>( mipLevelDims, mipLevelDims + numMipLevels ) } );
        }
        return ImageSource::readMipTail( dest, mipTailFirstLevel, numMipLevels, mipLevelDims, stream );
    }

    std::vector<MipTailRead> mipTailReads() const
    {
        std::lock_guard<std::mutex> lock( mutex_ );
        return mipTailReads_;
    }

    bool               readBaseColor( float4& ) override { return false; }
    unsigned long long getNumTilesRead() const override { return numTilesRead_; }
    unsigned long long getNumBytesRead() const override { return numBytesRead_; }
    double             getTotalReadTime() const override { return 0.0; }

  protected:
    // For an image whose open() does not come to TestImage::open().
    void countOpen() { ++numOpens_; }

  private:
    void fillNoise( char* dest, uint32_t mipLevel, uint32_t x0, uint32_t y0, uint32_t width, uint32_t height, uint32_t pitchTexels )
    {
        for( uint32_t y = 0; y < height; ++y )
        {
            for( uint32_t x = 0; x < width; ++x )
            {
                char* texel = dest + ( static_cast<size_t>( y ) * pitchTexels + x ) * info_.numChannels;
                for( uint32_t channel = 0; channel < info_.numChannels; ++channel )
                    texel[channel] = static_cast<char>( noiseTexel( mipLevel, x0 + x, y0 + y, channel ) );
            }
        }
    }

    TextureInfo                     info_{};
    Pattern                         pattern_ = Pattern::Uniform;
    uint8_t                         value_   = 0;
    bool                            open_    = false;
    std::atomic<uint32_t>           numOpens_{ 0 };
    std::atomic<unsigned long long> numTilesRead_{ 0 };
    std::atomic<unsigned long long> numBytesRead_{ 0 };
    mutable std::mutex              mutex_;
    std::vector<MipTailRead>        mipTailReads_;
};

// An image that does not open, in each way that an image source has for that. It is a uniform image of 256 x 256
// texels with 4 channels of the value 0x55, so a lookup that reads its texels is not zero.
class FailingOpenImage : public TestImage
{
  public:
    enum class Failure
    {
        Throws,                // open() throws a std::exception.
        ThrowsNoStdException,  // open() throws an exception of another type.
        StaysClosed,           // open() returns with a valid info, and isOpen() stays false.
        InfoNotValid           // open() returns, the source is open, and the info has isValid not set.
    };

    explicit FailingOpenImage( Failure failure )
        : TestImage( 256, 256, 1, true, 0x55, 4 )
        , failure_( failure )
    {
    }

    static const char* nameOf( Failure failure )
    {
        switch( failure )
        {
            case Failure::Throws:
                return "open() throws";
            case Failure::ThrowsNoStdException:
                return "open() throws an exception that is no std::exception";
            case Failure::StaysClosed:
                return "the source is not open after open()";
            default:
                return "the info is not valid";
        }
    }
    static std::vector<Failure> eachFailure()
    {
        return { Failure::Throws, Failure::ThrowsNoStdException, Failure::StaysClosed, Failure::InfoNotValid };
    }

    void open( TextureInfo* info ) override
    {
        switch( failure_ )
        {
            case Failure::Throws:
                countOpen();
                throw std::runtime_error( "the image of the test does not open" );
            case Failure::ThrowsNoStdException:
                countOpen();
                throw 42;
            case Failure::StaysClosed:
                countOpen();
                if( info )
                    *info = TestImage::getInfo();
                return;
            case Failure::InfoNotValid:
                // TestImage::open() counts the call.
                TestImage::open( info );
                if( info )
                    info->isValid = false;
                return;
        }
    }

    // The loader must not read the info of an image that did not open.
    const TextureInfo& getInfo() const override
    {
        ++numGetInfos_;
        return TestImage::getInfo();
    }

    uint32_t numGetInfos() const { return numGetInfos_; }

  private:
    Failure                       failure_;
    mutable std::atomic<uint32_t> numGetInfos_{ 0 };
};

// An image with one call that waits at a gate until the test opens the gate: open(), or readTile(). The test
// holds a worker of the loader there, does its work, and then opens the gate.
// Open the gate at the end of each path of the test, with OpenGateAtExit: the destructor of the loader waits for
// its workers.
class GatedImage : public TestImage
{
  public:
    enum class Call
    {
        Open,
        ReadTile
    };

    GatedImage( Call gated, uint32_t width, uint32_t height, uint32_t numMipLevels, Pattern pattern, uint8_t value = 0, uint32_t numChannels = 1 )
        : TestImage( width, height, numMipLevels, pattern, value, numChannels )
        , gated_( gated )
    {
    }

    void open( TextureInfo* info ) override
    {
        if( gated_ == Call::Open )
            waitAtGate();
        TestImage::open( info );
        if( gated_ == Call::Open )
            countReturn();
    }

    bool readTile( char* dest, unsigned int mipLevel, const Tile& tile, hipStream_t stream ) override
    {
        if( gated_ == Call::ReadTile )
            waitAtGate();
        const bool read = TestImage::readTile( dest, mipLevel, tile, stream );
        if( gated_ == Call::ReadTile )
            countReturn();
        return read;
    }

    void openGate()
    {
        {
            std::lock_guard<std::mutex> lock( gateMutex_ );
            gateOpen_ = true;
        }
        gateChanged_.notify_all();
    }

    // Waits until this number of calls wait at the gate. False after the time limit.
    bool waitForCalls( uint32_t count, std::chrono::seconds limit = std::chrono::seconds( 20 ) )
    {
        std::unique_lock<std::mutex> lock( gateMutex_ );
        return gateChanged_.wait_for( lock, limit, [&] { return waiting_ >= count; } );
    }

    // Waits until this number of calls went through the gate and came to their end. False after the time limit.
    bool waitForReturns( uint32_t count, std::chrono::seconds limit = std::chrono::seconds( 20 ) )
    {
        std::unique_lock<std::mutex> lock( gateMutex_ );
        return gateChanged_.wait_for( lock, limit, [&] { return returned_ >= count; } );
    }

    // The calls that wait at the gate now.
    uint32_t numWaitingCalls()
    {
        std::lock_guard<std::mutex> lock( gateMutex_ );
        return waiting_;
    }

  private:
    void waitAtGate()
    {
        std::unique_lock<std::mutex> lock( gateMutex_ );
        ++waiting_;
        gateChanged_.notify_all();
        gateChanged_.wait( lock, [this] { return gateOpen_; } );
        --waiting_;
    }

    void countReturn()
    {
        {
            std::lock_guard<std::mutex> lock( gateMutex_ );
            ++returned_;
        }
        gateChanged_.notify_all();
    }

    const Call              gated_;
    std::mutex              gateMutex_;
    std::condition_variable gateChanged_;
    uint32_t                waiting_  = 0;
    uint32_t                returned_ = 0;
    bool                    gateOpen_ = false;
};

// Opens the gate of an image when a test ends, also when an assertion ends it early, so that the destructor of the
// loader does not wait for a worker at the gate.
struct OpenGateAtExit
{
    std::shared_ptr<GatedImage> image;
    ~OpenGateAtExit() { image->openGate(); }
};

// The record of a texture that is loaded and empty and is not in a UDIM grid: the two bits, and each other byte
// is that of a record with no texture. So it has no size, no level, no page and no grid. What a caller of
// loadTextureMetadata() of VmmTextureSampling.h reads from it: 0 mip levels, an anisotropy of 0, and a mip tail that
// starts at level 0 and has no page.
inline testing::AssertionResult isEmptyRecord( const DeviceTextureInfo& info )
{
    DeviceTextureInfo expected{};
    expected.setLoaded( true );
    expected.setEmpty( true );
    const bool fields = info.isLoaded() && info.isEmpty() && !info.isUdim() && info.width == 0 && info.height == 0
                        && info.mipCount() == 0 && info.mipTailFirstLevel() == 0 && info.maxAnisotropy() == 0
                        && info.mipTailPage == INVALID_PAGE;
    if( fields && std::memcmp( &info, &expected, sizeof( info ) ) == 0 )
        return testing::AssertionSuccess();
    return testing::AssertionFailure()
           << "the record is not that of an empty texture: loaded " << info.isLoaded() << ", empty " << info.isEmpty()
           << ", in a grid " << info.isUdim() << ", " << info.width << " x " << info.height << ", " << info.mipCount()
           << " levels, sampling word " << info.sampling << ", mip tail page " << info.mipTailPage;
}

// A descriptor that differs from the default one in each field that a device record holds, but the normalized
// coordinates.
inline TextureDescriptor otherDescriptor()
{
    TextureDescriptor descriptor{};
    descriptor.addressMode[0]   = hipAddressModeClamp;
    descriptor.addressMode[1]   = hipAddressModeBorder;
    descriptor.filterMode       = hipFilterModePoint;
    descriptor.mipmapFilterMode = hipFilterModePoint;
    descriptor.sRGB             = true;
    descriptor.maxAnisotropy    = 16;
    return descriptor;
}

// The device record has the fields of the descriptor. For an image of 8-bit unsigned channels: the record of
// another format has no sRGB bit.
inline void expectDescriptor( const DeviceTextureInfo& info, const TextureDescriptor& descriptor )
{
    EXPECT_EQ( info.addressMode( 0 ), static_cast<uint32_t>( descriptor.addressMode[0] ) );
    EXPECT_EQ( info.addressMode( 1 ), static_cast<uint32_t>( descriptor.addressMode[1] ) );
    EXPECT_EQ( info.filterMode(), static_cast<uint32_t>( descriptor.filterMode ) );
    EXPECT_EQ( info.mipmapFilterMode(), static_cast<uint32_t>( descriptor.mipmapFilterMode ) );
    EXPECT_EQ( info.normalizedCoords(), descriptor.normalizedCoords );
    EXPECT_EQ( info.maxAnisotropy(), descriptor.maxAnisotropy );
    EXPECT_EQ( info.sRGB(), descriptor.sRGB );
}

// The fields of a record that are of its image, and not of the descriptor or of the UDIM grid of its texture: the
// size, the texel, the tiles and the levels, the cascade level, the page of the mip tail, the first page of each
// level, and the bit of the wide offsets. The records of two ids of one image source have them equal: the ids
// share the pages of the image.
inline testing::AssertionResult haveTheSameImage( const DeviceTextureInfo& a, const DeviceTextureInfo& b )
{
    const bool pages = a.mipTailPage == b.mipTailPage && std::equal( std::begin( a.mips ), std::end( a.mips ), std::begin( b.mips ) );
    if( pages && a.width == b.width && a.height == b.height && a.texel == b.texel && a.layout == b.layout
        && a.cascadeLevel == b.cascadeLevel && a.wideOffsets() == b.wideOffsets() )
        return testing::AssertionSuccess();
    testing::AssertionResult result = testing::AssertionFailure();
    result << "the two records do not have the same image: " << a.width << " x " << a.height << " and " << b.width
           << " x " << b.height << ", texel " << a.texel << " and " << b.texel << ", layout " << a.layout << " and "
           << b.layout << ", cascade level " << a.cascadeLevel << " and " << b.cascadeLevel << ", mip tail page "
           << a.mipTailPage << " and " << b.mipTailPage << ", first pages";
    for( uint32_t level = 0; level < MAX_TILED_MIP_LEVELS; ++level )
        result << " " << a.mips[level] << "/" << b.mips[level];
    return result;
}

class VmmLoaderTest : public ::testing::Test
{
  protected:
    void SetUp() override
    {
        int deviceCount = 0;
        if( hipGetDeviceCount( &deviceCount ) != hipSuccess || deviceCount == 0 )
            GTEST_SKIP() << "No HIP device";
        ASSERT_EQ( hipSetDevice( 0 ), hipSuccess );
        int vmmSupported = 0;
        ASSERT_EQ( hipDeviceGetAttribute( &vmmSupported, hipDeviceAttributeVirtualMemoryManagementSupported, 0 ), hipSuccess );
        if( !vmmSupported )
            GTEST_SKIP() << "No virtual memory management";
        ASSERT_EQ( hipStreamCreate( &stream_ ), hipSuccess );
    }

    void TearDown() override
    {
        loader_.reset();
        if( stream_ )
            ASSERT_EQ( hipStreamDestroy( stream_ ), hipSuccess );
    }

    // The bytes of a number of pages, for Options::maxTextureBytes.
    static size_t pagesToBytes( uint32_t pages ) { return size_t( pages ) * PageSystem::PAGE_BYTES; }

    // The defaults of Options, with the tag of this backend. The default tag is that of the hardware backend: the
    // one loader class then makes a hardware loader, and the VMM implementation alone refuses the tag.
    static Options vmmDefaults()
    {
        Options options{};
        options.backend = Backend::Vmm;
        return options;
    }

    // Small limits, no eviction, no cascades. The budget is 4096 pages.
    static Options defaultOptions()
    {
        Options options                     = vmmDefaults();
        options.vmm.maxVirtualPages         = 4096;
        options.maxTextureBytes             = pagesToBytes( 4096 );
        options.maxTextures                 = 16;
        options.maxRequests                 = 256;
        options.enableEviction              = false;
        options.maxThreads                  = 2;
        options.vmm.coalesceWhiteBlackTiles = false;
        return options;
    }

    void createLoader( bool coalesceWhiteBlackTiles )
    {
        Options options                     = defaultOptions();
        options.vmm.coalesceWhiteBlackTiles = coalesceWhiteBlackTiles;
        createLoader( options );
    }

    void createLoader( const Options& options )
    {
        options_ = options;
        // The one loader class makes the loader, as for a client. The way in of the tests gives the implementation
        // behind it. So each test of this fixture runs the destructor of the public class.
        loader_ = std::make_unique<DemandTextureLoader>( options );
        impl_   = hip_demand::test::vmmImpl( *loader_ );
        ASSERT_NE( impl_, nullptr ) << "the options do not have the tag of the VMM backend";
        // Fills the block. Its context has the resource table the request ids are computed from.
        loader_->launchPrepare( stream_, block_ );
        ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        ASSERT_TRUE( matches( block_, Backend::Vmm ) );
    }

    uint32_t textureInfoResourceId( uint32_t textureId ) const
    {
        return context_.resourceTable.textureInfos.getResourceId( textureId );
    }
    uint32_t pageResourceId( uint32_t pageId ) const { return context_.resourceTable.textureTiles.getResourceId( pageId ); }
    uint32_t cascadeResourceId( uint32_t textureId, uint32_t level ) const
    {
        return context_.resourceTable.cascades.getResourceId( textureId * MAX_TILED_MIP_LEVELS + level );
    }
    uint32_t tilePageId( const DeviceTextureInfo& info, uint32_t level, uint32_t x, uint32_t y ) const
    {
        const DeviceMipLevel mip = info.getMipLevel( level );
        return mip.startPage + y * mip.tilesX + x;
    }

    // Runs one request pass for the given resources, as a sampling kernel would request them, and returns its ticket.
    Ticket requestResources( const std::vector<uint32_t>& resourceIds )
    {
        Ticket ticket = startPass( resourceIds );
        ticket.wait();
        EXPECT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        return ticket;
    }

    // Starts a request pass for the given resources and returns its ticket without waiting for it.
    Ticket startPass( const std::vector<uint32_t>& resourceIds )
    {
        loader_->launchPrepare( stream_, block_ );
        EXPECT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        std::vector<uint32_t> words( context_.referenceBits.len, 0 );
        for( uint32_t resourceId : resourceIds )
            words[resourceId / 32] |= 1u << ( resourceId % 32 );
        EXPECT_EQ( hipMemcpy( context_.referenceBits.ptr, words.data(), words.size() * sizeof( uint32_t ), hipMemcpyHostToDevice ), hipSuccess );
        return loader_->processRequests( stream_, block_ );
    }

    // A pass that references nothing.
    void runPass() { requestResources( {} ); }

    // Runs passes that reference the given resources until none of them is requested any more, or maxPasses.
    void requestUntilResident( const std::vector<uint32_t>& resourceIds, uint32_t maxPasses = 16 )
    {
        for( uint32_t pass = 0; pass < maxPasses; ++pass )
        {
            if( requestResources( resourceIds ).numTasksTotal() == 0 )
                return;
        }
    }

    DeviceTextureInfo readTextureInfo( uint32_t textureId )
    {
        DeviceTextureInfo info{};
        EXPECT_EQ( hipMemcpy( &info, context_.textureInfos.ptr + textureId, sizeof( info ), hipMemcpyDeviceToHost ), hipSuccess );
        return info;
    }

    DeviceTextureInfo loadTextureInfo( uint32_t texture )
    {
        requestResources( { textureInfoResourceId( texture ) } );
        const DeviceTextureInfo info = readTextureInfo( texture );
        EXPECT_TRUE( info.isLoaded() );
        return info;
    }

    // Loads every tile of the finest level and returns their page ids.
    std::vector<uint32_t> loadLevel0( const DeviceTextureInfo& info )
    {
        return loadLevel0Tiles( info, []( uint32_t, uint32_t ) { return true; } );
    }

    // Loads the tiles of the finest level that the predicate accepts by their (x, y) and returns their page ids.
    template <class Predicate>
    std::vector<uint32_t> loadLevel0Tiles( const DeviceTextureInfo& info, Predicate accept )
    {
        return loadLevelTiles( info, 0, accept );
    }

    // Loads every tile of a tiled level and returns their page ids.
    std::vector<uint32_t> loadLevel( const DeviceTextureInfo& info, uint32_t level )
    {
        return loadLevelTiles( info, level, []( uint32_t, uint32_t ) { return true; } );
    }

    template <class Predicate>
    std::vector<uint32_t> loadLevelTiles( const DeviceTextureInfo& info, uint32_t level, Predicate accept )
    {
        const DeviceMipLevel  mip = info.getMipLevel( level );
        std::vector<uint32_t> pageIds, resourceIds;
        for( uint32_t y = 0; y < mip.tilesY; ++y )
        {
            for( uint32_t x = 0; x < mip.tilesX; ++x )
            {
                if( !accept( x, y ) )
                    continue;
                const uint32_t pageId = mip.startPage + y * mip.tilesX + x;
                pageIds.push_back( pageId );
                resourceIds.push_back( pageResourceId( pageId ) );
            }
        }
        requestResources( resourceIds );
        return pageIds;
    }

    // Loads every tiled level and the mip tail.
    void loadWholeTexture( const DeviceTextureInfo& info )
    {
        for( uint32_t level = info.cascadeLevel; level < info.mipTailFirstLevel(); ++level )
            loadLevel( info, level );
        if( info.mipTailFirstLevel() < info.mipCount() )
            requestResources( { pageResourceId( info.mipTailPage ) } );
    }

    bool isResourceResident( uint32_t resourceId )
    {
        uint32_t word = 0;
        EXPECT_EQ( hipMemcpy( &word, context_.residenceBits.ptr + resourceId / 32, sizeof( word ), hipMemcpyDeviceToHost ), hipSuccess );
        return ( word >> ( resourceId % 32 ) ) & 1u;
    }

    bool isResident( uint32_t pageId ) { return isResourceResident( pageResourceId( pageId ) ); }

    // The LRU counter of a page, when eviction is enabled.
    uint32_t lruValue( uint32_t pageId )
    {
        uint32_t word = 0;
        EXPECT_NE( context_.lru.ptr, nullptr );
        EXPECT_EQ( hipMemcpy( &word, context_.lru.ptr + pageId / 8, sizeof( word ), hipMemcpyDeviceToHost ), hipSuccess );
        return ( word >> ( 4 * ( pageId % 8 ) ) ) & 0xF;
    }

    // The first bytes of a page (all of them by default).
    std::vector<uint8_t> readPage( uint32_t pageId, size_t bytes = 0 )
    {
        std::vector<uint8_t> host( bytes ? bytes : context_.pageSize );
        EXPECT_EQ( hipMemcpy( host.data(), context_.pageMemory.ptr + pageId * context_.pageSize, host.size(), hipMemcpyDeviceToHost ), hipSuccess );
        return host;
    }

    // The value the first bytes of a page hold (all of them by default), or -1 when they hold more than one.
    int pageValue( uint32_t pageId, size_t bytes = 0 )
    {
        std::vector<uint8_t> host( bytes ? bytes : context_.pageSize );
        if( hipMemcpy( host.data(), context_.pageMemory.ptr + pageId * context_.pageSize, host.size(), hipMemcpyDeviceToHost ) != hipSuccess )
            return -2;
        for( uint8_t byte : host )
        {
            if( byte != host[0] )
                return -1;
        }
        return host[0];
    }

    hipStream_t stream_ = nullptr;
    Options     options_{};
    // The loader of the test: the public class, hip_demand::DemandTextureLoader.
    std::unique_ptr<DemandTextureLoader> loader_;
    // The implementation behind loader_: the inner state of the VMM loader, and createUdimTexture(), which the
    // public class does not have. After abort() it stays valid when loader_ is destroyed: the public class leaves an
    // aborted implementation alive.
    DemandTextureLoaderImpl* impl_ = nullptr;
    // The block of the last launchPrepare() of the fixture: what the loader fills, and what a kernel and
    // processRequests() take.
    DeviceContextBlock block_{};
    // The typed context of block_, for a test that examines a field of it or that reads and writes device memory
    // through it. It has the content of block_ at each moment.
    const DeviceContext& context_ = vmm::deviceContext( block_ );
};


}  // namespace hip_demand::vmm::test
