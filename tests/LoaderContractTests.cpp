// SPDX-License-Identifier: MIT
// The contract tests of the one loader class, hip_demand::DemandTextureLoader.
//
// Each test shows a rule that the comments of DemandTextureLoader.h state for both backends. One body runs for each
// backend: the backend is the parameter of the test. A test is the code of a client. It uses the public class and
// the block, and no function of an implementation. One part is not of a client: two tests read the count of the hook
// of the library for HIP calls (LoaderHipRecords).
//
// One stream. A test gives each loader one stream, for each launchPrepare() and each processRequests(). The launch of
// the test is on that stream too.
// The end of a loader. A test ends each loader in the order of the header: each ticket is complete, the stream is
// synchronized one time, and then the destructor runs. endOf() does that.
// A launch. launch() is the sequence of the comment of the class: launchPrepare(), the comparison of the block, the
// kernel, processRequests(), Ticket::wait(). It does not synchronize the stream after the wait.
//
// The runs of the test script. The instantiation "HardwareTextures" has the tests of the hardware backend. It runs
// with the tests of the hardware loader ("--gtest_filter=-Vmm*"). The instantiation "Vmm" has the tests of the VMM
// backend. It runs with the tests of the VMM loader ("--gtest_filter=Vmm*"). A test of both runs can make a loader of
// the other backend too.
// No test of LoaderContractTest calls abort(). An aborted loader of each backend stays alive with its device memory
// and its threads. A test that aborts a loader must run in a suite whose full name starts with "Vmm", for each
// backend: no test of that run resets the device. The tests of abort() are in LoaderAbortContractTest. Its
// instantiation "VmmRun" has both backends, and it runs with the tests of the VMM loader.

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include "LoaderContractTestData.h"
#include "TestUtils.h"
#include "TicketTestUtils.h"
#include <DemandLoading/DemandTextureLoader.h>
#include <DemandLoading/Internal/HipCalls.h>
#include <DemandLoading/SrgbDecoding.h>
#include <ImageSource/ImageSource.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace hip_demand {
namespace test {
namespace {

// An image for both backends: 4 channels of 8 bits and each mip level. A texel is a hash of the seed, the level, the
// position and the channel, so each texel of each level says where it is from.
// The class has readMipLevel() for the hardware backend and readTile() for the VMM backend. It takes the default
// readMipTail().
class ContractImage : public ImageSource
{
  public:
    ContractImage( uint32_t width, uint32_t height, uint32_t seed )
        : seed_( seed )
    {
        info_.width        = width;
        info_.height       = height;
        info_.format       = HIP_AD_FORMAT_UNSIGNED_INT8;
        info_.numChannels  = 4;
        info_.numMipLevels = calculateNumMipLevels( width, height );
        info_.isValid      = true;
        info_.isTiled      = true;
    }

    uint32_t levelWidth( uint32_t level ) const { return std::max( info_.width >> level, 1u ); }
    uint32_t levelHeight( uint32_t level ) const { return std::max( info_.height >> level, 1u ); }

    // The host reference: one channel of one texel.
    uint8_t texel( uint32_t level, uint32_t x, uint32_t y, uint32_t channel ) const
    {
        uint32_t hash = seed_ * 0x9E3779B9u ^ level * 0x7FEB352Du ^ x * 0x85EBCA6Bu ^ y * 0xC2B2AE35u ^ channel * 0x27D4EB2Fu;
        hash ^= hash >> 15;
        hash *= 0x2C1B3C6Du;
        hash ^= hash >> 12;
        return static_cast<uint8_t>( hash );
    }

    // A switch of the test: from now on open() throws, as for a file that the source cannot open.
    void failOpen() { failOpen_ = true; }
    // The calls of open().
    uint32_t opens() const { return opens_; }

    // A switch of the test for the reads of the image, readMipLevel() and readTile(). While it is on, each read
    // fails: it returns false, or it throws std::bad_alloc. A loader takes both as a read that failed.
    enum class ReadFailure
    {
        None,
        ReturnsFalse,
        ThrowsBadAlloc
    };
    void failReads( ReadFailure failure ) { readFailure_ = failure; }
    // The reads that failed.
    uint32_t failedReads() const { return failedReads_; }

    void open( TextureInfo* info ) override
    {
        ++opens_;
        if( failOpen_ )
            throw std::runtime_error( "the image of the contract test does not open" );
        open_ = true;
        if( info )
            *info = info_;
    }
    void               close() override { open_ = false; }
    bool               isOpen() const override { return open_; }
    const TextureInfo& getInfo() const override { return info_; }

    bool readMipLevel( char* dest, unsigned int mipLevel, unsigned int width, unsigned int height, hipStream_t ) override
    {
        if( readFails() )
            return false;
        if( mipLevel >= info_.numMipLevels || width != levelWidth( mipLevel ) || height != levelHeight( mipLevel ) )
            return false;
        for( uint32_t y = 0; y < height; ++y )
        {
            for( uint32_t x = 0; x < width; ++x )
            {
                for( uint32_t channel = 0; channel < 4; ++channel )
                    *dest++ = static_cast<char>( texel( mipLevel, x, y, channel ) );
            }
        }
        if( mipLevel == 0 )
            ++wholeLevelZeroReads_;
        return true;
    }

    // The texels of the tile that are in the level. A texel past the edge of the level gets 0xEE: no lookup reads it.
    bool readTile( char* dest, unsigned int mipLevel, const Tile& tile, hipStream_t ) override
    {
        if( readFails() )
            return false;
        if( mipLevel >= info_.numMipLevels )
            return false;
        for( uint32_t row = 0; row < tile.height; ++row )
        {
            for( uint32_t column = 0; column < tile.width; ++column )
            {
                const uint32_t x      = tile.x * tile.width + column;
                const uint32_t y      = tile.y * tile.height + row;
                const bool     inside = x < levelWidth( mipLevel ) && y < levelHeight( mipLevel );
                for( uint32_t channel = 0; channel < 4; ++channel )
                    *dest++ = inside ? static_cast<char>( texel( mipLevel, x, y, channel ) ) : static_cast<char>( 0xEE );
            }
        }
        ++tileReads_;
        return true;
    }

    bool               readBaseColor( float4& ) override { return false; }
    unsigned long long getNumBytesRead() const override { return 0; }
    double             getTotalReadTime() const override { return 0.0; }

    // The reads of level 0 as one level: the hardware backend reads in this way.
    uint32_t wholeLevelZeroReads() const { return wholeLevelZeroReads_; }
    // The reads of a tile: the VMM backend reads in this way.
    uint32_t tileReads() const { return tileReads_; }

  private:
    // True when the switch of the reads is on. It throws for the form of the switch that throws.
    bool readFails()
    {
        const ReadFailure failure = readFailure_;
        if( failure == ReadFailure::None )
            return false;
        ++failedReads_;
        if( failure == ReadFailure::ThrowsBadAlloc )
            throw std::bad_alloc();
        return true;
    }

    TextureInfo              info_{};
    uint32_t                 seed_ = 0;
    std::atomic<bool>        open_{ false };
    std::atomic<bool>        failOpen_{ false };
    std::atomic<ReadFailure> readFailure_{ ReadFailure::None };
    std::atomic<uint32_t>    opens_{ 0 };
    std::atomic<uint32_t>    failedReads_{ 0 };
    std::atomic<uint32_t>    wholeLevelZeroReads_{ 0 };
    std::atomic<uint32_t>    tileReads_{ 0 };
};

// The hook of the library for the loaders that this thread makes while the object lives.
// Hardware textures: each HIP call of the loader leaves a record.
// VMM: the HIP call at the start of each thread of the loader leaves a record, and some places of a request pass. No
// other HIP call of a VMM loader leaves one, so a count that does not grow says little for that backend.
struct LoaderHipRecords
{
    std::shared_ptr<internal::HipFaultState> state = std::make_shared<internal::HipFaultState>();
    LoaderHipRecords() { internal::setHipFaultState( state ); }
    ~LoaderHipRecords() { internal::setHipFaultState( nullptr ); }
    size_t count() const { return state->records().size(); }
};

Backend otherOf( Backend backend )
{
    return backend == Backend::Vmm ? Backend::HardwareTextures : Backend::Vmm;
}

const char* nameOf( Backend backend )
{
    return backend == Backend::Vmm ? "Backend::Vmm" : "Backend::HardwareTextures";
}

// Small options of a backend. Each field of a group has its default.
Options optionsOf( Backend backend )
{
    Options options;
    options.backend     = backend;
    options.maxTextures = 8;
    options.maxRequests = 64;
    options.maxThreads  = 2;
    return options;
}

// The point filter on the texels and on the mip levels: a lookup at the center of a texel gives that texel.
TextureDescriptor pointDescriptor()
{
    TextureDescriptor descriptor;
    descriptor.filterMode       = hipFilterModePoint;
    descriptor.mipmapFilterMode = hipFilterModePoint;
    return descriptor;
}

// Lookups at centers of texels of an image of 256 x 256 texels or more: a grid on level 0, on level 1 and on level 3,
// and the one texel of the last level. For an image of 256 x 256 texels the VMM backend has level 0 in four tiles,
// level 1 in one tile, and each other level in the mip tail.
std::vector<ContractLookup> texelCenters( uint32_t textureId, const ContractImage& image )
{
    std::vector<ContractLookup> lookups;
    const auto                  grid = [&]( uint32_t level, uint32_t perAxis ) {
        const uint32_t width  = image.levelWidth( level );
        const uint32_t height = image.levelHeight( level );
        for( uint32_t j = 0; j < perAxis; ++j )
        {
            for( uint32_t i = 0; i < perAxis; ++i )
            {
                const uint32_t x = std::min( ( 2 * i + 1 ) * width / ( 2 * perAxis ), width - 1 );
                const uint32_t y = std::min( ( 2 * j + 1 ) * height / ( 2 * perAxis ), height - 1 );
                lookups.push_back( { textureId, ( static_cast<float>( x ) + 0.5f ) / static_cast<float>( width ),
                                     ( static_cast<float>( y ) + 0.5f ) / static_cast<float>( height ),
                                     static_cast<float>( level ) } );
            }
        }
    };
    grid( 0, 12 );
    grid( 1, 6 );
    grid( 3, 4 );
    grid( image.getInfo().numMipLevels - 1, 1 );
    return lookups;
}

// The sample that the image gives for a lookup of texelCenters().
float4 referenceOf( const ContractImage& image, const ContractLookup& lookup )
{
    const uint32_t level = static_cast<uint32_t>( std::lround( lookup.lod ) );
    const uint32_t x = static_cast<uint32_t>( std::floor( lookup.u * static_cast<float>( image.levelWidth( level ) ) ) );
    const uint32_t y = static_cast<uint32_t>( std::floor( lookup.v * static_cast<float>( image.levelHeight( level ) ) ) );
    float channels[4];
    for( uint32_t channel = 0; channel < 4; ++channel )
        channels[channel] = static_cast<float>( image.texel( level, x, y, channel ) ) / 255.0f;
    return make_float4( channels[0], channels[1], channels[2], channels[3] );
}

// The sample that the image gives for a lookup at the center of a texel that can be outside 0 to 1, with the point
// filter and one address mode on both axes: wrap or clamp.
float4 referenceOutside( const ContractImage& image, const ContractLookup& lookup, hipTextureAddressMode addressMode )
{
    const uint32_t level  = static_cast<uint32_t>( std::lround( lookup.lod ) );
    const int      width  = static_cast<int>( image.levelWidth( level ) );
    const int      height = static_cast<int>( image.levelHeight( level ) );
    int            x      = static_cast<int>( std::floor( lookup.u * static_cast<float>( width ) ) );
    int            y      = static_cast<int>( std::floor( lookup.v * static_cast<float>( height ) ) );
    if( addressMode == hipAddressModeWrap )
    {
        x = ( ( x % width ) + width ) % width;
        y = ( ( y % height ) + height ) % height;
    }
    else
    {
        x = std::clamp( x, 0, width - 1 );
        y = std::clamp( y, 0, height - 1 );
    }
    float channels[4];
    for( uint32_t channel = 0; channel < 4; ++channel )
        channels[channel] =
            static_cast<float>( image.texel( level, static_cast<uint32_t>( x ), static_cast<uint32_t>( y ), channel ) ) / 255.0f;
    return make_float4( channels[0], channels[1], channels[2], channels[3] );
}

// The largest difference of a channel of two samples.
float largestDifference( const float4& a, const float4& b )
{
    return std::max( std::max( std::fabs( a.x - b.x ), std::fabs( a.y - b.y ) ),
                     std::max( std::fabs( a.z - b.z ), std::fabs( a.w - b.w ) ) );
}

// A part of the lookups of a launch.
struct Range
{
    size_t begin = 0;
    size_t end   = 0;
};

Range append( std::vector<ContractLookup>& all, const std::vector<ContractLookup>& part )
{
    const Range range{ all.size(), all.size() + part.size() };
    all.insert( all.end(), part.begin(), part.end() );
    return range;
}

// The number of the samples of the range that say "resident".
size_t residentCount( const std::vector<ContractSample>& samples, Range range )
{
    size_t count = 0;
    for( size_t i = range.begin; i < range.end; ++i )
        count += samples[i].resident == 1 ? 1 : 0;
    return count;
}

bool allResident( const std::vector<ContractSample>& samples, Range range )
{
    return residentCount( samples, range ) == range.end - range.begin;
}

// Each sample of the range is resident and has the texel of the image, to 1e-6.
testing::AssertionResult haveTheTexelsOf( const ContractImage&               image,
                                          const std::vector<ContractSample>& samples,
                                          const std::vector<ContractLookup>& lookups,
                                          Range                              range )
{
    if( samples.size() != lookups.size() || range.end > samples.size() || range.begin >= range.end )
        return testing::AssertionFailure() << "the range " << range.begin << " to " << range.end << " is not a part of "
                                           << samples.size() << " samples and " << lookups.size() << " lookups";
    size_t             wrong = 0;
    std::ostringstream text;
    for( size_t i = range.begin; i < range.end; ++i )
    {
        const float4 expected = referenceOf( image, lookups[i] );
        const float4 actual   = samples[i].value;
        const float error = std::max( std::max( std::fabs( actual.x - expected.x ), std::fabs( actual.y - expected.y ) ),
                                      std::max( std::fabs( actual.z - expected.z ), std::fabs( actual.w - expected.w ) ) );
        // The comparison is written so that a value that is not a number is wrong.
        if( samples[i].resident == 1 && error <= 1e-6f )
            continue;
        if( ++wrong <= 4 )
            text << "\n  lookup " << i << " (texture " << lookups[i].textureId << ", u " << lookups[i].u << ", v "
                 << lookups[i].v << ", level " << lookups[i].lod << "): resident " << samples[i].resident << ", value "
                 << actual.x << " " << actual.y << " " << actual.z << " " << actual.w << ", the image has "
                 << expected.x << " " << expected.y << " " << expected.z << " " << expected.w;
    }
    if( wrong == 0 )
        return testing::AssertionSuccess();
    return testing::AssertionFailure() << wrong << " of " << ( range.end - range.begin )
                                       << " samples do not have the texel of the image:" << text.str();
}

// Each sample of the range is zero in each channel and says "resident": the answer for an id that no texture has.
testing::AssertionResult areZeroAndResident( const std::vector<ContractSample>& samples, Range range )
{
    size_t             wrong = 0;
    std::ostringstream text;
    for( size_t i = range.begin; i < range.end && i < samples.size(); ++i )
    {
        const float4 value = samples[i].value;
        if( samples[i].resident == 1 && value.x == 0.0f && value.y == 0.0f && value.z == 0.0f && value.w == 0.0f )
            continue;
        if( ++wrong <= 4 )
            text << "\n  lookup " << i << ": resident " << samples[i].resident << ", value " << value.x << " "
                 << value.y << " " << value.z << " " << value.w;
    }
    if( wrong == 0 && range.end <= samples.size() )
        return testing::AssertionSuccess();
    return testing::AssertionFailure() << wrong << " of " << ( range.end - range.begin )
                                       << " samples are not zero and resident:" << text.str();
}

// The text of the std::invalid_argument of a call. Another exception and no exception give a text that names it.
template <class Call>
std::string refusalOf( Call&& call )
{
    try
    {
        call();
    }
    catch( const std::invalid_argument& error )
    {
        return std::string( "std::invalid_argument: " ) + error.what();
    }
    catch( const std::exception& error )
    {
        return std::string( "another exception: " ) + error.what();
    }
    return "no exception";
}

bool isRefusal( const std::string& text )
{
    return text.rfind( "std::invalid_argument: ", 0 ) == 0;
}

// The free memory of the device, in bytes. It is a coarse detector: it shows the memory of a texture or of a tile,
// and it does not show a small allocation, which the HIP runtime takes from a pool that it has.
size_t freeDeviceMemory()
{
    size_t free  = 0;
    size_t total = 0;
    EXPECT_EQ( hipMemGetInfo( &free, &total ), hipSuccess );
    return free;
}

// The counters that do not depend on the time of a read.
auto countersOf( const Statistics& s )
{
    return std::make_tuple( s.numTextures, s.numImageSources, s.numFailedOpens, s.numFailedReads, s.numFailedRequests,
                            s.numResidentTextures, s.residentTextureBytes, s.numRequests, s.requestOverflow,
                            s.numTilesRead, s.numBytesRead, s.virtualTextureBytes, s.deviceMemoryUsed,
                            s.bytesTransferredToDevice, s.numEvictions, s.residentTileBytes, s.peakResidentTileBytes,
                            s.numDeniedRequests, s.budgetExhausted, s.numUnloadedPages );
}

// One loader with its one stream, and the ticket of each of its passes.
struct Client
{
    Backend                              backend = Backend::None;
    hipStream_t                          stream  = nullptr;
    std::unique_ptr<DemandTextureLoader> loader;
    std::vector<Ticket>                  tickets;
};

// What one launch gave: the sample of each lookup, and the ticket of the pass of the launch.
struct Launch
{
    std::vector<ContractSample> samples;
    Ticket                      ticket;
};

// The device, the kernel and the buffers of a launch. The fixture does not reset the device at its end.
class LoaderContractTest : public ::testing::TestWithParam<Backend>
{
  protected:
    static constexpr uint32_t MaxLookups  = 1024;
    static constexpr int      MaxLaunches = 8;

    void SetUp() override
    {
        int device = 0;
        ASSERT_NO_THROW( device = parseTestDevice( std::getenv( "HIP_DEMAND_TEST_DEVICE" ) ) );
        int deviceCount = 0;
        ASSERT_EQ( hipGetDeviceCount( &deviceCount ), hipSuccess );
        ASSERT_LT( device, deviceCount );
        ASSERT_EQ( hipSetDevice( device ), hipSuccess );
        int vmmSupported = 0;
        ASSERT_EQ( hipDeviceGetAttribute( &vmmSupported, hipDeviceAttributeVirtualMemoryManagementSupported, device ), hipSuccess );
        vmmSupported_ = vmmSupported != 0;
        if( GetParam() == Backend::Vmm && !vmmSupported_ )
            GTEST_SKIP() << "No virtual memory management: the device cannot make a VMM loader";

        ASSERT_EQ( hipModuleLoad( &module_, LOADER_CONTRACT_KERNEL_PATH ), hipSuccess );
        ASSERT_EQ( hipModuleGetFunction( &kernel_, module_, "sampleThroughBlock" ), hipSuccess );
        ASSERT_EQ( hipMalloc( &deviceLookups_, MaxLookups * sizeof( ContractLookup ) ), hipSuccess );
        ASSERT_EQ( hipMalloc( &deviceSamples_, MaxLookups * sizeof( ContractSample ) ), hipSuccess );
        ASSERT_EQ( hipHostMalloc( &hostLookups_, MaxLookups * sizeof( ContractLookup ) ), hipSuccess );
        ASSERT_EQ( hipHostMalloc( &hostSamples_, MaxLookups * sizeof( ContractSample ) ), hipSuccess );
    }

    void TearDown() override
    {
        // A test that stopped at a failure can leave a loader. It ends in the order of the header too: its tickets
        // are complete, because launch() waits for each one.
        for( const std::unique_ptr<Client>& client : clients_ )
        {
            if( client->loader )
            {
                EXPECT_EQ( hipStreamSynchronize( client->stream ), hipSuccess );
                client->loader.reset();
            }
        }
        clients_.clear();
        for( hipStream_t stream : streams_ )
            EXPECT_EQ( hipStreamDestroy( stream ), hipSuccess );
        streams_.clear();
        if( hostSamples_ )
            EXPECT_EQ( hipHostFree( hostSamples_ ), hipSuccess );
        if( hostLookups_ )
            EXPECT_EQ( hipHostFree( hostLookups_ ), hipSuccess );
        if( deviceSamples_ )
            EXPECT_EQ( hipFree( deviceSamples_ ), hipSuccess );
        if( deviceLookups_ )
            EXPECT_EQ( hipFree( deviceLookups_ ), hipSuccess );
        if( module_ )
            EXPECT_EQ( hipModuleUnload( module_ ), hipSuccess );
    }

    // A stream of the test. It lives until the end of the test.
    hipStream_t newStream()
    {
        hipStream_t stream = nullptr;
        EXPECT_EQ( hipStreamCreate( &stream ), hipSuccess );
        if( stream )
            streams_.push_back( stream );
        return stream;
    }

    // A loader of the options with its one stream: a new stream, or the stream of the caller. When the constructor
    // throws, the test fails and the loader of the client is null.
    Client& makeClient( const Options& options, hipStream_t stream = nullptr )
    {
        clients_.push_back( std::make_unique<Client>() );
        Client& client = *clients_.back();
        client.backend = options.backend;
        client.stream  = stream ? stream : newStream();
        EXPECT_NO_THROW( client.loader = std::make_unique<DemandTextureLoader>( options ) );
        return client;
    }

    // One launch of a client with its request pass, as the comment of the class has it: launchPrepare(), the
    // comparison of the block, the launch, processRequests(), Ticket::wait(). The launch is the kernel of this file on
    // the stream of the loader. It ends when the samples are on the host.
    void launch( Client& client, const std::vector<ContractLookup>& lookups, Launch& result )
    {
        DeviceContextBlock block;
        ASSERT_NO_FATAL_FAILURE( launchWithNoPass( client, lookups, result, block ) );

        // The pass of the launch. The test waits for its ticket before the next launchPrepare().
        ASSERT_NO_THROW( result.ticket = client.loader->processRequests( client.stream, block ) );
        result.ticket.wait();
        EXPECT_EQ( result.ticket.numTasksRemaining(), 0 ) << "a ticket is complete after wait()";
        EXPECT_GE( result.ticket.numTasksTotal(), 0 );
        client.tickets.push_back( result.ticket );
    }

    // The first part of launch(): launchPrepare(), the comparison of the block, and the launch. The block is that of
    // the launch: the device has the requests of the launch, and no pass took them.
    void launchWithNoPass( Client& client, const std::vector<ContractLookup>& lookups, Launch& result, DeviceContextBlock& block )
    {
        ASSERT_NE( client.loader, nullptr );
        ASSERT_FALSE( lookups.empty() );
        ASSERT_LE( lookups.size(), MaxLookups );
        uint32_t     count       = static_cast<uint32_t>( lookups.size() );
        const size_t lookupBytes = count * sizeof( ContractLookup );
        const size_t sampleBytes = count * sizeof( ContractSample );
        std::memcpy( hostLookups_, lookups.data(), lookupBytes );

        ASSERT_NO_THROW( client.loader->launchPrepare( client.stream, block ) );
        ASSERT_TRUE( matches( block, client.backend ) ) << "the block has the tag " << static_cast<uint32_t>( block.backend );

        // The launch. The kernel takes the block by value. Each sample starts as 0xEE bytes: a thread that makes no
        // lookup leaves them.
        ASSERT_EQ( hipMemcpyAsync( deviceLookups_, hostLookups_, lookupBytes, hipMemcpyHostToDevice, client.stream ), hipSuccess );
        ASSERT_EQ( hipMemsetAsync( deviceSamples_, 0xEE, sampleBytes, client.stream ), hipSuccess );
        DeviceContextBlock argument    = block;
        void*              arguments[] = { &argument, &deviceLookups_, &count, &deviceSamples_ };
        ASSERT_EQ( hipModuleLaunchKernel( kernel_, ( count + 63 ) / 64, 1, 1, 64, 1, 1, 0, client.stream, arguments, nullptr ),
                   hipSuccess );
        ASSERT_EQ( hipMemcpyAsync( hostSamples_, deviceSamples_, sampleBytes, hipMemcpyDeviceToHost, client.stream ), hipSuccess );
        ASSERT_EQ( hipStreamSynchronize( client.stream ), hipSuccess );
        result.samples.assign( hostSamples_, hostSamples_ + count );
        const size_t sampled =
            static_cast<size_t>( std::count_if( result.samples.begin(), result.samples.end(), [&]( const ContractSample& sample ) {
                return sample.sampler == static_cast<uint32_t>( client.backend ) && sample.resident <= 1;
            } ) );
        ASSERT_EQ( sampled, count ) << "each lookup of the launch goes through the sampler of " << nameOf( client.backend );
    }

    // Launches until each lookup is resident. `last` is the last launch.
    void loadUntilResident( Client& client, const std::vector<ContractLookup>& lookups, Launch& last, int* numLaunches = nullptr )
    {
        const Range all{ 0, lookups.size() };
        int         count = 0;
        do
        {
            ASSERT_NO_FATAL_FAILURE( launch( client, lookups, last ) );
            ++count;
        } while( !allResident( last.samples, all ) && count < MaxLaunches );
        if( numLaunches )
            *numLaunches = count;
        ASSERT_TRUE( allResident( last.samples, all ) ) << residentCount( last.samples, all ) << " of " << lookups.size()
                                                        << " lookups are resident after " << count << " launches";
    }

    // Registers the image with the point filter, loads it, and compares a sample of each lookup with the image.
    void registerAndLoad( Client& client, const std::shared_ptr<ContractImage>& image, uint32_t expectedId )
    {
        ASSERT_NE( client.loader, nullptr );
        uint32_t id = InvalidTextureId;
        ASSERT_NO_THROW( id = client.loader->createTexture( image, pointDescriptor() ) );
        ASSERT_EQ( id, expectedId );
        const std::vector<ContractLookup> lookups = texelCenters( id, *image );
        Launch                            last;
        ASSERT_NO_FATAL_FAILURE( loadUntilResident( client, lookups, last ) );
        EXPECT_TRUE( haveTheTexelsOf( *image, last.samples, lookups, { 0, lookups.size() } ) );
    }

    // The end of a loader, in the order of the header: each ticket is complete, the stream of the loader is
    // synchronized one time, and then the destructor runs.
    void endOf( Client& client )
    {
        ASSERT_NE( client.loader, nullptr );
        for( const Ticket& ticket : client.tickets )
            EXPECT_EQ( ticket.numTasksRemaining(), 0 ) << "each ticket is complete before the end";
        ASSERT_EQ( hipStreamSynchronize( client.stream ), hipSuccess );
        client.loader.reset();
    }

    hipModule_t     module_        = nullptr;
    hipFunction_t   kernel_        = nullptr;
    ContractLookup* deviceLookups_ = nullptr;
    ContractSample* deviceSamples_ = nullptr;
    ContractLookup* hostLookups_   = nullptr;
    ContractSample* hostSamples_   = nullptr;
    bool            vmmSupported_  = false;

    std::vector<std::unique_ptr<Client>> clients_;
    std::vector<hipStream_t>             streams_;
};

// A test that makes a loader of each backend needs a device that can make a VMM loader.
#define SKIP_WITHOUT_BOTH_BACKENDS()                                                                                   \
    if( !vmmSupported_ )                                                                                               \
    GTEST_SKIP() << "No virtual memory management: the device cannot make a loader of each backend"

// The same fixture, for the tests that abort a loader. An aborted loader of each backend stays alive with its device
// memory and its threads. So the instantiation of this suite has a name that starts with "Vmm" for both backends,
// and its tests run with the tests of the VMM loader: no test of that run resets the device.
// A test of this suite does not end an aborted loader with endOf(): that function is for a loader that is not
// aborted. It destroys the loader, and the destructor frees nothing.
class LoaderAbortContractTest : public LoaderContractTest
{
  protected:
    // The options of a loader that the test aborts. An aborted loader keeps the addresses that it reserved. So the
    // VMM loader reserves 4096 pages, which are 256 MiB of addresses, and not the 256 GiB of the default: many runs
    // of a test in one process then leave room.
    static Options abortOptionsOf( Backend backend )
    {
        Options options             = optionsOf( backend );
        options.vmm.maxVirtualPages = 4096;
        return options;
    }
};

}  // namespace

// "Creates the loader of options.backend." The loader fills a block with the tag of its backend, and a launch that
// samples nothing has a pass with no request.
TEST_P( LoaderContractTest, TheConstructorMakesALoaderOfTheBackend )
{
    const Backend backend = GetParam();
    Client&       client  = makeClient( optionsOf( backend ) );
    ASSERT_NE( client.loader, nullptr );
    DemandTextureLoader& loader = *client.loader;
    EXPECT_FALSE( loader.isAborted() );
    EXPECT_EQ( loader.getStatistics().numTextures, 0u );

    // A block that no loader filled is the block of no backend. launchPrepare() fills it for this backend only.
    DeviceContextBlock block;
    EXPECT_FALSE( matches( block, backend ) );
    ASSERT_NO_THROW( loader.launchPrepare( client.stream, block ) );
    EXPECT_TRUE( matches( block, backend ) ) << "the block has the tag " << static_cast<uint32_t>( block.backend );
    EXPECT_FALSE( matches( block, otherOf( backend ) ) );
    EXPECT_FALSE( matches( block, Backend::None ) );

    Ticket ticket;
    ASSERT_NO_THROW( ticket = loader.processRequests( client.stream, block ) );
    ticket.wait();
    EXPECT_EQ( ticket.numTasksTotal(), 0 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    client.tickets.push_back( ticket );
    ASSERT_NO_FATAL_FAILURE( endOf( client ) );
}

// Both backends in one process, one after the other: a loader of this backend, then a loader of the other backend,
// then a loader of this backend again. Each loads a texture and gives the texels of its image.
TEST_P( LoaderContractTest, OneLoaderAfterTheOtherInOneProcess )
{
    SKIP_WITHOUT_BOTH_BACKENDS();
    const Backend first = GetParam();
    uint32_t      seed  = 20;
    for( Backend backend : { first, otherOf( first ), first } )
    {
        SCOPED_TRACE( nameOf( backend ) );
        Client& client = makeClient( optionsOf( backend ) );
        ASSERT_NE( client.loader, nullptr );
        ASSERT_NO_FATAL_FAILURE( registerAndLoad( client, std::make_shared<ContractImage>( 256, 256, ++seed ), 0 ) );
        EXPECT_EQ( client.loader->getStatistics().numTextures, 1u );
        ASSERT_NO_FATAL_FAILURE( endOf( client ) );
    }
}

// Both backends in one process, alive at the same time. Each loader has its own stream, its own ids and its own
// image. The launches of the two take turns. The end of one loader leaves the other as it is.
TEST_P( LoaderContractTest, TwoLoadersAliveAtTheSameTime )
{
    SKIP_WITHOUT_BOTH_BACKENDS();
    Client& a = makeClient( optionsOf( GetParam() ) );
    Client& b = makeClient( optionsOf( otherOf( GetParam() ) ) );
    ASSERT_NE( a.loader, nullptr );
    ASSERT_NE( b.loader, nullptr );
    ASSERT_NE( a.stream, b.stream );

    const auto imageA = std::make_shared<ContractImage>( 256, 256, 31 );
    const auto imageB = std::make_shared<ContractImage>( 256, 256, 32 );
    uint32_t   idA    = InvalidTextureId;
    uint32_t   idB    = InvalidTextureId;
    ASSERT_NO_THROW( idA = a.loader->createTexture( imageA, pointDescriptor() ) );
    ASSERT_NO_THROW( idB = b.loader->createTexture( imageB, pointDescriptor() ) );
    EXPECT_EQ( idA, 0u );
    EXPECT_EQ( idB, 0u ) << "each loader counts its own ids";
    const std::vector<ContractLookup> lookupsA = texelCenters( idA, *imageA );
    const std::vector<ContractLookup> lookupsB = texelCenters( idB, *imageB );
    const Range                       allA{ 0, lookupsA.size() };
    const Range                       allB{ 0, lookupsB.size() };

    Launch launchA, launchB;
    for( int i = 0; i < MaxLaunches; ++i )
    {
        ASSERT_NO_FATAL_FAILURE( launch( a, lookupsA, launchA ) );
        ASSERT_NO_FATAL_FAILURE( launch( b, lookupsB, launchB ) );
        if( i == 0 )
        {
            EXPECT_EQ( residentCount( launchA.samples, allA ), 0u ) << nameOf( a.backend );
            EXPECT_EQ( residentCount( launchB.samples, allB ), 0u ) << nameOf( b.backend );
        }
        if( allResident( launchA.samples, allA ) && allResident( launchB.samples, allB ) )
            break;
    }
    EXPECT_TRUE( haveTheTexelsOf( *imageA, launchA.samples, lookupsA, allA ) ) << nameOf( a.backend );
    EXPECT_TRUE( haveTheTexelsOf( *imageB, launchB.samples, lookupsB, allB ) ) << nameOf( b.backend );
    EXPECT_EQ( a.loader->getStatistics().numTextures, 1u );
    EXPECT_EQ( b.loader->getStatistics().numTextures, 1u );

    // The first loader ends. The second one still has its texture, and its next launch requests nothing.
    ASSERT_NO_FATAL_FAILURE( endOf( a ) );
    ASSERT_NO_FATAL_FAILURE( launch( b, lookupsB, launchB ) );
    EXPECT_TRUE( haveTheTexelsOf( *imageB, launchB.samples, lookupsB, allB ) ) << nameOf( b.backend );
    EXPECT_EQ( launchB.ticket.numTasksTotal(), 0 );
    ASSERT_NO_FATAL_FAILURE( endOf( b ) );
}

// "Throws std::invalid_argument for ... maxTextures or maxRequests of 0 ... before its first HIP call. A constructor
// that throws leaves no HIP resource."
// The detectors, over 48 refused constructors:
//  - The free memory of the device does not change. This detector is coarse.
//  - The hook of the library has no record. Hardware textures: the constructor made no HIP call. VMM: the constructor
//    started no thread of the loader. For the VMM backend, "before its first HIP call" is read from the code, and
//    VmmOptionsCheck shows that one function with no HIP call examines the options.
TEST_P( LoaderContractTest, OptionsWithNoTextureOrNoRequestAreRefused )
{
    const Backend    backend = GetParam();
    LoaderHipRecords records;
    const size_t     freeBefore = freeDeviceMemory();
    for( int repeat = 0; repeat < 16; ++repeat )
    {
        Options noTexture     = optionsOf( backend );
        noTexture.maxTextures = 0;
        std::string text      = refusalOf( [&] { DemandTextureLoader loader( noTexture ); } );
        EXPECT_TRUE( isRefusal( text ) ) << text;
        EXPECT_NE( text.find( "maxTextures" ), std::string::npos ) << text;

        Options noRequest     = optionsOf( backend );
        noRequest.maxRequests = 0;
        text                  = refusalOf( [&] { DemandTextureLoader loader( noRequest ); } );
        EXPECT_TRUE( isRefusal( text ) ) << text;
        EXPECT_NE( text.find( "maxRequests" ), std::string::npos ) << text;

        Options neither     = optionsOf( backend );
        neither.maxTextures = 0;
        neither.maxRequests = 0;
        text                = refusalOf( [&] { DemandTextureLoader loader( neither ); } );
        EXPECT_TRUE( isRefusal( text ) ) << text;
    }
    EXPECT_EQ( freeDeviceMemory(), freeBefore ) << "a refused constructor leaves no device memory";
    EXPECT_EQ( records.count(), 0u ) << "a refused constructor makes no HIP call that the hook counts, and starts no "
                                        "thread";

    // The control: 1 texture and 1 request are in the range, and the loader then obeys them. The second texture is
    // one more than Options::maxTextures.
    Options smallest     = optionsOf( backend );
    smallest.maxTextures = 1;
    smallest.maxRequests = 1;
    Client& client       = makeClient( smallest );
    ASSERT_NE( client.loader, nullptr );
    EXPECT_EQ( client.loader->createTexture( std::make_shared<ContractImage>( 256, 256, 41 ), pointDescriptor() ), 0u );
    EXPECT_THROW( client.loader->createTexture( std::make_shared<ContractImage>( 256, 256, 42 ), pointDescriptor() ),
                  std::runtime_error );
    EXPECT_EQ( client.loader->getStatistics().numTextures, 1u );
    ASSERT_NO_FATAL_FAILURE( endOf( client ) );
    // The control of the hook. The destructor waited for the threads of the loader, so each one left its record.
    EXPECT_GT( records.count(), 0u ) << "the hook has no record of a loader that was made";
}

// Register, request, wait, sample. "The pixels are not loaded until a launch requests them": no lookup of the first
// launch is resident. After the passes of some launches each lookup is resident and has the texel of the image. The
// texels are from level 0, from level 1, from the mip tail and from the last level.
TEST_P( LoaderContractTest, ATextureIsNotResidentAtTheFirstLaunchAndHasTheTexelsOfItsImageLater )
{
    Client& client = makeClient( optionsOf( GetParam() ) );
    ASSERT_NE( client.loader, nullptr );
    const auto image = std::make_shared<ContractImage>( 256, 256, 51 );
    uint32_t   id    = InvalidTextureId;
    ASSERT_NO_THROW( id = client.loader->createTexture( image, pointDescriptor() ) );
    EXPECT_EQ( id, 0u ) << "the first id is 0";
    EXPECT_EQ( client.loader->getStatistics().numTextures, 1u );
    const std::vector<ContractLookup> lookups = texelCenters( id, *image );
    const Range                       all{ 0, lookups.size() };

    // The first launch: nothing is resident, and the pass has requests.
    Launch first;
    ASSERT_NO_FATAL_FAILURE( launch( client, lookups, first ) );
    EXPECT_EQ( residentCount( first.samples, all ), 0u );
    EXPECT_GT( first.ticket.numTasksTotal(), 0 ) << "the first launch asks for the texture";

    // Later launches.
    Launch later;
    int    numLaunches = 0;
    ASSERT_NO_FATAL_FAILURE( loadUntilResident( client, lookups, later, &numLaunches ) );
    EXPECT_TRUE( haveTheTexelsOf( *image, later.samples, lookups, all ) );

    // The texture stays resident: one more launch has the same texels and asks for nothing.
    Launch again;
    ASSERT_NO_FATAL_FAILURE( launch( client, lookups, again ) );
    EXPECT_TRUE( haveTheTexelsOf( *image, again.samples, lookups, all ) );
    EXPECT_EQ( again.ticket.numTasksTotal(), 0 ) << "a launch with each texture resident asks for nothing";

    const Statistics statistics = client.loader->getStatistics();
    EXPECT_EQ( statistics.numTextures, 1u );
    EXPECT_EQ( statistics.numFailedReads, 0u );
    EXPECT_EQ( statistics.numFailedRequests, 0u );
    ASSERT_NO_FATAL_FAILURE( endOf( client ) );
}

// One image object goes through both backends. A loader of this backend and a loader of the other backend are alive
// at the same time, and both register the same object. Each gives the texels of the image. The object has
// readMipLevel() and readTile(), and it takes the default readMipTail().
TEST_P( LoaderContractTest, OneImageObjectGoesThroughBothBackends )
{
    SKIP_WITHOUT_BOTH_BACKENDS();
    const auto image = std::make_shared<ContractImage>( 256, 256, 61 );
    Client&    a     = makeClient( optionsOf( GetParam() ) );
    Client&    b     = makeClient( optionsOf( otherOf( GetParam() ) ) );
    ASSERT_NE( a.loader, nullptr );
    ASSERT_NE( b.loader, nullptr );

    // The loader of this backend takes the object first. Then the loader of the other backend takes the same object.
    ASSERT_NO_FATAL_FAILURE( registerAndLoad( a, image, 0 ) ) << nameOf( a.backend );
    ASSERT_NO_FATAL_FAILURE( registerAndLoad( b, image, 0 ) ) << nameOf( b.backend );

    // The object was read in the way of each backend: level 0 as one level, and tiles.
    EXPECT_GT( image->wholeLevelZeroReads(), 0u ) << "the hardware backend reads whole levels";
    EXPECT_GT( image->tileReads(), 0u ) << "the VMM backend reads tiles";

    // The first loader still has the texels after the other backend read the object.
    const std::vector<ContractLookup> lookups = texelCenters( 0, *image );
    Launch                            again;
    ASSERT_NO_FATAL_FAILURE( launch( a, lookups, again ) );
    EXPECT_TRUE( haveTheTexelsOf( *image, again.samples, lookups, { 0, lookups.size() } ) ) << nameOf( a.backend );
    EXPECT_EQ( again.ticket.numTasksTotal(), 0 );

    // "The loader keeps the image source until the loader is destroyed."
    EXPECT_GE( image.use_count(), 3 );
    ASSERT_NO_FATAL_FAILURE( endOf( a ) );
    ASSERT_NO_FATAL_FAILURE( endOf( b ) );
    EXPECT_EQ( image.use_count(), 1 );
}

// createTexture(): two calls with one image source, the same ImageSource object.
// What holds for both backends:
//  - The second call throws nothing, and the loader opens the image one time.
//  - "Each call returns a new id, also for the same image source": the second id is the first plus 1, and
//    Statistics::numTextures is 2.
//  - Statistics::numImageSources is 1.
//  - A lookup through each returned id has the texels of the image.
//  - The image is read as for one texture: the reads are those of a loader with one call and the same lookups.
//  - unloadTexture() of one returned id frees the memory that both ids use: the next launch finds the lookups of
//    both ids not resident and requests them, and then they have the texels of the image again.
//  - Each id samples with its own descriptor: at points outside 0 to 1, the id with the wrap mode and the id with
//    the clamp mode are each equal to their host reference, and the two differ.
TEST_P( LoaderContractTest, TwoCallsWithOneImageSource )
{
    const Backend backend = GetParam();
    Client&       client  = makeClient( optionsOf( backend ) );
    ASSERT_NE( client.loader, nullptr );
    DemandTextureLoader&    loader = *client.loader;
    const auto              image  = std::make_shared<ContractImage>( 256, 256, 161 );
    const TextureDescriptor wrap   = pointDescriptor();
    TextureDescriptor       clamp  = pointDescriptor();
    clamp.addressMode[0]           = hipAddressModeClamp;
    clamp.addressMode[1]           = hipAddressModeClamp;

    uint32_t first  = InvalidTextureId;
    uint32_t second = InvalidTextureId;
    ASSERT_NO_THROW( first = loader.createTexture( image, wrap ) );
    ASSERT_NO_THROW( second = loader.createTexture( image, clamp ) ) << "the second call with the same image source";
    EXPECT_EQ( first, 0u );
    EXPECT_EQ( second, first + 1 );
    Statistics statistics = loader.getStatistics();
    EXPECT_EQ( statistics.numTextures, 2u );
    EXPECT_EQ( statistics.numImageSources, 1u );

    // Texel centers through each returned id.
    std::vector<ContractLookup> lookups;
    const Range                 ofFirst  = append( lookups, texelCenters( first, *image ) );
    const Range                 ofSecond = append( lookups, texelCenters( second, *image ) );
    Launch                      loaded;
    ASSERT_NO_FATAL_FAILURE( loadUntilResident( client, lookups, loaded ) );
    EXPECT_TRUE( haveTheTexelsOf( *image, loaded.samples, lookups, ofFirst ) );
    EXPECT_TRUE( haveTheTexelsOf( *image, loaded.samples, lookups, ofSecond ) );
    EXPECT_EQ( image->opens(), 1u ) << "the loader opens the image one time";
    statistics = loader.getStatistics();
    EXPECT_EQ( statistics.numImageSources, 1u );
    EXPECT_EQ( statistics.numFailedRequests, 0u );

    // The image was read as for one texture. The control is a loader with one call, an image with the same
    // texels, and the same lookups through its one id.
    {
        Client& control = makeClient( optionsOf( backend ) );
        ASSERT_NE( control.loader, nullptr );
        const auto controlImage = std::make_shared<ContractImage>( 256, 256, 161 );
        uint32_t   controlId    = InvalidTextureId;
        ASSERT_NO_THROW( controlId = control.loader->createTexture( controlImage, wrap ) );
        std::vector<ContractLookup> controlLookups = texelCenters( controlId, *controlImage );
        append( controlLookups, texelCenters( controlId, *controlImage ) );
        Launch controlLoaded;
        ASSERT_NO_FATAL_FAILURE( loadUntilResident( control, controlLookups, controlLoaded ) );
        EXPECT_EQ( image->tileReads(), controlImage->tileReads() ) << "the tiles of the image were read two times";
        EXPECT_EQ( image->wholeLevelZeroReads(), controlImage->wholeLevelZeroReads() );
        const Statistics controlStatistics = control.loader->getStatistics();
        EXPECT_EQ( statistics.bytesTransferredToDevice, controlStatistics.bytesTransferredToDevice );
        EXPECT_EQ( statistics.residentTileBytes, controlStatistics.residentTileBytes );
        EXPECT_EQ( statistics.residentTextureBytes, controlStatistics.residentTextureBytes );
        EXPECT_EQ( statistics.virtualTextureBytes, controlStatistics.virtualTextureBytes );
        ASSERT_NO_FATAL_FAILURE( endOf( control ) );
    }

    // unloadTexture() of one returned id: the memory that goes is that of both ids. The next launch finds the
    // lookups of both ids not resident and requests them. Then the texels are right again. The same for the
    // other id.
    for( const uint32_t unloaded : { second, first } )
    {
        SCOPED_TRACE( testing::Message() << "unloadTexture() of the id " << unloaded );
        loader.unloadTexture( unloaded );
        Launch afterUnload;
        ASSERT_NO_FATAL_FAILURE( launch( client, lookups, afterUnload ) );
        EXPECT_EQ( residentCount( afterUnload.samples, ofFirst ), 0u ) << "a lookup of the first id is resident";
        EXPECT_EQ( residentCount( afterUnload.samples, ofSecond ), 0u ) << "a lookup of the second id is resident";
        EXPECT_GT( afterUnload.ticket.numTasksTotal(), 0 ) << "the launch requests the image again";
        Launch reloaded;
        ASSERT_NO_FATAL_FAILURE( loadUntilResident( client, lookups, reloaded ) );
        EXPECT_TRUE( haveTheTexelsOf( *image, reloaded.samples, lookups, ofFirst ) );
        EXPECT_TRUE( haveTheTexelsOf( *image, reloaded.samples, lookups, ofSecond ) );
    }
    statistics = loader.getStatistics();
    EXPECT_EQ( statistics.numTextures, 2u ) << "both ids stay registered";
    EXPECT_EQ( statistics.numImageSources, 1u );

    // Each id samples with its own descriptor: points outside 0 to 1, at centers of texels of the levels 0 and 1.
    {
        EXPECT_EQ( image->opens(), 1u ) << "the loader opened the image again after an unload";
        const std::pair<float, float> shifts[] = { { 1.0f, 0.0f }, { 0.0f, -1.0f }, { -2.0f, 1.0f }, { 3.0f, 2.0f } };
        std::vector<ContractLookup>   outside;
        for( const uint32_t level : { 0u, 1u } )
        {
            const uint32_t width  = image->levelWidth( level );
            const uint32_t height = image->levelHeight( level );
            for( const auto& [shiftU, shiftV] : shifts )
            {
                for( uint32_t j = 0; j < 6; ++j )
                {
                    for( uint32_t i = 0; i < 6; ++i )
                    {
                        const uint32_t x = ( 2 * i + 1 ) * width / 12;
                        const uint32_t y = ( 2 * j + 1 ) * height / 12;
                        outside.push_back( { 0, ( static_cast<float>( x ) + 0.5f ) / static_cast<float>( width ) + shiftU,
                                             ( static_cast<float>( y ) + 0.5f ) / static_cast<float>( height ) + shiftV,
                                             static_cast<float>( level ) } );
                    }
                }
            }
        }
        // The same points through the id with the wrap mode, and then through the id with the clamp mode.
        std::vector<ContractLookup> lookupsOutside;
        for( const uint32_t id : { first, second } )
        {
            for( ContractLookup lookup : outside )
            {
                lookup.textureId = id;
                lookupsOutside.push_back( lookup );
            }
        }
        Launch sampled;
        ASSERT_NO_FATAL_FAILURE( loadUntilResident( client, lookupsOutside, sampled ) );
        size_t wrong = 0, different = 0;
        for( size_t i = 0; i < outside.size(); ++i )
        {
            const float4          ofWrap      = referenceOutside( *image, outside[i], hipAddressModeWrap );
            const float4          ofClamp     = referenceOutside( *image, outside[i], hipAddressModeClamp );
            const ContractSample& wrapSample  = sampled.samples[i];
            const ContractSample& clampSample = sampled.samples[outside.size() + i];
            wrong += wrapSample.resident == 1 && largestDifference( wrapSample.value, ofWrap ) <= 1e-6f ? 0 : 1;
            wrong += clampSample.resident == 1 && largestDifference( clampSample.value, ofClamp ) <= 1e-6f ? 0 : 1;
            different += largestDifference( wrapSample.value, clampSample.value ) > 1e-3f ? 1 : 0;
        }
        EXPECT_EQ( wrong, 0u ) << "lookups that are not equal to the host reference of the address mode of their id";
        EXPECT_GT( different, outside.size() / 2 ) << "the id with the wrap mode and the id with the clamp mode differ";
    }
    ASSERT_NO_FATAL_FAILURE( endOf( client ) );
}

// createTexture(): an id without TextureDescriptor::sRGB and an id with it, of one image source with 8 unsigned bits
// for each channel. What holds for both backends:
//  - The second id is the first plus 1, Statistics::numTextures is 2 and Statistics::numImageSources is 1.
//  - The two ids share the image: the loader opens it one time, and the reads and the resident bytes are those of a
//    loader with one call and the same lookups.
//  - Each id samples with its own descriptor: the id without sRGB has the bytes of the image divided by 255. The id
//    with sRGB has the decoded value of each color channel, and the plain alpha. The two differ.
//  - unloadTexture() of one id frees the memory that both ids use, and then both have their texels again.
TEST_P( LoaderContractTest, AnSrgbIdAndALinearIdOfOneByteImage )
{
    const Backend backend = GetParam();
    Client&       client  = makeClient( optionsOf( backend ) );
    ASSERT_NE( client.loader, nullptr );
    DemandTextureLoader&    loader = *client.loader;
    const auto              image  = std::make_shared<ContractImage>( 256, 256, 173 );
    const TextureDescriptor linear = pointDescriptor();
    TextureDescriptor       srgb   = pointDescriptor();
    srgb.sRGB                      = true;

    uint32_t first  = InvalidTextureId;
    uint32_t second = InvalidTextureId;
    ASSERT_NO_THROW( first = loader.createTexture( image, linear ) );
    ASSERT_NO_THROW( second = loader.createTexture( image, srgb ) ) << "the second call with the same image source";
    EXPECT_EQ( second, first + 1 );
    Statistics statistics = loader.getStatistics();
    EXPECT_EQ( statistics.numTextures, 2u );
    EXPECT_EQ( statistics.numImageSources, 1u );

    std::vector<ContractLookup> lookups;
    const Range                 ofLinear = append( lookups, texelCenters( first, *image ) );
    const Range                 ofSrgb   = append( lookups, texelCenters( second, *image ) );
    // The lookups of the id with sRGB: each color channel is the decoded value of its byte, with a difference of
    // 1/512 at the most, and alpha is the byte divided by 255. The lookup with the same index of the id without
    // sRGB has other colors.
    const auto decodes = [&]( const std::vector<ContractSample>& samples ) -> testing::AssertionResult {
        size_t wrong = 0, different = 0;
        for( size_t i = ofSrgb.begin; i < ofSrgb.end; ++i )
        {
            const ContractLookup& lookup = lookups[i];
            const uint32_t        level  = static_cast<uint32_t>( std::lround( lookup.lod ) );
            const uint32_t x = static_cast<uint32_t>( std::floor( lookup.u * static_cast<float>( image->levelWidth( level ) ) ) );
            const uint32_t y =
                static_cast<uint32_t>( std::floor( lookup.v * static_cast<float>( image->levelHeight( level ) ) ) );
            const float4& actual = samples[i].value;
            const float   colors[3]{ actual.x, actual.y, actual.z };
            bool          right = samples[i].resident == 1;
            for( uint32_t channel = 0; channel < 3; ++channel )
                right = right
                        && std::fabs( colors[channel] - detail::SRGB8_TO_LINEAR[image->texel( level, x, y, channel )] )
                               <= 1.0f / 512.0f;
            right = right && std::fabs( actual.w - static_cast<float>( image->texel( level, x, y, 3 ) ) / 255.0f ) <= 1e-6f;
            wrong += right ? 0 : 1;
            const float4& plain = samples[ofLinear.begin + ( i - ofSrgb.begin )].value;
            different += std::max( std::max( std::fabs( actual.x - plain.x ), std::fabs( actual.y - plain.y ) ),
                                   std::fabs( actual.z - plain.z ) )
                                 > 1.0f / 512.0f ?
                             1 :
                             0;
        }
        const size_t count = ofSrgb.end - ofSrgb.begin;
        if( wrong != 0 )
            return testing::AssertionFailure()
                   << wrong << " of " << count << " lookups of the id with sRGB do not have the decoded texel";
        if( different <= count / 2 )
            return testing::AssertionFailure() << "the id with sRGB and the id without it differ in " << different
                                               << " of " << count << " lookups only";
        return testing::AssertionSuccess();
    };
    Launch loaded;
    ASSERT_NO_FATAL_FAILURE( loadUntilResident( client, lookups, loaded ) );
    EXPECT_TRUE( haveTheTexelsOf( *image, loaded.samples, lookups, ofLinear ) );
    EXPECT_TRUE( decodes( loaded.samples ) );
    EXPECT_EQ( image->opens(), 1u ) << "the loader opens the image one time";
    statistics = loader.getStatistics();
    EXPECT_EQ( statistics.numFailedRequests, 0u );

    // The image was read as for one texture. The control is a loader with one call, an image with the same
    // texels, and the same lookups through its one id.
    {
        Client& control = makeClient( optionsOf( backend ) );
        ASSERT_NE( control.loader, nullptr );
        const auto controlImage = std::make_shared<ContractImage>( 256, 256, 173 );
        uint32_t   controlId    = InvalidTextureId;
        ASSERT_NO_THROW( controlId = control.loader->createTexture( controlImage, linear ) );
        std::vector<ContractLookup> controlLookups = texelCenters( controlId, *controlImage );
        append( controlLookups, texelCenters( controlId, *controlImage ) );
        Launch controlLoaded;
        ASSERT_NO_FATAL_FAILURE( loadUntilResident( control, controlLookups, controlLoaded ) );
        EXPECT_EQ( image->tileReads(), controlImage->tileReads() ) << "the tiles of the image were read two times";
        EXPECT_EQ( image->wholeLevelZeroReads(), controlImage->wholeLevelZeroReads() );
        const Statistics controlStatistics = control.loader->getStatistics();
        EXPECT_EQ( statistics.bytesTransferredToDevice, controlStatistics.bytesTransferredToDevice );
        EXPECT_EQ( statistics.residentTileBytes, controlStatistics.residentTileBytes );
        EXPECT_EQ( statistics.residentTextureBytes, controlStatistics.residentTextureBytes );
        ASSERT_NO_FATAL_FAILURE( endOf( control ) );
    }

    // unloadTexture() of one id: the memory that goes is that of both ids. Then both have their texels again.
    for( const uint32_t unloaded : { second, first } )
    {
        SCOPED_TRACE( testing::Message() << "unloadTexture() of the id " << unloaded );
        loader.unloadTexture( unloaded );
        Launch afterUnload;
        ASSERT_NO_FATAL_FAILURE( launch( client, lookups, afterUnload ) );
        EXPECT_EQ( residentCount( afterUnload.samples, ofLinear ), 0u ) << "a lookup of the id without sRGB is "
                                                                           "resident";
        EXPECT_EQ( residentCount( afterUnload.samples, ofSrgb ), 0u ) << "a lookup of the id with sRGB is resident";
        Launch reloaded;
        ASSERT_NO_FATAL_FAILURE( loadUntilResident( client, lookups, reloaded ) );
        EXPECT_TRUE( haveTheTexelsOf( *image, reloaded.samples, lookups, ofLinear ) );
        EXPECT_TRUE( decodes( reloaded.samples ) );
    }
    EXPECT_EQ( image->opens(), 1u );
    ASSERT_NO_FATAL_FAILURE( endOf( client ) );
}

// createTexture(): "The call can open the image, and it throws when that fails. A backend that opens the image
// later logs the failure one time and makes the texture empty: a lookup returns zero and says "resident"."
// The image of the test has an open() that throws. The rule of each backend:
//  - Hardware textures: createTexture() opens the image. The call throws std::runtime_error, registers nothing and
//    uses no id. Statistics::numFailedOpens stays 0.
//  - VMM: createTexture() returns the id and does not open the image. The loader opens it when a launch first
//    samples the texture. The texture is then empty: the launches of a client that go on until nothing is requested
//    come to their end, each lookup is zero and says "resident", the log has one line, and
//    Statistics::numFailedOpens counts the texture. It is no failed request.
// In both backends the loader goes on: the next image gets the next id and has its texels.
TEST_P( LoaderContractTest, AnImageThatDoesNotOpenThrowsOrMakesTheTextureEmpty )
{
    const Backend backend = GetParam();
    Client&       client  = makeClient( optionsOf( backend ) );
    ASSERT_NE( client.loader, nullptr );
    DemandTextureLoader& loader = *client.loader;
    const auto           closed = std::make_shared<ContractImage>( 256, 256, 141 );
    closed->failOpen();
    const auto                        image         = std::make_shared<ContractImage>( 256, 256, 142 );
    const std::vector<ContractLookup> lookupsOfZero = texelCenters( 0, *closed );
    const Range                       allOfZero{ 0, lookupsOfZero.size() };

    if( backend == Backend::HardwareTextures )
    {
        // The call opens the image, and it throws.
        std::string text;
        try
        {
            loader.createTexture( closed, pointDescriptor() );
            text = "no exception";
        }
        catch( const std::runtime_error& error )
        {
            text = std::string( "std::runtime_error: " ) + error.what();
        }
        catch( const std::exception& error )
        {
            text = std::string( "another exception: " ) + error.what();
        }
        EXPECT_EQ( text.rfind( "std::runtime_error: ", 0 ), 0u ) << text;
        EXPECT_NE( text.find( "the image did not open" ), std::string::npos ) << text;
        EXPECT_NE( text.find( "the image of the contract test does not open" ), std::string::npos ) << text;
        EXPECT_EQ( closed->opens(), 1u ) << "createTexture() opens the image";

        // "A call that throws registers nothing and uses no id."
        EXPECT_EQ( closed.use_count(), 1 ) << "the loader keeps the image source of a call that threw";
        Statistics statistics = loader.getStatistics();
        EXPECT_EQ( statistics.numTextures, 0u );
        EXPECT_EQ( statistics.numFailedOpens, 0u ) << "createTexture() threw: the caller has the failure";
        EXPECT_EQ( statistics.numFailedRequests, 0u );
        // The id 0 is the id of no texture: a lookup with it is zero and resident, and it records no request.
        Launch noTexture;
        ASSERT_NO_FATAL_FAILURE( launch( client, lookupsOfZero, noTexture ) );
        EXPECT_TRUE( areZeroAndResident( noTexture.samples, allOfZero ) );
        EXPECT_EQ( noTexture.ticket.numTasksTotal(), 0 );

        // The next image gets the id 0, and it has its texels.
        ASSERT_NO_FATAL_FAILURE( registerAndLoad( client, image, 0 ) );
        statistics = loader.getStatistics();
        EXPECT_EQ( statistics.numTextures, 1u );
        EXPECT_EQ( statistics.numFailedOpens, 0u );
    }
    else
    {
        // The call returns the id, and it does not open the image.
        uint32_t id = InvalidTextureId;
        ASSERT_NO_THROW( id = loader.createTexture( closed, pointDescriptor() ) );
        EXPECT_EQ( id, 0u );
        EXPECT_EQ( closed->opens(), 0u ) << "createTexture() does not open the image";
        EXPECT_EQ( closed.use_count(), 2 ) << "the loader keeps the image source";
        Statistics statistics = loader.getStatistics();
        EXPECT_EQ( statistics.numTextures, 1u );
        EXPECT_EQ( statistics.numFailedOpens, 0u );

        // The launches of a client that go on until a launch requests nothing. The loop has a limit: with the rule
        // of before, each launch requested the texture again, and the loop did not end.
        LoaderLogCapture log;
        std::vector<int> requests;
        Launch           last;
        for( int i = 0; i < MaxLaunches; ++i )
        {
            ASSERT_NO_FATAL_FAILURE( launch( client, lookupsOfZero, last ) );
            requests.push_back( last.ticket.numTasksTotal() );
            if( requests.back() == 0 )
                break;
        }
        const std::string text = log.stop();
        EXPECT_EQ( requests, ( std::vector<int>{ 1, 0 } ) ) << "the first launch requests the texture, and the second "
                                                               "one requests nothing";
        EXPECT_TRUE( areZeroAndResident( last.samples, allOfZero ) );
        EXPECT_EQ( closed->opens(), 1u ) << "the loader opens the image one time";
        EXPECT_EQ( countLines( text, "the image did not open" ), 1u ) << text;
        EXPECT_EQ( countLines( text, "the image of the contract test does not open" ), 1u ) << text;
        statistics = loader.getStatistics();
        EXPECT_EQ( statistics.numTextures, 1u ) << "the texture stays registered";
        EXPECT_EQ( statistics.numFailedOpens, 1u );
        EXPECT_EQ( statistics.numFailedRequests, 0u );
        EXPECT_EQ( statistics.numFailedReads, 0u );

        // The next image gets the id 1, and it has its texels. The empty texture stays empty beside it, also after
        // unloadTexture(): no launch requests it, and the loader does not open its image again.
        ASSERT_NO_FATAL_FAILURE( registerAndLoad( client, image, 1 ) );
        loader.unloadTexture( 0 );
        std::vector<ContractLookup> lookups;
        const Range                 ofTheEmptyTexture = append( lookups, lookupsOfZero );
        const Range                 ofTheImage        = append( lookups, texelCenters( 1, *image ) );
        Launch                      both;
        ASSERT_NO_FATAL_FAILURE( launch( client, lookups, both ) );
        EXPECT_TRUE( areZeroAndResident( both.samples, ofTheEmptyTexture ) );
        EXPECT_TRUE( haveTheTexelsOf( *image, both.samples, lookups, ofTheImage ) );
        EXPECT_EQ( both.ticket.numTasksTotal(), 0 );
        statistics = loader.getStatistics();
        EXPECT_EQ( statistics.numTextures, 2u );
        EXPECT_EQ( statistics.numFailedOpens, 1u );
        EXPECT_EQ( statistics.numFailedRequests, 0u );
        EXPECT_EQ( closed->opens(), 1u );
    }
    ASSERT_NO_FATAL_FAILURE( endOf( client ) );
}

// processRequests(): "A read that the image source failed. What failed is resident and reads as zero. See
// Statistics::numFailedReads." One rule for both backends, and one body:
//  - The pass and the wait for its ticket throw nothing, and the failure is no failed request.
//  - The launches of a client that go on until a launch requests nothing come to their end.
//  - Each lookup of the texture is zero and says "resident".
//  - The log has one line for the texture, at the level Warn.
//  - Statistics::numFailedReads counts what failed: the texture (hardware textures), or the tiles and the mip tail
//    that the lookups read (VMM).
// A read fails when it returns false, and when it throws: the test has the form that throws std::bad_alloc. The body
// runs one time for each form, each with a loader of its own.
// The loader goes on: the next image has its texels beside the texture that reads as zero. unloadTexture() frees
// what reads as zero, and a later request reads the image again: with reads that pass, the texture has its texels.
TEST_P( LoaderContractTest, AReadThatFailsMakesTheTextureResidentAndZero )
{
    const Backend backend = GetParam();
    for( const ContractImage::ReadFailure form : { ContractImage::ReadFailure::ReturnsFalse, ContractImage::ReadFailure::ThrowsBadAlloc } )
    {
        SCOPED_TRACE( form == ContractImage::ReadFailure::ReturnsFalse ? "a read returns false" : "a read throws std::bad_alloc" );
        Client& client = makeClient( optionsOf( backend ) );
        ASSERT_NE( client.loader, nullptr );
        DemandTextureLoader& loader  = *client.loader;
        const auto           failing = std::make_shared<ContractImage>( 256, 256, 151 );
        const auto           image   = std::make_shared<ContractImage>( 256, 256, 152 );
        uint32_t             id      = InvalidTextureId;
        ASSERT_NO_THROW( id = loader.createTexture( failing, pointDescriptor() ) );
        ASSERT_EQ( id, 0u );
        failing->failReads( form );
        const std::vector<ContractLookup> lookupsOfZero = texelCenters( 0, *failing );
        const Range                       allOfZero{ 0, lookupsOfZero.size() };

        // The launches of a client that go on until a launch requests nothing. The loop has a limit: with the rule
        // of before, each launch of the hardware backend requested the texture again, and the loop did not end.
        // launch() fails the test when processRequests() or the wait for the ticket throws.
        LoaderLogCapture log( LogLevel::Warn );
        std::vector<int> requests;
        Launch           last;
        for( int i = 0; i < MaxLaunches; ++i )
        {
            ASSERT_NO_FATAL_FAILURE( launch( client, lookupsOfZero, last ) );
            requests.push_back( last.ticket.numTasksTotal() );
            if( requests.back() == 0 )
                break;
        }
        const std::string text = log.stop();
        EXPECT_GT( requests.front(), 0 ) << "the first launch requests the texture";
        EXPECT_EQ( requests.back(), 0 ) << "a launch still requests the texture after " << requests.size() << " launches";
        EXPECT_LT( requests.size(), static_cast<size_t>( MaxLaunches ) );
        EXPECT_TRUE( areZeroAndResident( last.samples, allOfZero ) );
        EXPECT_EQ( countLines( text, "could not be read and reads as zero" ), 1u ) << text;
        EXPECT_EQ( countLines( text, "texture 0" ), 1u ) << text;

        // What failed counts in numFailedReads, and in no other field of a failure.
        // Hardware textures: 1, the texture. VMM: 6, what the lookups read: the 4 tiles of level 0, the tile of
        // level 1, and the mip tail.
        const size_t failedReads = backend == Backend::HardwareTextures ? 1u : 6u;
        Statistics   statistics  = loader.getStatistics();
        EXPECT_EQ( statistics.numFailedReads, failedReads );
        EXPECT_EQ( statistics.numFailedOpens, 0u );
        EXPECT_EQ( statistics.numFailedRequests, 0u );
        EXPECT_GT( failing->failedReads(), 0u );

        // The loader goes on: the next image gets the next id and has its texels. The first texture stays zero
        // beside it, and no launch requests it: the loader does not read its image again.
        const uint32_t readsThatFailed = failing->failedReads();
        ASSERT_NO_FATAL_FAILURE( registerAndLoad( client, image, 1 ) );
        std::vector<ContractLookup> lookups;
        const Range                 ofTheFailedImage = append( lookups, lookupsOfZero );
        const Range                 ofTheImage       = append( lookups, texelCenters( 1, *image ) );
        Launch                      both;
        ASSERT_NO_FATAL_FAILURE( launch( client, lookups, both ) );
        EXPECT_TRUE( areZeroAndResident( both.samples, ofTheFailedImage ) );
        EXPECT_TRUE( haveTheTexelsOf( *image, both.samples, lookups, ofTheImage ) );
        EXPECT_EQ( both.ticket.numTasksTotal(), 0 );
        EXPECT_EQ( failing->failedReads(), readsThatFailed ) << "the loader read the image again";
        EXPECT_EQ( loader.getStatistics().numFailedReads, failedReads );

        // unloadTexture() frees what reads as zero. The reads pass now: the next launches request the texture
        // again, the loader reads the image again, and the texture has the texels of its image.
        failing->failReads( ContractImage::ReadFailure::None );
        loader.unloadTexture( 0 );
        Launch reloaded;
        ASSERT_NO_FATAL_FAILURE( loadUntilResident( client, lookups, reloaded ) );
        EXPECT_TRUE( haveTheTexelsOf( *failing, reloaded.samples, lookups, ofTheFailedImage ) );
        EXPECT_TRUE( haveTheTexelsOf( *image, reloaded.samples, lookups, ofTheImage ) );
        statistics = loader.getStatistics();
        EXPECT_EQ( statistics.numFailedReads, failedReads ) << "a read that passes adds no count";
        EXPECT_EQ( statistics.numFailedRequests, 0u );
        EXPECT_EQ( statistics.numTextures, 2u );
        ASSERT_NO_FATAL_FAILURE( endOf( client ) );
    }
}

// unloadTexture(): "The texture stays registered and keeps its id. A launch that samples it requests it again." "The
// call unloads the texture of this id only." unloadAll(): "unloadTexture() for each texture that is registered now."
// The two textures have two image objects.
TEST_P( LoaderContractTest, AnUnloadedTextureIsRequestedAgainAndKeepsItsId )
{
    Client& client = makeClient( optionsOf( GetParam() ) );
    ASSERT_NE( client.loader, nullptr );
    DemandTextureLoader& loader = *client.loader;
    const auto           imageA = std::make_shared<ContractImage>( 256, 256, 71 );
    const auto           imageB = std::make_shared<ContractImage>( 256, 256, 72 );
    uint32_t             idA    = InvalidTextureId;
    uint32_t             idB    = InvalidTextureId;
    ASSERT_NO_THROW( idA = loader.createTexture( imageA, pointDescriptor() ) );
    ASSERT_NO_THROW( idB = loader.createTexture( imageB, pointDescriptor() ) );
    EXPECT_EQ( idA, 0u );
    EXPECT_EQ( idB, 1u ) << "each new id is the last one plus 1";

    std::vector<ContractLookup> lookups;
    const Range                 rangeA = append( lookups, texelCenters( idA, *imageA ) );
    const Range                 rangeB = append( lookups, texelCenters( idB, *imageB ) );
    Launch                      loaded;
    ASSERT_NO_FATAL_FAILURE( loadUntilResident( client, lookups, loaded ) );
    EXPECT_TRUE( haveTheTexelsOf( *imageA, loaded.samples, lookups, rangeA ) );
    EXPECT_TRUE( haveTheTexelsOf( *imageB, loaded.samples, lookups, rangeB ) );

    // The ticket of the last pass is complete, and no launch is in work. launch() makes the one more launchPrepare()
    // and the launch: that launch finds texture A not resident and requests it again. Texture B is as before.
    loader.unloadTexture( idA );
    Launch afterUnload;
    ASSERT_NO_FATAL_FAILURE( launch( client, lookups, afterUnload ) );
    EXPECT_EQ( residentCount( afterUnload.samples, rangeA ), 0u ) << "no lookup of the unloaded texture is resident";
    EXPECT_TRUE( haveTheTexelsOf( *imageB, afterUnload.samples, lookups, rangeB ) ) << "the other texture stays "
                                                                                       "resident";
    EXPECT_GT( afterUnload.ticket.numTasksTotal(), 0 ) << "the launch requests the unloaded texture again";
    EXPECT_EQ( loader.getStatistics().numTextures, 2u ) << "the texture stays registered";

    // The same id has the same texels again.
    Launch reloaded;
    ASSERT_NO_FATAL_FAILURE( loadUntilResident( client, lookups, reloaded ) );
    EXPECT_TRUE( haveTheTexelsOf( *imageA, reloaded.samples, lookups, rangeA ) );
    EXPECT_TRUE( haveTheTexelsOf( *imageB, reloaded.samples, lookups, rangeB ) );

    // The unload gave no id back: a new texture gets the next id.
    const auto imageC = std::make_shared<ContractImage>( 256, 256, 73 );
    uint32_t   idC    = InvalidTextureId;
    ASSERT_NO_THROW( idC = loader.createTexture( imageC, pointDescriptor() ) );
    EXPECT_EQ( idC, 2u );

    // unloadAll(): each texture that was resident is requested again.
    loader.unloadAll();
    Launch afterUnloadAll;
    ASSERT_NO_FATAL_FAILURE( launch( client, lookups, afterUnloadAll ) );
    EXPECT_EQ( residentCount( afterUnloadAll.samples, rangeA ), 0u );
    EXPECT_EQ( residentCount( afterUnloadAll.samples, rangeB ), 0u );
    EXPECT_GT( afterUnloadAll.ticket.numTasksTotal(), 0 );
    ASSERT_NO_FATAL_FAILURE( loadUntilResident( client, lookups, reloaded ) );
    EXPECT_TRUE( haveTheTexelsOf( *imageA, reloaded.samples, lookups, rangeA ) );
    EXPECT_TRUE( haveTheTexelsOf( *imageB, reloaded.samples, lookups, rangeB ) );
    EXPECT_EQ( loader.getStatistics().numTextures, 3u );
    ASSERT_NO_FATAL_FAILURE( endOf( client ) );
}

// "An id that no texture has is ignored, with no HIP call. The loader logs the first one."
// Ignored: the texture of the loader stays resident with its texels, and the counters do not change. The log has one
// line, for the first id. No HIP call: for the hardware backend, the hook of the library has no new record. For the
// VMM backend the rule "no HIP call" is read from the code: its unloadTexture() makes no HIP call for each id, and
// the hook counts no call of that function.
TEST_P( LoaderContractTest, UnloadTextureIgnoresAnIdThatNoTextureHas )
{
    const Backend    backend = GetParam();
    LoaderHipRecords records;
    Client&          client = makeClient( optionsOf( backend ) );
    ASSERT_NE( client.loader, nullptr );
    DemandTextureLoader& loader = *client.loader;
    const auto           image  = std::make_shared<ContractImage>( 256, 256, 81 );
    ASSERT_NO_FATAL_FAILURE( registerAndLoad( client, image, 0 ) );
    const std::vector<ContractLookup> lookups = texelCenters( 0, *image );
    const Range                       all{ 0, lookups.size() };
    // One launch with each lookup resident, so that the counters of the last launch are those of such a launch.
    Launch before;
    ASSERT_NO_FATAL_FAILURE( launch( client, lookups, before ) );
    const Statistics statisticsBefore = loader.getStatistics();

    // The loader has the id 0, and Options::maxTextures is 8.
    const uint32_t   ids[]          = { 7u, 1u, 8u, 9u, 0x7FFFFFFFu, UINT32_MAX - 1, InvalidTextureId };
    const size_t     hipCallsBefore = records.count();
    LoaderLogCapture log;
    for( int repeat = 0; repeat < 2; ++repeat )
    {
        for( uint32_t id : ids )
            EXPECT_NO_THROW( loader.unloadTexture( id ) ) << "id " << id;
    }
    const std::string text = log.stop();
    EXPECT_EQ( countLines( text, "no texture has the id" ), 1u ) << text;
    EXPECT_EQ( countLines( text, "no texture has the id 7" ), 1u ) << text;
    if( backend == Backend::HardwareTextures )
        EXPECT_EQ( records.count(), hipCallsBefore ) << "the calls made a HIP call";

    Launch after;
    ASSERT_NO_FATAL_FAILURE( launch( client, lookups, after ) );
    EXPECT_TRUE( haveTheTexelsOf( *image, after.samples, lookups, all ) );
    EXPECT_EQ( after.ticket.numTasksTotal(), 0 );
    EXPECT_TRUE( countersOf( loader.getStatistics() ) == countersOf( statisticsBefore ) );

    // The control: the id of the texture is not ignored. The next launch finds the texture not resident.
    const size_t hipCallsBeforeUnload = records.count();
    loader.unloadTexture( 0 );
    if( backend == Backend::HardwareTextures )
        EXPECT_GT( records.count(), hipCallsBeforeUnload ) << "the hook records the HIP calls of an unload of the "
                                                              "hardware backend";
    Launch unloaded;
    ASSERT_NO_FATAL_FAILURE( launch( client, lookups, unloaded ) );
    EXPECT_EQ( residentCount( unloaded.samples, all ), 0u );
    ASSERT_NO_FATAL_FAILURE( endOf( client ) );
}

// "On the device, a lookup with such an id returns zero and says "resident", and records no request. Both samplers do
// this." The id is at or above the number of the textures that are registered.
TEST_P( LoaderContractTest, ALookupWithAnIdThatNoTextureHasIsZeroAndResident )
{
    Client& client = makeClient( optionsOf( GetParam() ) );
    ASSERT_NE( client.loader, nullptr );
    DemandTextureLoader& loader = *client.loader;

    // The lookups of some ids, at three points and three mip levels each. Options::maxTextures is 8.
    const auto lookupsOf = []( std::initializer_list<uint32_t> ids ) {
        std::vector<ContractLookup> lookups;
        for( uint32_t id : ids )
        {
            for( float lod : { 0.0f, 1.0f, 5.0f } )
            {
                lookups.push_back( { id, 0.5f, 0.5f, lod } );
                lookups.push_back( { id, 0.01f, 0.99f, lod } );
                lookups.push_back( { id, 1.75f, -0.25f, lod } );
            }
        }
        return lookups;
    };

    // No texture is registered: each id is an id that no texture has.
    {
        const std::vector<ContractLookup> lookups =
            lookupsOf( { 0u, 1u, 7u, 8u, 9u, 0x7FFFFFFFu, UINT32_MAX - 1, InvalidTextureId } );
        Launch empty;
        ASSERT_NO_FATAL_FAILURE( launch( client, lookups, empty ) );
        EXPECT_TRUE( areZeroAndResident( empty.samples, { 0, lookups.size() } ) );
        EXPECT_EQ( empty.ticket.numTasksTotal(), 0 ) << "a lookup with an id that no texture has records no request";
        EXPECT_EQ( loader.getStatistics().numRequests, 0u );
    }

    // One texture is registered: the id 0 has a texture, and each other id has none.
    const auto image = std::make_shared<ContractImage>( 256, 256, 91 );
    ASSERT_NO_THROW( EXPECT_EQ( loader.createTexture( image, pointDescriptor() ), 0u ) );
    std::vector<ContractLookup> lookups;
    const Range                 ofTheTexture = append( lookups, texelCenters( 0, *image ) );
    const Range ofNoTexture = append( lookups, lookupsOf( { 1u, 7u, 8u, 9u, 0x7FFFFFFFu, UINT32_MAX - 1, InvalidTextureId } ) );

    // The first launch. The texture is not resident, and the launch requests it. A lookup with another id is zero and
    // resident in the same launch.
    Launch first;
    ASSERT_NO_FATAL_FAILURE( launch( client, lookups, first ) );
    EXPECT_EQ( residentCount( first.samples, ofTheTexture ), 0u );
    EXPECT_TRUE( areZeroAndResident( first.samples, ofNoTexture ) );

    // The control of "no request": the first launch of a loader with the same texture and with no other id has the
    // same number of requests.
    {
        Client& control = makeClient( optionsOf( GetParam() ) );
        ASSERT_NE( control.loader, nullptr );
        const auto sameImage = std::make_shared<ContractImage>( 256, 256, 91 );
        ASSERT_NO_THROW( EXPECT_EQ( control.loader->createTexture( sameImage, pointDescriptor() ), 0u ) );
        Launch controlFirst;
        ASSERT_NO_FATAL_FAILURE( launch( control, texelCenters( 0, *sameImage ), controlFirst ) );
        EXPECT_GT( controlFirst.ticket.numTasksTotal(), 0 );
        EXPECT_EQ( first.ticket.numTasksTotal(), controlFirst.ticket.numTasksTotal() );
        ASSERT_NO_FATAL_FAILURE( endOf( control ) );
    }

    // The texture is resident: its lookups have its texels, a lookup with another id is zero and resident, and the
    // launch has no request.
    Launch loaded;
    ASSERT_NO_FATAL_FAILURE( loadUntilResident( client, lookups, loaded ) );
    Launch again;
    ASSERT_NO_FATAL_FAILURE( launch( client, lookups, again ) );
    EXPECT_TRUE( haveTheTexelsOf( *image, again.samples, lookups, ofTheTexture ) );
    EXPECT_TRUE( areZeroAndResident( again.samples, ofNoTexture ) );
    EXPECT_EQ( again.ticket.numTasksTotal(), 0 );
    EXPECT_EQ( loader.getStatistics().numRequests, 0u );
    EXPECT_EQ( loader.getStatistics().numFailedRequests, 0u );
    ASSERT_NO_FATAL_FAILURE( endOf( client ) );
}

// processRequests(): "Throws std::invalid_argument for a block that is empty, that has another layout version or that
// the other backend filled. The loader then reads no pointer of the block."
TEST_P( LoaderContractTest, TheBlockOfTheOtherBackendIsRefused )
{
    SKIP_WITHOUT_BOTH_BACKENDS();
    const Backend backend     = GetParam();
    Client&       client      = makeClient( optionsOf( backend ) );
    Client&       otherClient = makeClient( optionsOf( otherOf( backend ) ) );
    ASSERT_NE( client.loader, nullptr );
    ASSERT_NE( otherClient.loader, nullptr );
    const auto image = std::make_shared<ContractImage>( 256, 256, 101 );
    ASSERT_NO_FATAL_FAILURE( registerAndLoad( client, image, 0 ) );
    const std::vector<ContractLookup> lookups = texelCenters( 0, *image );
    Launch                            before;
    ASSERT_NO_FATAL_FAILURE( launch( client, lookups, before ) );
    const Statistics statisticsBefore = client.loader->getStatistics();

    // The block of this loader for a launch, and the block that the loader of the other backend filled.
    DeviceContextBlock own;
    DeviceContextBlock ofTheOther;
    ASSERT_NO_THROW( client.loader->launchPrepare( client.stream, own ) );
    ASSERT_NO_THROW( otherClient.loader->launchPrepare( otherClient.stream, ofTheOther ) );
    ASSERT_TRUE( matches( own, backend ) );
    ASSERT_TRUE( matches( ofTheOther, otherOf( backend ) ) );

    const auto refused = [&]( const DeviceContextBlock& block ) {
        const std::string text = refusalOf( [&] { client.loader->processRequests( client.stream, block ); } );
        return isRefusal( text ) ? testing::AssertionSuccess() : testing::AssertionFailure() << text;
    };
    EXPECT_TRUE( refused( ofTheOther ) ) << "a block that the other backend filled";
    EXPECT_TRUE( refused( DeviceContextBlock{} ) ) << "an empty block";
    DeviceContextBlock otherVersion = own;
    otherVersion.layoutVersion      = DeviceContextBlockLayoutVersion + 1;
    EXPECT_TRUE( refused( otherVersion ) ) << "a block with another layout version";

    // The loader reads no pointer of a block that it refuses: these blocks have bytes of 0xFF in place of each
    // pointer. A loader that gave such a pointer to HIP gets a HIP error, which is no std::invalid_argument.
    DeviceContextBlock noPointers = ofTheOther;
    std::memset( noPointers.context, 0xFF, sizeof( noPointers.context ) );
    EXPECT_TRUE( refused( noPointers ) ) << "the tag of the other backend, and no pointer";
    noPointers = otherVersion;
    std::memset( noPointers.context, 0xFF, sizeof( noPointers.context ) );
    EXPECT_TRUE( refused( noPointers ) ) << "another layout version, and no pointer";

    // A refused block starts no pass. The loader takes its own block after that, and it is as before.
    Ticket ticket;
    ASSERT_NO_THROW( ticket = client.loader->processRequests( client.stream, own ) );
    ticket.wait();
    EXPECT_EQ( ticket.numTasksTotal(), 0 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    client.tickets.push_back( ticket );
    EXPECT_TRUE( countersOf( client.loader->getStatistics() ) == countersOf( statisticsBefore ) );
    Launch after;
    ASSERT_NO_FATAL_FAILURE( launch( client, lookups, after ) );
    EXPECT_TRUE( haveTheTexelsOf( *image, after.samples, lookups, { 0, lookups.size() } ) );
    EXPECT_EQ( after.ticket.numTasksTotal(), 0 );

    // The loader of the other backend takes the block that it filled.
    ASSERT_NO_THROW( ticket = otherClient.loader->processRequests( otherClient.stream, ofTheOther ) );
    ticket.wait();
    EXPECT_EQ( ticket.numTasksTotal(), 0 );
    otherClient.tickets.push_back( ticket );
    ASSERT_NO_FATAL_FAILURE( endOf( client ) );
    ASSERT_NO_FATAL_FAILURE( endOf( otherClient ) );
}

// "The loader does not examine the group of the other backend: Options::hardware or Options::vmm."
// A loader whose options have each field of the other group far from its default does what a loader with the
// defaults does: the same launches, the same requests, the same samples and the same counters.
TEST_P( LoaderContractTest, TheFieldsOfTheOtherBackendAreIgnored )
{
    const Backend backend = GetParam();
    const Options plain   = optionsOf( backend );
    Options       changed = plain;
    if( backend == Backend::HardwareTextures )
    {
        // maxVirtualPages of 0 is outside the range of the VMM backend.
        changed.vmm.maxVirtualPages         = 0;
        changed.vmm.strictPhysicalLimit     = true;
        changed.vmm.maxEvictedPages         = 0;
        changed.vmm.enableCascades          = true;
        changed.vmm.coalesceWhiteBlackTiles = true;
        changed.vmm.preloadTextures         = true;
    }
    else
        changed.hardware.minResidentFrames = UINT32_MAX;

    struct Outcome
    {
        std::vector<int>            requests;  // Of each launch.
        std::vector<ContractSample> samples;   // Of the last launch.
        Statistics                  statistics;
    };
    const auto run = [&]( const Options& options, Outcome& outcome ) {
        Client& client = makeClient( options );
        ASSERT_NE( client.loader, nullptr );
        const auto image = std::make_shared<ContractImage>( 256, 256, 111 );
        ASSERT_NO_THROW( EXPECT_EQ( client.loader->createTexture( image, pointDescriptor() ), 0u ) );
        const std::vector<ContractLookup> lookups = texelCenters( 0, *image );
        Launch                            last;
        ASSERT_NO_FATAL_FAILURE( loadUntilResident( client, lookups, last ) );
        EXPECT_TRUE( haveTheTexelsOf( *image, last.samples, lookups, { 0, lookups.size() } ) );
        for( const Ticket& ticket : client.tickets )
            outcome.requests.push_back( ticket.numTasksTotal() );
        outcome.samples    = last.samples;
        outcome.statistics = client.loader->getStatistics();
        ASSERT_NO_FATAL_FAILURE( endOf( client ) );
    };
    Outcome withDefaults, withChanges;
    ASSERT_NO_FATAL_FAILURE( run( plain, withDefaults ) );
    ASSERT_NO_FATAL_FAILURE( run( changed, withChanges ) );
    EXPECT_EQ( withChanges.requests, withDefaults.requests );
    ASSERT_EQ( withChanges.samples.size(), withDefaults.samples.size() );
    EXPECT_EQ( std::memcmp( withChanges.samples.data(), withDefaults.samples.data(),
                            withDefaults.samples.size() * sizeof( ContractSample ) ),
               0 );
    EXPECT_TRUE( countersOf( withChanges.statistics ) == countersOf( withDefaults.statistics ) );

    // The control: the backend of a group examines it. The VMM backend refuses the value that the hardware backend
    // took above. The one field of the hardware group has no value outside a range.
    if( backend == Backend::Vmm )
    {
        Options outside             = plain;
        outside.vmm.maxVirtualPages = 0;
        const std::string text      = refusalOf( [&] { DemandTextureLoader loader( outside ); } );
        EXPECT_TRUE( isRefusal( text ) ) << text;
        EXPECT_NE( text.find( "maxVirtualPages" ), std::string::npos ) << text;
    }
}

// The end of a loader: some passes on the one stream, each ticket complete, the stream synchronized one time, then
// the destructor. The test does it three times on one stream: the stream stays valid, and the next loader works on
// it. After the destructor the loader keeps no image source, the memory of its texture is free again, and each ticket
// still has its counts.
TEST_P( LoaderContractTest, TheEndOfALoader )
{
    const hipStream_t stream = newStream();
    ASSERT_NE( stream, nullptr );
    for( uint32_t round = 0; round < 3; ++round )
    {
        SCOPED_TRACE( testing::Message() << "round " << round );
        const size_t freeBefore = freeDeviceMemory();
        Client&      client     = makeClient( optionsOf( GetParam() ), stream );
        ASSERT_NE( client.loader, nullptr );
        ASSERT_EQ( client.stream, stream );
        // An image of 4 MiB at level 0: the free memory of the device shows it.
        auto                       image = std::make_shared<ContractImage>( 1024, 1024, 121 + round );
        std::weak_ptr<ImageSource> kept  = image;
        ASSERT_NO_THROW( EXPECT_EQ( client.loader->createTexture( image, pointDescriptor() ), 0u ) );
        const std::vector<ContractLookup> lookups = texelCenters( 0, *image );
        const Range                       all{ 0, lookups.size() };

        // Some passes on the one stream: those that load the texture, and two more.
        Launch last;
        ASSERT_NO_FATAL_FAILURE( loadUntilResident( client, lookups, last ) );
        ASSERT_NO_FATAL_FAILURE( launch( client, lookups, last ) );
        ASSERT_NO_FATAL_FAILURE( launch( client, lookups, last ) );
        EXPECT_TRUE( haveTheTexelsOf( *image, last.samples, lookups, all ) );
        image.reset();
        EXPECT_FALSE( kept.expired() ) << "the loader keeps the image source";
        const size_t freeLoaded = freeDeviceMemory();
        EXPECT_LT( freeLoaded, freeBefore ) << "the control: the free memory of the device shows the texture of the "
                                               "loader";

        // The tickets of the passes, and the number of requests of each.
        std::vector<Ticket> tickets = client.tickets;
        ASSERT_GE( tickets.size(), 4u );
        std::vector<int> requests;
        for( const Ticket& ticket : tickets )
            requests.push_back( ticket.numTasksTotal() );
        EXPECT_GT( requests.front(), 0 );
        EXPECT_EQ( requests.back(), 0 );

        // The end. Each ticket is complete. The stream is synchronized one time. Then the destructor runs.
        for( const Ticket& ticket : tickets )
            EXPECT_EQ( ticket.numTasksRemaining(), 0 );
        ASSERT_EQ( hipStreamSynchronize( stream ), hipSuccess );
        client.loader.reset();

        // After the destructor. The first round can make a pool of the HIP runtime grow, so the memory is compared
        // from the second round on.
        EXPECT_TRUE( kept.expired() ) << "the destructor released the image source";
        EXPECT_GT( freeDeviceMemory(), freeLoaded ) << "the destructor freed the memory of the texture";
        if( round > 0 )
            EXPECT_EQ( freeDeviceMemory(), freeBefore ) << "the destructor freed each resource of the loader";
        for( size_t i = 0; i < tickets.size(); ++i )
        {
            tickets[i].wait();
            EXPECT_EQ( tickets[i].numTasksRemaining(), 0 );
            EXPECT_EQ( tickets[i].numTasksTotal(), requests[i] ) << "a ticket lives longer than its loader, and its "
                                                                    "counts stay valid";
        }
        EXPECT_EQ( hipStreamSynchronize( stream ), hipSuccess ) << "the stream is still valid";
    }
}

INSTANTIATE_TEST_SUITE_P( HardwareTextures, LoaderContractTest, ::testing::Values( Backend::HardwareTextures ) );
INSTANTIATE_TEST_SUITE_P( Vmm, LoaderContractTest, ::testing::Values( Backend::Vmm ) );

// "Stops the loader after a GPU fault": what a client sees after abort(), the same for both backends.
//  - isAborted() is true, and a second abort() does nothing.
//  - launchPrepare() leaves the block as it is.
//  - processRequests() returns a complete ticket with no request. The loader does not read the block, and nothing
//    loads: the launch before abort() asked for a texture, and the loader reads no texel of its image.
//  - unloadTexture() and unloadAll() do nothing: nothing is freed.
//  - createTexture() still registers.
//  - The destructor frees nothing: the loader keeps its image sources and its device memory.
// The count of the hook of the library is exact for the hardware backend only: see LoaderHipRecords.
TEST_P( LoaderAbortContractTest, AfterAbortTheLoaderDoesNothing )
{
    const Backend    backend     = GetParam();
    const size_t     freeAtStart = freeDeviceMemory();
    LoaderHipRecords records;
    Client&          client = makeClient( abortOptionsOf( backend ) );
    ASSERT_NE( client.loader, nullptr );
    DemandTextureLoader& loader = *client.loader;

    // A texture that is resident: its image has 4 MiB at level 0, so the free memory of the device shows it. And a
    // texture that no pass loaded.
    auto                       first  = std::make_shared<ContractImage>( 1024, 1024, 131 );
    const auto                 second = std::make_shared<ContractImage>( 256, 256, 132 );
    std::weak_ptr<ImageSource> kept   = first;
    ASSERT_NO_FATAL_FAILURE( registerAndLoad( client, first, 0 ) );
    uint32_t secondId = InvalidTextureId;
    ASSERT_NO_THROW( secondId = loader.createTexture( second, pointDescriptor() ) );
    ASSERT_EQ( secondId, 1u );

    // The last launch before abort(). It asks for the second texture, and no pass takes its requests.
    const std::vector<ContractLookup> lookups = texelCenters( secondId, *second );
    Launch                            lastLaunch;
    DeviceContextBlock                block;
    ASSERT_NO_FATAL_FAILURE( launchWithNoPass( client, lookups, lastLaunch, block ) );
    ASSERT_EQ( residentCount( lastLaunch.samples, { 0, lookups.size() } ), 0u ) << "the control: the launch asked for "
                                                                                   "the second texture";
    ASSERT_EQ( second->wholeLevelZeroReads() + second->tileReads(), 0u );
    const Statistics before     = loader.getStatistics();
    const size_t     freeBefore = freeDeviceMemory();
    ASSERT_LT( freeBefore, freeAtStart ) << "the control: the free memory of the device shows the texture of the "
                                            "loader";
    const size_t hipCalls = records.state->hipCallCount();

    EXPECT_FALSE( loader.isAborted() );
    loader.abort();
    EXPECT_TRUE( loader.isAborted() );
    loader.abort();
    EXPECT_TRUE( loader.isAborted() );

    // launchPrepare() leaves the block as it is: a block with bytes of before, and the block of the last launch.
    DeviceContextBlock used;
    std::memset( static_cast<void*>( &used ), 0xA5, sizeof( used ) );
    const DeviceContextBlock usedBefore  = used;
    const DeviceContextBlock blockBefore = block;
    EXPECT_NO_THROW( loader.launchPrepare( client.stream, used ) );
    EXPECT_NO_THROW( loader.launchPrepare( client.stream, block ) );
    EXPECT_EQ( std::memcmp( &used, &usedBefore, sizeof( used ) ), 0 );
    EXPECT_FALSE( matches( used, backend ) );
    EXPECT_EQ( std::memcmp( &block, &blockBefore, sizeof( block ) ), 0 );

    // processRequests() returns a complete ticket with no request, also for an empty block. Nothing loads.
    Ticket afterAbort, ofEmptyBlock;
    ASSERT_NO_THROW( afterAbort = loader.processRequests( client.stream, block ) );
    ASSERT_NO_THROW( ofEmptyBlock = loader.processRequests( client.stream, DeviceContextBlock{} ) );
    afterAbort.wait();
    ofEmptyBlock.wait();
    EXPECT_EQ( afterAbort.numTasksTotal(), 0 );
    EXPECT_EQ( afterAbort.numTasksRemaining(), 0 );
    EXPECT_EQ( ofEmptyBlock.numTasksTotal(), 0 );
    EXPECT_EQ( ofEmptyBlock.numTasksRemaining(), 0 );
    // The stream of a device that works runs what it has. No work of the loader comes after it.
    ASSERT_EQ( hipStreamSynchronize( client.stream ), hipSuccess );
    EXPECT_EQ( second->wholeLevelZeroReads() + second->tileReads(), 0u ) << "the loader read the image of the "
                                                                            "texture that the launch asked for";

    // unloadTexture() and unloadAll() do nothing, also for an id that no texture has. Each counter is as before.
    EXPECT_NO_THROW( loader.unloadTexture( 0 ) );
    EXPECT_NO_THROW( loader.unloadTexture( 77 ) );
    EXPECT_NO_THROW( loader.unloadAll() );
    EXPECT_TRUE( countersOf( loader.getStatistics() ) == countersOf( before ) );
    EXPECT_EQ( freeDeviceMemory(), freeBefore ) << "a function of an aborted loader changed the free memory of the "
                                                   "device";
    EXPECT_EQ( records.state->hipCallCount(), hipCalls ) << "a function of an aborted loader made a HIP call that "
                                                            "the hook counts";

    // createTexture() still registers, and the texture gets the next id.
    uint32_t later = InvalidTextureId;
    EXPECT_NO_THROW( later = loader.createTexture( std::make_shared<ContractImage>( 256, 256, 133 ), pointDescriptor() ) );
    EXPECT_EQ( later, 2u );
    EXPECT_EQ( loader.getStatistics().numTextures, 3u );

    // The destructor of an aborted loader frees nothing. The stream of the client is still valid.
    first.reset();
    client.loader.reset();
    EXPECT_FALSE( kept.expired() ) << "the destructor of an aborted loader released an image source";
    EXPECT_EQ( freeDeviceMemory(), freeBefore ) << "the destructor of an aborted loader freed device memory";
    EXPECT_EQ( records.state->hipCallCount(), hipCalls );
    EXPECT_EQ( hipStreamSynchronize( client.stream ), hipSuccess );
}

// "After abort() of the loader it records nothing and makes no HIP call. That holds for each ticket of the loader
// and for each copy, also for a ticket that was complete before abort()." RecordDetector says whether a record came
// to an event: the record of a ticket is a direct HIP call, which the hook of the library does not have.
TEST_P( LoaderAbortContractTest, AfterAbortACompleteTicketAndItsCopyRecordNothing )
{
    Client& client = makeClient( abortOptionsOf( GetParam() ) );
    ASSERT_NE( client.loader, nullptr );
    DemandTextureLoader& loader = *client.loader;
    ASSERT_NO_FATAL_FAILURE( registerAndLoad( client, std::make_shared<ContractImage>( 256, 256, 141 ), 0 ) );

    // The ticket of the first pass and the ticket of the last pass. Both are complete. The loader made passes after
    // the first one, so it does not hold that ticket any more: abort() cannot reach it through a list of the loader.
    ASSERT_GE( client.tickets.size(), 2u );
    Ticket    first      = client.tickets.front();
    Ticket    last       = client.tickets.back();
    Ticket    copy       = first;
    const int firstTotal = first.numTasksTotal();
    const int lastTotal  = last.numTasksTotal();
    ASSERT_GT( firstTotal, 0 ) << "the first pass loaded the texture";
    ASSERT_EQ( first.numTasksRemaining(), 0 );
    ASSERT_EQ( last.numTasksRemaining(), 0 );

    // The control: before abort(), a wait with an event on the complete ticket records the event.
    {
        RecordDetector control;
        first.wait( control.event() );
        EXPECT_TRUE( control.recorded() ) << "the control: before abort() a wait with an event records";
        ASSERT_EQ( hipStreamSynchronize( client.stream ), hipSuccess );
        EXPECT_TRUE( control.ran() );
    }

    loader.abort();
    ASSERT_TRUE( loader.isAborted() );

    RecordDetector ofFirst, ofCopy, ofLaterCopy, ofLast, ofTicketAfterAbort;
    first.wait( ofFirst.event() );
    copy.wait( ofCopy.event() );
    Ticket laterCopy = first;
    laterCopy.wait( ofLaterCopy.event() );
    last.wait( ofLast.event() );
    Ticket afterAbort;
    ASSERT_NO_THROW( afterAbort = loader.processRequests( client.stream, DeviceContextBlock{} ) );
    afterAbort.wait( ofTicketAfterAbort.event() );
    first.wait();
    afterAbort.wait();
    EXPECT_FALSE( ofFirst.recorded() ) << "the ticket was complete before abort()";
    EXPECT_FALSE( ofCopy.recorded() ) << "a copy of before abort()";
    EXPECT_FALSE( ofLaterCopy.recorded() ) << "a copy of after abort()";
    EXPECT_FALSE( ofLast.recorded() ) << "the ticket of the last pass before abort()";
    EXPECT_FALSE( ofTicketAfterAbort.recorded() ) << "the ticket of a processRequests() of after abort()";
    // abort() does not change the counts of a complete ticket.
    EXPECT_EQ( first.numTasksTotal(), firstTotal );
    EXPECT_EQ( first.numTasksRemaining(), 0 );
    EXPECT_EQ( last.numTasksTotal(), lastTotal );
    EXPECT_EQ( last.numTasksRemaining(), 0 );

    // A ticket lives longer than its aborted loader, and it still records nothing.
    client.loader.reset();
    RecordDetector ofFirstAfterTheLoader;
    first.wait( ofFirstAfterTheLoader.event() );
    EXPECT_FALSE( ofFirstAfterTheLoader.recorded() );
    EXPECT_EQ( first.numTasksTotal(), firstTotal );
    EXPECT_EQ( hipStreamSynchronize( client.stream ), hipSuccess );
}

// Both backends in one instantiation with a name of the VMM run: see LoaderAbortContractTest.
INSTANTIATE_TEST_SUITE_P( VmmRun,
                          LoaderAbortContractTest,
                          ::testing::Values( Backend::HardwareTextures, Backend::Vmm ),
                          []( const ::testing::TestParamInfo<Backend>& info ) {
                              return std::string( info.param == Backend::Vmm ? "Vmm" : "HardwareTextures" );
                          } );

}  // namespace test
}  // namespace hip_demand
