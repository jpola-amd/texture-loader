// SPDX-License-Identifier: MIT
// Tests of abort() of the hardware backend: abort() makes no HIP call, waits for no thread and frees nothing.
//
// The detectors. Each HIP call of the hardware loader goes through the hook of the library (Internal/HipCalls.h), and
// the tests count the calls there. The record of a ticket is a direct HIP call that the hook does not have:
// RecordDetector says whether wait( &event ) recorded. The free memory of the device shows a texture of 4 MiB.
//
// The run of the test script. The suite has a name that starts with "Vmm", so it runs with the tests of the VMM
// loader ("--gtest_filter=Vmm*"). An aborted loader can stay alive with its device memory and its threads, and no
// test of that run resets the device. The fixture does not reset the device either.

#include "TestUtils.h"
#include "TicketTestUtils.h"

#include <DemandLoading/Internal/HipCalls.h>
#include <ImageSource/ImageSource.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace hip_demand {
namespace test {
namespace {

// An image of 4 channels of 8 bits with its first mip levels. It counts its reads.
class AbortTestImage : public ImageSource
{
  public:
    AbortTestImage( uint32_t width, uint32_t height, uint32_t numLevels )
    {
        info_.width        = width;
        info_.height       = height;
        info_.numChannels  = 4;
        info_.format       = HIP_AD_FORMAT_UNSIGNED_INT8;
        info_.numMipLevels = numLevels;
        info_.isValid      = true;
    }
    void open( TextureInfo* info ) override
    {
        open_ = true;
        if( info )
            *info = info_;
    }
    void               close() override { open_ = false; }
    bool               isOpen() const override { return open_; }
    const TextureInfo& getInfo() const override { return info_; }
    bool readMipLevel( char* dest, unsigned int mipLevel, unsigned int width, unsigned int height, hipStream_t ) override
    {
        ++reads_;
        if( mipLevel >= info_.numMipLevels )
            return false;
        std::memset( dest, 0x60, static_cast<size_t>( width ) * height * 4 );
        return true;
    }
    bool               readTile( char*, unsigned int, const Tile&, hipStream_t ) override { return false; }
    bool               readBaseColor( float4& ) override { return false; }
    unsigned long long getNumBytesRead() const override { return 0; }
    double             getTotalReadTime() const override { return 0.0; }

    uint32_t reads() const { return reads_; }

  private:
    TextureInfo           info_{};
    std::atomic<bool>     open_{ false };
    std::atomic<uint32_t> reads_{ 0 };
};

// The free memory of the device, in bytes. It shows the memory of a texture of 4 MiB, and it does not show a small
// allocation, which the HIP runtime takes from a pool that it has.
size_t freeDeviceMemory()
{
    size_t free  = 0;
    size_t total = 0;
    EXPECT_EQ( hipMemGetInfo( &free, &total ), hipSuccess );
    return free;
}

// One device and one stream, and the hook of the library for the loaders that the test makes. The fixture does not
// reset the device at its end: a test can leave an aborted loader alive.
class VmmRunHardwareAbortTest : public ::testing::Test
{
  protected:
    void SetUp() override
    {
        int device = 0;
        ASSERT_NO_THROW( device = parseTestDevice( std::getenv( "HIP_DEMAND_TEST_DEVICE" ) ) );
        int deviceCount = 0;
        ASSERT_EQ( hipGetDeviceCount( &deviceCount ), hipSuccess );
        ASSERT_LT( device, deviceCount );
        ASSERT_EQ( hipSetDevice( device ), hipSuccess );
        ASSERT_EQ( hipStreamCreate( &stream_ ), hipSuccess );
        internal::setHipFaultState( hipCalls_ );
    }

    void TearDown() override
    {
        internal::setHipFaultState( nullptr );
        if( stream_ )
        {
            EXPECT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
            EXPECT_EQ( hipStreamDestroy( stream_ ), hipSuccess );
        }
    }

    // A hardware loader with a pool of maxThreads threads. Its HIP calls go to the hook of the fixture.
    std::unique_ptr<DemandTextureLoader> makeLoader( uint32_t maxThreads = 2 )
    {
        Options options;
        options.backend     = Backend::HardwareTextures;
        options.maxTextures = 8;
        options.maxRequests = 16;
        options.maxThreads  = maxThreads;
        std::unique_ptr<DemandTextureLoader> loader;
        EXPECT_NO_THROW( loader = std::make_unique<DemandTextureLoader>( options ) );
        return loader;
    }

    // The launchPrepare() of a launch, and the requests that the launch records: the test writes the request list
    // and its count on the device, through the pointers of the context in the block, as a lookup of a kernel does.
    void launchWithRequests( DemandTextureLoader& loader, DeviceContextBlock& block, const std::vector<uint32_t>& ids )
    {
        ASSERT_NO_THROW( loader.launchPrepare( stream_, block ) );
        ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        ASSERT_TRUE( matches( block, Backend::HardwareTextures ) );
        const DeviceContext& context = deviceContext( block );
        const uint32_t       count   = static_cast<uint32_t>( ids.size() );
        ASSERT_LE( count, context.maxRequests );
        if( count )
            ASSERT_EQ( hipMemcpy( context.requests, ids.data(), ids.size() * sizeof( uint32_t ), hipMemcpyHostToDevice ), hipSuccess );
        ASSERT_EQ( hipMemcpy( context.requestCount, &count, sizeof( count ), hipMemcpyHostToDevice ), hipSuccess );
    }

    // The number of HIP calls that the loaders of the test made so far.
    size_t hipCallCount() const { return hipCalls_->hipCallCount(); }

    hipStream_t                                    stream_   = nullptr;
    const std::shared_ptr<internal::HipFaultState> hipCalls_ = std::make_shared<internal::HipFaultState>();
};

}  // namespace

// abort() makes no HIP call and frees nothing: the texture that was resident keeps its device memory. abort() stops
// no thread of the loader, and a second call does nothing.
TEST_F( VmmRunHardwareAbortTest, AbortMakesNoHipCallAndFreesNothing )
{
    const size_t                         freeAtStart = freeDeviceMemory();
    std::unique_ptr<DemandTextureLoader> loader      = makeLoader();
    ASSERT_NE( loader, nullptr );
    // One level of 1024 x 1024 texels: 4 MiB on the device.
    const uint32_t id = loader->createTexture( std::make_shared<AbortTestImage>( 1024, 1024, 1 ), TextureDescriptor{} );
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE( launchWithRequests( *loader, block, { id } ) );
    const Ticket ticket = loader->processRequests( stream_, block );
    ASSERT_EQ( ticket.numTasksRemaining(), 0 );
    const Statistics before = loader->getStatistics();
    ASSERT_EQ( before.numResidentTextures, 1u );
    ASSERT_GE( before.residentTextureBytes, size_t{ 4 } * 1024 * 1024 );
    const size_t freeBefore = freeDeviceMemory();
    ASSERT_LT( freeBefore, freeAtStart ) << "the control: the free memory of the device shows the texture";

    const size_t hipCalls = hipCallCount();
    ASSERT_GT( hipCalls, 0u ) << "the control: the hook has the HIP calls of the loader";
    const int threads = processThreadCount();
    EXPECT_FALSE( loader->isAborted() );

    loader->abort();

    EXPECT_EQ( hipCallCount(), hipCalls ) << "abort() made a HIP call";
    EXPECT_TRUE( loader->isAborted() );
    if( threads >= 0 )
        EXPECT_EQ( processThreadCount(), threads ) << "abort() stops no thread of the loader";

    // Nothing is freed.
    const Statistics after = loader->getStatistics();
    EXPECT_EQ( after.numResidentTextures, 1u );
    EXPECT_EQ( after.residentTextureBytes, before.residentTextureBytes );
    EXPECT_EQ( freeDeviceMemory(), freeBefore ) << "abort() changed the free memory of the device";

    // A second call does nothing.
    loader->abort();
    EXPECT_TRUE( loader->isAborted() );
    EXPECT_EQ( hipCallCount(), hipCalls );
    EXPECT_EQ( freeDeviceMemory(), freeBefore );
}

}  // namespace test
}  // namespace hip_demand
