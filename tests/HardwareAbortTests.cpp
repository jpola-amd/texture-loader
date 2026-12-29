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

    // A function of the loader in work when abort() comes. Thread A is inside processRequests(), in the load of a
    // texture: the hook of the library holds it before a HIP call of holdOperation. Thread B calls abort(), and
    // abort() returns while thread A is held. After the release thread A ends its function, with each HIP call that
    // the function has left: the test does not limit them. Then each function of the class makes no HIP call, and
    // each ticket is complete.
    // onPoolThread is false: a pass with one texture, which loads on the thread of the caller. True: a pass with two
    // textures and a pool of one thread, so the first load is on the pool thread and the second one waits for it.
    // Each wait of the test has a time limit: a thread that does not come or does not return fails the test.
    void abortWhileALoadIsHeld( bool onPoolThread, internal::HipOperation holdOperation );

    hipStream_t                                    stream_   = nullptr;
    const std::shared_ptr<internal::HipFaultState> hipCalls_ = std::make_shared<internal::HipFaultState>();
};

void VmmRunHardwareAbortTest::abortWhileALoadIsHeld( bool onPoolThread, internal::HipOperation holdOperation )
{
    std::unique_ptr<DemandTextureLoader> loader = makeLoader( 1 );
    ASSERT_NE( loader, nullptr );
    // Each image has two mip levels: the first load of the loader then makes the test of the mip support, which is
    // a HIP call under the lock of the loader.
    std::vector<std::shared_ptr<AbortTestImage>> images;
    std::vector<uint32_t>                        ids;
    for( size_t i = 0; i < ( onPoolThread ? 2u : 1u ); ++i )
    {
        images.push_back( std::make_shared<AbortTestImage>( 64, 64, 2 ) );
        ids.push_back( loader->createTexture( images.back(), TextureDescriptor{} ) );
    }
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE( launchWithRequests( *loader, block, ids ) );

    // What the threads share with the test. The threads are detached, so each of them owns what it uses.
    struct Shared
    {
        HoldPoint       hold;
        std::mutex      mutex;
        std::thread::id heldThread;
        std::thread::id passThread;
        Ticket          ticket;
    };
    const auto shared = std::make_shared<Shared>();
    hipCalls_->setBeforeCall( [shared, holdOperation]( internal::HipOperation operation ) {
        if( operation != holdOperation )
            return;
        {
            std::lock_guard<std::mutex> lock( shared->mutex );
            if( shared->heldThread == std::thread::id() )
                shared->heldThread = std::this_thread::get_id();
        }
        shared->hold.hold();
    } );

    // Thread A: the pass.
    DetachedCall pass( [shared, loader = loader.get(), stream = stream_, block] {
        {
            std::lock_guard<std::mutex> lock( shared->mutex );
            shared->passThread = std::this_thread::get_id();
        }
        Ticket                      ticket = loader->processRequests( stream, block );
        std::lock_guard<std::mutex> lock( shared->mutex );
        shared->ticket = ticket;
    } );
    // At each end of this function thread A is let go, and the test waits for it. A thread that does not return is
    // still inside the loader: the loader then stays alive.
    struct Release
    {
        Shared&                               shared;
        DetachedCall&                         pass;
        internal::HipFaultState&              hipCalls;
        std::unique_ptr<DemandTextureLoader>& loader;
        ~Release()
        {
            shared.hold.release();
            if( !pass.finished() )
                (void)loader.release();
            hipCalls.setBeforeCall( nullptr );
        }
    } release{ *shared, pass, *hipCalls_, loader };

    ASSERT_TRUE( shared->hold.reached() ) << "no thread of the pass came to the HIP call of the hold";
    EXPECT_FALSE( pass.isDone() );
    {
        std::lock_guard<std::mutex> lock( shared->mutex );
        if( onPoolThread )
            EXPECT_NE( shared->heldThread, shared->passThread ) << "the load is on a thread of the pool";
        else
            EXPECT_EQ( shared->heldThread, shared->passThread ) << "the load is on the thread of the caller";
    }
    const size_t hipCallsAtAbort = hipCallCount();

    // Thread B: abort() returns while thread A is held.
    DetachedCall aborter( [loader = loader.get()] { loader->abort(); } );
    if( !aborter.finished() )
    {
        ADD_FAILURE() << "abort() waits for the thread that is held";
        // Both threads are let go. A thread that does not return then is still inside the loader: the loader stays
        // alive.
        shared->hold.release();
        if( !aborter.finished() )
            (void)loader.release();
        return;
    }
    EXPECT_TRUE( loader->isAborted() );
    EXPECT_FALSE( pass.isDone() ) << "the pass is still in work";
    EXPECT_EQ( hipCallCount(), hipCallsAtAbort ) << "abort() made a HIP call";

    // Thread A ends its function.
    shared->hold.release();
    ASSERT_TRUE( pass.finished() ) << "the thread that was held did not end its function";
    hipCalls_->setBeforeCall( nullptr );
    const size_t hipCalls = hipCallCount();

    // The ticket of the pass is complete, and it records nothing.
    Ticket ticket;
    {
        std::lock_guard<std::mutex> lock( shared->mutex );
        ticket = shared->ticket;
    }
    EXPECT_EQ( ticket.numTasksTotal(), static_cast<int>( ids.size() ) );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    RecordDetector ofTicket;
    ticket.wait( ofTicket.event() );
    EXPECT_FALSE( ofTicket.recorded() );

    // What the pass leaves. The load that was in work went on to its end: the test does not limit it, and it prints
    // what it finds. A load that had not started reads the abort flag at its start, and it reads no image.
    const Statistics statistics = loader->getStatistics();
    std::cout << "the pass in work at abort(): " << ( hipCalls - hipCallsAtAbort ) << " HIP calls after abort() returned, "
              << statistics.numResidentTextures << " of " << ids.size() << " textures resident, "
              << statistics.residentTextureBytes << " bytes, " << images[0]->reads() << " reads of the first image\n";
    EXPECT_LE( statistics.numResidentTextures, 1u );
    if( onPoolThread )
        EXPECT_EQ( images[1]->reads(), 0u ) << "the load of the second texture started after abort()";

    // Then each function of the class makes no HIP call.
    DeviceContextBlock used;
    std::memset( static_cast<void*>( &used ), 0xA5, sizeof( used ) );
    const DeviceContextBlock usedBefore = used;
    EXPECT_NO_THROW( loader->launchPrepare( stream_, used ) );
    EXPECT_EQ( std::memcmp( &used, &usedBefore, sizeof( used ) ), 0 );
    Ticket afterAbort;
    EXPECT_NO_THROW( afterAbort = loader->processRequests( stream_, block ) );
    EXPECT_EQ( afterAbort.numTasksTotal(), 0 );
    EXPECT_EQ( afterAbort.numTasksRemaining(), 0 );
    RecordDetector ofTicketAfterAbort;
    afterAbort.wait( ofTicketAfterAbort.event() );
    EXPECT_FALSE( ofTicketAfterAbort.recorded() );
    EXPECT_NO_THROW( loader->unloadTexture( ids[0] ) );
    EXPECT_NO_THROW( loader->unloadAll() );
    EXPECT_NO_THROW( loader->createTexture( std::make_shared<AbortTestImage>( 8, 8, 1 ), TextureDescriptor{} ) );
    const Statistics later = loader->getStatistics();
    EXPECT_EQ( later.numResidentTextures, statistics.numResidentTextures );
    EXPECT_EQ( later.residentTextureBytes, statistics.residentTextureBytes );
    loader->abort();
    EXPECT_TRUE( loader->isAborted() );
    EXPECT_EQ( hipCallCount(), hipCalls ) << "a function made a HIP call after abort()";
}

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

// After abort() each function of the class returns with no HIP call. Nothing becomes resident, and nothing is freed.
// wait( &event ) records nothing, on a ticket that was complete before abort(), on its copy, and on the ticket of a
// processRequests() of after abort().
TEST_F( VmmRunHardwareAbortTest, AfterAbortEachFunctionMakesNoHipCall )
{
    std::unique_ptr<DemandTextureLoader> loader = makeLoader();
    ASSERT_NE( loader, nullptr );
    // A texture that is resident: one level of 1024 x 1024 texels. A texture that is not: two levels.
    const auto waiting = std::make_shared<AbortTestImage>( 64, 64, 2 );
    const uint32_t residentId = loader->createTexture( std::make_shared<AbortTestImage>( 1024, 1024, 1 ), TextureDescriptor{} );
    const uint32_t     waitingId = loader->createTexture( waiting, TextureDescriptor{} );
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE( launchWithRequests( *loader, block, { residentId } ) );
    Ticket ticket = loader->processRequests( stream_, block );
    ASSERT_EQ( ticket.numTasksTotal(), 1 );
    ASSERT_EQ( ticket.numTasksRemaining(), 0 );
    Ticket copy = ticket;

    // The controls, before abort(). The hook has the HIP calls of a launchPrepare(), and a wait with an event on
    // the complete ticket records the event.
    const size_t hipCallsOfBefore = hipCallCount();
    // The block of the last launch before abort(). The launch has a request for the texture that is not resident,
    // and the loader has the texture of the pass above to upload.
    ASSERT_NO_FATAL_FAILURE( launchWithRequests( *loader, block, { waitingId } ) );
    EXPECT_GT( hipCallCount(), hipCallsOfBefore ) << "the control: the hook has the HIP calls of launchPrepare()";
    {
        RecordDetector control;
        ticket.wait( control.event() );
        EXPECT_TRUE( control.recorded() ) << "the control: before abort() a wait with an event records";
        ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    }
    const Statistics before = loader->getStatistics();
    ASSERT_EQ( before.numTextures, 2u );
    ASSERT_EQ( before.numResidentTextures, 1u );
    const size_t freeBefore = freeDeviceMemory();
    const size_t hipCalls   = hipCallCount();

    loader->abort();
    ASSERT_TRUE( loader->isAborted() );

    // launchPrepare() leaves the block as it is: a block with bytes of before, and the block of the last launch.
    DeviceContextBlock used;
    std::memset( static_cast<void*>( &used ), 0xA5, sizeof( used ) );
    const DeviceContextBlock usedBefore  = used;
    const DeviceContextBlock blockBefore = block;
    EXPECT_NO_THROW( loader->launchPrepare( stream_, used ) );
    EXPECT_NO_THROW( loader->launchPrepare( stream_, block ) );
    EXPECT_EQ( std::memcmp( &used, &usedBefore, sizeof( used ) ), 0 );
    EXPECT_EQ( std::memcmp( &block, &blockBefore, sizeof( block ) ), 0 );
    EXPECT_EQ( hipCallCount(), hipCalls ) << "launchPrepare() made a HIP call";

    // processRequests() returns a complete ticket with no request. It does not read the block: the request of the
    // last launch loads nothing, and an empty block is no error.
    Ticket afterAbort;
    EXPECT_NO_THROW( afterAbort = loader->processRequests( stream_, block ) );
    EXPECT_EQ( afterAbort.numTasksTotal(), 0 );
    EXPECT_EQ( afterAbort.numTasksRemaining(), 0 );
    Ticket ofEmptyBlock;
    EXPECT_NO_THROW( ofEmptyBlock = loader->processRequests( stream_, DeviceContextBlock{} ) );
    EXPECT_EQ( ofEmptyBlock.numTasksTotal(), 0 );
    EXPECT_EQ( ofEmptyBlock.numTasksRemaining(), 0 );
    EXPECT_EQ( waiting->reads(), 0u ) << "the pass read the image of a texture";
    EXPECT_EQ( hipCallCount(), hipCalls ) << "processRequests() made a HIP call";

    // unloadTexture() and unloadAll() do nothing, also for an id that no texture has.
    EXPECT_NO_THROW( loader->unloadTexture( residentId ) );
    EXPECT_NO_THROW( loader->unloadTexture( waitingId ) );
    EXPECT_NO_THROW( loader->unloadTexture( 7 ) );
    EXPECT_NO_THROW( loader->unloadTexture( InvalidTextureId ) );
    EXPECT_NO_THROW( loader->unloadAll() );
    EXPECT_EQ( hipCallCount(), hipCalls ) << "an unload made a HIP call";

    // createTexture() still registers, with no HIP call. The functions that only this backend has make none either.
    uint32_t later = InvalidTextureId;
    EXPECT_NO_THROW( later = loader->createTexture( std::make_shared<AbortTestImage>( 8, 8, 1 ), TextureDescriptor{} ) );
    EXPECT_EQ( later, 2u );
    hardware::DemandTextureLoaderImpl* hardware = hardwareImpl( *loader );
    ASSERT_NE( hardware, nullptr );
    const unsigned char pixel[4] = { 1, 2, 3, 4 };
    EXPECT_EQ( hardware->createTextureFromMemory( pixel, 1, 1, 4 ), 3u );
    hardware->enableEviction( false );
    hardware->setMaxTextureMemory( 1 );
    EXPECT_EQ( hardware->getMaxTextureMemory(), 1u );
    hardware->updateEvictionPriority( residentId, EvictionPriority::Low );
    EXPECT_EQ( hipCallCount(), hipCalls ) << "a registration or an eviction control made a HIP call";

    // getStatistics(), isAborted() and a second abort(). Nothing became resident, and nothing is freed.
    const Statistics after = loader->getStatistics();
    EXPECT_EQ( after.numTextures, 4u );
    EXPECT_EQ( after.numResidentTextures, 1u );
    EXPECT_EQ( after.residentTextureBytes, before.residentTextureBytes );
    EXPECT_EQ( after.numRequests, before.numRequests ) << "processRequests() read the request count of the device";
    EXPECT_TRUE( loader->isAborted() );
    loader->abort();
    EXPECT_TRUE( loader->isAborted() );
    EXPECT_EQ( hipCallCount(), hipCalls );
    EXPECT_EQ( freeDeviceMemory(), freeBefore ) << "a function changed the free memory of the device";

    // wait( &event ) records nothing. A wait with no event returns.
    RecordDetector ofTicket, ofCopy, ofLaterCopy, ofTicketAfterAbort;
    ticket.wait( ofTicket.event() );
    copy.wait( ofCopy.event() );
    Ticket laterCopy = ticket;
    laterCopy.wait( ofLaterCopy.event() );
    afterAbort.wait( ofTicketAfterAbort.event() );
    ticket.wait();
    afterAbort.wait();
    EXPECT_FALSE( ofTicket.recorded() ) << "the ticket was complete before abort()";
    EXPECT_FALSE( ofCopy.recorded() ) << "a copy of before abort()";
    EXPECT_FALSE( ofLaterCopy.recorded() ) << "a copy of after abort()";
    EXPECT_FALSE( ofTicketAfterAbort.recorded() ) << "the ticket of a processRequests() of after abort()";
    EXPECT_EQ( ticket.numTasksTotal(), 1 ) << "abort() does not change the counts of a complete ticket";
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_EQ( hipCallCount(), hipCalls );
}

// The destructor of an aborted loader makes no HIP call, frees nothing and stops no thread: the implementation stays
// alive, with the image sources, the device memory and the threads of the loader. The control is a loader that is not
// aborted: its destructor makes HIP calls, releases the image source and frees the memory of the texture.
TEST_F( VmmRunHardwareAbortTest, TheDestructorOfAnAbortedLoaderFreesNothing )
{
    for( bool aborted : { true, false } )
    {
        SCOPED_TRACE( aborted ? "aborted" : "not aborted" );
        const size_t                         freeAtStart = freeDeviceMemory();
        std::unique_ptr<DemandTextureLoader> loader      = makeLoader();
        ASSERT_NE( loader, nullptr );
        std::weak_ptr<ImageSource> kept;
        uint32_t                   id = InvalidTextureId;
        {
            // One level of 1024 x 1024 texels: 4 MiB on the device.
            auto image = std::make_shared<AbortTestImage>( 1024, 1024, 1 );
            kept       = image;
            id         = loader->createTexture( std::move( image ), TextureDescriptor{} );
        }
        DeviceContextBlock block;
        ASSERT_NO_FATAL_FAILURE( launchWithRequests( *loader, block, { id } ) );
        const Ticket ticket = loader->processRequests( stream_, block );
        ASSERT_EQ( ticket.numTasksRemaining(), 0 );
        ASSERT_EQ( loader->getStatistics().numResidentTextures, 1u );
        // The end of a loader: the ticket is complete, and the stream ran the work of the loader.
        ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        const size_t freeLoaded = freeDeviceMemory();
        ASSERT_LT( freeLoaded, freeAtStart ) << "the control: the free memory of the device shows the texture";
        ASSERT_FALSE( kept.expired() ) << "the loader keeps the image source";

        if( aborted )
            loader->abort();
        const size_t hipCalls = hipCallCount();
        const int    threads  = processThreadCount();

        loader.reset();

        if( aborted )
        {
            EXPECT_EQ( hipCallCount(), hipCalls ) << "the destructor of an aborted loader made a HIP call";
            EXPECT_FALSE( kept.expired() ) << "the destructor of an aborted loader released the image source";
            EXPECT_EQ( freeDeviceMemory(), freeLoaded ) << "the destructor of an aborted loader freed device memory";
            if( threads >= 0 )
                EXPECT_EQ( processThreadCount(), threads ) << "the destructor of an aborted loader stopped a thread";
        }
        else
        {
            EXPECT_GT( hipCallCount(), hipCalls ) << "the control: the hook has the HIP calls of a destructor";
            EXPECT_TRUE( kept.expired() );
            EXPECT_GT( freeDeviceMemory(), freeLoaded ) << "the control: a destructor frees the memory of the texture";
            if( threads >= 0 )
                EXPECT_EQ( processThreadCount(), threads - 2 ) << "the control: a destructor ends the two threads of "
                                                                  "the pool";
        }
    }
}

// A function in work when abort() comes: a pass with one texture, whose load is on the thread of the caller. The
// thread is held at two places of the load, one after the other with a new loader for each. The upload of the texels:
// the thread holds no lock there. The test of the mip support: the thread holds the lock of the loader there, so
// abort() takes no lock that a thread holds during a HIP call.
TEST_F( VmmRunHardwareAbortTest, AbortReturnsWhileTheCallerIsHeldInTheLoadOfATexture )
{
    {
        SCOPED_TRACE( "held before the upload of the texels" );
        ASSERT_NO_FATAL_FAILURE( abortWhileALoadIsHeld( false, internal::HipOperation::Upload ) );
    }
    {
        SCOPED_TRACE( "held before the test of the mip support, with the lock of the loader" );
        ASSERT_NO_FATAL_FAILURE( abortWhileALoadIsHeld( false, internal::HipOperation::MipmapSupport ) );
    }
}

// The same for a pass with two textures, whose loads are on a thread of the pool. abort() does not join the pool: it
// returns while the pool thread is held, and the thread of the caller waits for the pool.
TEST_F( VmmRunHardwareAbortTest, AbortReturnsWhileAPoolThreadIsHeldInTheLoadOfATexture )
{
    {
        SCOPED_TRACE( "held before the upload of the texels" );
        ASSERT_NO_FATAL_FAILURE( abortWhileALoadIsHeld( true, internal::HipOperation::Upload ) );
    }
    {
        SCOPED_TRACE( "held before the test of the mip support, with the lock of the loader" );
        ASSERT_NO_FATAL_FAILURE( abortWhileALoadIsHeld( true, internal::HipOperation::MipmapSupport ) );
    }
}

namespace {
// An image of 64 x 64 texels with one level whose read waits at a hold point of the test, and then fails.
class HeldFailingImage : public ImageSource
{
  public:
    explicit HeldFailingImage( std::shared_ptr<HoldPoint> hold )
        : hold_( std::move( hold ) )
    {
        info_.width        = 64;
        info_.height       = 64;
        info_.numChannels  = 4;
        info_.format       = HIP_AD_FORMAT_UNSIGNED_INT8;
        info_.numMipLevels = 1;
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
    bool               readMipLevel( char*, unsigned int, unsigned int, unsigned int, hipStream_t ) override
    {
        ++reads_;
        hold_->hold();
        return false;
    }
    bool               readTile( char*, unsigned int, const Tile&, hipStream_t ) override { return false; }
    bool               readBaseColor( float4& ) override { return false; }
    unsigned long long getNumBytesRead() const override { return 0; }
    double             getTotalReadTime() const override { return 0.0; }

    uint32_t reads() const { return reads_; }

  private:
    TextureInfo                info_{};
    std::shared_ptr<HoldPoint> hold_;
    std::atomic<bool>          open_{ false };
    std::atomic<uint32_t>      reads_{ 0 };
};
}  // namespace

// A load that is in work when abort() comes goes on to its end, also when its read fails. The image source holds
// the thread of the pass in its read. abort() returns, with no HIP call. The read then returns false: the load
// counts the failed read and makes the texture of zeros, with its 3 HIP calls, as a load whose read passes makes its
// texture. The texture is resident in the host state only: launchPrepare() does nothing after abort().
TEST_F( VmmRunHardwareAbortTest, ALoadWhoseReadFailsAfterAbortGoesOnToItsEnd )
{
    std::unique_ptr<DemandTextureLoader> loader = makeLoader( 1 );
    ASSERT_NE( loader, nullptr );
    // The image source and the thread of the pass share the hold point: an aborted loader keeps its image sources.
    const auto         hold  = std::make_shared<HoldPoint>();
    const auto         image = std::make_shared<HeldFailingImage>( hold );
    const uint32_t     id    = loader->createTexture( image, TextureDescriptor{} );
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE( launchWithRequests( *loader, block, { id } ) );

    struct Shared
    {
        std::mutex mutex;
        Ticket     ticket;
    };
    const auto shared = std::make_shared<Shared>();
    // The pass has one texture, so its load is on this thread.
    DetachedCall pass( [shared, loader = loader.get(), stream = stream_, block] {
        Ticket                      ticket = loader->processRequests( stream, block );
        std::lock_guard<std::mutex> lock( shared->mutex );
        shared->ticket = ticket;
    } );
    // At each end of the test the thread of the pass is let go. A thread that does not return is still inside the
    // loader: the loader then stays alive.
    struct Release
    {
        HoldPoint&                            hold;
        DetachedCall&                         pass;
        std::unique_ptr<DemandTextureLoader>& loader;
        ~Release()
        {
            hold.release();
            if( !pass.finished() )
                (void)loader.release();
        }
    } release{ *hold, pass, loader };

    ASSERT_TRUE( hold->reached() ) << "the pass did not come to the read of the image";
    EXPECT_FALSE( pass.isDone() );
    EXPECT_EQ( image->reads(), 1u );
    const size_t hipCallsAtAbort = hipCallCount();

    DetachedCall aborter( [loader = loader.get()] { loader->abort(); } );
    ASSERT_TRUE( aborter.finished() ) << "abort() waits for the thread that is held in the read";
    EXPECT_TRUE( loader->isAborted() );
    EXPECT_FALSE( pass.isDone() ) << "the pass is still in work";
    EXPECT_EQ( hipCallCount(), hipCallsAtAbort ) << "abort() made a HIP call";

    // The read returns false now. The load goes on to its end.
    hold->release();
    ASSERT_TRUE( pass.finished() ) << "the thread that was held did not end its function";
    Ticket ticket;
    {
        std::lock_guard<std::mutex> lock( shared->mutex );
        ticket = shared->ticket;
    }
    EXPECT_EQ( ticket.numTasksTotal(), 1 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    // The allocation of the array of one texel, the copy of the texel, and the texture object.
    EXPECT_EQ( hipCallCount() - hipCallsAtAbort, 3u ) << "the HIP calls of the texture of zeros";
    const Statistics statistics = loader->getStatistics();
    EXPECT_EQ( statistics.numResidentTextures, 1u );
    EXPECT_EQ( statistics.residentTextureBytes, 4u );
    EXPECT_EQ( statistics.numFailedReads, 1u );
    EXPECT_EQ( statistics.numFailedRequests, 0u );
    EXPECT_EQ( image->reads(), 1u );

    // The device does not get the texture: launchPrepare() makes no HIP call and leaves the block as it is.
    const size_t       hipCalls = hipCallCount();
    DeviceContextBlock used;
    std::memset( static_cast<void*>( &used ), 0xA5, sizeof( used ) );
    const DeviceContextBlock usedBefore = used;
    EXPECT_NO_THROW( loader->launchPrepare( stream_, used ) );
    EXPECT_EQ( std::memcmp( &used, &usedBefore, sizeof( used ) ), 0 );
    Ticket afterAbort;
    EXPECT_NO_THROW( afterAbort = loader->processRequests( stream_, block ) );
    EXPECT_EQ( afterAbort.numTasksTotal(), 0 );
    EXPECT_EQ( hipCallCount(), hipCalls ) << "a function made a HIP call after abort()";
    EXPECT_EQ( loader->getStatistics().numFailedReads, 1u );
}

// An image that counts each call of the loader.
class CountingAbortImage : public AbortTestImage
{
  public:
    using AbortTestImage::AbortTestImage;
    void open( TextureInfo* info ) override
    {
        ++calls;
        AbortTestImage::open( info );
    }
    bool isOpen() const override
    {
        ++calls;
        return AbortTestImage::isOpen();
    }
    const TextureInfo& getInfo() const override
    {
        ++calls;
        return AbortTestImage::getInfo();
    }
    unsigned long long getHash( hipStream_t = nullptr ) const override
    {
        ++calls;
        return 0;
    }
    mutable std::atomic<uint32_t> calls{ 0 };
};

// createTexture() after abort() with an image source that the loader has: the call returns the next id, with no
// HIP call and no call of the source.
TEST_F( VmmRunHardwareAbortTest, CreateTextureWithAKnownSourceAfterAbortMakesNoCallOfTheSource )
{
    std::unique_ptr<DemandTextureLoader> loader = makeLoader();
    ASSERT_NE( loader, nullptr );
    const auto     image = std::make_shared<CountingAbortImage>( 64, 64, 1 );
    const uint32_t first = loader->createTexture( image, TextureDescriptor{} );
    loader->abort();
    const size_t   hipCalls = hipCallCount();
    const uint32_t calls    = image->calls;
    uint32_t       second   = InvalidTextureId;
    EXPECT_NO_THROW( second = loader->createTexture( image, TextureDescriptor{} ) );
    EXPECT_EQ( second, first + 1 );
    EXPECT_EQ( hipCallCount(), hipCalls ) << "createTexture() made a HIP call after abort()";
    EXPECT_EQ( image->calls.load(), calls ) << "createTexture() made a call of an image source that the loader has";
    const Statistics statistics = loader->getStatistics();
    EXPECT_EQ( statistics.numTextures, 2u );
    EXPECT_EQ( statistics.numImageSources, 1u );
    EXPECT_EQ( statistics.numResidentTextures, 0u );
}
}  // namespace test
}  // namespace hip_demand
