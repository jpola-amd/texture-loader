// SPDX-License-Identifier: MIT
// Tests for the ends of a request pass of the VMM loader. Each boundary of a pass owns its failures: it catches
// each type of exception, logs, counts, and brings the ticket of the pass to its end. After a failure the ticket
// completes, the process lives, and the next pass completes.
//
// How a test makes a failure. The loader has places that a test can make fail (HipCalls::faultPoint() and
// HipCalls::call() of src/DemandLoading/Internal/HipCalls.h, with HIP_DEMAND_TEST_HOOKS). A loader takes the fault
// state of the thread that makes it, as the hardware loader does. A fault point throws InjectedFault, which is no
// std::exception. A HIP call with a fault returns the HIP error of the test, and the loader throws
// std::runtime_error for it. No test gives the device a HIP call that fails.
// Each test reads the count of the failures from the public statistics: Statistics::numFailedRequests.

#include "TestUtils.h"
#include "TicketTestUtils.h"
#include "VmmLoaderTestUtils.h"
#include <DemandLoading/Internal/HipCalls.h>

namespace hip_demand::vmm::test {

using hip_demand::internal::HipFaultState;
using hip_demand::internal::HipOperation;
using hip_demand::test::countLines;
using hip_demand::test::DetachedCall;
using hip_demand::test::LoaderLogCapture;

namespace {

// An image whose read of a tile throws an exception that is no std::exception.
class ThrowingReadImage : public TestImage
{
  public:
    using TestImage::TestImage;
    bool readTile( char*, unsigned int, const Tile&, hipStream_t ) override { throw 7; }
};

}  // namespace

class VmmPassFailureTest : public VmmLoaderTest
{
  protected:
    // 1024x1024 with one level and one channel: 16 tiles, and no mip tail.
    static std::shared_ptr<TestImage> tilesImage()
    {
        return std::make_shared<TestImage>( 1024, 1024, 1, TestImage::Pattern::Tiles );
    }

    // Makes the loader with the fault state of the fixture. The loader takes the state at its creation.
    void createLoaderWithFaults( const Options& options )
    {
        struct Reset
        {
            ~Reset() { internal::setHipFaultState( nullptr ); }
        } reset;
        internal::setHipFaultState( faults_ );
        createLoader( options );
    }

    // The loader, one texture with its metadata loaded, and the resource ids of the first tiles of its level 0.
    void createLoaderAndTexture( const Options& options, uint32_t tileCount )
    {
        createLoaderWithFaults( options );
        ASSERT_NE( impl_, nullptr );
        info_ = loadTextureInfo( loader_->createTexture( tilesImage(), TextureDescriptor{} ) );
        for( uint32_t x = 0; x < tileCount; ++x )
        {
            pages_.push_back( tilePageId( info_, 0, x, 0 ) );
            tiles_.push_back( pageResourceId( pages_.back() ) );
        }
    }

    // Waits for the ticket, with a time limit: a ticket that does not complete gives a failed test.
    static bool completes( Ticket ticket )
    {
        DetachedCall waiter( [ticket]() mutable { ticket.wait(); } );
        return waiter.finished();
    }

    // A pass for these resources. The test fails when its ticket does not complete.
    Ticket pass( const std::vector<uint32_t>& resourceIds )
    {
        Ticket ticket = startPass( resourceIds );
        EXPECT_TRUE( completes( ticket ) ) << "the ticket of the pass does not complete";
        EXPECT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        return ticket;
    }

    // Statistics::numFailedRequests of the loader.
    size_t failedRequests() const { return loader_->getStatistics().numFailedRequests; }

    // The number of retirements of an upload buffer that the test made fail.
    size_t failedRetirements() const
    {
        size_t count = 0;
        for( const auto& record : faults_->records() )
            count += record.operation == HipOperation::VmmRetireUpload && record.injected ? 1 : 0;
        return count;
    }

    uint32_t residentCount( const std::vector<uint32_t>& pageIds )
    {
        uint32_t count = 0;
        for( const uint32_t pageId : pageIds )
            count += isResident( pageId ) ? 1 : 0;
        return count;
    }

    std::shared_ptr<HipFaultState> faults_ = std::make_shared<HipFaultState>();
    DeviceTextureInfo              info_{};
    std::vector<uint32_t>          pages_;  // Page ids.
    std::vector<uint32_t>          tiles_;  // The resource ids of these pages.
};

// The request. processRequest() catches each type of exception, and the worker ends the task of the ticket.
TEST_F( VmmPassFailureTest, ARequestThatThrowsEndsItsTaskOfTheTicket )
{
    ASSERT_NO_FATAL_FAILURE( createLoaderAndTexture( defaultOptions(), 3 ) );

    // The next request throws an exception that is no std::exception.
    faults_->fail( HipOperation::VmmRequest, hipErrorOutOfMemory );
    LoaderLogCapture  log;
    Ticket            ticket = pass( tiles_ );
    const std::string logged = log.stop();
    EXPECT_EQ( ticket.numTasksTotal(), 3 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_EQ( residentCount( pages_ ), 2u ) << "the request that failed is not resident";
    EXPECT_EQ( failedRequests(), 1u );
    EXPECT_EQ( countLines( logged, "vmm loader: resource" ), 1u ) << logged;
    EXPECT_EQ( impl_->passesInWork(), 0u );

    // The next launch requests the tile again, and the pass loads it.
    ticket = pass( tiles_ );
    EXPECT_EQ( ticket.numTasksTotal(), 1 ) << "the device requests the one tile that is not resident";
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_EQ( residentCount( pages_ ), 3u );
    EXPECT_EQ( failedRequests(), 1u );
    for( uint32_t x = 0; x < 3; ++x )
        EXPECT_EQ( readPage( pages_[x], 4 ), TestImage::tileMarker( 0, x, 0 ) ) << "tile " << x;
}

// A request that fails on a worker, and is not a failed read, stays not resident. The next launch requests it
// again. The log has it one time, and each failure counts.
// The failure here is a limit: the texture needs more pages than the loader has addresses for.
TEST_F( VmmPassFailureTest, ARequestOverALimitStaysNotResidentAndIsLoggedOneTime )
{
    Options options             = defaultOptions();
    options.vmm.maxVirtualPages = 16;
    options.maxTextureBytes     = pagesToBytes( 16 );
    createLoaderWithFaults( options );
    // 22 pages: 21 tiles and the mip tail.
    const uint32_t large =
        loader_->createTexture( std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Tiles ), TextureDescriptor{} );
    const uint32_t resource = textureInfoResourceId( large );

    LoaderLogCapture log;
    for( uint32_t launch = 1; launch <= 3; ++launch )
    {
        SCOPED_TRACE( testing::Message() << "launch " << launch );
        Ticket ticket = pass( { resource } );
        EXPECT_EQ( ticket.numTasksTotal(), 1 ) << "the launch requests the resource, also after it failed";
        EXPECT_EQ( ticket.numTasksRemaining(), 0 );
        EXPECT_FALSE( isResourceResident( resource ) );
        EXPECT_EQ( failedRequests(), launch );
    }
    const std::string logged = log.stop();
    EXPECT_EQ( countLines( logged, "vmm loader: resource " + std::to_string( resource ) ), 1u ) << logged;
    EXPECT_EQ( countLines( logged, "Maximum demand virtual page count exceeded" ), 1u ) << logged;

    // The loader works for a texture that fits.
    const uint32_t small = loader_->createTexture( std::make_shared<TestImage>( 256, 256, 1, true, 0x5A ), TextureDescriptor{} );
    const DeviceTextureInfo info   = loadTextureInfo( small );
    Ticket                  ticket = pass( { pageResourceId( tilePageId( info, 0, 0, 0 ) ) } );
    EXPECT_EQ( ticket.numTasksTotal(), 1 );
    EXPECT_TRUE( isResident( tilePageId( info, 0, 0, 0 ) ) );
    EXPECT_EQ( pageValue( tilePageId( info, 0, 0, 0 ) ), 0x5A );
    EXPECT_EQ( failedRequests(), 3u );
}

// A read that throws is a failed read, also when the exception is no std::exception: the tile is resident and
// reads as zero. It is no failed request.
TEST_F( VmmPassFailureTest, AReadThatThrowsAnyTypeIsAFailedRead )
{
    createLoaderWithFaults( defaultOptions() );
    const DeviceTextureInfo info = loadTextureInfo( loader_->createTexture(
        std::make_shared<ThrowingReadImage>( 1024, 1024, 1, TestImage::Pattern::Tiles ), TextureDescriptor{} ) );
    const uint32_t          page = tilePageId( info, 0, 1, 1 );

    Ticket ticket = pass( { pageResourceId( page ) } );
    EXPECT_EQ( ticket.numTasksTotal(), 1 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_TRUE( isResident( page ) );
    EXPECT_EQ( pageValue( page ), 0 );
    EXPECT_EQ( failedRequests(), 0u );
    EXPECT_EQ( loader_->getStatistics().numFailedReads, 1u ) << "a failed read has a count of its own";
    EXPECT_EQ( pass( { pageResourceId( page ) } ).numTasksTotal(), 0 ) << "the launch does not request the tile again";
}

// The stream callback. A failure before the requests go to the workers ends the ticket with the number of requests
// that the callback read as its total, and with none that remains. A total of 0 would say that the launch asked
// for nothing.
TEST_F( VmmPassFailureTest, ACallbackThatFailsEndsTheTicketWithTheNumberOfItsRequests )
{
    ASSERT_NO_FATAL_FAILURE( createLoaderAndTexture( defaultOptions(), 3 ) );

    // The planning of the pass fails, before the submission of its requests.
    faults_->fail( HipOperation::VmmPlanPass, hipErrorOutOfMemory );
    LoaderLogCapture  log;
    Ticket            ticket = pass( tiles_ );
    const std::string logged = log.stop();
    EXPECT_EQ( ticket.numTasksTotal(), 3 ) << "the number of requests that the callback read";
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_EQ( impl_->queuedRequestCount(), 0u ) << "the queue has no request of the pass";
    EXPECT_EQ( impl_->passesInWork(), 0u );
    EXPECT_EQ( residentCount( pages_ ), 0u );
    EXPECT_EQ( failedRequests(), 3u );
    EXPECT_EQ( countLines( logged, "a request pass failed" ), 1u ) << logged;

    // The next pass completes: the launch requests the three tiles again, and the workers load them.
    ticket = pass( tiles_ );
    EXPECT_EQ( ticket.numTasksTotal(), 3 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_EQ( residentCount( pages_ ), 3u );
    EXPECT_EQ( failedRequests(), 3u );
}

// The submission of a pass is all or nothing. Here the memory of its entries fails, inside the submission. The
// queue then has no request of the pass, and the ticket ends with the number of requests of the launch.
// Before, the queue set the counts of the ticket first and then added its entries one at a time: a failure
// between the two left a ticket that never completes.
TEST_F( VmmPassFailureTest, ASubmissionThatFailsLeavesNoRequestInTheQueue )
{
    ASSERT_NO_FATAL_FAILURE( createLoaderAndTexture( defaultOptions(), 3 ) );

    faults_->fail( HipOperation::VmmSubmitPass, hipErrorOutOfMemory );
    Ticket ticket = pass( tiles_ );
    EXPECT_EQ( ticket.numTasksTotal(), 3 ) << "the number of requests that the callback read";
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_EQ( impl_->queuedRequestCount(), 0u ) << "the queue has no request of the pass";
    EXPECT_EQ( impl_->passesInWork(), 0u );
    EXPECT_EQ( residentCount( pages_ ), 0u ) << "no worker got a request of the pass";
    EXPECT_EQ( impl_->physicalPageCount(), 0u );
    EXPECT_EQ( failedRequests(), 3u );

    // The next pass completes: the launch requests the three tiles again, and the workers load them.
    ticket = pass( tiles_ );
    EXPECT_EQ( ticket.numTasksTotal(), 3 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_EQ( impl_->queuedRequestCount(), 0u );
    EXPECT_EQ( residentCount( pages_ ), 3u );
    EXPECT_EQ( failedRequests(), 3u );
}

// The last publication of a pass, which tells the device what the workers loaded. When it fails, the worker
// completes the ticket and stays in its loop. The resources are resident on the host then, and the device does
// not know them. The loader must not leave them so: no request loads such a resource again. The next
// launchPrepare() publishes them, or the next processRequests().
TEST_F( VmmPassFailureTest, APublicationThatFailsLeavesNoResourceResidentOnTheHostOnly )
{
    for( const bool byLaunchPrepare : { true, false } )
    {
        SCOPED_TRACE( byLaunchPrepare ? "the next launchPrepare() publishes" : "the next processRequests() publishes" );
        pages_.clear();
        tiles_.clear();
        faults_ = std::make_shared<HipFaultState>();
        ASSERT_NO_FATAL_FAILURE( createLoaderAndTexture( defaultOptions(), 3 ) );
        const std::vector<uint32_t> two{ tiles_[0], tiles_[1] };

        faults_->fail( HipOperation::VmmPublish, hipErrorOutOfMemory );
        LoaderLogCapture  log;
        Ticket            ticket = pass( two );
        const std::string logged = log.stop();
        EXPECT_EQ( ticket.numTasksTotal(), 2 );
        EXPECT_EQ( ticket.numTasksRemaining(), 0 );
        EXPECT_EQ( impl_->passesInWork(), 0u );
        EXPECT_FALSE( isResident( pages_[0] ) ) << "the device does not know the tile";
        EXPECT_FALSE( isResident( pages_[1] ) );
        EXPECT_EQ( impl_->physicalPageCount(), 2u ) << "the workers loaded both tiles";
        EXPECT_EQ( failedRequests(), 2u ) << "the resources of the publication";
        EXPECT_EQ( countLines( logged, "the device update at the end of a request pass failed" ), 1u ) << logged;

        if( byLaunchPrepare )
        {
            loader_->launchPrepare( stream_, block_ );
            ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        }
        else
        {
            // The reference bits on the device are those of the launch before: the two tiles.
            ticket = loader_->processRequests( stream_, block_ );
            ASSERT_TRUE( completes( ticket ) );
            ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
            EXPECT_EQ( ticket.numTasksTotal(), 0 ) << "the publication came before the pass read its requests";
        }
        EXPECT_TRUE( isResident( pages_[0] ) );
        EXPECT_TRUE( isResident( pages_[1] ) );
        EXPECT_EQ( readPage( pages_[0], 4 ), TestImage::tileMarker( 0, 0, 0 ) );
        EXPECT_EQ( readPage( pages_[1], 4 ), TestImage::tileMarker( 0, 1, 0 ) );

        // A later launch gets the tiles: it requests neither. The worker stayed in its loop: the next pass loads
        // the third tile.
        ticket = pass( tiles_ );
        EXPECT_EQ( ticket.numTasksTotal(), 1 );
        EXPECT_EQ( ticket.numTasksRemaining(), 0 );
        EXPECT_EQ( residentCount( pages_ ), 3u );
        EXPECT_EQ( impl_->physicalPageCount(), 3u );
        EXPECT_EQ( failedRequests(), 2u );
        loader_.reset();
    }
}

// The publication of the list on the thread of the caller can fail too. The call then throws, and the list stays
// for the next call.
TEST_F( VmmPassFailureTest, APublicationThatFailsAgainThrowsToTheCallerAndStays )
{
    ASSERT_NO_FATAL_FAILURE( createLoaderAndTexture( defaultOptions(), 2 ) );

    faults_->fail( HipOperation::VmmPublish, hipErrorOutOfMemory, 1 );
    faults_->fail( HipOperation::VmmPublish, hipErrorOutOfMemory, 2 );
    Ticket ticket = pass( tiles_ );
    EXPECT_EQ( ticket.numTasksTotal(), 2 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_EQ( failedRequests(), 2u );

    // The second failure is on the thread of the caller. It does not count.
    EXPECT_ANY_THROW( loader_->launchPrepare( stream_, block_ ) );
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_EQ( residentCount( pages_ ), 0u );
    EXPECT_EQ( failedRequests(), 2u );

    loader_->launchPrepare( stream_, block_ );
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_EQ( residentCount( pages_ ), 2u );
    EXPECT_EQ( pass( tiles_ ).numTasksTotal(), 0 );
}

// The cleanup of a request throws nothing. A worker retires its upload buffer at the end of its request, and that
// step can fail: it records an event. Here it fails for a request that had no other error. The failure is one of
// the request: it counts 1, the log has it, and the task of the ticket ends. Before, the destructor of the buffer
// did this step, and an exception there ended the process.
TEST_F( VmmPassFailureTest, ARetirementThatFailsAtTheEndOfARequestFailsTheRequest )
{
    ASSERT_NO_FATAL_FAILURE( createLoaderAndTexture( defaultOptions(), 1 ) );

    faults_->fail( HipOperation::VmmRetireUpload, hipErrorOutOfMemory );
    LoaderLogCapture  log;
    Ticket            ticket = pass( tiles_ );
    const std::string logged = log.stop();
    EXPECT_EQ( failedRetirements(), 1u );
    EXPECT_EQ( ticket.numTasksTotal(), 1 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_EQ( impl_->passesInWork(), 0u );
    EXPECT_EQ( failedRequests(), 1u );
    EXPECT_EQ( countLines( logged, "vmm loader: resource " + std::to_string( tiles_[0] ) ), 1u ) << logged;
    // What the failure leaves: the tile is not resident, and its page is mapped.
    EXPECT_FALSE( isResident( pages_[0] ) );
    EXPECT_EQ( impl_->physicalPageCount(), 1u );

    // The next launch requests the tile again. The request uses the page that is mapped, and the tile is resident.
    ticket = pass( tiles_ );
    EXPECT_EQ( ticket.numTasksTotal(), 1 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_TRUE( isResident( pages_[0] ) );
    EXPECT_EQ( readPage( pages_[0], 4 ), TestImage::tileMarker( 0, 0, 0 ) );
    EXPECT_EQ( impl_->physicalPageCount(), 1u );
    EXPECT_EQ( failedRequests(), 1u );
}

// A failed open is for good, also when the request of the texture fails after it. Here the image does not open,
// and then the retirement of the upload buffer of the empty record fails. That is a failed request: the record is
// not resident, and the next launch requests the texture again. That request does not open the image again. So the
// texture counts one time in numFailedOpens, and the log has one line for the failed open.
TEST_F( VmmPassFailureTest, ARequestThatFailsAfterAFailedOpenDoesNotOpenTheImageAgain )
{
    createLoaderWithFaults( defaultOptions() );
    ASSERT_NE( impl_, nullptr );
    const auto     image    = std::make_shared<FailingOpenImage>( FailingOpenImage::Failure::Throws );
    const uint32_t texture  = loader_->createTexture( image, TextureDescriptor{} );
    const uint32_t resource = textureInfoResourceId( texture );

    faults_->fail( HipOperation::VmmRetireUpload, hipErrorOutOfMemory );
    LoaderLogCapture log;
    Ticket           ticket = pass( { resource } );
    EXPECT_EQ( failedRetirements(), 1u );
    EXPECT_EQ( ticket.numTasksTotal(), 1 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_FALSE( isResourceResident( resource ) ) << "the request failed after the open";
    EXPECT_EQ( failedRequests(), 1u );
    EXPECT_EQ( loader_->getStatistics().numFailedOpens, 1u );
    EXPECT_EQ( image->numOpens(), 1u );

    // The next launch requests the texture again, and its record becomes resident: loaded and empty.
    ticket = pass( { resource } );
    EXPECT_EQ( ticket.numTasksTotal(), 1 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_TRUE( isResourceResident( resource ) );
    const DeviceTextureInfo info = readTextureInfo( texture );
    EXPECT_TRUE( info.isLoaded() );
    EXPECT_TRUE( info.isEmpty() );
    EXPECT_EQ( pass( { resource } ).numTasksTotal(), 0 );
    const std::string logged = log.stop();
    EXPECT_EQ( image->numOpens(), 1u ) << "the second request opened the image again";
    EXPECT_EQ( loader_->getStatistics().numFailedOpens, 1u );
    EXPECT_EQ( failedRequests(), 1u );
    EXPECT_EQ( countLines( logged, "the image did not open" ), 1u ) << logged;
    EXPECT_EQ( countLines( logged, "vmm loader: resource " + std::to_string( resource ) ), 1u ) << logged;
}

// The levels of an image get their pages one time. Here the request for the record of a texture fails after that
// step: the retirement of its upload buffer fails. The next launch requests the record again. That request builds
// the record from the layout of the image: it takes no new page, and it does not open the image again.
// Before, the second request gave the levels new pages, and the pages of the first request were lost.
TEST_F( VmmPassFailureTest, ARecordUploadThatFailsKeepsTheAddressesOfTheImage )
{
    createLoaderWithFaults( defaultOptions() );
    ASSERT_NE( impl_, nullptr );
    // 22 pages: 16, 4 and 1 tiles of the levels 0 to 2, and the mip tail.
    const auto     image    = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Tiles );
    const uint32_t texture  = loader_->createTexture( image, TextureDescriptor{} );
    const uint32_t resource = textureInfoResourceId( texture );

    faults_->fail( HipOperation::VmmRetireUpload, hipErrorOutOfMemory );
    Ticket ticket = pass( { resource } );
    EXPECT_EQ( failedRetirements(), 1u );
    EXPECT_EQ( ticket.numTasksTotal(), 1 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_FALSE( isResourceResident( resource ) ) << "the request failed after the levels got their pages";
    EXPECT_EQ( failedRequests(), 1u );
    EXPECT_EQ( image->numOpens(), 1u );

    // The next launch requests the record again, and it becomes resident, with the pages of the first request.
    ticket = pass( { resource } );
    EXPECT_EQ( ticket.numTasksTotal(), 1 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_TRUE( isResourceResident( resource ) );
    const DeviceTextureInfo info = readTextureInfo( texture );
    EXPECT_TRUE( info.isLoaded() );
    EXPECT_FALSE( info.isEmpty() );
    EXPECT_EQ( info.getMipLevel( 0 ).startPage, 0u ) << "the second request gave the levels new pages";
    EXPECT_EQ( info.getMipLevel( 1 ).startPage, 16u );
    EXPECT_EQ( info.getMipLevel( 2 ).startPage, 20u );
    EXPECT_EQ( info.mipTailPage, 21u );
    EXPECT_EQ( image->numOpens(), 1u ) << "the second request opened the image again";
    EXPECT_EQ( failedRequests(), 1u );

    // No address was lost: the next image starts right after the 22 pages of this one.
    const DeviceTextureInfo next = loadTextureInfo( loader_->createTexture( tilesImage(), TextureDescriptor{} ) );
    EXPECT_EQ( next.getMipLevel( 0 ).startPage, 22u );

    // A page of the first image is its tile.
    const uint32_t page = tilePageId( info, 1, 1, 0 );
    ticket              = pass( { pageResourceId( page ) } );
    EXPECT_EQ( ticket.numTasksTotal(), 1 );
    EXPECT_TRUE( isResident( page ) );
    EXPECT_EQ( readPage( page, 4 ), TestImage::tileMarker( 1, 1, 0 ) );
    EXPECT_EQ( image->getNumTilesRead(), 1u );
}

// Here a request fails, and the retirement of its buffer fails during the unwinding, in the destructor of the
// buffer. The destructor throws nothing: the process lives, and the ticket completes. The request has the count
// of its first failure only.
TEST_F( VmmPassFailureTest, ARetirementThatFailsDuringTheUnwindingEndsNothing )
{
    Options options             = defaultOptions();
    options.vmm.maxVirtualPages = 16;
    options.maxTextureBytes     = pagesToBytes( 16 );
    createLoaderWithFaults( options );
    ASSERT_NE( impl_, nullptr );
    // 22 pages: the request for the metadata fails at the limit of the addresses, with its upload buffer in use.
    const uint32_t large =
        loader_->createTexture( std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Tiles ), TextureDescriptor{} );
    const uint32_t resource = textureInfoResourceId( large );

    faults_->fail( HipOperation::VmmRetireUpload, hipErrorOutOfMemory );
    LoaderLogCapture  log;
    Ticket            ticket = pass( { resource } );
    const std::string logged = log.stop();
    EXPECT_EQ( failedRetirements(), 1u ) << "the destructor of the buffer came to the retirement";
    EXPECT_EQ( ticket.numTasksTotal(), 1 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_EQ( impl_->passesInWork(), 0u );
    EXPECT_FALSE( isResourceResident( resource ) );
    EXPECT_EQ( failedRequests(), 1u ) << "the second failure adds no count";
    EXPECT_EQ( countLines( logged, "Maximum demand virtual page count exceeded" ), 1u ) << logged;
    EXPECT_EQ( countLines( logged, "did not go back into its pool" ), 1u ) << logged;

    // The next pass completes.
    const uint32_t small = loader_->createTexture( std::make_shared<TestImage>( 256, 256, 1, true, 0x5A ), TextureDescriptor{} );
    const DeviceTextureInfo info = loadTextureInfo( small );
    ticket                       = pass( { pageResourceId( tilePageId( info, 0, 0, 0 ) ) } );
    EXPECT_EQ( ticket.numTasksTotal(), 1 );
    EXPECT_TRUE( isResident( tilePageId( info, 0, 0, 0 ) ) );
    EXPECT_EQ( pageValue( tilePageId( info, 0, 0, 0 ) ), 0x5A );
}

// On the thread of the caller a retirement that fails throws to the caller, and it does not count. Here it is the
// buffer of the publication of launchPrepare(), with the preload.
TEST_F( VmmPassFailureTest, ARetirementThatFailsInLaunchPrepareThrowsToTheCaller )
{
    Options options             = defaultOptions();
    options.vmm.preloadTextures = true;
    createLoaderWithFaults( options );
    ASSERT_NE( impl_, nullptr );
    // One level, so no mip tail: the preload has the buffer of the metadata, and then that of its publication.
    const uint32_t texture = loader_->createTexture( tilesImage(), TextureDescriptor{} );

    faults_->fail( HipOperation::VmmRetireUpload, hipErrorOutOfMemory, 2 );
    const std::string text =
        hip_demand::test::thrownText<std::runtime_error>( [&] { loader_->launchPrepare( stream_, block_ ); } );
    EXPECT_TRUE( hip_demand::test::namesHipError( text, hipErrorOutOfMemory ) ) << text;
    EXPECT_EQ( failedRetirements(), 1u );
    EXPECT_EQ( failedRequests(), 0u );

    // The publication was queued before the retirement. The next launchPrepare() works.
    loader_->launchPrepare( stream_, block_ );
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_TRUE( matches( block_, Backend::Vmm ) );
    EXPECT_TRUE( isResourceResident( textureInfoResourceId( texture ) ) );
    EXPECT_TRUE( readTextureInfo( texture ).isLoaded() );
}

// The start of a worker. A worker that cannot select the device does not leave the queue: it takes requests and
// fails each one. With no worker left, no later ticket would complete.
TEST_F( VmmPassFailureTest, AWorkerWithNoDeviceFailsEachRequestAndStaysInTheQueue )
{
    Options options    = defaultOptions();
    options.maxThreads = 2;
    // Each of the two workers fails to select the device.
    faults_->fail( HipOperation::VmmWorkerStart, hipErrorInvalidDevice, 1 );
    faults_->fail( HipOperation::VmmWorkerStart, hipErrorInvalidDevice, 2 );
    LoaderLogCapture log;
    createLoaderWithFaults( options );
    ASSERT_NE( impl_, nullptr );
    const uint32_t resource = textureInfoResourceId( loader_->createTexture( tilesImage(), TextureDescriptor{} ) );

    for( uint32_t launch = 1; launch <= 3; ++launch )
    {
        SCOPED_TRACE( testing::Message() << "launch " << launch );
        Ticket ticket = pass( { resource } );
        EXPECT_EQ( ticket.numTasksTotal(), 1 );
        EXPECT_EQ( ticket.numTasksRemaining(), 0 );
        EXPECT_FALSE( isResourceResident( resource ) );
        EXPECT_EQ( failedRequests(), launch );
        EXPECT_EQ( impl_->passesInWork(), 0u );
    }
    const std::string logged = log.stop();
    EXPECT_EQ( countLines( logged, "a request worker has no device" ), 2u ) << logged;
    EXPECT_EQ( countLines( logged, "vmm loader: resource " + std::to_string( resource ) ), 1u ) << logged;
}

// The thread of the caller. processRequests() throws for a HIP error there and returns no ticket. The ticket of
// that pass, which the loader has in its list, is complete with no request. The failure does not count.
TEST_F( VmmPassFailureTest, AHipErrorOnTheThreadOfTheCallerThrowsAndReturnsNoTicket )
{
    ASSERT_NO_FATAL_FAILURE( createLoaderAndTexture( defaultOptions(), 2 ) );

    faults_->fail( HipOperation::VmmStartPass, hipErrorOutOfMemory );
    Ticket            ticket;
    const std::string text = hip_demand::test::thrownText<std::runtime_error>( [&] { ticket = startPass( tiles_ ); } );
    EXPECT_TRUE( hip_demand::test::namesHipError( text, hipErrorOutOfMemory ) ) << text;
    EXPECT_EQ( ticket.numTasksTotal(), 0 ) << "the call returned no ticket";
    const std::shared_ptr<TicketImpl> ofThePass = impl_->lastPassTicket();
    ASSERT_NE( ofThePass, nullptr );
    EXPECT_EQ( ofThePass->numTasksTotal(), 0 );
    EXPECT_EQ( ofThePass->numTasksRemaining(), 0 );
    EXPECT_EQ( impl_->passesInWork(), 0u );
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_EQ( residentCount( pages_ ), 0u );
    EXPECT_EQ( failedRequests(), 0u );

    // The next pass completes and loads the tiles.
    ticket = pass( tiles_ );
    EXPECT_EQ( ticket.numTasksTotal(), 2 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_EQ( residentCount( pages_ ), 2u );
}

}  // namespace hip_demand::vmm::test
