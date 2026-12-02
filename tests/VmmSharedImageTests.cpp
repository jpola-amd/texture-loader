// SPDX-License-Identifier: MIT
// Tests for the VMM loader's shared images: the ids of one image source share the image.
//
// The same image source is the same ImageSource object. Each call of createTexture() returns a new id, with a
// device record of its own. The records of the ids of one image source hold the same page numbers. So the image has
// one set of addresses, and each tile and the mip tail have one read, one copy, one mapping and one residence bit.
// The tests of the sampler with two ids are in VmmSamplerTests.cpp, those of the unload in VmmLifecycleTests.cpp,
// those of the budget in VmmEvictionTests.cpp, those of the cascades in VmmCascadeTests.cpp, and those of a
// registration that fails in VmmTextureTests.cpp.

#include "TestUtils.h"
#include "TicketTestUtils.h"
#include "VmmLoaderTestUtils.h"
#include <DemandLoading/Internal/HipCalls.h>
#include <ImageSource/TextureInfo.h>
#include <array>
#include <functional>
#include <set>
#include <string>

namespace hip_demand::vmm::test {

using hip_demand::internal::HipFaultState;
using hip_demand::internal::HipOperation;
using hip_demand::test::countLines;
using hip_demand::test::DetachedCall;
using hip_demand::test::LoaderLogCapture;

namespace {

constexpr size_t pageBytes = PageSystem::PAGE_BYTES;

// An image whose reads fail from the moment the test says so. A read of a tile throws, with a text that names the
// tile. A read of the mip tail returns false.
class FailingReadImage : public TestImage
{
  public:
    using TestImage::TestImage;

    void               failReads() { failReads_ = true; }
    uint32_t           numFailedReads() const { return numFailedReads_; }
    static std::string textOf( uint32_t tileX, uint32_t tileY )
    {
        return "the test fails the read of the tile " + std::to_string( tileX ) + ", " + std::to_string( tileY );
    }

    bool readTile( char* dest, unsigned int mipLevel, const Tile& tile, hipStream_t stream ) override
    {
        if( !failReads_ )
            return TestImage::readTile( dest, mipLevel, tile, stream );
        ++numFailedReads_;
        throw std::runtime_error( textOf( tile.x, tile.y ) );
    }

    bool readMipTail( char* dest, unsigned int mipTailFirstLevel, unsigned int numMipLevels, const uint2* mipLevelDims, hipStream_t stream ) override
    {
        if( !failReads_ )
            return TestImage::readMipTail( dest, mipTailFirstLevel, numMipLevels, mipLevelDims, stream );
        ++numFailedReads_;
        return false;
    }

  private:
    std::atomic<bool>     failReads_{ false };
    std::atomic<uint32_t> numFailedReads_{ 0 };
};

// An image with a hash that is not 0. It counts the calls of getHash().
class HashedImage : public TestImage
{
  public:
    using TestImage::TestImage;
    unsigned long long getHash( hipStream_t ) const override
    {
        ++numHashCalls_;
        return 0x1234567890ull;
    }
    uint32_t numHashCalls() const { return numHashCalls_; }

  private:
    mutable std::atomic<uint32_t> numHashCalls_{ 0 };
};

// Counts the threads that came to a place of the loader. A test waits for a number of them, with a time limit.
class Arrivals
{
  public:
    void arrive()
    {
        {
            std::lock_guard<std::mutex> lock( mutex_ );
            ++count_;
        }
        changed_.notify_all();
    }

    bool waitFor( uint32_t count, std::chrono::seconds limit = std::chrono::seconds( 20 ) )
    {
        std::unique_lock<std::mutex> lock( mutex_ );
        return changed_.wait_for( lock, limit, [&] { return count_ >= count; } );
    }

  private:
    std::mutex              mutex_;
    std::condition_variable changed_;
    uint32_t                count_ = 0;
};

// The lines of a text that have the part.
std::vector<std::string> linesWith( const std::string& text, const std::string& part )
{
    std::vector<std::string> lines;
    size_t                   begin = 0;
    while( begin < text.size() )
    {
        size_t end = text.find( '\n', begin );
        if( end == std::string::npos )
            end = text.size();
        const std::string line = text.substr( begin, end - begin );
        if( line.find( part ) != std::string::npos )
            lines.push_back( line );
        begin = end + 1;
    }
    return lines;
}

// What follows the part in a line.
std::string textAfter( const std::string& line, const std::string& part )
{
    const size_t at = line.find( part );
    return at == std::string::npos ? std::string() : line.substr( at + part.size() );
}

class VmmSharedImageTest : public VmmLoaderTest
{
  protected:
    // 1024x1024 with 11 levels and one channel: the levels 0 to 2 are tiled, with 16, 4 and 1 tiles, and the levels
    // 3 to 10 are the mip tail. 22 pages.
    static std::shared_ptr<TestImage> tilesImage()
    {
        return std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Tiles );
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

    // Waits for the ticket, with a time limit: a ticket that does not complete gives a failed test.
    static bool completes( Ticket ticket )
    {
        DetachedCall waiter( [ticket]() mutable { ticket.wait(); } );
        return waiter.finished();
    }

    // The pages of the levels that the record has pages for, and its mip tail.
    static std::vector<uint32_t> pagesOf( const DeviceTextureInfo& info )
    {
        std::vector<uint32_t> pages;
        for( uint32_t level = info.cascadeLevel; level < info.mipTailFirstLevel(); ++level )
        {
            const DeviceMipLevel mip = info.getMipLevel( level );
            for( uint32_t page = 0; page < mip.pageCount(); ++page )
                pages.push_back( mip.startPage + page );
        }
        if( info.mipTailPage != INVALID_PAGE )
            pages.push_back( info.mipTailPage );
        return pages;
    }

    std::vector<uint32_t> resourceIds( const std::vector<uint32_t>& pageIds ) const
    {
        std::vector<uint32_t> ids;
        for( uint32_t pageId : pageIds )
            ids.push_back( pageResourceId( pageId ) );
        return ids;
    }

    uint32_t residentCount( const std::vector<uint32_t>& pageIds )
    {
        return static_cast<uint32_t>(
            std::count_if( pageIds.begin(), pageIds.end(), [&]( uint32_t pageId ) { return isResident( pageId ); } ) );
    }

    std::shared_ptr<HipFaultState> faults_ = std::make_shared<HipFaultState>();
};

}  // namespace

// The device record did not change with this work: Arnold compiles the header into its shaders.
static_assert( sizeof( DeviceTextureInfo ) == 72, "the device record of a texture has 18 words" );

// The second id of an image source has a record of its own, with its descriptor. Its levels point to the pages of
// the image: the two records have the same page numbers, and the second id took no address.
TEST_F( VmmSharedImageTest, TheRecordsOfTwoIdsHaveTheSamePagesAndTheirOwnDescriptor )
{
    createLoader( defaultOptions() );
    const auto              image = tilesImage();
    const TextureDescriptor first{};
    const TextureDescriptor second = otherDescriptor();
    const uint32_t          a      = loader_->createTexture( image, first );
    const uint32_t          b      = loader_->createTexture( image, second );
    EXPECT_EQ( b, a + 1 ) << "each call returns the next id";
    EXPECT_EQ( impl_->sharedIdCount( a ), 2u );
    EXPECT_EQ( impl_->sharedIdCount( b ), 2u );
    EXPECT_EQ( image.use_count(), 2 ) << "the loader holds one reference to the image source";

    const DeviceTextureInfo infoA = loadTextureInfo( a );
    const DeviceTextureInfo infoB = loadTextureInfo( b );
    EXPECT_TRUE( haveTheSameImage( infoA, infoB ) );
    EXPECT_EQ( infoA.getMipLevel( 0 ).startPage, 0u );
    EXPECT_EQ( infoA.mipTailPage, 21u );
    EXPECT_FALSE( infoA.isEmpty() );
    EXPECT_FALSE( infoB.isEmpty() );

    // Each record has the descriptor of its id.
    {
        SCOPED_TRACE( "the first id" );
        expectDescriptor( infoA, first );
    }
    {
        SCOPED_TRACE( "the second id" );
        expectDescriptor( infoB, second );
    }
    EXPECT_NE( infoA.sampling, infoB.sampling );

    // The record of the first id is as it was before the second one loaded.
    const DeviceTextureInfo again = readTextureInfo( a );
    EXPECT_EQ( std::memcmp( &again, &infoA, sizeof( again ) ), 0 );

    // The second id took no address: another image gets the pages right after the 22 pages of this one.
    const DeviceTextureInfo next = loadTextureInfo( loader_->createTexture( tilesImage(), TextureDescriptor{} ) );
    EXPECT_EQ( next.getMipLevel( 0 ).startPage, 22u );
    EXPECT_EQ( image->numOpens(), 1u ) << "the loader opens the image one time";
}

// A loader with two ids of an image and a loader with one id, with the same requests: the image is read, copied
// and mapped as for one texture.
TEST_F( VmmSharedImageTest, TheStatisticsShowOneSetOfTilesAndOfMappings )
{
    struct Result
    {
        Statistics stats;
        uint32_t   physicalPages   = 0;
        uint32_t   pageAllocations = 0;
        size_t     imageBytes      = 0;
    };
    const auto run = [&]( uint32_t idCount ) {
        createLoader( defaultOptions() );
        const auto                     image = tilesImage();
        std::vector<DeviceTextureInfo> infos;
        for( uint32_t i = 0; i < idCount; ++i )
            infos.push_back( loadTextureInfo( loader_->createTexture( image, i == 0 ? TextureDescriptor{} : otherDescriptor() ) ) );
        // The same lookups two times: through each id, or two times through the one id. Each tile and the mip tail.
        for( uint32_t i = 0; i < 2; ++i )
            loadWholeTexture( infos[i % idCount] );
        Result result;
        result.stats           = loader_->getStatistics();
        result.physicalPages   = impl_->physicalPageCount();
        result.pageAllocations = impl_->pageAllocationCount();
        result.imageBytes      = getTextureSizeInBytes( image->getInfo() );
        EXPECT_EQ( image->getNumTilesRead(), 21u );
        EXPECT_EQ( image->mipTailReads().size(), 1u );
        EXPECT_EQ( image->numOpens(), 1u );
        return result;
    };
    const Result two = run( 2 );
    const Result one = run( 1 );

    EXPECT_EQ( two.stats.numTextures, 2u );
    EXPECT_EQ( one.stats.numTextures, 1u );
    EXPECT_EQ( two.stats.numImageSources, 1u );
    EXPECT_EQ( one.stats.numImageSources, 1u );

    // One set of tiles.
    EXPECT_EQ( two.stats.numTilesRead, 21u );
    EXPECT_EQ( two.stats.numTilesRead, one.stats.numTilesRead );
    EXPECT_EQ( two.stats.numBytesRead, one.stats.numBytesRead );
    EXPECT_EQ( two.stats.bytesTransferredToDevice, 22 * pageBytes );
    EXPECT_EQ( two.stats.bytesTransferredToDevice, one.stats.bytesTransferredToDevice );
    EXPECT_EQ( two.stats.virtualTextureBytes, two.imageBytes ) << "the bytes of the image, one time";
    EXPECT_EQ( two.stats.virtualTextureBytes, one.stats.virtualTextureBytes );

    // One set of mappings.
    EXPECT_EQ( two.physicalPages, 22u );
    EXPECT_EQ( two.physicalPages, one.physicalPages );
    EXPECT_EQ( two.pageAllocations, one.pageAllocations );
    EXPECT_EQ( two.stats.residentTileBytes, 22 * pageBytes );
    EXPECT_EQ( two.stats.residentTileBytes, one.stats.residentTileBytes );
    EXPECT_EQ( two.stats.peakResidentTileBytes, one.stats.peakResidentTileBytes );
    EXPECT_EQ( two.stats.deviceMemoryUsed, one.stats.deviceMemoryUsed );
    EXPECT_EQ( two.stats.numFailedRequests, 0u );
    EXPECT_EQ( two.stats.numFailedReads, 0u );
    EXPECT_EQ( two.stats.numFailedOpens, 0u );
}

// The loader opens an image one time, also when the records of two of its ids load in one pass on two workers.
// The test holds the first worker inside open(), until the other worker has the other request. That worker waits
// for the open of the first one, and then takes its result.
TEST_F( VmmSharedImageTest, TwoIdsOpenTheirImageOneTime )
{
    Options options    = defaultOptions();
    options.maxThreads = 2;
    createLoaderWithFaults( options );
    ASSERT_NE( impl_, nullptr );
    const auto image = std::make_shared<GatedImage>( GatedImage::Call::Open, 1024, 1024, 11, TestImage::Pattern::Tiles );
    const OpenGateAtExit openAtExit{ image };
    const uint32_t       a = loader_->createTexture( image, TextureDescriptor{} );
    const uint32_t       b = loader_->createTexture( image, otherDescriptor() );

    // The requests that came to a worker.
    const auto requests = std::make_shared<Arrivals>();
    faults_->setBeforeCall( [requests]( HipOperation operation ) {
        if( operation == HipOperation::VmmRequest )
            requests->arrive();
    } );

    Ticket ticket = startPass( { textureInfoResourceId( a ), textureInfoResourceId( b ) } );
    ASSERT_TRUE( image->waitForCalls( 1 ) ) << "no worker came to open()";
    ASSERT_TRUE( requests->waitFor( 2 ) ) << "the second request did not come to a worker";
    EXPECT_EQ( image->numWaitingCalls(), 1u ) << "two workers are inside open() of one image";

    image->openGate();
    EXPECT_TRUE( completes( ticket ) ) << "the ticket of the pass does not complete";
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    faults_->setBeforeCall( nullptr );

    EXPECT_EQ( image->numOpens(), 1u );
    EXPECT_EQ( ticket.numTasksTotal(), 2 );
    EXPECT_TRUE( isResourceResident( textureInfoResourceId( a ) ) );
    EXPECT_TRUE( isResourceResident( textureInfoResourceId( b ) ) );
    const DeviceTextureInfo infoA = readTextureInfo( a );
    const DeviceTextureInfo infoB = readTextureInfo( b );
    EXPECT_TRUE( infoA.isLoaded() );
    EXPECT_TRUE( infoB.isLoaded() );
    EXPECT_FALSE( infoA.isEmpty() );
    EXPECT_TRUE( haveTheSameImage( infoA, infoB ) );
    EXPECT_EQ( infoA.mipTailPage, 21u ) << "the levels of the image got their pages one time";
    EXPECT_EQ( loader_->getStatistics().numFailedRequests, 0u );

    // A later request for a record does not open the image again.
    loadTextureInfo( loader_->createTexture( image, TextureDescriptor{} ) );
    EXPECT_EQ( image->numOpens(), 1u );
}

// A read that fails for a tile or a mip tail that two ids share is one read. It counts 1, and the log has one
// line for each id of the image, one time for each id. What failed is resident and reads as zero, for each id.
TEST_F( VmmSharedImageTest, AReadThatFailsForASharedTileCountsOneTimeAndIsLoggedForEachId )
{
    for( const bool mipTailFirst : { false, true } )
    {
        SCOPED_TRACE( mipTailFirst ? "the first read that fails is that of the mip tail" : "the first read that fails is that of a tile" );
        createLoader( defaultOptions() );
        // The texture 0 is of another image, so the ids of the test are 1 and 2.
        loader_->createTexture( tilesImage(), TextureDescriptor{} );
        const auto              image = std::make_shared<FailingReadImage>( 1024, 1024, 11, TestImage::Pattern::Tiles );
        const uint32_t          a     = loader_->createTexture( image, TextureDescriptor{} );
        const uint32_t          b     = loader_->createTexture( image, otherDescriptor() );
        const DeviceTextureInfo infoA = loadTextureInfo( a );
        const DeviceTextureInfo infoB = loadTextureInfo( b );
        ASSERT_EQ( a, 1u );
        ASSERT_EQ( b, 2u );
        ASSERT_TRUE( haveTheSameImage( infoA, infoB ) );
        image->failReads();

        // The first read that fails. The request names the page through the record of the second id.
        const uint32_t    firstPage = mipTailFirst ? infoB.mipTailPage : tilePageId( infoB, 0, 1, 2 );
        const std::string what      = mipTailFirst ? "a mip tail" : "a tile";
        LoaderLogCapture  log( LogLevel::Warn );
        Ticket            ticket = requestResources( { pageResourceId( firstPage ) } );
        std::string       logged = log.stop();
        EXPECT_EQ( ticket.numTasksTotal(), 1 );
        EXPECT_EQ( image->numFailedReads(), 1u ) << "one read of the image source";
        Statistics stats = loader_->getStatistics();
        EXPECT_EQ( stats.numFailedReads, 1u );
        EXPECT_EQ( stats.numFailedRequests, 0u );
        EXPECT_EQ( countLines( logged, "could not be read and reads as zero" ), 2u ) << logged;
        EXPECT_EQ( countLines( logged, "vmm loader: texture 1: " + what + " could not be read and reads as zero" ), 1u ) << logged;
        EXPECT_EQ( countLines( logged, "vmm loader: texture 2: " + what + " could not be read and reads as zero" ), 1u ) << logged;
        if( !mipTailFirst )
            EXPECT_EQ( countLines( logged, FailingReadImage::textOf( 1, 2 ) ), 2u )
                << "each line has the text of the failure: " << logged;

        // Zero and resident, through the record of each id: it is one page.
        const uint32_t samePage = mipTailFirst ? infoA.mipTailPage : tilePageId( infoA, 0, 1, 2 );
        EXPECT_EQ( samePage, firstPage );
        EXPECT_TRUE( isResident( firstPage ) );
        EXPECT_EQ( pageValue( firstPage ), 0 );
        EXPECT_EQ( requestResources( { pageResourceId( samePage ) } ).numTasksTotal(), 0 ) << "the launch requests the "
                                                                                              "page again";

        // A second read of the image that fails counts, and no id gets a second line: not for a second tile, and
        // not for the other kind of read.
        LoaderLogCapture later( LogLevel::Warn );
        const uint32_t   secondPage = tilePageId( infoA, 1, 0, 1 );
        const uint32_t   thirdPage  = mipTailFirst ? tilePageId( infoA, 0, 3, 3 ) : infoA.mipTailPage;
        EXPECT_EQ( requestResources( { pageResourceId( secondPage ) } ).numTasksTotal(), 1 );
        EXPECT_EQ( requestResources( { pageResourceId( thirdPage ) } ).numTasksTotal(), 1 );
        logged = later.stop();
        stats  = loader_->getStatistics();
        EXPECT_EQ( stats.numFailedReads, 3u );
        EXPECT_EQ( image->numFailedReads(), 3u );
        EXPECT_EQ( countLines( logged, "could not be read and reads as zero" ), 0u ) << logged;
        EXPECT_TRUE( isResident( secondPage ) );
        EXPECT_TRUE( isResident( thirdPage ) );
        EXPECT_EQ( pageValue( secondPage ), 0 );
        EXPECT_EQ( pageValue( thirdPage ), 0 );
        EXPECT_EQ( stats.numFailedRequests, 0u );
    }
}

// An id that is registered after a read of its image failed reads the zeros too. It gets its line when its record
// loads, by a request or by the preload of launchPrepare(), with the text of the first read of the image that
// failed. The read does not count again, and the ids of before get no second line.
TEST_F( VmmSharedImageTest, AnIdThatIsRegisteredAfterAFailedReadGetsItsLineOneTime )
{
    for( const bool preload : { false, true } )
    {
        SCOPED_TRACE( preload ? "the record loads in launchPrepare()" : "the record loads by a request" );
        Options options             = defaultOptions();
        options.vmm.preloadTextures = preload;
        createLoader( options );
        loader_->createTexture( tilesImage(), TextureDescriptor{} );  // Texture 0, of another image.
        // One level, so no mip tail: the preload reads nothing of the image.
        const auto     image = std::make_shared<FailingReadImage>( 1024, 1024, 1, TestImage::Pattern::Tiles );
        const uint32_t a     = loader_->createTexture( image, TextureDescriptor{} );
        const uint32_t b     = loader_->createTexture( image, otherDescriptor() );
        requestResources( { textureInfoResourceId( a ), textureInfoResourceId( b ) } );
        const DeviceTextureInfo info = readTextureInfo( a );
        ASSERT_TRUE( info.isLoaded() );
        ASSERT_TRUE( readTextureInfo( b ).isLoaded() );
        image->failReads();

        // The first read that fails: the tile 2, 1. Two lines, for the ids 1 and 2.
        LoaderLogCapture first( LogLevel::Warn );
        requestResources( { pageResourceId( tilePageId( info, 0, 2, 1 ) ) } );
        std::string logged = first.stop();
        ASSERT_EQ( countLines( logged, "could not be read and reads as zero" ), 2u ) << logged;
        ASSERT_EQ( loader_->getStatistics().numFailedReads, 1u );

        // The third id of the image, after the failure. Its record loads.
        LoaderLogCapture second( LogLevel::Warn );
        const uint32_t   c = loader_->createTexture( image, TextureDescriptor{} );
        ASSERT_EQ( c, 3u );
        if( preload )
        {
            loader_->launchPrepare( stream_, block_ );
            ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        }
        else
            EXPECT_EQ( requestResources( { textureInfoResourceId( c ) } ).numTasksTotal(), 1 );
        logged = second.stop();
        EXPECT_TRUE( isResourceResident( textureInfoResourceId( c ) ) );
        EXPECT_TRUE( haveTheSameImage( readTextureInfo( c ), info ) );
        EXPECT_EQ( countLines( logged, "could not be read and reads as zero" ), 1u ) << logged;
        EXPECT_EQ( countLines( logged, "vmm loader: texture 3: a tile could not be read and reads as zero: "
                                           + FailingReadImage::textOf( 2, 1 ) ),
                   1u )
            << "the line of the new id, with the text of the first failure: " << logged;
        EXPECT_EQ( loader_->getStatistics().numFailedReads, 1u ) << "there was no new read";
        EXPECT_EQ( image->numFailedReads(), 1u );
        EXPECT_TRUE( isResident( tilePageId( readTextureInfo( c ), 0, 2, 1 ) ) ) << "the tile of zeros is resident for "
                                                                                    "the new id";

        // The record of the new id loads one time, so its line comes one time. Another read of the image that
        // fails counts, and no id gets a line.
        LoaderLogCapture third( LogLevel::Warn );
        EXPECT_EQ( requestResources( { textureInfoResourceId( c ) } ).numTasksTotal(), 0 );
        EXPECT_EQ( requestResources( { pageResourceId( tilePageId( info, 0, 0, 3 ) ) } ).numTasksTotal(), 1 );
        logged = third.stop();
        EXPECT_EQ( countLines( logged, "could not be read and reads as zero" ), 0u ) << logged;
        EXPECT_EQ( loader_->getStatistics().numFailedReads, 2u );
        EXPECT_EQ( loader_->getStatistics().numFailedRequests, 0u );
    }
}

// createTexture() takes no lock that a worker holds during a read of an image source. Here a worker is held
// inside the read of a tile, and createTexture() with the same image source returns on another thread. The new
// id is in the list of its image, and its record loads in a later pass, with the pages of the image.
TEST_F( VmmSharedImageTest, CreateTextureReturnsWhileAWorkerReadsTheImage )
{
    createLoader( defaultOptions() );
    const auto image = std::make_shared<GatedImage>( GatedImage::Call::ReadTile, 1024, 1024, 11, TestImage::Pattern::Tiles );
    const OpenGateAtExit    openAtExit{ image };
    const uint32_t          a     = loader_->createTexture( image, TextureDescriptor{} );
    const DeviceTextureInfo infoA = loadTextureInfo( a );
    const uint32_t          page  = tilePageId( infoA, 0, 2, 3 );

    Ticket ticket = startPass( { pageResourceId( page ) } );
    ASSERT_TRUE( image->waitForCalls( 1 ) ) << "no worker came to the read";

    // The call on another thread, with a time limit. It owns what it uses.
    const auto   newId = std::make_shared<std::atomic<uint32_t>>( INVALID_TEXTURE );
    DetachedCall creator( [loader = loader_.get(), image, newId, descriptor = otherDescriptor()] {
        newId->store( loader->createTexture( image, descriptor ) );
    } );
    ASSERT_TRUE( creator.finished() ) << "createTexture() waits for the worker in the read";
    const uint32_t b = newId->load();
    EXPECT_EQ( b, a + 1 );
    EXPECT_EQ( impl_->sharedIdCount( a ), 2u );
    EXPECT_EQ( loader_->getStatistics().numTextures, 2u ) << "getStatistics() returns too";
    EXPECT_EQ( ticket.numTasksRemaining(), 1 ) << "the worker is in the read still";

    image->openGate();
    EXPECT_TRUE( completes( ticket ) ) << "the ticket of the pass does not complete";
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_TRUE( isResident( page ) );

    // The record of the new id loads in a later pass. The tile that the worker read is resident for it.
    const DeviceTextureInfo infoB = loadTextureInfo( b );
    EXPECT_TRUE( haveTheSameImage( infoA, infoB ) );
    {
        SCOPED_TRACE( "the new id" );
        expectDescriptor( infoB, otherDescriptor() );
    }
    EXPECT_EQ( requestResources( { pageResourceId( tilePageId( infoB, 0, 2, 3 ) ) } ).numTasksTotal(), 0 );
    EXPECT_EQ( readPage( page, 4 ), TestImage::tileMarker( 0, 2, 3 ) );
    EXPECT_EQ( image->getNumTilesRead(), 1u );
    EXPECT_EQ( image->numOpens(), 1u );
}

// The same image source is the same object. getHash() has no part: two objects with one hash that is not 0 are
// two images, with two sets of pages. The loader makes no call of getHash().
TEST_F( VmmSharedImageTest, TwoObjectsWithOneHashAreTwoImages )
{
    createLoader( defaultOptions() );
    const auto first  = std::make_shared<HashedImage>( 1024, 1024, 11, TestImage::Pattern::Tiles );
    const auto second = std::make_shared<HashedImage>( 1024, 1024, 11, TestImage::Pattern::Tiles );
    ASSERT_EQ( first->getHash( nullptr ), second->getHash( nullptr ) );
    ASSERT_NE( first->getHash( nullptr ), 0ull );
    // The calls of the test itself.
    const uint32_t hashCallsOfFirst  = first->numHashCalls();
    const uint32_t hashCallsOfSecond = second->numHashCalls();

    const uint32_t a = loader_->createTexture( first, TextureDescriptor{} );
    const uint32_t b = loader_->createTexture( second, TextureDescriptor{} );
    EXPECT_EQ( b, a + 1 );
    EXPECT_EQ( impl_->sharedIdCount( a ), 1u );
    EXPECT_EQ( impl_->sharedIdCount( b ), 1u );
    EXPECT_EQ( loader_->getStatistics().numImageSources, 2u );

    // The pages of the second image come after the 22 pages of the first one.
    const DeviceTextureInfo infoA = loadTextureInfo( a );
    const DeviceTextureInfo infoB = loadTextureInfo( b );
    EXPECT_EQ( infoA.getMipLevel( 0 ).startPage, 0u );
    EXPECT_EQ( infoB.getMipLevel( 0 ).startPage, 22u );
    EXPECT_FALSE( haveTheSameImage( infoA, infoB ) );

    // The same tile through each id: two reads, one of each object, and two pages.
    const uint32_t pageA = tilePageId( infoA, 0, 1, 1 );
    const uint32_t pageB = tilePageId( infoB, 0, 1, 1 );
    EXPECT_EQ( requestResources( { pageResourceId( pageA ) } ).numTasksTotal(), 1 );
    EXPECT_FALSE( isResident( pageB ) );
    EXPECT_EQ( requestResources( { pageResourceId( pageB ) } ).numTasksTotal(), 1 );
    EXPECT_EQ( first->getNumTilesRead(), 1u );
    EXPECT_EQ( second->getNumTilesRead(), 1u );
    EXPECT_EQ( impl_->physicalPageCount(), 2u );
    EXPECT_EQ( first->numOpens(), 1u );
    EXPECT_EQ( second->numOpens(), 1u );

    EXPECT_EQ( first->numHashCalls(), hashCallsOfFirst ) << "the loader called getHash()";
    EXPECT_EQ( second->numHashCalls(), hashCallsOfSecond ) << "the loader called getHash()";
}

// Two threads that register one object at one time get one image record: the lookup of the object and the new
// entry are one step under the lock of the loader. Here 8 threads start together, for several loaders.
TEST_F( VmmSharedImageTest, TwoThreadsThatRegisterOneObjectGetOneImage )
{
    constexpr uint32_t threadCount = 8;
    for( uint32_t round = 0; round < 8; ++round )
    {
        SCOPED_TRACE( testing::Message() << "round " << round );
        createLoader( defaultOptions() );
        const auto image = tilesImage();

        // The start gate of the threads, and the ids that they got. The threads own what they use.
        struct Start
        {
            std::mutex              mutex;
            std::condition_variable changed;
            uint32_t                ready = 0;
            bool                    go    = false;
        };
        const auto                start = std::make_shared<Start>();
        const auto                ids   = std::make_shared<std::array<std::atomic<uint32_t>, threadCount>>();
        std::vector<DetachedCall> calls;
        calls.reserve( threadCount );
        for( uint32_t i = 0; i < threadCount; ++i )
        {
            ( *ids )[i].store( INVALID_TEXTURE );
            calls.emplace_back( [loader = loader_.get(), image, start, ids, i] {
                {
                    std::unique_lock<std::mutex> lock( start->mutex );
                    ++start->ready;
                    start->changed.notify_all();
                    start->changed.wait( lock, [&] { return start->go; } );
                }
                ( *ids )[i].store( loader->createTexture( image, TextureDescriptor{} ) );
            } );
        }
        bool allReady = false;
        {
            std::unique_lock<std::mutex> lock( start->mutex );
            allReady =
                start->changed.wait_for( lock, std::chrono::seconds( 20 ), [&] { return start->ready == threadCount; } );
            start->go = true;
        }
        start->changed.notify_all();
        ASSERT_TRUE( allReady ) << "the threads of the test did not start";
        bool allFinished = true;
        for( DetachedCall& call : calls )
            allFinished = call.finished() && allFinished;
        ASSERT_TRUE( allFinished ) << "a createTexture() did not return";

        // The ids 0 to 7, each one time.
        std::set<uint32_t> got;
        for( uint32_t i = 0; i < threadCount; ++i )
            got.insert( ( *ids )[i].load() );
        std::set<uint32_t> expected;
        for( uint32_t id = 0; id < threadCount; ++id )
            expected.insert( id );
        EXPECT_EQ( got, expected );

        // One image record: one reference of the loader, and each id in its list.
        EXPECT_EQ( image.use_count(), 2 ) << "the test and one image record";
        for( uint32_t id = 0; id < threadCount; ++id )
            EXPECT_EQ( impl_->sharedIdCount( id ), threadCount ) << "id " << id;
        const Statistics stats = loader_->getStatistics();
        EXPECT_EQ( stats.numTextures, threadCount );
        EXPECT_EQ( stats.numImageSources, 1u );

        // The records load: one open, and each record has the pages of the image.
        std::vector<uint32_t> resources;
        for( uint32_t id = 0; id < threadCount; ++id )
            resources.push_back( textureInfoResourceId( id ) );
        EXPECT_EQ( requestResources( resources ).numTasksTotal(), static_cast<int>( threadCount ) );
        const DeviceTextureInfo first = readTextureInfo( 0 );
        EXPECT_TRUE( first.isLoaded() );
        EXPECT_EQ( first.mipTailPage, 21u );
        for( uint32_t id = 1; id < threadCount; ++id )
        {
            EXPECT_TRUE( readTextureInfo( id ).isLoaded() ) << "id " << id;
            EXPECT_TRUE( haveTheSameImage( first, readTextureInfo( id ) ) ) << "id " << id;
        }
        EXPECT_EQ( image->numOpens(), 1u );
    }
}

// A failed open is for good, for the image. An id that is registered after the open failed is empty with no
// second open: its record is loaded and empty from its first request. It counts in numFailedOpens from its
// registration on, and the log has one line for it, with the reason of the failure.
TEST_F( VmmSharedImageTest, AnIdThatIsRegisteredAfterAFailedOpenIsEmptyWithNoSecondOpen )
{
    const std::string lineOfATexture = "the image did not open, and the texture is empty: ";
    for( FailingOpenImage::Failure failure : FailingOpenImage::eachFailure() )
    {
        SCOPED_TRACE( FailingOpenImage::nameOf( failure ) );
        createLoader( defaultOptions() );
        loader_->createTexture( tilesImage(), TextureDescriptor{} );  // Texture 0, of another image.
        const auto     image = std::make_shared<FailingOpenImage>( failure );
        const uint32_t a     = loader_->createTexture( image, TextureDescriptor{} );
        ASSERT_EQ( a, 1u );

        // The first id: its request opens the image, and the open fails.
        LoaderLogCapture first;
        EXPECT_EQ( requestResources( { textureInfoResourceId( a ) } ).numTasksTotal(), 1 );
        std::string logged = first.stop();
        ASSERT_EQ( image->numOpens(), 1u );
        ASSERT_EQ( countLines( logged, lineOfATexture ), 1u ) << logged;
        ASSERT_EQ( countLines( logged, "vmm loader: texture 1: " + lineOfATexture ), 1u ) << logged;
        const std::string reason = textAfter( linesWith( logged, lineOfATexture ).front(), lineOfATexture );
        EXPECT_FALSE( reason.empty() );
        EXPECT_EQ( loader_->getStatistics().numFailedOpens, 1u );

        // The second id, after the failure. It counts from its registration on.
        const uint32_t b = loader_->createTexture( image, otherDescriptor() );
        ASSERT_EQ( b, 2u );
        EXPECT_EQ( impl_->sharedIdCount( b ), 2u );
        Statistics stats = loader_->getStatistics();
        EXPECT_EQ( stats.numFailedOpens, 2u );
        EXPECT_EQ( stats.numTextures, 3u );
        EXPECT_EQ( stats.numImageSources, 2u );
        EXPECT_FALSE( readTextureInfo( b ).isLoaded() );

        // The first launch requests its record: loaded and empty, with no call of the image source. The second
        // launch requests nothing.
        LoaderLogCapture second;
        EXPECT_EQ( requestResources( { textureInfoResourceId( b ) } ).numTasksTotal(), 1 );
        EXPECT_TRUE( isResourceResident( textureInfoResourceId( b ) ) );
        EXPECT_TRUE( isEmptyRecord( readTextureInfo( b ) ) );
        EXPECT_EQ( requestResources( { textureInfoResourceId( a ), textureInfoResourceId( b ) } ).numTasksTotal(), 0 );
        logged = second.stop();
        EXPECT_EQ( countLines( logged, lineOfATexture ), 1u ) << logged;
        ASSERT_EQ( countLines( logged, "vmm loader: texture 2: " + lineOfATexture ), 1u ) << logged;
        EXPECT_EQ( textAfter( linesWith( logged, lineOfATexture ).front(), lineOfATexture ), reason )
            << "the reason of the failure";
        EXPECT_EQ( image->numOpens(), 1u ) << "the loader opened the image again";
        EXPECT_EQ( image->numGetInfos(), 0u ) << "the loader read the info of an image that did not open";

        // unloadTexture() of the new id and unloadAll() change nothing of that.
        LoaderLogCapture third;
        loader_->unloadTexture( b );
        EXPECT_EQ( requestResources( { textureInfoResourceId( a ), textureInfoResourceId( b ) } ).numTasksTotal(), 0 );
        loader_->unloadAll();
        EXPECT_EQ( requestResources( { textureInfoResourceId( a ), textureInfoResourceId( b ) } ).numTasksTotal(), 0 );
        logged = third.stop();
        EXPECT_EQ( countLines( logged, lineOfATexture ), 0u ) << logged;
        EXPECT_TRUE( isEmptyRecord( readTextureInfo( a ) ) );
        EXPECT_TRUE( isEmptyRecord( readTextureInfo( b ) ) );
        EXPECT_EQ( image->numOpens(), 1u );
        EXPECT_EQ( image->numGetInfos(), 0u );
        stats = loader_->getStatistics();
        EXPECT_EQ( stats.numFailedOpens, 2u );
        EXPECT_EQ( stats.numFailedRequests, 0u );
        EXPECT_EQ( stats.numUnloadedPages, 0u );
        EXPECT_EQ( stats.residentTileBytes, 0u );
    }
}

// Metadata that is not valid is an image that does not open, for each id of the image. Here the records of two
// ids load in one pass on two workers: one open, and both are empty. An id that comes later is empty with no
// open. The image got no page.
TEST_F( VmmSharedImageTest, TheIdsOfAnImageWhoseInfoIsNotValidAreEmptyForGood )
{
    const std::vector<std::pair<const char*, std::function<void( TextureInfo& )>>> changes{
        { "isValid is not set", []( TextureInfo& info ) { info.isValid = false; } },
        { "the width is 0", []( TextureInfo& info ) { info.width = 0; } },
        { "the height is 0", []( TextureInfo& info ) { info.height = 0; } },
        { "no mip level", []( TextureInfo& info ) { info.numMipLevels = 0; } },
        { "no channel", []( TextureInfo& info ) { info.numChannels = 0; } },
        { "5 channels", []( TextureInfo& info ) { info.numChannels = 5; } },
        { "a format that the loader does not serve",
          []( TextureInfo& info ) { info.format = static_cast<hipArray_Format>( 0xFF ); } },
    };
    for( const auto& [name, change] : changes )
    {
        SCOPED_TRACE( name );
        Options options    = defaultOptions();
        options.maxThreads = 2;
        createLoader( options );
        const auto image = tilesImage();
        change( image->mutableInfo() );
        const uint32_t a = loader_->createTexture( image, TextureDescriptor{} );
        const uint32_t b = loader_->createTexture( image, otherDescriptor() );

        // Both records in one pass.
        LoaderLogCapture log;
        Ticket           ticket = requestResources( { textureInfoResourceId( a ), textureInfoResourceId( b ) } );
        std::string      logged = log.stop();
        EXPECT_EQ( ticket.numTasksTotal(), 2 );
        EXPECT_TRUE( isEmptyRecord( readTextureInfo( a ) ) );
        EXPECT_TRUE( isEmptyRecord( readTextureInfo( b ) ) );
        EXPECT_TRUE( isResourceResident( textureInfoResourceId( a ) ) );
        EXPECT_TRUE( isResourceResident( textureInfoResourceId( b ) ) );
        EXPECT_EQ( image->numOpens(), 1u );
        EXPECT_EQ( countLines( logged, "the image did not open, and the texture is empty" ), 2u ) << logged;
        EXPECT_EQ( countLines( logged, "vmm loader: texture " + std::to_string( a ) + ": the image did not open" ), 1u ) << logged;
        EXPECT_EQ( countLines( logged, "vmm loader: texture " + std::to_string( b ) + ": the image did not open" ), 1u ) << logged;
        Statistics stats = loader_->getStatistics();
        EXPECT_EQ( stats.numFailedOpens, 2u );
        EXPECT_EQ( stats.numImageSources, 1u );
        EXPECT_EQ( stats.numFailedRequests, 0u );
        EXPECT_EQ( stats.virtualTextureBytes, 0u );

        // A third id: empty, with no open.
        const uint32_t c = loader_->createTexture( image, TextureDescriptor{} );
        EXPECT_EQ( requestResources( { textureInfoResourceId( c ) } ).numTasksTotal(), 1 );
        EXPECT_TRUE( isEmptyRecord( readTextureInfo( c ) ) );
        EXPECT_EQ( image->numOpens(), 1u );
        EXPECT_EQ( loader_->getStatistics().numFailedOpens, 3u );

        // After unloadAll() no launch requests an id of the image.
        loader_->unloadAll();
        EXPECT_EQ(
            requestResources( { textureInfoResourceId( a ), textureInfoResourceId( b ), textureInfoResourceId( c ) } ).numTasksTotal(), 0 );
        EXPECT_EQ( image->numOpens(), 1u );
        EXPECT_EQ( loader_->getStatistics().numUnloadedPages, 0u );

        // The image got no page: an image that is valid starts at the page 0.
        const DeviceTextureInfo valid = loadTextureInfo( loader_->createTexture( tilesImage(), TextureDescriptor{} ) );
        EXPECT_FALSE( valid.isEmpty() );
        EXPECT_EQ( valid.getMipLevel( 0 ).startPage, 0u );
    }
}

// --- UDIM grids ---

// A cell of a UDIM grid is an id as each other id. Two cells with one image source have two records with the
// pages of one image. The fields of the grid and the descriptor are of each cell. A tile that both cells read is
// one page with one read.
TEST_F( VmmSharedImageTest, TheCellsOfAGridWithOneSourceShareItsPages )
{
    createLoader( defaultOptions() );
    loader_->createTexture( tilesImage(), TextureDescriptor{} );  // Texture 0, so the grid does not start at 0.
    const auto image = tilesImage();
    const auto other = tilesImage();

    // A grid of 2 x 2: the image, another image, an empty cell, and the image again with another descriptor.
    std::vector<TextureDescriptor> descriptors( 4 );
    descriptors[3]       = otherDescriptor();
    const uint32_t entry = impl_->createUdimTexture( { image, other, nullptr, image }, descriptors, 2, 2 );
    ASSERT_EQ( entry, 1u );
    const uint32_t firstCell = entry, otherCell = entry + 1, emptyCell = entry + 2, lastCell = entry + 3;
    EXPECT_EQ( impl_->sharedIdCount( firstCell ), 2u );
    EXPECT_EQ( impl_->sharedIdCount( lastCell ), 2u );
    EXPECT_EQ( impl_->sharedIdCount( otherCell ), 1u );
    EXPECT_EQ( impl_->sharedIdCount( emptyCell ), 0u );
    EXPECT_EQ( image.use_count(), 2 ) << "the loader holds one reference to the image source of the two cells";
    Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numTextures, 4u );
    EXPECT_EQ( stats.numImageSources, 3u );

    requestResources( { textureInfoResourceId( firstCell ), textureInfoResourceId( otherCell ),
                        textureInfoResourceId( emptyCell ), textureInfoResourceId( lastCell ) } );
    const DeviceTextureInfo first = readTextureInfo( firstCell );
    const DeviceTextureInfo last  = readTextureInfo( lastCell );
    EXPECT_TRUE( haveTheSameImage( first, last ) );
    EXPECT_FALSE( haveTheSameImage( first, readTextureInfo( otherCell ) ) );
    EXPECT_TRUE( readTextureInfo( emptyCell ).isEmpty() );
    for( uint32_t id = firstCell; id <= lastCell; ++id )
    {
        const DeviceTextureInfo info = readTextureInfo( id );
        EXPECT_TRUE( info.isLoaded() ) << "cell " << id;
        EXPECT_TRUE( info.isUdim() ) << "cell " << id;
        EXPECT_EQ( info.udimStartTexture, entry ) << "cell " << id;
        EXPECT_EQ( info.udim(), 2u ) << "cell " << id;
        EXPECT_EQ( info.vdim(), 2u ) << "cell " << id;
        EXPECT_EQ( info.udimChannels(), 1u ) << "cell " << id;
    }
    {
        SCOPED_TRACE( "the first cell" );
        expectDescriptor( first, TextureDescriptor{} );
    }
    {
        SCOPED_TRACE( "the last cell" );
        expectDescriptor( last, otherDescriptor() );
    }
    EXPECT_EQ( image->numOpens(), 1u );

    // A tile through the record of each cell: one page, one request and one read.
    const uint32_t page = tilePageId( first, 0, 2, 1 );
    EXPECT_EQ( tilePageId( last, 0, 2, 1 ), page );
    EXPECT_EQ( requestResources( { pageResourceId( page ), pageResourceId( tilePageId( last, 0, 2, 1 ) ) } ).numTasksTotal(), 1 );
    EXPECT_EQ( requestResources( { pageResourceId( tilePageId( last, 0, 2, 1 ) ) } ).numTasksTotal(), 0 );
    EXPECT_EQ( readPage( page, 4 ), TestImage::tileMarker( 0, 2, 1 ) );
    EXPECT_EQ( image->getNumTilesRead(), 1u );
    EXPECT_EQ( impl_->physicalPageCount(), 1u );

    // The grid has two images with pages, 44 pages. The texture 0 gets its pages right after them.
    EXPECT_EQ( loadTextureInfo( 0 ).getMipLevel( 0 ).startPage, 44u );
}

// An image source that is in a grid and outside it has one image. The texture outside has no field of a grid, and
// the cell has them. An unload of the cell id frees the pages of the image, for the texture outside too. The
// pages of the other cell stay. The order of the two registrations has no effect.
TEST_F( VmmSharedImageTest, ASourceInAGridAndOutsideItSharesItsPages )
{
    for( const bool gridFirst : { false, true } )
    {
        SCOPED_TRACE( gridFirst ? "the grid is registered first" : "the texture outside the grid is registered first" );
        createLoader( defaultOptions() );
        const auto image = tilesImage();
        const auto other = tilesImage();
        // A grid of 2 x 1: another image, and the image.
        const auto createGrid = [&] {
            return impl_->createUdimTexture( { other, image }, std::vector<TextureDescriptor>( 2 ), 2, 1 );
        };
        uint32_t entry = 0, plain = 0;
        if( gridFirst )
        {
            entry = createGrid();
            plain = loader_->createTexture( image, otherDescriptor() );
        }
        else
        {
            plain = loader_->createTexture( image, otherDescriptor() );
            entry = createGrid();
        }
        const uint32_t cell = entry + 1;
        EXPECT_EQ( impl_->sharedIdCount( plain ), 2u );
        EXPECT_EQ( impl_->sharedIdCount( cell ), 2u );
        EXPECT_EQ( impl_->sharedIdCount( entry ), 1u );
        EXPECT_EQ( loader_->getStatistics().numImageSources, 2u );

        const DeviceTextureInfo plainInfo = loadTextureInfo( plain );
        const DeviceTextureInfo cellInfo  = loadTextureInfo( cell );
        const DeviceTextureInfo otherInfo = loadTextureInfo( entry );
        EXPECT_TRUE( haveTheSameImage( plainInfo, cellInfo ) );
        EXPECT_FALSE( haveTheSameImage( plainInfo, otherInfo ) );
        // The fields of the grid are of the id.
        EXPECT_FALSE( plainInfo.isUdim() );
        EXPECT_EQ( plainInfo.udimStartTexture, INVALID_TEXTURE );
        EXPECT_EQ( plainInfo.udimGrid, 0u );
        EXPECT_EQ( plainInfo.udimChannels(), 0u );
        EXPECT_TRUE( cellInfo.isUdim() );
        EXPECT_EQ( cellInfo.udimStartTexture, entry );
        EXPECT_EQ( cellInfo.udim(), 2u );
        EXPECT_EQ( cellInfo.vdim(), 1u );
        {
            SCOPED_TRACE( "the texture outside the grid" );
            expectDescriptor( plainInfo, otherDescriptor() );
        }
        {
            SCOPED_TRACE( "the cell" );
            expectDescriptor( cellInfo, TextureDescriptor{} );
        }

        // The pages of both images, loaded through the texture outside and through the other cell.
        loadWholeTexture( plainInfo );
        loadWholeTexture( otherInfo );
        const std::vector<uint32_t> pages      = pagesOf( plainInfo );
        const std::vector<uint32_t> otherPages = pagesOf( otherInfo );
        ASSERT_EQ( pages, pagesOf( cellInfo ) );
        ASSERT_EQ( residentCount( pages ), 22u );
        ASSERT_EQ( residentCount( otherPages ), 22u );
        ASSERT_EQ( image->getNumTilesRead(), 21u );

        // The unload of the cell id.
        loader_->unloadTexture( cell );
        loader_->launchPrepare( stream_, block_ );
        ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        EXPECT_EQ( residentCount( pages ), 0u ) << "the pages of the image go for the texture outside the grid too";
        EXPECT_EQ( residentCount( otherPages ), 22u ) << "the pages of the other cell stay";
        EXPECT_EQ( impl_->physicalPageCount(), 22u );
        EXPECT_EQ( loader_->getStatistics().numUnloadedPages, 22u );
        EXPECT_TRUE( readTextureInfo( plain ).isLoaded() );
        EXPECT_TRUE( readTextureInfo( cell ).isLoaded() );
        EXPECT_TRUE( readTextureInfo( cell ).isUdim() );

        // The texture outside the grid requests the pages again.
        EXPECT_EQ( requestResources( resourceIds( pages ) ).numTasksTotal(), 22 );
        EXPECT_EQ( residentCount( pagesOf( cellInfo ) ), 22u );
        EXPECT_EQ( image->getNumTilesRead(), 42u );
        EXPECT_EQ( other->getNumTilesRead(), 21u );
        EXPECT_EQ( image->numOpens(), 1u );
    }
}

}  // namespace hip_demand::vmm::test
