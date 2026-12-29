// SPDX-License-Identifier: MIT
// Tests for the lifecycle calls of the VMM loader: unloadTexture() and unloadAll(), which give the memory of the
// tiles of a texture back at the next launchPrepare(), and abort(), which stops the loader without a HIP call.

#include "TicketTestUtils.h"
#include "VmmLoaderTestUtils.h"
#include <DemandLoading/Internal/HipCalls.h>
#include <chrono>
#include <condition_variable>
#include <future>
#include <thread>

namespace hip_demand::vmm::test {

using hip_demand::test::DetachedCall;
using hip_demand::test::HoldPoint;
using hip_demand::test::RecordDetector;
using hip_demand::test::StreamBlocker;

namespace {

constexpr size_t pageBytes = PageSystem::PAGE_BYTES;

// An image whose readTile() waits at a gate until the test opens it.
class BlockingImage : public TestImage
{
  public:
    using TestImage::TestImage;

    bool readTile( char* dest, unsigned int mipLevel, const Tile& tile, hipStream_t stream ) override
    {
        {
            std::unique_lock<std::mutex> lock( gateMutex_ );
            ++waiting_;
            gateChanged_.notify_all();
            gateChanged_.wait( lock, [this] { return open_; } );
            --waiting_;
        }
        return TestImage::readTile( dest, mipLevel, tile, stream );
    }

    void open()
    {
        {
            std::lock_guard<std::mutex> lock( gateMutex_ );
            open_ = true;
        }
        gateChanged_.notify_all();
    }

    // Waits until the given number of reads wait at the gate. False after the timeout.
    bool waitForReaders( uint32_t count, std::chrono::seconds timeout = std::chrono::seconds( 30 ) )
    {
        std::unique_lock<std::mutex> lock( gateMutex_ );
        return gateChanged_.wait_for( lock, timeout, [&] { return waiting_ >= count; } );
    }

  private:
    std::mutex              gateMutex_;
    std::condition_variable gateChanged_;
    uint32_t                waiting_ = 0;
    bool                    open_    = false;
};

// Opens the gate when a test ends, also when an assertion ends it early, so that the workers can be joined.
struct OpenAtExit
{
    std::shared_ptr<BlockingImage> image;
    ~OpenAtExit() { image->open(); }
};

class VmmLifecycleTest : public VmmLoaderTest
{
  protected:
    // 1024x1024 with 11 levels and one channel: levels 0 to 2 are tiled, with 16, 4 and 1 tiles, and levels 3 to 10
    // are the mip tail. 22 pages.
    static std::shared_ptr<TestImage> tilesImage()
    {
        return std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Tiles );
    }

    // What a renderer does before a launch.
    void prepareLaunch()
    {
        loader_->launchPrepare( stream_, block_ );
        ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    }

    // The pages of the levels that the texture has pages for, and its mip tail.
    std::vector<uint32_t> texturePages( const DeviceTextureInfo& info ) const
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
        return static_cast<uint32_t>( std::count_if( pageIds.begin(), pageIds.end(), [&]( uint32_t pageId ) { return isResident( pageId ); } ) );
    }

    // Creates a texture of the image and loads its metadata and every page of it.
    DeviceTextureInfo loadTexture( std::shared_ptr<ImageSource> image )
    {
        const uint32_t          texture = loader_->createTexture( std::move( image ), TextureDescriptor{} );
        const DeviceTextureInfo info    = loadTextureInfo( texture );
        loadWholeTexture( info );
        return info;
    }

    bool isTextureLoaded( uint32_t textureId )
    {
        return isResourceResident( textureInfoResourceId( textureId ) ) && readTextureInfo( textureId ).isLoaded();
    }

    // Polls until the condition holds. False after the timeout.
    template <class Condition>
    static bool waitUntil( Condition condition, std::chrono::seconds timeout = std::chrono::seconds( 30 ) )
    {
        const auto end = std::chrono::steady_clock::now() + timeout;
        while( !condition() )
        {
            if( std::chrono::steady_clock::now() > end )
                return false;
            std::this_thread::sleep_for( std::chrono::milliseconds( 2 ) );
        }
        return true;
    }

    // Gives the workers that left a read the time to do what they would do next.
    static void letWorkersRun() { std::this_thread::sleep_for( std::chrono::milliseconds( 200 ) ); }
};

}  // namespace

TEST_F( VmmLifecycleTest, AnUnloadWaitsForTheNextLaunchPrepare )
{
    createLoader( defaultOptions() );
    const DeviceTextureInfo     info  = loadTexture( tilesImage() );
    const std::vector<uint32_t> pages = texturePages( info );
    ASSERT_EQ( pages.size(), 22u );
    ASSERT_EQ( residentCount( pages ), 22u );
    EXPECT_EQ( impl_->pendingUnloadCount(), 0u );

    loader_->unloadTexture( 0 );
    EXPECT_EQ( impl_->pendingUnloadCount(), 1u );
    EXPECT_EQ( residentCount( pages ), 22u ) << "the call changes nothing on the device";
    EXPECT_EQ( impl_->physicalPageCount(), 22u );
    EXPECT_EQ( loader_->getStatistics().residentTileBytes, 22 * pageBytes );

    prepareLaunch();
    EXPECT_EQ( impl_->pendingUnloadCount(), 0u );
    EXPECT_EQ( residentCount( pages ), 0u ) << "no tile and no mip tail of the texture is resident";
    EXPECT_TRUE( isTextureLoaded( 0 ) ) << "the record stays";
    EXPECT_EQ( impl_->physicalPageCount(), 0u );
    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.residentTileBytes, 0u );
    EXPECT_EQ( stats.peakResidentTileBytes, 22 * pageBytes );
    EXPECT_EQ( stats.numUnloadedPages, 22u );
    EXPECT_EQ( stats.numEvictions, 0u );
    EXPECT_EQ( stats.numTextures, 1u );

    // The next launchPrepare() has nothing left to do.
    prepareLaunch();
    EXPECT_EQ( loader_->getStatistics().numUnloadedPages, 22u );
}

TEST_F( VmmLifecycleTest, UnloadedTilesLoadAgainWhenTheyAreRequested )
{
    createLoader( defaultOptions() );
    const auto                  image = tilesImage();
    const DeviceTextureInfo     info  = loadTexture( image );
    const std::vector<uint32_t> pages = texturePages( info );
    ASSERT_EQ( image->getNumTilesRead(), 21u );
    ASSERT_EQ( image->mipTailReads().size(), 1u );

    loader_->unloadTexture( 0 );
    prepareLaunch();
    ASSERT_EQ( residentCount( pages ), 0u );

    // The record is resident, so a launch asks for the pages at once. Every page is a request.
    std::vector<uint32_t> resources = resourceIds( pages );
    resources.push_back( textureInfoResourceId( 0 ) );
    EXPECT_EQ( requestResources( resources ).numTasksTotal(), 22 );
    EXPECT_EQ( residentCount( pages ), 22u );
    EXPECT_EQ( image->getNumTilesRead(), 42u );
    EXPECT_EQ( image->mipTailReads().size(), 2u );
    for( uint32_t level = 0; level < 3; ++level )
    {
        const DeviceMipLevel mip = info.getMipLevel( level );
        for( uint32_t y = 0; y < mip.tilesY; ++y )
            for( uint32_t x = 0; x < mip.tilesX; ++x )
                EXPECT_EQ( readPage( tilePageId( info, level, x, y ), 4 ), TestImage::tileMarker( level, x, y ) )
                    << "level " << level << " tile " << x << ", " << y;
    }
    // The mip tail starts with its finest level, which holds its number.
    EXPECT_EQ( pageValue( info.mipTailPage, 128 * 128 ), 3 );
    EXPECT_EQ( impl_->physicalPageCount(), 22u );

    // A second unload works like the first.
    loader_->unloadTexture( 0 );
    prepareLaunch();
    EXPECT_EQ( residentCount( pages ), 0u );
    EXPECT_EQ( loader_->getStatistics().numUnloadedPages, 44u );
}

TEST_F( VmmLifecycleTest, TheTilesOfOtherTexturesStay )
{
    createLoader( defaultOptions() );
    const DeviceTextureInfo     first       = loadTexture( std::make_shared<TestImage>( 1024, 1024, 11, true, 0xAA ) );
    const DeviceTextureInfo     second      = loadTexture( std::make_shared<TestImage>( 1024, 1024, 11, true, 0xBB ) );
    const std::vector<uint32_t> firstPages  = texturePages( first );
    const std::vector<uint32_t> secondPages = texturePages( second );
    ASSERT_EQ( impl_->physicalPageCount(), 44u );

    loader_->unloadTexture( 0 );
    // The same texture twice is one unload.
    loader_->unloadTexture( 0 );
    prepareLaunch();
    EXPECT_EQ( residentCount( firstPages ), 0u );
    EXPECT_EQ( residentCount( secondPages ), 22u );
    for( uint32_t pageId : secondPages )
    {
        if( pageId != second.mipTailPage )
            EXPECT_EQ( pageValue( pageId ), 0xBB ) << "page " << pageId;
    }
    EXPECT_EQ( pageValue( second.mipTailPage, second.mipTailLevelOffset( second.mipCount() ) ), 0xBB );
    EXPECT_TRUE( isTextureLoaded( 0 ) );
    EXPECT_TRUE( isTextureLoaded( 1 ) );
    EXPECT_EQ( impl_->physicalPageCount(), 22u );
    EXPECT_EQ( loader_->getStatistics().numUnloadedPages, 22u );

    // Resident tiles are not requested again, and the unloaded ones are.
    EXPECT_EQ( requestResources( resourceIds( secondPages ) ).numTasksTotal(), 0 );
    EXPECT_EQ( requestResources( { pageResourceId( tilePageId( first, 0, 2, 1 ) ) } ).numTasksTotal(), 1 );
    EXPECT_EQ( pageValue( tilePageId( first, 0, 2, 1 ) ), 0xAA );
}

TEST_F( VmmLifecycleTest, UnloadAllUnloadsEveryTexture )
{
    createLoader( defaultOptions() );
    std::vector<uint32_t> pages;
    for( uint32_t i = 0; i < 3; ++i )
    {
        const std::vector<uint32_t> texture = texturePages( loadTexture( tilesImage() ) );
        pages.insert( pages.end(), texture.begin(), texture.end() );
    }
    ASSERT_EQ( residentCount( pages ), 66u );

    loader_->unloadAll();
    // A texture that is created after the call is not part of it.
    const DeviceTextureInfo     later      = loadTextureInfo( loader_->createTexture( tilesImage(), TextureDescriptor{} ) );
    const std::vector<uint32_t> laterPages = texturePages( later );
    loadWholeTexture( later );

    EXPECT_EQ( residentCount( pages ), 0u );
    EXPECT_EQ( residentCount( laterPages ), 22u );
    for( uint32_t textureId = 0; textureId < 4; ++textureId )
        EXPECT_TRUE( isTextureLoaded( textureId ) ) << "texture " << textureId;
    EXPECT_EQ( impl_->physicalPageCount(), 22u );
    EXPECT_EQ( loader_->getStatistics().numUnloadedPages, 66u );

    loader_->unloadAll();
    prepareLaunch();
    EXPECT_EQ( residentCount( laterPages ), 0u );
    EXPECT_EQ( impl_->physicalPageCount(), 0u );
    EXPECT_EQ( loader_->getStatistics().residentTileBytes, 0u );
}

TEST_F( VmmLifecycleTest, ATextureWithoutMetadataHasNothingToUnload )
{
    createLoader( defaultOptions() );
    const auto              image  = tilesImage();
    const uint32_t          texture = loader_->createTexture( image, TextureDescriptor{} );
    const DeviceTextureInfo other  = loadTexture( tilesImage() );

    loader_->unloadTexture( texture );
    prepareLaunch();
    EXPECT_FALSE( image->isOpen() );
    EXPECT_FALSE( isTextureLoaded( texture ) );
    EXPECT_EQ( residentCount( texturePages( other ) ), 22u );
    EXPECT_EQ( loader_->getStatistics().numUnloadedPages, 0u );

    // The texture loads as usual afterwards.
    const DeviceTextureInfo info = loadTextureInfo( texture );
    EXPECT_EQ( requestResources( { pageResourceId( tilePageId( info, 0, 0, 0 ) ) } ).numTasksTotal(), 1 );
    EXPECT_EQ( readPage( tilePageId( info, 0, 0, 0 ), 4 ), TestImage::tileMarker( 0, 0, 0 ) );
}

TEST_F( VmmLifecycleTest, AnUnloadWaitsWhileAPassIsInWork )
{
    createLoader( defaultOptions() );
    const DeviceTextureInfo     loaded  = loadTexture( tilesImage() );
    const std::vector<uint32_t> pages   = texturePages( loaded );
    const auto                  blocked = std::make_shared<BlockingImage>( 1024, 1024, 1, TestImage::Pattern::Tiles );
    const OpenAtExit            openAtExit{ blocked };
    const DeviceTextureInfo     info    = loadTextureInfo( loader_->createTexture( blocked, TextureDescriptor{} ) );

    // A worker of the pass waits in a read. Its tile gets a page when the read returns.
    Ticket ticket = startPass( { pageResourceId( tilePageId( info, 0, 0, 0 ) ) } );
    ASSERT_TRUE( blocked->waitForReaders( 1 ) );

    loader_->unloadAll();
    loader_->launchPrepare( stream_, block_ );
    EXPECT_EQ( impl_->pendingUnloadCount(), 2u ) << "nothing is unmapped under a pass";
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_EQ( residentCount( pages ), 22u );
    EXPECT_EQ( impl_->physicalPageCount(), 22u );

    blocked->open();
    ticket.wait();
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_TRUE( isResident( tilePageId( info, 0, 0, 0 ) ) );

    // With the ticket complete, the next launchPrepare() unloads, also the tile that the pass loaded.
    prepareLaunch();
    EXPECT_EQ( impl_->pendingUnloadCount(), 0u );
    EXPECT_EQ( residentCount( pages ), 0u );
    EXPECT_FALSE( isResident( tilePageId( info, 0, 0, 0 ) ) );
    EXPECT_EQ( impl_->physicalPageCount(), 0u );
    EXPECT_EQ( loader_->getStatistics().numUnloadedPages, 23u );
}

TEST_F( VmmLifecycleTest, AnUnloadMakesRoomInTheBudgetWhileVictimsWait )
{
    // The victim of an eviction waits in two states: picked, and cleared on the device but still mapped.
    for( const bool victimCleared : { false, true } )
    {
        SCOPED_TRACE( victimCleared ? "the victim is cleared on the device" : "the victim is picked" );
        Options options             = defaultOptions();
        options.maxTextureBytes     = pagesToBytes( 16 );
        options.enableEviction      = true;
        options.vmm.maxEvictedPages = 64;
        createLoader( options );

        const DeviceTextureInfo     large      = loadTexture( std::make_shared<TestImage>( 1024, 1024, 1, true, 0xAA ) );
        const std::vector<uint32_t> largePages = texturePages( large );
        ASSERT_EQ( largePages.size(), 16u );
        const DeviceTextureInfo small =
            loadTextureInfo( loader_->createTexture( std::make_shared<TestImage>( 256, 256, 1, true, 0xBB ), TextureDescriptor{} ) );
        const uint32_t smallPage = tilePageId( small, 0, 0, 0 );

        // The budget is full: the pass picks a victim among the 16 tiles and puts the request off.
        requestResources( { pageResourceId( smallPage ) } );
        ASSERT_FALSE( isResident( smallPage ) );
        ASSERT_EQ( loader_->getStatistics().numDeniedRequests, 1u );
        if( victimCleared )
        {
            prepareLaunch();
            ASSERT_EQ( residentCount( largePages ), 15u );
        }

        loader_->unloadTexture( 0 );
        requestResources( { pageResourceId( smallPage ) } );
        EXPECT_TRUE( isResident( smallPage ) );
        EXPECT_EQ( pageValue( smallPage ), 0xBB );
        EXPECT_EQ( residentCount( largePages ), 0u );
        Statistics stats = loader_->getStatistics();
        EXPECT_EQ( stats.numUnloadedPages, 16u );
        EXPECT_EQ( stats.numEvictions, 0u ) << "the victim was unloaded before it was evicted";
        EXPECT_EQ( stats.residentTileBytes, pageBytes );
        EXPECT_EQ( impl_->physicalPageCount(), 1u );

        // 15 tiles fit beside the small texture again, with no request put off and nothing evicted.
        const std::vector<uint32_t> fifteen( largePages.begin(), largePages.begin() + 15 );
        EXPECT_EQ( requestResources( resourceIds( fifteen ) ).numTasksTotal(), 15 );
        EXPECT_EQ( residentCount( fifteen ), 15u );
        EXPECT_TRUE( isResident( smallPage ) );
        for( uint32_t pageId : fifteen )
            EXPECT_EQ( pageValue( pageId ), 0xAA ) << "page " << pageId;
        stats = loader_->getStatistics();
        EXPECT_EQ( stats.numDeniedRequests, 1u );
        EXPECT_EQ( stats.numEvictions, 0u );
        EXPECT_EQ( stats.residentTileBytes, 16 * pageBytes );

        // The budget is full again and eviction works as before.
        requestUntilResident( { pageResourceId( largePages[15] ) } );
        EXPECT_TRUE( isResident( largePages[15] ) );
        EXPECT_EQ( loader_->getStatistics().numEvictions, 1u );
        EXPECT_EQ( loader_->getStatistics().residentTileBytes, 16 * pageBytes );
    }
}

TEST_F( VmmLifecycleTest, UnloadAllFreesTheRunsOfPages )
{
    // Without a budget, pages of one pass that are neighbours share one allocation, also across two textures.
    Options options         = defaultOptions();
    options.maxTextureBytes = 0;
    options.maxThreads      = 8;
    createLoader( options );
    const uint32_t          firstTexture  = loader_->createTexture( std::make_shared<TestImage>( 1024, 1024, 11, true, 0xAA ), TextureDescriptor{} );
    const uint32_t          secondTexture = loader_->createTexture( std::make_shared<TestImage>( 1024, 1024, 11, true, 0xBB ), TextureDescriptor{} );
    const DeviceTextureInfo first         = loadTextureInfo( firstTexture );
    const DeviceTextureInfo second        = loadTextureInfo( secondTexture );
    const uint32_t          firstLast     = tilePageId( first, 2, 0, 0 );
    const uint32_t          secondFirst   = tilePageId( second, 0, 0, 0 );
    ASSERT_EQ( first.mipTailPage + 1, secondFirst );
    ASSERT_EQ( firstLast + 1, first.mipTailPage );

    // Four neighbours in one pass, two of each texture: one run.
    requestResources( { pageResourceId( firstLast ), pageResourceId( first.mipTailPage ), pageResourceId( secondFirst ),
                        pageResourceId( secondFirst + 1 ) } );
    ASSERT_EQ( impl_->pageAllocationCount(), 1u );
    ASSERT_EQ( impl_->physicalPageCount(), 4u );

    // The run keeps its memory for the pages of the other texture.
    loader_->unloadTexture( firstTexture );
    prepareLaunch();
    EXPECT_FALSE( isResident( firstLast ) );
    EXPECT_FALSE( isResident( first.mipTailPage ) );
    EXPECT_TRUE( isResident( secondFirst ) );
    EXPECT_EQ( pageValue( secondFirst ), 0xBB );
    EXPECT_EQ( pageValue( secondFirst + 1 ), 0xBB );
    EXPECT_EQ( impl_->pageAllocationCount(), 1u );
    EXPECT_EQ( impl_->physicalPageCount(), 4u );
    EXPECT_EQ( loader_->getStatistics().numUnloadedPages, 2u );

    // An unloaded page of the run gets its place in it back.
    requestResources( { pageResourceId( firstLast ) } );
    EXPECT_EQ( pageValue( firstLast ), 0xAA );
    EXPECT_EQ( impl_->pageAllocationCount(), 1u );

    loadWholeTexture( first );
    loadWholeTexture( second );
    ASSERT_EQ( impl_->physicalPageCount(), 44u );
    loader_->unloadAll();
    prepareLaunch();
    EXPECT_EQ( impl_->pageAllocationCount(), 0u );
    EXPECT_EQ( impl_->physicalPageCount(), 0u );
    EXPECT_EQ( loader_->getStatistics().residentTileBytes, 0u );
}

TEST_F( VmmLifecycleTest, ASharedWhitePageOutlivesTheUnloadOfItsTiles )
{
    createLoader( true );
    const DeviceTextureInfo     large      = loadTexture( std::make_shared<TestImage>( 1024, 1024, 1, true, 255 ) );
    const std::vector<uint32_t> largePages = texturePages( large );
    // 512x512: four tiles. A texture of one page is a mip tail, which takes no shared page.
    const DeviceTextureInfo     small      = loadTexture( std::make_shared<TestImage>( 512, 512, 1, true, 255 ) );
    const std::vector<uint32_t> smallPages = texturePages( small );
    ASSERT_EQ( smallPages.size(), 4u );
    ASSERT_EQ( impl_->physicalPageCount(), 1u );
    ASSERT_EQ( impl_->whiteBlackTileCount(), 1u );

    // The first texture started the shared page. The tiles of the second one keep it.
    loader_->unloadTexture( 0 );
    prepareLaunch();
    EXPECT_EQ( residentCount( largePages ), 0u );
    EXPECT_EQ( residentCount( smallPages ), 4u );
    for( uint32_t pageId : smallPages )
        EXPECT_EQ( pageValue( pageId ), 255 ) << "page " << pageId;
    EXPECT_EQ( impl_->physicalPageCount(), 1u );
    EXPECT_EQ( impl_->whiteBlackTileCount(), 1u );
    EXPECT_EQ( loader_->getStatistics().numUnloadedPages, 16u );

    // The page stays also without a tile, and the tiles join it again.
    loader_->unloadAll();
    prepareLaunch();
    EXPECT_EQ( residentCount( smallPages ), 0u );
    EXPECT_EQ( impl_->physicalPageCount(), 1u );
    requestResources( resourceIds( largePages ) );
    EXPECT_EQ( residentCount( largePages ), 16u );
    for( uint32_t pageId : largePages )
        EXPECT_EQ( pageValue( pageId ), 255 ) << "page " << pageId;
    EXPECT_EQ( impl_->physicalPageCount(), 1u );
    EXPECT_EQ( impl_->whiteBlackTileCount(), 1u );
}

TEST_F( VmmLifecycleTest, ACascadeTextureUnloadsTheLevelsThatHavePages )
{
    Options options            = defaultOptions();
    options.vmm.enableCascades = true;
    createLoader( options );
    const uint32_t          texture = loader_->createTexture( tilesImage(), TextureDescriptor{} );
    const DeviceTextureInfo initial = loadTextureInfo( texture );
    ASSERT_EQ( initial.cascadeLevel, 3u ) << "the texture starts with its mip tail";

    // Levels 1 and 2 get pages. Level 0 has none.
    requestResources( { cascadeResourceId( texture, 1 ) } );
    const DeviceTextureInfo info = readTextureInfo( texture );
    ASSERT_EQ( info.cascadeLevel, 1u );
    loadWholeTexture( info );
    const std::vector<uint32_t> pages = texturePages( info );
    ASSERT_EQ( pages.size(), 6u );
    ASSERT_EQ( residentCount( pages ), 6u );

    loader_->unloadTexture( texture );
    prepareLaunch();
    EXPECT_EQ( residentCount( pages ), 0u );
    EXPECT_EQ( impl_->physicalPageCount(), 0u );
    EXPECT_EQ( loader_->getStatistics().numUnloadedPages, 6u );

    // The texture keeps its record and its levels.
    EXPECT_TRUE( isTextureLoaded( texture ) );
    EXPECT_TRUE( isResourceResident( cascadeResourceId( texture, 1 ) ) );
    const DeviceTextureInfo after = readTextureInfo( texture );
    EXPECT_EQ( after.cascadeLevel, 1u );
    EXPECT_EQ( after.getMipLevel( 1 ).startPage, info.getMipLevel( 1 ).startPage );
    EXPECT_EQ( requestResources( { pageResourceId( tilePageId( info, 1, 1, 1 ) ) } ).numTasksTotal(), 1 );
    EXPECT_EQ( readPage( tilePageId( info, 1, 1, 1 ), 4 ), TestImage::tileMarker( 1, 1, 1 ) );
}

TEST_F( VmmLifecycleTest, AnUnloadedTextureIsNotPreloadedAgain )
{
    Options options             = defaultOptions();
    options.vmm.preloadTextures = true;
    createLoader( options );
    const auto     image   = tilesImage();
    const uint32_t texture = loader_->createTexture( image, TextureDescriptor{} );
    prepareLaunch();
    ASSERT_TRUE( isTextureLoaded( texture ) );
    const DeviceTextureInfo info = readTextureInfo( texture );
    ASSERT_TRUE( isResident( info.mipTailPage ) );
    ASSERT_EQ( image->mipTailReads().size(), 1u );

    loader_->unloadTexture( texture );
    prepareLaunch();
    EXPECT_FALSE( isResident( info.mipTailPage ) );
    EXPECT_TRUE( isTextureLoaded( texture ) );
    prepareLaunch();
    EXPECT_FALSE( isResident( info.mipTailPage ) );
    EXPECT_EQ( image->mipTailReads().size(), 1u );

    // The launch that reads the mip tail requests it.
    EXPECT_EQ( requestResources( { pageResourceId( info.mipTailPage ) } ).numTasksTotal(), 1 );
    EXPECT_TRUE( isResident( info.mipTailPage ) );
    EXPECT_EQ( image->mipTailReads().size(), 2u );
    EXPECT_EQ( pageValue( info.mipTailPage, 128 * 128 ), 3 );
}

TEST_F( VmmLifecycleTest, AnIdThatNoTextureHasIsIgnored )
{
    createLoader( defaultOptions() );
    loader_->createTexture( tilesImage(), TextureDescriptor{} );

    EXPECT_NO_THROW( loader_->unloadTexture( 1 ) );
    EXPECT_NO_THROW( loader_->unloadTexture( options_.maxTextures ) );
    EXPECT_NO_THROW( loader_->unloadTexture( INVALID_TEXTURE ) );
    EXPECT_EQ( impl_->pendingUnloadCount(), 0u );

    loader_->unloadTexture( 0 );
    EXPECT_EQ( impl_->pendingUnloadCount(), 1u );
}

TEST_F( VmmLifecycleTest, UnloadAllNamesTheTexturesThatAreRegistered )
{
    createLoader( defaultOptions() );
    loader_->unloadAll();
    EXPECT_EQ( impl_->pendingUnloadCount(), 0u ) << "no texture yet";

    for( uint32_t i = 0; i < 3; ++i )
        loader_->createTexture( tilesImage(), TextureDescriptor{} );
    loader_->unloadTexture( 1 );
    loader_->unloadAll();
    EXPECT_EQ( impl_->pendingUnloadCount(), 3u );
}

// --- two ids of one image source ---

// The pages belong to the image, and no id owns them. unloadTexture() of one id frees the pages of its image: no
// page of the image is resident, for no id. The pages count one time. The other id requests them again, and the
// loader reads them again. The record of each id stays loaded. The call does the same for the first id and for
// the second one.
TEST_F( VmmLifecycleTest, AnUnloadOfOneIdFreesThePagesOfBothAndTheOtherRequestsThemAgain )
{
    for( const bool unloadTheFirst : { true, false } )
    {
        SCOPED_TRACE( unloadTheFirst ? "unloadTexture() of the first id" : "unloadTexture() of the second id" );
        createLoader( defaultOptions() );
        const auto        image = tilesImage();
        TextureDescriptor clamp{};
        clamp.addressMode[0] = clamp.addressMode[1] = hipAddressModeClamp;

        const uint32_t          first      = loader_->createTexture( image, TextureDescriptor{} );
        const uint32_t          second     = loader_->createTexture( image, clamp );
        const DeviceTextureInfo firstInfo  = loadTextureInfo( first );
        const DeviceTextureInfo secondInfo = loadTextureInfo( second );
        loadWholeTexture( firstInfo );
        const std::vector<uint32_t> pages = texturePages( firstInfo );
        ASSERT_EQ( pages, texturePages( secondInfo ) ) << "the two ids have the same pages";
        ASSERT_EQ( pages.size(), 22u );
        ASSERT_EQ( residentCount( pages ), 22u );
        ASSERT_EQ( image->getNumTilesRead(), 21u );
        // Another image, with its pages loaded.
        const DeviceTextureInfo     other      = loadTexture( tilesImage() );
        const std::vector<uint32_t> otherPages = texturePages( other );
        ASSERT_EQ( impl_->physicalPageCount(), 44u );

        const uint32_t           unloaded = unloadTheFirst ? first : second;
        const uint32_t           kept     = unloadTheFirst ? second : first;
        const DeviceTextureInfo& keptInfo = unloadTheFirst ? secondInfo : firstInfo;
        loader_->unloadTexture( unloaded );
        prepareLaunch();
        EXPECT_EQ( residentCount( pages ), 0u ) << "no page of the image is resident, for no id";
        EXPECT_EQ( residentCount( otherPages ), 22u ) << "the memory of the other image stays";
        EXPECT_EQ( impl_->physicalPageCount(), 22u );
        EXPECT_EQ( loader_->getStatistics().numUnloadedPages, 22u ) << "the pages of the image, one time";

        // Both records stay loaded, and they are as before.
        EXPECT_TRUE( isTextureLoaded( first ) );
        EXPECT_TRUE( isTextureLoaded( second ) );
        const DeviceTextureInfo firstAfter  = readTextureInfo( first );
        const DeviceTextureInfo secondAfter = readTextureInfo( second );
        EXPECT_EQ( std::memcmp( &firstAfter, &firstInfo, sizeof( firstInfo ) ), 0 );
        EXPECT_EQ( std::memcmp( &secondAfter, &secondInfo, sizeof( secondInfo ) ), 0 );

        // The id that was not unloaded requests the pages again: each page is a request, and the loader reads it
        // again.
        std::vector<uint32_t> resources = resourceIds( texturePages( keptInfo ) );
        resources.push_back( textureInfoResourceId( kept ) );
        EXPECT_EQ( requestResources( resources ).numTasksTotal(), 22 );
        EXPECT_EQ( residentCount( pages ), 22u );
        EXPECT_EQ( image->getNumTilesRead(), 42u );
        EXPECT_EQ( image->mipTailReads().size(), 2u );
        for( uint32_t level = 0; level < 3; ++level )
        {
            const DeviceMipLevel mip = keptInfo.getMipLevel( level );
            for( uint32_t y = 0; y < mip.tilesY; ++y )
                for( uint32_t x = 0; x < mip.tilesX; ++x )
                    EXPECT_EQ( readPage( tilePageId( keptInfo, level, x, y ), 4 ), TestImage::tileMarker( level, x, y ) )
                        << "level " << level << " tile " << x << ", " << y;
        }
        EXPECT_EQ( pageValue( keptInfo.mipTailPage, 128 * 128 ), 3 );

        // The pages are resident for the id that was unloaded too.
        EXPECT_EQ( requestResources( resourceIds( texturePages( readTextureInfo( unloaded ) ) ) ).numTasksTotal(), 0 );
        EXPECT_EQ( impl_->physicalPageCount(), 44u );
        EXPECT_EQ( loader_->getStatistics().numUnloadedPages, 22u );
        EXPECT_EQ( image->numOpens(), 1u ) << "the loader opened the image again";
    }
}

// Two ids of one image in the list of one launchPrepare(): each page goes one time, and counts one time. The same
// for unloadAll().
TEST_F( VmmLifecycleTest, TwoIdsOfOneImageInOneUnloadCountThePagesOneTime )
{
    createLoader( defaultOptions() );
    const auto              image  = tilesImage();
    const uint32_t          first  = loader_->createTexture( image, TextureDescriptor{} );
    const uint32_t          second = loader_->createTexture( image, TextureDescriptor{} );
    const DeviceTextureInfo info   = loadTextureInfo( first );
    loadTextureInfo( second );
    loadWholeTexture( info );
    const std::vector<uint32_t> pages = texturePages( info );
    ASSERT_EQ( residentCount( pages ), 22u );

    loader_->unloadTexture( first );
    loader_->unloadTexture( second );
    EXPECT_EQ( impl_->pendingUnloadCount(), 2u );
    prepareLaunch();
    EXPECT_EQ( impl_->pendingUnloadCount(), 0u );
    EXPECT_EQ( residentCount( pages ), 0u );
    EXPECT_EQ( impl_->physicalPageCount(), 0u );
    Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numUnloadedPages, 22u ) << "each page of the image counts one time";
    EXPECT_EQ( stats.residentTileBytes, 0u );

    // The pages load again, and unloadAll() frees them one time too, with the pages of another image.
    loadWholeTexture( info );
    const std::vector<uint32_t> otherPages = texturePages( loadTexture( tilesImage() ) );
    ASSERT_EQ( residentCount( pages ), 22u );
    ASSERT_EQ( impl_->physicalPageCount(), 44u );
    loader_->unloadAll();
    EXPECT_EQ( impl_->pendingUnloadCount(), 3u );
    prepareLaunch();
    EXPECT_EQ( residentCount( pages ), 0u );
    EXPECT_EQ( residentCount( otherPages ), 0u );
    EXPECT_EQ( impl_->physicalPageCount(), 0u );
    stats = loader_->getStatistics();
    EXPECT_EQ( stats.numUnloadedPages, 66u );
    EXPECT_TRUE( isTextureLoaded( first ) );
    EXPECT_TRUE( isTextureLoaded( second ) );
}

// An unload removes no image: the image keeps its addresses, the result of its open and its cascade level, also
// after each of its ids was unloaded. An id that is registered after that with the same image source is one more
// id of the image. Its record has the pages of the records of before, the loader does not open the image again,
// and the id takes no address. The tiles are not resident: the first request reads them again, for each id.
// With VmmOptions::preloadTextures the launchPrepare() that loads the record of the new id loads the mip tail
// again.
TEST_F( VmmLifecycleTest, AnIdThatIsRegisteredAfterTheUnloadOfEachIdSharesTheImage )
{
    struct Case
    {
        const char* name;
        bool        cascades;
        bool        preload;
    };
    for( const Case& c : { Case{ "each level has its pages", false, false }, Case{ "with cascades", true, false },
                           Case{ "with the preload", false, true } } )
    {
        SCOPED_TRACE( c.name );
        Options options             = defaultOptions();
        options.vmm.enableCascades  = c.cascades;
        options.vmm.preloadTextures = c.preload;
        createLoader( options );
        const auto        image = tilesImage();
        const uint32_t    a     = loader_->createTexture( image, TextureDescriptor{} );
        const uint32_t    b     = loader_->createTexture( image, TextureDescriptor{} );
        DeviceTextureInfo infoA = loadTextureInfo( a );
        loadTextureInfo( b );
        if( c.cascades )
        {
            // The image starts with its mip tail. The levels 1 and 2 get pages. The level 0 has none.
            ASSERT_EQ( infoA.cascadeLevel, 3u );
            requestResources( { cascadeResourceId( a, 1 ) } );
            infoA = readTextureInfo( a );
            ASSERT_EQ( infoA.cascadeLevel, 1u );
        }
        loadWholeTexture( infoA );
        const std::vector<uint32_t> pages = texturePages( infoA );
        const uint32_t              level = c.cascades ? 1 : 0;
        ASSERT_EQ( pages.size(), c.cascades ? 6u : 22u );
        ASSERT_EQ( residentCount( pages ), pages.size() );
        const unsigned long long tilesRead = image->getNumTilesRead();
        ASSERT_EQ( tilesRead, c.cascades ? 5u : 21u );
        ASSERT_EQ( image->mipTailReads().size(), 1u );

        // Each id of the image is unloaded.
        loader_->unloadTexture( a );
        loader_->unloadTexture( b );
        prepareLaunch();
        ASSERT_EQ( residentCount( pages ), 0u );
        ASSERT_EQ( impl_->physicalPageCount(), 0u );

        // A third id with the same object.
        TextureDescriptor clamp{};
        clamp.addressMode[0] = clamp.addressMode[1] = hipAddressModeClamp;

        const uint32_t idC = loader_->createTexture( image, clamp );
        EXPECT_EQ( idC, 2u );
        EXPECT_EQ( impl_->sharedIdCount( idC ), 3u );
        EXPECT_EQ( image.use_count(), 2 );
        DeviceTextureInfo infoC{};
        if( c.preload )
        {
            prepareLaunch();
            ASSERT_TRUE( isTextureLoaded( idC ) );
            infoC = readTextureInfo( idC );
        }
        else
            infoC = loadTextureInfo( idC );
        EXPECT_TRUE( haveTheSameImage( infoA, infoC ) ) << "the record of the new id has the pages of the image";
        EXPECT_EQ( infoC.cascadeLevel, c.cascades ? 1u : 0u );
        EXPECT_EQ( infoC.addressMode( 0 ), static_cast<uint32_t>( hipAddressModeClamp ) );
        EXPECT_EQ( image->numOpens(), 1u ) << "the loader opened the image again";

        // The tiles are not resident. The mip tail is resident again with the preload only.
        const uint32_t tile = tilePageId( infoC, level, 1, 1 );
        EXPECT_FALSE( isResident( tile ) );
        EXPECT_EQ( isResident( infoC.mipTailPage ), c.preload );
        EXPECT_EQ( image->mipTailReads().size(), c.preload ? 2u : 1u );
        EXPECT_EQ( image->getNumTilesRead(), tilesRead );

        // A request of the new id reads the tile again, one time. It is resident for each id of the image.
        EXPECT_EQ( requestResources( { pageResourceId( tile ) } ).numTasksTotal(), 1 );
        EXPECT_EQ( image->getNumTilesRead(), tilesRead + 1 );
        EXPECT_EQ( readPage( tile, 4 ), TestImage::tileMarker( level, 1, 1 ) );
        for( uint32_t id : { a, b, idC } )
        {
            const uint32_t page = tilePageId( readTextureInfo( id ), level, 1, 1 );
            EXPECT_EQ( page, tile ) << "id " << id;
            EXPECT_TRUE( isResident( page ) ) << "id " << id;
        }
        EXPECT_EQ( requestResources( { pageResourceId( tilePageId( infoA, level, 1, 1 ) ) } ).numTasksTotal(), 0 );

        // The new id took no address: the next image gets its pages right after those of this image.
        const uint32_t          next     = loader_->createTexture( tilesImage(), TextureDescriptor{} );
        const DeviceTextureInfo nextInfo = loadTextureInfo( next );
        if( c.cascades )
            EXPECT_EQ( nextInfo.mipTailPage, 6u );
        else
            EXPECT_EQ( nextInfo.getMipLevel( 0 ).startPage, 22u );
        EXPECT_EQ( loader_->getStatistics().numImageSources, 2u );
    }
}

TEST_F( VmmLifecycleTest, APassIsInWorkUntilItsTicketIsComplete )
{
    createLoader( defaultOptions() );
    EXPECT_EQ( impl_->passesInWork(), 0u );

    const auto              image = std::make_shared<BlockingImage>( 1024, 1024, 1, TestImage::Pattern::Tiles );
    const OpenAtExit        openAtExit{ image };
    const DeviceTextureInfo info  = loadTextureInfo( loader_->createTexture( image, TextureDescriptor{} ) );
    EXPECT_EQ( impl_->passesInWork(), 0u ) << "the pass of the metadata is complete";

    // Two workers read, and both wait at the gate.
    Ticket ticket = startPass( { pageResourceId( tilePageId( info, 0, 0, 0 ) ), pageResourceId( tilePageId( info, 0, 1, 0 ) ) } );
    ASSERT_TRUE( image->waitForReaders( 2 ) );
    EXPECT_EQ( impl_->passesInWork(), 1u );
    EXPECT_EQ( ticket.numTasksRemaining(), 2 );

    image->open();
    ticket.wait();
    EXPECT_EQ( impl_->passesInWork(), 0u );
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_TRUE( isResident( tilePageId( info, 0, 0, 0 ) ) );

    // A pass without a request is complete when the stream has run its callback.
    ticket = startPass( {} );
    ticket.wait();
    EXPECT_EQ( impl_->passesInWork(), 0u );
}

TEST_F( VmmLifecycleTest, AnAbortedLoaderLeavesTheDeviceAlone )
{
    createLoader( defaultOptions() );
    const DeviceTextureInfo     info  = loadTexture( tilesImage() );
    const std::vector<uint32_t> pages = texturePages( info );
    EXPECT_FALSE( loader_->isAborted() );

    // Values that launchPrepare() and processRequests() overwrite: the first clears the reference bits, the second
    // the counters.
    prepareLaunch();
    const uint32_t marker = 0xC0FFEE11u;
    ASSERT_EQ( hipMemcpy( context_.referenceBits.ptr, &marker, sizeof( marker ), hipMemcpyHostToDevice ), hipSuccess );
    ASSERT_EQ( hipMemcpy( context_.counters.ptr, &marker, sizeof( marker ), hipMemcpyHostToDevice ), hipSuccess );
    const auto deviceWord = [&]( const DeviceSpan<uint32_t>& span ) {
        uint32_t word = 0;
        EXPECT_EQ( hipMemcpy( &word, span.ptr, sizeof( word ), hipMemcpyDeviceToHost ), hipSuccess );
        return word;
    };

    loader_->abort();
    EXPECT_TRUE( loader_->isAborted() );

    DeviceContextBlock block{};
    loader_->launchPrepare( stream_, block );
    EXPECT_FALSE( matches( block, Backend::Vmm ) ) << "the block is left as it was";
    EXPECT_EQ( vmm::deviceContext( block ).pageMemory.ptr, nullptr );
    Ticket ticket = loader_->processRequests( stream_, block_ );
    EXPECT_EQ( ticket.numTasksTotal(), 0 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    ticket.wait();
    EXPECT_EQ( impl_->passesInWork(), 0u );
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_EQ( deviceWord( context_.referenceBits ), marker );
    EXPECT_EQ( deviceWord( context_.counters ), marker );

    // Nothing was freed, and the statistics are still there.
    EXPECT_EQ( impl_->physicalPageCount(), 22u );
    EXPECT_EQ( residentCount( pages ), 22u );
    EXPECT_EQ( loader_->getStatistics().residentTileBytes, 22 * pageBytes );

    // A second abort() does nothing.
    loader_->abort();
    EXPECT_TRUE( loader_->isAborted() );
}

TEST_F( VmmLifecycleTest, AbortCancelsTheUnloadsThatWait )
{
    createLoader( defaultOptions() );
    const DeviceTextureInfo     info  = loadTexture( tilesImage() );
    const std::vector<uint32_t> pages = texturePages( info );

    loader_->unloadTexture( 0 );
    loader_->abort();
    loader_->launchPrepare( stream_, block_ );
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_EQ( impl_->physicalPageCount(), 22u ) << "the tiles are still mapped";
    EXPECT_EQ( residentCount( pages ), 22u );
    EXPECT_EQ( loader_->getStatistics().numUnloadedPages, 0u );

    // An unload after abort() is not taken.
    loader_->unloadAll();
    loader_->unloadTexture( 0 );
    EXPECT_EQ( impl_->pendingUnloadCount(), 1u );
}

TEST_F( VmmLifecycleTest, AbortDoesNotWaitForAWorkerInARead )
{
    createLoader( defaultOptions() );
    const auto              image = std::make_shared<BlockingImage>( 1024, 1024, 1, TestImage::Pattern::Tiles );
    const OpenAtExit        openAtExit{ image };
    const DeviceTextureInfo info  = loadTextureInfo( loader_->createTexture( image, TextureDescriptor{} ) );
    const uint32_t          first = tilePageId( info, 0, 0, 0 ), second = tilePageId( info, 0, 1, 0 );

    // Both workers wait in a read.
    Ticket ticket = startPass( { pageResourceId( first ), pageResourceId( second ) } );
    ASSERT_TRUE( image->waitForReaders( 2 ) );
    ASSERT_EQ( ticket.numTasksRemaining(), 2 );

    // abort() returns while they wait, and the ticket of the pass is complete.
    std::future<void> aborted = std::async( std::launch::async, [&] { loader_->abort(); } );
    ASSERT_EQ( aborted.wait_for( std::chrono::seconds( 20 ) ), std::future_status::ready );
    std::future<void> waited = std::async( std::launch::async, [&] { ticket.wait(); } );
    ASSERT_EQ( waited.wait_for( std::chrono::seconds( 20 ) ), std::future_status::ready );
    EXPECT_EQ( ticket.numTasksTotal(), 2 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_EQ( impl_->passesInWork(), 0u );

    // The reads return. The workers map nothing and copy nothing afterwards: no tile becomes resident.
    image->open();
    ASSERT_TRUE( waitUntil( [&] { return image->getNumTilesRead() == 2; } ) );
    letWorkersRun();
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_EQ( impl_->physicalPageCount(), 0u );
    EXPECT_FALSE( isResident( first ) );
    EXPECT_FALSE( isResident( second ) );
    EXPECT_EQ( loader_->getStatistics().bytesTransferredToDevice, 0u );
}

// abort() takes no lock of an image record. Here a worker is held inside open() of an image, with the lock of that
// open. The pass has the record of a second id of the same image too, so the other worker waits for that lock.
// abort() returns while the first worker is in open(), and the ticket of the pass is complete.
// A request that abort() ended is no failed open, and it stores no result. After abort() a worker starts no call
// of an image source: the image has its one call of open().
TEST_F( VmmLifecycleTest, AbortDoesNotWaitForAWorkerInAnOpen )
{
    createLoader( defaultOptions() );
    const auto image = std::make_shared<GatedImage>( GatedImage::Call::Open, 1024, 1024, 11, TestImage::Pattern::Tiles );
    const OpenGateAtExit openAtExit{ image };
    const uint32_t       first  = loader_->createTexture( image, TextureDescriptor{} );
    const uint32_t       second = loader_->createTexture( image, TextureDescriptor{} );

    Ticket ticket = startPass( { textureInfoResourceId( first ), textureInfoResourceId( second ) } );
    ASSERT_TRUE( image->waitForCalls( 1 ) ) << "no worker came to open()";
    ASSERT_EQ( ticket.numTasksRemaining(), 2 );

    // abort() returns while the worker is in open(), and the ticket of the pass is complete.
    DetachedCall aborter( [loader = loader_.get()] { loader->abort(); } );
    ASSERT_TRUE( aborter.finished() ) << "abort() waits for the worker in open()";
    DetachedCall waiter( [ticket]() mutable { ticket.wait(); } );
    ASSERT_TRUE( waiter.finished() ) << "the ticket of the pass does not complete";
    EXPECT_EQ( ticket.numTasksTotal(), 2 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_EQ( impl_->passesInWork(), 0u );
    EXPECT_EQ( image->numWaitingCalls(), 1u ) << "two workers are inside open() of one image";

    // open() returns. The worker stores no result and uploads nothing: no record is loaded, and no open failed.
    image->openGate();
    ASSERT_TRUE( image->waitForReturns( 1 ) );
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_EQ( image->numOpens(), 1u ) << "a worker opened the image after abort()";
    EXPECT_FALSE( isResourceResident( textureInfoResourceId( first ) ) );
    EXPECT_FALSE( isResourceResident( textureInfoResourceId( second ) ) );
    EXPECT_FALSE( readTextureInfo( first ).isLoaded() );
    EXPECT_FALSE( readTextureInfo( second ).isLoaded() );
    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numFailedOpens, 0u );
    EXPECT_EQ( stats.numFailedRequests, 0u );
    EXPECT_EQ( stats.bytesTransferredToDevice, 0u );
}

TEST_F( VmmLifecycleTest, AbortDropsTheRequestsInTheQueue )
{
    Options options    = defaultOptions();
    options.maxThreads = 1;
    createLoader( options );
    const auto              image = std::make_shared<BlockingImage>( 1024, 1024, 1, TestImage::Pattern::Tiles );
    const OpenAtExit        openAtExit{ image };
    const DeviceTextureInfo info  = loadTextureInfo( loader_->createTexture( image, TextureDescriptor{} ) );
    const std::vector<uint32_t> pages = texturePages( info );
    ASSERT_EQ( pages.size(), 16u );

    // The one worker waits in the read of the first tile. Fifteen requests wait in the queue.
    Ticket ticket = startPass( resourceIds( pages ) );
    ASSERT_TRUE( image->waitForReaders( 1 ) );
    ASSERT_EQ( ticket.numTasksTotal(), 16 );

    loader_->abort();
    ticket.wait();
    EXPECT_EQ( ticket.numTasksTotal(), 16 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );

    image->open();
    ASSERT_TRUE( waitUntil( [&] { return image->getNumTilesRead() == 1; } ) );
    letWorkersRun();
    EXPECT_EQ( image->getNumTilesRead(), 1u ) << "the worker took no request from the queue";
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_EQ( residentCount( pages ), 0u );
    EXPECT_EQ( impl_->physicalPageCount(), 0u );
}

TEST_F( VmmLifecycleTest, AbortCompletesATicketWhoseStreamDoesNotReachItsCallback )
{
    // After a GPU fault the stream stops, and the callback that gives a ticket its tasks never runs. Here a host
    // function holds the stream.
    createLoader( defaultOptions() );
    const auto              image = tilesImage();
    const DeviceTextureInfo info  = loadTextureInfo( loader_->createTexture( image, TextureDescriptor{} ) );
    const uint32_t          page  = tilePageId( info, 0, 0, 0 );

    loader_->launchPrepare( stream_, block_ );
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    const uint32_t resourceId = pageResourceId( page );
    const uint32_t word       = 1u << ( resourceId % 32 );
    ASSERT_EQ( hipMemcpy( context_.referenceBits.ptr + resourceId / 32, &word, sizeof( word ), hipMemcpyHostToDevice ), hipSuccess );

    StreamBlocker blocker;
    blocker.block( stream_ );
    Ticket ticket = loader_->processRequests( stream_, block_ );
    EXPECT_EQ( ticket.numTasksRemaining(), -1 ) << "the callback has not run";
    EXPECT_EQ( impl_->passesInWork(), 1u );

    loader_->abort();
    std::future<void> waited = std::async( std::launch::async, [&] { ticket.wait(); } );
    ASSERT_EQ( waited.wait_for( std::chrono::seconds( 20 ) ), std::future_status::ready );
    EXPECT_EQ( ticket.numTasksTotal(), 0 );

    // The stream of a healthy device goes on and runs the callback after abort(): it starts no pass.
    blocker.release();
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    letWorkersRun();
    EXPECT_EQ( ticket.numTasksTotal(), 0 );
    EXPECT_EQ( image->getNumTilesRead(), 0u );
    EXPECT_FALSE( isResident( page ) );
    EXPECT_EQ( impl_->physicalPageCount(), 0u );
}

TEST_F( VmmLifecycleTest, DestroyingAnAbortedLoaderDoesNotWaitForAWorker )
{
    createLoader( defaultOptions() );
    const auto                     image = std::make_shared<BlockingImage>( 1024, 1024, 1, TestImage::Pattern::Tiles );
    const OpenAtExit               openAtExit{ image };
    const std::weak_ptr<TestImage> held = image;
    const DeviceTextureInfo        info = loadTextureInfo( loader_->createTexture( image, TextureDescriptor{} ) );

    Ticket ticket = startPass( { pageResourceId( tilePageId( info, 0, 0, 0 ) ) } );
    ASSERT_TRUE( image->waitForReaders( 1 ) );
    loader_->abort();
    ticket.wait();

    // The destructor returns while the worker waits in the read.
    std::future<void> destroyed = std::async( std::launch::async, [&] { loader_.reset(); } );
    ASSERT_EQ( destroyed.wait_for( std::chrono::seconds( 20 ) ), std::future_status::ready );
    EXPECT_NO_THROW( destroyed.get() );

    // The worker comes back to the loader afterwards. It is still there, with its image.
    const long usersOfTheImage = held.use_count();
    EXPECT_GE( usersOfTheImage, 2 ) << "the test and the texture of the loader";
    image->open();
    ASSERT_TRUE( waitUntil( [&] { return image->getNumTilesRead() == 1; } ) );
    letWorkersRun();
    EXPECT_EQ( held.use_count(), usersOfTheImage );
    EXPECT_TRUE( impl_->isAborted() );
    EXPECT_EQ( impl_->physicalPageCount(), 0u );
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
}

TEST_F( VmmLifecycleTest, DestroyingAnAbortedLoaderDoesNotWaitForTheStream )
{
    createLoader( defaultOptions() );
    const auto image = tilesImage();
    loadTexture( image );
    prepareLaunch();

    // The stream is held before the callback of the pass.
    StreamBlocker blocker;
    blocker.block( stream_ );
    Ticket ticket = loader_->processRequests( stream_, block_ );
    loader_->abort();
    ticket.wait();

    std::future<void> destroyed = std::async( std::launch::async, [&] { loader_.reset(); } );
    ASSERT_EQ( destroyed.wait_for( std::chrono::seconds( 20 ) ), std::future_status::ready );
    EXPECT_NO_THROW( destroyed.get() );

    // The stream runs the callback afterwards, on a loader that is still there with what it had loaded.
    blocker.release();
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_EQ( ticket.numTasksTotal(), 0 );
    EXPECT_EQ( impl_->physicalPageCount(), 22u );
    EXPECT_EQ( image.use_count(), 2 );
}

TEST_F( VmmLifecycleTest, DestroyingALoaderThatWasNotAbortedFreesItsTextures )
{
    createLoader( defaultOptions() );
    const auto                     image = tilesImage();
    const std::weak_ptr<TestImage> held  = image;
    loadTexture( image );
    ASSERT_EQ( held.use_count(), 2 );

    loader_.reset();
    EXPECT_EQ( held.use_count(), 1 );
}

// The ticket and abort(). Each ticket shares the abort state of its loader: after abort(), wait( &event ) records
// nothing and makes no HIP call, also for a ticket that was complete before abort(), and for each copy.
// RecordDetector says whether a record came to an event.

// A ticket can live longer than its loader. Its counts stay valid, wait() returns, and wait( &event ) records on
// the stream of the pass, which is still valid.
TEST_F( VmmLifecycleTest, ATicketAndItsCopyLiveLongerThanTheirLoader )
{
    createLoader( defaultOptions() );
    const DeviceTextureInfo info = loadTextureInfo( loader_->createTexture( tilesImage(), TextureDescriptor{} ) );
    Ticket ticket = startPass( { pageResourceId( tilePageId( info, 0, 0, 0 ) ), pageResourceId( tilePageId( info, 0, 1, 0 ) ) } );
    Ticket copy = ticket;
    // The end of a loader: each ticket is complete, and the stream ran the work of the loader.
    ticket.wait();
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    loader_.reset();

    EXPECT_EQ( ticket.numTasksTotal(), 2 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    EXPECT_EQ( copy.numTasksTotal(), 2 );
    EXPECT_EQ( copy.numTasksRemaining(), 0 );
    ticket.wait();
    copy.wait();

    StreamBlocker blocker;
    ASSERT_NO_FATAL_FAILURE( blocker.block( stream_ ) );
    RecordDetector ofTicket, ofCopy;
    ticket.wait( ofTicket.event() );
    copy.wait( ofCopy.event() );
    EXPECT_TRUE( ofTicket.recorded() );
    EXPECT_TRUE( ofCopy.recorded() );
    EXPECT_FALSE( ofTicket.ran() ) << "the record is behind the host function, so it is on the stream of the pass";
    EXPECT_FALSE( ofCopy.ran() );
    blocker.release();
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_TRUE( ofTicket.ran() );
    EXPECT_TRUE( ofCopy.ran() );
}

TEST_F( VmmLifecycleTest, AfterAbortACompleteTicketAndItsCopyRecordNothing )
{
    createLoader( defaultOptions() );
    const DeviceTextureInfo info   = loadTextureInfo( loader_->createTexture( tilesImage(), TextureDescriptor{} ) );
    Ticket                  ticket = startPass( { pageResourceId( tilePageId( info, 0, 0, 0 ) ) } );
    ticket.wait();
    ASSERT_EQ( ticket.numTasksTotal(), 1 );
    ASSERT_EQ( ticket.numTasksRemaining(), 0 );
    // The loader keeps a ticket in its list until a call takes the complete ones out. abort() completes the tickets
    // of that list. This ticket is not in the list any more: abort() cannot reach it there.
    ASSERT_EQ( impl_->passesInWork(), 0u );
    ASSERT_EQ( impl_->lastPassTicket(), nullptr );

    // The control: before abort(), a wait with an event on the complete ticket records the event.
    {
        RecordDetector control;
        ticket.wait( control.event() );
        EXPECT_TRUE( control.recorded() );
        ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    }

    Ticket copy = ticket;
    loader_->abort();

    RecordDetector ofTicket, ofCopy, ofLaterCopy, ofTicketAfterAbort;
    ticket.wait( ofTicket.event() );
    copy.wait( ofCopy.event() );
    Ticket laterCopy = ticket;
    laterCopy.wait( ofLaterCopy.event() );
    EXPECT_FALSE( ofTicket.recorded() ) << "the ticket was complete before abort()";
    EXPECT_FALSE( ofCopy.recorded() ) << "a copy of before abort()";
    EXPECT_FALSE( ofLaterCopy.recorded() ) << "a copy of after abort()";

    // The ticket that processRequests() returns after abort() records nothing either.
    Ticket afterAbort = loader_->processRequests( stream_, block_ );
    afterAbort.wait( ofTicketAfterAbort.event() );
    EXPECT_FALSE( ofTicketAfterAbort.recorded() );
    EXPECT_EQ( ticket.numTasksTotal(), 1 ) << "abort() does not change the counts of a complete ticket";
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
}

// Thread A calls abort(). Then thread B waits with an event, on a complete ticket and on its copy.
TEST_F( VmmLifecycleTest, AfterAbortAWaitOnAnotherThreadRecordsNothing )
{
    createLoader( defaultOptions() );
    const DeviceTextureInfo info   = loadTextureInfo( loader_->createTexture( tilesImage(), TextureDescriptor{} ) );
    Ticket                  ticket = startPass( { pageResourceId( tilePageId( info, 0, 0, 0 ) ) } );
    ticket.wait();
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    // The ticket is not in the list of the loader any more: abort() cannot reach it there.
    ASSERT_EQ( impl_->passesInWork(), 0u );
    ASSERT_EQ( impl_->lastPassTicket(), nullptr );
    Ticket copy = ticket;

    DetachedCall aborter( [loader = loader_.get()] { loader->abort(); } );
    ASSERT_TRUE( aborter.finished() );
    ASSERT_TRUE( loader_->isAborted() );

    const auto   ofTicket = std::make_shared<RecordDetector>();
    const auto   ofCopy   = std::make_shared<RecordDetector>();
    DetachedCall waiter( [ticket, copy, ofTicket, ofCopy]() mutable {
        ticket.wait( ofTicket->event() );
        copy.wait( ofCopy->event() );
    } );
    ASSERT_TRUE( waiter.finished() );
    EXPECT_FALSE( ofTicket->recorded() );
    EXPECT_FALSE( ofCopy->recorded() );
}

// Thread A waits with an event for a pass in work. Thread B calls abort(). The wait returns, and nothing is recorded.
TEST_F( VmmLifecycleTest, AbortEndsAWaitWithAnEventAndNothingIsRecorded )
{
    createLoader( defaultOptions() );
    const auto              image = std::make_shared<BlockingImage>( 1024, 1024, 1, TestImage::Pattern::Tiles );
    const OpenAtExit        openAtExit{ image };
    const DeviceTextureInfo info = loadTextureInfo( loader_->createTexture( image, TextureDescriptor{} ) );

    // A worker of the pass waits in a read, so the ticket is not complete.
    Ticket ticket = startPass( { pageResourceId( tilePageId( info, 0, 0, 0 ) ) } );
    ASSERT_TRUE( image->waitForReaders( 1 ) );
    ASSERT_EQ( ticket.numTasksRemaining(), 1 );

    // The hook says when thread A has the mutex of the ticket and waits next. abort() needs that mutex to complete
    // the ticket, so it gets it only when thread A is in its wait: the test has no race to win.
    const auto seen    = std::make_shared<HoldPoint>();
    const auto hooks   = std::make_shared<TicketTestHooks>();
    hooks->beforeBlock = [seen] { seen->pass(); };
    TicketImpl::getImpl( ticket )->setTestHooks( hooks );

    const auto   detector = std::make_shared<RecordDetector>();
    DetachedCall waiter( [ticket, detector]() mutable { ticket.wait( detector->event() ); } );
    ASSERT_TRUE( seen->reached() );
    EXPECT_FALSE( waiter.isDone() );

    DetachedCall aborter( [loader = loader_.get()] { loader->abort(); } );
    ASSERT_TRUE( aborter.finished() );
    ASSERT_TRUE( waiter.finished() ) << "abort() completes the ticket, and the wait returns";
    EXPECT_FALSE( detector->recorded() );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
}

// The one exception (the answer A to Q3 of the design): a wait( event ) that another thread has in work when abort()
// comes can record its event. abort() does not wait for that thread. A hook holds thread A between its read of the
// abort state and its record. abort() returns while thread A is held: wait() holds no lock there that abort() takes.
TEST_F( VmmLifecycleTest, AbortReturnsWhileAWaiterIsHeldBeforeItsRecord )
{
    createLoader( defaultOptions() );
    const DeviceTextureInfo info   = loadTextureInfo( loader_->createTexture( tilesImage(), TextureDescriptor{} ) );
    Ticket                  ticket = startPass( { pageResourceId( tilePageId( info, 0, 0, 0 ) ) } );
    ticket.wait();
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );

    const auto hold     = std::make_shared<HoldPoint>();
    const auto hooks    = std::make_shared<TicketTestHooks>();
    hooks->beforeRecord = [hold] { hold->hold(); };
    TicketImpl::getImpl( ticket )->setTestHooks( hooks );

    const auto   detector = std::make_shared<RecordDetector>();
    DetachedCall waiter( [ticket, detector]() mutable { ticket.wait( detector->event() ); } );
    ASSERT_TRUE( hold->reached() ) << "thread A read the abort state, which was not set, and is before its record";

    DetachedCall aborter( [loader = loader_.get()] { loader->abort(); } );
    ASSERT_TRUE( aborter.finished() ) << "abort() waits for no thread";
    EXPECT_TRUE( loader_->isAborted() );
    EXPECT_FALSE( waiter.isDone() );

    hold->release();
    ASSERT_TRUE( waiter.finished() );
    // The record of thread A is permitted. The test does not examine it.
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );

    // A wait that starts after abort() returned records nothing.
    TicketImpl::getImpl( ticket )->setTestHooks( nullptr );
    RecordDetector later;
    ticket.wait( later.event() );
    EXPECT_FALSE( later.recorded() );
}

// The ticket and the request queue need no device.

namespace {
// The abort state of a loader that is not aborted, for a ticket that the test makes with no loader.
std::shared_ptr<AbortState> notAborted()
{
    return std::make_shared<AbortState>();
}
}  // namespace

TEST( VmmTicketTest, CancelCompletesATicketThatHasNoTaskCountYet )
{
    Ticket                            ticket = TicketImpl::create( nullptr, notAborted() );
    const std::shared_ptr<TicketImpl> impl   = TicketImpl::getImpl( ticket );
    ASSERT_EQ( ticket.numTasksRemaining(), -1 ) << "the stream callback has not run";

    impl->cancel();
    EXPECT_TRUE( impl->isCancelled() );
    EXPECT_EQ( ticket.numTasksTotal(), 0 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    ticket.wait();

    // The stream callback comes later and changes nothing.
    impl->initialize( 5 );
    EXPECT_EQ( ticket.numTasksTotal(), 0 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    ticket.wait();
}

TEST( VmmTicketTest, CancelCompletesATicketWithTasksInWork )
{
    Ticket                            ticket = TicketImpl::create( nullptr, notAborted() );
    const std::shared_ptr<TicketImpl> impl   = TicketImpl::getImpl( ticket );
    impl->initialize( 3 );
    EXPECT_FALSE( impl->finishTaskAndClaimFinalization() );
    ASSERT_EQ( ticket.numTasksRemaining(), 2 );

    impl->cancel();
    EXPECT_EQ( ticket.numTasksTotal(), 3 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );

    // The workers that had the other two tasks finish them afterwards. None of them ends the pass.
    EXPECT_FALSE( impl->finishTaskAndClaimFinalization() );
    EXPECT_FALSE( impl->finishTaskAndClaimFinalization() );
    impl->publishCompletion();
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    impl->cancel();
    EXPECT_EQ( ticket.numTasksTotal(), 3 );
}

TEST( VmmTicketTest, ACancelledTicketRecordsNoEvent )
{
    // wait() records the event on the stream of the ticket, which is a HIP call. Neither handle is valid here.
    Ticket     ticket = TicketImpl::createCancelled( nullptr, notAborted() );
    hipEvent_t event  = nullptr;
    EXPECT_EQ( ticket.numTasksTotal(), 0 );
    EXPECT_NO_THROW( ticket.wait( &event ) );
}

TEST( VmmTicketTest, ACompleteTicketOfAnAbortedLoaderRecordsNoEvent )
{
    // The ticket was complete before the abort state was set, and it was not cancelled. Neither handle is valid
    // here: a record is a HIP call that fails.
    const std::shared_ptr<AbortState> state  = notAborted();
    Ticket                            ticket = TicketImpl::createComplete( nullptr, state, 3 );
    Ticket                            copy   = ticket;
    ASSERT_FALSE( TicketImpl::getImpl( ticket )->isCancelled() );
    state->aborted.store( true );

    hipEvent_t event = nullptr;
    EXPECT_NO_THROW( ticket.wait( &event ) );
    EXPECT_NO_THROW( copy.wait( &event ) );
    EXPECT_EQ( ticket.numTasksTotal(), 3 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
}

TEST( VmmTicketTest, FinishEndsAPassWithItsTotal )
{
    Ticket                            ticket = TicketImpl::create( nullptr, notAborted() );
    const std::shared_ptr<TicketImpl> impl   = TicketImpl::getImpl( ticket );
    ASSERT_EQ( ticket.numTasksTotal(), -1 );

    impl->finish( 7 );
    EXPECT_EQ( ticket.numTasksTotal(), 7 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    ticket.wait();

    // A ticket that abort() completed keeps what abort() left.
    Ticket cancelled = TicketImpl::createCancelled( nullptr, notAborted() );
    TicketImpl::getImpl( cancelled )->finish( 7 );
    EXPECT_EQ( cancelled.numTasksTotal(), 0 );
    EXPECT_EQ( cancelled.numTasksRemaining(), 0 );
}

TEST( VmmRequestQueueTest, TheQueueGivesTheRequestsOfEachPassInOrder )
{
    RequestQueue                queue( 4 );
    Ticket                      first = TicketImpl::create( nullptr, notAborted() );
    const std::vector<uint32_t> firstIds{ 10, 11, 12 };
    queue.push( firstIds.data(), static_cast<uint32_t>( firstIds.size() ), first );
    EXPECT_EQ( first.numTasksTotal(), 3 );
    EXPECT_EQ( queue.size(), 3u );

    // The queue has room for one request more. The ticket counts only the requests that the queue took.
    Ticket                      second = TicketImpl::create( nullptr, notAborted() );
    const std::vector<uint32_t> secondIds{ 20, 21 };
    queue.push( secondIds.data(), static_cast<uint32_t>( secondIds.size() ), second );
    EXPECT_EQ( second.numTasksTotal(), 1 );
    EXPECT_EQ( second.numTasksRemaining(), 1 );
    EXPECT_EQ( queue.size(), 4u );

    // A pass with no request, and a pass for a full queue: the ticket is complete, and the queue takes nothing.
    Ticket none = TicketImpl::create( nullptr, notAborted() );
    queue.push( nullptr, 0, none );
    EXPECT_EQ( none.numTasksTotal(), 0 );
    Ticket full = TicketImpl::create( nullptr, notAborted() );
    queue.push( secondIds.data(), static_cast<uint32_t>( secondIds.size() ), full );
    EXPECT_EQ( full.numTasksTotal(), 0 );
    EXPECT_EQ( full.numTasksRemaining(), 0 );
    EXPECT_EQ( queue.size(), 4u );

    const std::vector<uint32_t> expectedIds{ 10, 11, 12, 20 };
    for( size_t i = 0; i < expectedIds.size(); ++i )
    {
        ResourceRequest request;
        ASSERT_TRUE( queue.pop( request ) );
        EXPECT_EQ( request.resourceId, expectedIds[i] );
        EXPECT_EQ( TicketImpl::getImpl( request.ticket ), TicketImpl::getImpl( i < 3 ? first : second ) ) << "request " << i;
        EXPECT_EQ( queue.size(), expectedIds.size() - i - 1 );
    }
    queue.close();
    ResourceRequest request;
    EXPECT_FALSE( queue.pop( request ) );
}

// The submission of a pass is all or nothing: a push that throws leaves the queue and the ticket as they were.
TEST( VmmRequestQueueTest, APushThatFailsLeavesTheQueueAndTheTicketAsTheyWere )
{
    // The place where the test makes the allocation of the entries fail.
    const auto faults = std::make_shared<internal::HipFaultState>();
    internal::setHipFaultState( faults );
    const internal::HipCalls calls;
    internal::setHipFaultState( nullptr );

    RequestQueue                queue( 16 );
    const std::vector<uint32_t> ids{ 10, 11, 12 };
    Ticket                      before = TicketImpl::create( nullptr, notAborted() );
    queue.push( ids.data(), static_cast<uint32_t>( ids.size() ), before, &calls );
    ASSERT_EQ( queue.size(), 3u );

    faults->fail( internal::HipOperation::VmmSubmitPass, hipErrorOutOfMemory );
    Ticket ticket = TicketImpl::create( nullptr, notAborted() );
    EXPECT_ANY_THROW( queue.push( ids.data(), static_cast<uint32_t>( ids.size() ), ticket, &calls ) );
    EXPECT_EQ( ticket.numTasksTotal(), -1 ) << "the ticket has no count";
    EXPECT_EQ( ticket.numTasksRemaining(), -1 );
    EXPECT_EQ( queue.size(), 3u ) << "the queue has no request of the pass";
    EXPECT_EQ( before.numTasksRemaining(), 3 );

    // The owner of the failure ends the ticket with the number of requests of the pass.
    TicketImpl::getImpl( ticket )->finish( 3 );
    EXPECT_EQ( ticket.numTasksTotal(), 3 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );

    // The next push works.
    Ticket later = TicketImpl::create( nullptr, notAborted() );
    queue.push( ids.data(), static_cast<uint32_t>( ids.size() ), later, &calls );
    EXPECT_EQ( later.numTasksTotal(), 3 );
    EXPECT_EQ( queue.size(), 6u );
}

TEST( VmmRequestQueueTest, AbortDropsTheRequestsInTheQueue )
{
    RequestQueue                queue( 16 );
    Ticket                      ticket = TicketImpl::create( nullptr, notAborted() );
    const std::vector<uint32_t> ids{ 10, 11, 12, 13, 14 };
    queue.push( ids.data(), static_cast<uint32_t>( ids.size() ), ticket );
    ASSERT_EQ( ticket.numTasksTotal(), 5 );

    ResourceRequest request;
    ASSERT_TRUE( queue.pop( request ) );
    EXPECT_EQ( request.resourceId, 10u );

    queue.abort();
    EXPECT_FALSE( queue.pop( request ) ) << "four requests were dropped";
    EXPECT_EQ( ticket.numTasksRemaining(), 5 ) << "the queue does not complete the ticket";

    // A pass that comes after it has no task.
    Ticket later = TicketImpl::create( nullptr, notAborted() );
    queue.push( ids.data(), static_cast<uint32_t>( ids.size() ), later );
    EXPECT_EQ( later.numTasksTotal(), 0 );
    EXPECT_FALSE( queue.pop( request ) );
    later.wait();
}

}  // namespace hip_demand::vmm::test
