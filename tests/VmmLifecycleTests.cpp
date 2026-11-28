// SPDX-License-Identifier: MIT
// Tests for the lifecycle calls of the VMM loader: unloadTexture() and unloadAll(), which give the memory of the
// tiles of a texture back at the next launchPrepare().

#include "VmmLoaderTestUtils.h"
#include <chrono>
#include <condition_variable>

namespace hip_demand::vmm::test {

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
        loader_->launchPrepare( stream_, context_ );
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
        const DemandTexture&    texture = loader_->createTexture( std::move( image ), TextureDescriptor{} );
        const DeviceTextureInfo info    = loadTextureInfo( texture );
        loadWholeTexture( info );
        return info;
    }

    bool isTextureLoaded( uint32_t textureId )
    {
        return isResourceResident( textureInfoResourceId( textureId ) ) && readTextureInfo( textureId ).isLoaded();
    }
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

}  // namespace hip_demand::vmm::test
