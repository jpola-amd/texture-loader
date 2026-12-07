// SPDX-License-Identifier: MIT
// Tests for the VMM loader's preloading (Options::preloadTextures): the metadata and the mip tail of a texture are
// loaded by the first launchPrepare() after its creation, instead of by the requests of a launch.

#include "TestUtils.h"
#include "VmmLoaderTestUtils.h"

namespace hip_demand::vmm::test {

namespace {

constexpr size_t pageBytes = PageSystem::PAGE_BYTES;

class VmmPreloadTest : public VmmLoaderTest
{
  protected:
    static Options preloadOptions()
    {
        Options options             = defaultOptions();
        options.vmm.preloadTextures = true;
        return options;
    }

    // A budget of resident pages, kept by eviction.
    static Options preloadOptions( uint32_t budgetPages )
    {
        Options options             = preloadOptions();
        options.maxTextureBytes     = pagesToBytes( budgetPages );
        options.enableEviction      = true;
        options.vmm.maxEvictedPages = 64;
        return options;
    }

    // 1024x1024 with 11 levels and one channel: levels 0 to 2 are tiled, levels 3 to 10 are the mip tail.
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

    bool isTextureLoaded( uint32_t textureId )
    {
        return isResourceResident( textureInfoResourceId( textureId ) ) && readTextureInfo( textureId ).isLoaded();
    }
};

}  // namespace

TEST_F( VmmPreloadTest, MetadataAndMipTailAreResidentAfterLaunchPrepare )
{
    createLoader( preloadOptions() );
    const auto     image   = tilesImage();
    const uint32_t texture = loader_->createTexture( image, TextureDescriptor{} );
    EXPECT_FALSE( image->isOpen() ) << "nothing is loaded before the launch is prepared";

    prepareLaunch();
    EXPECT_TRUE( image->isOpen() );
    ASSERT_TRUE( isTextureLoaded( texture ) );
    const DeviceTextureInfo info = readTextureInfo( texture );
    ASSERT_EQ( info.mipTailFirstLevel(), 3u );
    ASSERT_TRUE( isResident( info.mipTailPage ) );

    // The page holds the tail levels one after another, each filled with its number.
    const std::vector<uint8_t> page = readPage( info.mipTailPage );
    for( uint32_t level = 3; level < 11; ++level )
    {
        const uint32_t begin = info.mipTailLevelOffset( level );
        const uint32_t end   = info.mipTailLevelOffset( level + 1 );
        EXPECT_TRUE( std::all_of( page.begin() + begin, page.begin() + end, [=]( uint8_t byte ) { return byte == level; } ) )
            << "level " << level;
    }
    EXPECT_EQ( image->mipTailReads().size(), 1u );
    EXPECT_EQ( image->getNumTilesRead(), 0u ) << "tiles are loaded on request";
    EXPECT_FALSE( isResident( tilePageId( info, 0, 0, 0 ) ) );

    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.residentTileBytes, pageBytes );
    EXPECT_EQ( stats.peakResidentTileBytes, pageBytes );
    EXPECT_EQ( stats.bytesTransferredToDevice, pageBytes );

    // A launch that reads both finds nothing missing, and one that reads a tile gets it in its own pass.
    EXPECT_EQ( requestResources( { textureInfoResourceId( texture ), pageResourceId( info.mipTailPage ) } ).numTasksTotal(), 0 );
    EXPECT_EQ( requestResources( { pageResourceId( tilePageId( info, 0, 1, 2 ) ) } ).numTasksTotal(), 1 );
    EXPECT_EQ( readPage( tilePageId( info, 0, 1, 2 ), 4 ), TestImage::tileMarker( 0, 1, 2 ) );
    EXPECT_EQ( image->mipTailReads().size(), 1u );
}

TEST_F( VmmPreloadTest, TexturesCreatedLaterAreLoadedByTheNextLaunchPrepare )
{
    createLoader( preloadOptions() );
    const auto     firstImage = tilesImage();
    const uint32_t first      = loader_->createTexture( firstImage, TextureDescriptor{} );
    prepareLaunch();
    ASSERT_TRUE( isTextureLoaded( first ) );

    const auto     secondImage = tilesImage();
    const uint32_t second      = loader_->createTexture( secondImage, TextureDescriptor{} );
    EXPECT_FALSE( isTextureLoaded( second ) );
    runPass();
    ASSERT_TRUE( isTextureLoaded( second ) );
    EXPECT_TRUE( isResident( readTextureInfo( second ).mipTailPage ) );

    // The first texture was loaded once, and its pages are where they were.
    EXPECT_EQ( firstImage->mipTailReads().size(), 1u );
    EXPECT_EQ( secondImage->mipTailReads().size(), 1u );
    EXPECT_EQ( readTextureInfo( first ).mipTailPage, 21u );
    EXPECT_EQ( readTextureInfo( second ).mipTailPage, 43u );
    EXPECT_EQ( loader_->getStatistics().residentTileBytes, 2 * pageBytes );
}

// Two ids of one image source: the preload loads the record of each id. The mip tail is one page of the image, so
// it is read one time and takes one page, and the image is opened one time. That holds for two ids of one
// launchPrepare(), and for an id that is registered after the image was preloaded.
TEST_F( VmmPreloadTest, TwoIdsOfOneImageLoadTheMipTailOneTime )
{
    createLoader( preloadOptions() );
    const auto        image = tilesImage();
    TextureDescriptor clamp{};
    clamp.addressMode[0] = clamp.addressMode[1] = hipAddressModeClamp;

    const uint32_t first  = loader_->createTexture( image, TextureDescriptor{} );
    const uint32_t second = loader_->createTexture( image, clamp );

    prepareLaunch();
    ASSERT_TRUE( isTextureLoaded( first ) );
    ASSERT_TRUE( isTextureLoaded( second ) );
    const DeviceTextureInfo firstInfo  = readTextureInfo( first );
    const DeviceTextureInfo secondInfo = readTextureInfo( second );
    EXPECT_TRUE( haveTheSameImage( firstInfo, secondInfo ) );
    EXPECT_EQ( firstInfo.addressMode( 0 ), static_cast<uint32_t>( hipAddressModeWrap ) );
    EXPECT_EQ( secondInfo.addressMode( 0 ), static_cast<uint32_t>( hipAddressModeClamp ) );
    EXPECT_EQ( firstInfo.mipTailPage, 21u );
    EXPECT_TRUE( isResident( firstInfo.mipTailPage ) );
    EXPECT_EQ( image->mipTailReads().size(), 1u ) << "the mip tail is one resource of the image";
    EXPECT_EQ( image->numOpens(), 1u );
    EXPECT_EQ( impl_->physicalPageCount(), 1u );
    Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.residentTileBytes, pageBytes );
    EXPECT_EQ( stats.bytesTransferredToDevice, pageBytes );

    // A launch that reads the record and the mip tail through each id finds nothing missing.
    EXPECT_EQ( requestResources( { textureInfoResourceId( first ), textureInfoResourceId( second ),
                                   pageResourceId( firstInfo.mipTailPage ), pageResourceId( secondInfo.mipTailPage ) } )
                   .numTasksTotal(),
               0 );

    // A third id, after the image was preloaded: the next launchPrepare() loads its record, and reads nothing.
    const uint32_t third = loader_->createTexture( image, TextureDescriptor{} );
    EXPECT_FALSE( isTextureLoaded( third ) );
    prepareLaunch();
    ASSERT_TRUE( isTextureLoaded( third ) );
    EXPECT_TRUE( haveTheSameImage( firstInfo, readTextureInfo( third ) ) );
    EXPECT_EQ( image->mipTailReads().size(), 1u );
    EXPECT_EQ( image->numOpens(), 1u );
    EXPECT_EQ( impl_->physicalPageCount(), 1u );
    stats = loader_->getStatistics();
    EXPECT_EQ( stats.residentTileBytes, pageBytes );
    EXPECT_EQ( stats.bytesTransferredToDevice, pageBytes );
    EXPECT_EQ( stats.numTextures, 3u );
    EXPECT_EQ( stats.numImageSources, 1u );

    // The next image gets its pages right after the 22 pages of this one.
    const uint32_t other = loader_->createTexture( tilesImage(), TextureDescriptor{} );
    prepareLaunch();
    EXPECT_EQ( readTextureInfo( other ).getMipLevel( 0 ).startPage, 22u );
}

TEST_F( VmmPreloadTest, MoreResourcesThanOnePassTakesArePublished )
{
    Options options     = preloadOptions();
    options.maxRequests = 4;
    createLoader( options );
    ASSERT_EQ( context_.processedResources.len, 4u );

    // Six textures give twelve resources.
    for( uint32_t i = 0; i < 6; ++i )
        loader_->createTexture( tilesImage(), TextureDescriptor{} );
    prepareLaunch();
    for( uint32_t textureId = 0; textureId < 6; ++textureId )
    {
        ASSERT_TRUE( isTextureLoaded( textureId ) ) << "texture " << textureId;
        EXPECT_TRUE( isResident( readTextureInfo( textureId ).mipTailPage ) ) << "texture " << textureId;
    }
}

TEST_F( VmmPreloadTest, UdimCellsAreLoaded )
{
    createLoader( preloadOptions() );
    // A 2x1 grid whose second cell is empty.
    const uint32_t entry = impl_->createUdimTexture( { tilesImage(), nullptr }, std::vector<TextureDescriptor>( 2 ), 2, 1 );
    prepareLaunch();

    ASSERT_TRUE( isTextureLoaded( entry ) );
    const DeviceTextureInfo cell = readTextureInfo( entry );
    EXPECT_TRUE( cell.isUdim() );
    EXPECT_FALSE( cell.isEmpty() );
    EXPECT_TRUE( isResident( cell.mipTailPage ) );

    ASSERT_TRUE( isTextureLoaded( entry + 1 ) );
    const DeviceTextureInfo empty = readTextureInfo( entry + 1 );
    EXPECT_TRUE( empty.isUdim() );
    EXPECT_TRUE( empty.isEmpty() );
    EXPECT_EQ( loader_->getStatistics().residentTileBytes, pageBytes ) << "an empty cell has no mip tail";
}

// An image whose info is not valid does not open: launchPrepare() makes its texture loaded and empty, and a launch
// does not request it.
// Before L14 the name of the test was AnImageThatDoesNotLoadIsLeftToTheRequests: the texture was not loaded, and
// each launch that sampled it requested its metadata again.
TEST_F( VmmPreloadTest, AnImageWithAnInfoThatIsNotValidIsAnEmptyTexture )
{
    createLoader( preloadOptions() );
    const auto invalid             = tilesImage();
    invalid->mutableInfo().isValid = false;
    const uint32_t broken          = loader_->createTexture( invalid, TextureDescriptor{} );
    const uint32_t valid           = loader_->createTexture( tilesImage(), TextureDescriptor{} );
    prepareLaunch();

    ASSERT_TRUE( isTextureLoaded( broken ) );
    EXPECT_TRUE( readTextureInfo( broken ).isEmpty() );
    ASSERT_TRUE( isTextureLoaded( valid ) );
    const DeviceTextureInfo info = readTextureInfo( valid );
    EXPECT_FALSE( info.isEmpty() );
    EXPECT_EQ( info.getMipLevel( 0 ).startPage, 0u ) << "the texture that failed got no pages";
    EXPECT_TRUE( isResident( info.mipTailPage ) );

    // A launch that samples the texture requests nothing.
    EXPECT_EQ( requestResources( { textureInfoResourceId( broken ) } ).numTasksTotal(), 0 );
    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numFailedOpens, 1u );
    EXPECT_EQ( stats.numFailedRequests, 0u );
}

// With VmmOptions::preloadTextures, launchPrepare() opens the image. An image that does not open, in each way,
// makes the texture loaded and empty there: its record is resident at the first launch, and no launch requests the
// texture. The statistics count one failed open, and the log has one line. launchPrepare() does not throw.
// The texture before it and the texture after it load as they do with no failure.
TEST_F( VmmPreloadTest, AnImageThatDoesNotOpenIsAnEmptyTextureAfterLaunchPrepare )
{
    for( FailingOpenImage::Failure failure : FailingOpenImage::eachFailure() )
    {
        SCOPED_TRACE( FailingOpenImage::nameOf( failure ) );
        createLoader( preloadOptions() );
        const uint32_t before = loader_->createTexture( tilesImage(), TextureDescriptor{} );
        const auto     image  = std::make_shared<FailingOpenImage>( failure );
        const uint32_t broken = loader_->createTexture( image, TextureDescriptor{} );
        const uint32_t after  = loader_->createTexture( tilesImage(), TextureDescriptor{} );
        EXPECT_EQ( image->numOpens(), 0u ) << "createTexture() does not open the image";

        hip_demand::test::LoaderLogCapture log;
        ASSERT_NO_THROW( loader_->launchPrepare( stream_, block_ ) );
        ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        EXPECT_EQ( image->numOpens(), 1u ) << "launchPrepare() opens the image";

        ASSERT_TRUE( isTextureLoaded( broken ) );
        DeviceTextureInfo expected{};
        expected.setLoaded( true );
        expected.setEmpty( true );
        const DeviceTextureInfo info = readTextureInfo( broken );
        EXPECT_EQ( std::memcmp( &info, &expected, sizeof( info ) ), 0 ) << "the record of an empty texture";
        for( uint32_t texture : { before, after } )
        {
            ASSERT_TRUE( isTextureLoaded( texture ) ) << "texture " << texture;
            EXPECT_FALSE( readTextureInfo( texture ).isEmpty() ) << "texture " << texture;
            EXPECT_TRUE( isResident( readTextureInfo( texture ).mipTailPage ) ) << "texture " << texture;
        }
        EXPECT_EQ( readTextureInfo( after ).getMipLevel( 0 ).startPage, 22u ) << "the empty texture got no pages";

        // The launches of a client: until a launch requests nothing. The first one requests nothing.
        const int        maxLaunches = 8;
        std::vector<int> requests;
        for( int launch = 0; launch < maxLaunches; ++launch )
        {
            requests.push_back( requestResources( { textureInfoResourceId( broken ) } ).numTasksTotal() );
            if( requests.back() == 0 )
                break;
        }
        EXPECT_EQ( requests, std::vector<int>{ 0 } );
        const std::string logged = log.stop();
        EXPECT_EQ( image->numOpens(), 1u ) << "a later launchPrepare() opened the image again";
        EXPECT_EQ( hip_demand::test::countLines( logged, "the image did not open" ), 1u ) << logged;
        EXPECT_EQ( hip_demand::test::countLines( logged, "vmm loader: texture 1: the image did not open" ), 1u ) << logged;
        EXPECT_EQ( hip_demand::test::countLines( logged, "vmm loader: resource" ), 0u ) << logged;

        const Statistics stats = loader_->getStatistics();
        EXPECT_EQ( stats.numFailedOpens, 1u );
        EXPECT_EQ( stats.numFailedRequests, 0u );
        EXPECT_EQ( stats.numFailedReads, 0u );
        EXPECT_EQ( stats.numTextures, 3u );
        EXPECT_EQ( stats.residentTileBytes, 2 * pageBytes ) << "the mip tails of the two other textures";
        EXPECT_EQ( image->numGetInfos(), 0u ) << "the loader read the info of an image that did not open";

        // The end of this loader, before the loop makes the next one.
        loader_.reset();
    }
}

// A texture whose image did not open at the preload stays empty: a texture that comes later is preloaded, and the
// empty one is not opened again, also not after unloadAll().
TEST_F( VmmPreloadTest, AnEmptyTextureOfThePreloadIsNotOpenedAgain )
{
    createLoader( preloadOptions() );
    const auto     image  = std::make_shared<FailingOpenImage>( FailingOpenImage::Failure::StaysClosed );
    const uint32_t broken = loader_->createTexture( image, TextureDescriptor{} );
    prepareLaunch();
    ASSERT_TRUE( isTextureLoaded( broken ) );
    ASSERT_TRUE( readTextureInfo( broken ).isEmpty() );

    const uint32_t later = loader_->createTexture( tilesImage(), TextureDescriptor{} );
    runPass();
    ASSERT_TRUE( isTextureLoaded( later ) );
    loader_->unloadAll();
    runPass();
    runPass();
    EXPECT_TRUE( isTextureLoaded( broken ) );
    EXPECT_TRUE( readTextureInfo( broken ).isEmpty() );
    EXPECT_EQ( image->numOpens(), 1u );
    EXPECT_EQ( loader_->getStatistics().numFailedOpens, 1u );
}

TEST_F( VmmPreloadTest, MipTailsBeyondTheBudgetAreLoadedOnRequest )
{
    createLoader( preloadOptions( 2 ) );
    std::vector<uint32_t> tails;
    for( uint32_t i = 0; i < 3; ++i )
        loader_->createTexture( tilesImage(), TextureDescriptor{} );
    prepareLaunch();
    for( uint32_t textureId = 0; textureId < 3; ++textureId )
    {
        ASSERT_TRUE( isTextureLoaded( textureId ) ) << "texture " << textureId;
        tails.push_back( readTextureInfo( textureId ).mipTailPage );
    }

    // The budget has room for two mip tails.
    EXPECT_TRUE( isResident( tails[0] ) );
    EXPECT_TRUE( isResident( tails[1] ) );
    EXPECT_FALSE( isResident( tails[2] ) );
    Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.peakResidentTileBytes, 2 * pageBytes );
    EXPECT_EQ( stats.numDeniedRequests, 0u );

    // The third comes with the launch that reads it, for which a preloaded one that the launch does not read leaves.
    requestUntilResident( { pageResourceId( tails[2] ) } );
    EXPECT_TRUE( isResident( tails[2] ) );
    EXPECT_NE( isResident( tails[0] ), isResident( tails[1] ) );
    stats = loader_->getStatistics();
    EXPECT_EQ( stats.numEvictions, 1u );
    EXPECT_EQ( stats.residentTileBytes, 2 * pageBytes );
    EXPECT_EQ( stats.peakResidentTileBytes, 2 * pageBytes );

    // A texture created now finds the budget full: its metadata is loaded, its mip tail is not.
    const uint32_t fourth = loader_->createTexture( tilesImage(), TextureDescriptor{} );
    runPass();
    ASSERT_TRUE( isTextureLoaded( fourth ) );
    EXPECT_FALSE( isResident( readTextureInfo( fourth ).mipTailPage ) );
    EXPECT_EQ( loader_->getStatistics().peakResidentTileBytes, 2 * pageBytes );
}

}  // namespace hip_demand::vmm::test
