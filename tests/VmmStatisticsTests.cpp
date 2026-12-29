// SPDX-License-Identifier: MIT
// Tests for the VMM loader's getStatistics(). The struct is hip_demand::Statistics of DemandTextureLoader.h, for
// both loaders. The tests of the request pass (VmmPassFailureTests.cpp) show numFailedRequests, and those of the
// eviction and of the unloads show the counters of their work.

#include "TestUtils.h"
#include "VmmLoaderTestUtils.h"
#include <ImageSource/TextureInfo.h>

namespace hip_demand::vmm::test {

namespace {

constexpr size_t pageBytes = PageSystem::PAGE_BYTES;

class VmmStatisticsTest : public VmmLoaderTest
{
  protected:
    // The four fields that only the hardware backend fills.
    static void expectNoHardwareCount( const Statistics& stats )
    {
        EXPECT_EQ( stats.numResidentTextures, 0u );
        EXPECT_EQ( stats.residentTextureBytes, 0u );
        EXPECT_EQ( stats.numRequests, 0u );
        EXPECT_FALSE( stats.requestOverflow );
    }
};

// An image that says how long its reads took.
class TimedImage : public TestImage
{
  public:
    TimedImage( double readTime )
        : TestImage( 256, 256, 1, true, 0 )
        , readTime_( readTime )
    {
    }
    double getTotalReadTime() const override { return readTime_; }

  private:
    double readTime_;
};

}  // namespace

TEST_F( VmmStatisticsTest, FreshLoaderHasNoActivity )
{
    createLoader( false );
    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numTextures, 0u );
    EXPECT_EQ( stats.numTilesRead, 0u );
    EXPECT_EQ( stats.numBytesRead, 0u );
    EXPECT_EQ( stats.readTime, 0.0 );
    EXPECT_EQ( stats.virtualTextureBytes, 0u );
    EXPECT_EQ( stats.bytesTransferredToDevice, 0u );
    EXPECT_EQ( stats.numEvictions, 0u );
    EXPECT_EQ( stats.deviceMemoryUsed, context_.residenceBits.sizeInBytes() + options_.maxTextures * sizeof( DeviceTextureInfo )
                                           + context_.referenceBits.sizeInBytes() + context_.requestedResources.sizeInBytes()
                                           + context_.processedResources.sizeInBytes() + context_.counters.sizeInBytes() );
    // The other fields of the VMM backend and of both backends.
    EXPECT_EQ( stats.numImageSources, 0u );
    EXPECT_EQ( stats.numFailedOpens, 0u );
    EXPECT_EQ( stats.numFailedReads, 0u );
    EXPECT_EQ( stats.numFailedRequests, 0u );
    EXPECT_EQ( stats.residentTileBytes, 0u );
    EXPECT_EQ( stats.peakResidentTileBytes, 0u );
    EXPECT_EQ( stats.numDeniedRequests, 0u );
    EXPECT_FALSE( stats.budgetExhausted );
    EXPECT_EQ( stats.numUnloadedPages, 0u );
    expectNoHardwareCount( stats );
}

TEST_F( VmmStatisticsTest, LoadedTilesAreCounted )
{
    createLoader( false );
    const auto                  image   = std::make_shared<TestImage>( 1024, 1024, 1, false, 0 );
    const uint32_t              texture = loader_->createTexture( image, TextureDescriptor{} );
    const Statistics            before  = loader_->getStatistics();
    const size_t                contextBytes = before.deviceMemoryUsed;
    EXPECT_EQ( before.numTextures, 1u );
    EXPECT_EQ( before.numImageSources, 1u );
    EXPECT_EQ( before.numTilesRead, 0u );
    EXPECT_EQ( before.bytesTransferredToDevice, 0u );

    const DeviceTextureInfo     info  = loadTextureInfo( texture );
    const std::vector<uint32_t> pages = loadLevel0( info );
    ASSERT_EQ( pages.size(), 16u );

    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numTextures, 1u );
    EXPECT_EQ( stats.numTilesRead, 16u );
    EXPECT_EQ( stats.numBytesRead, 1024u * 1024u );
    EXPECT_EQ( stats.virtualTextureBytes, getTextureSizeInBytes( image->getInfo() ) );
    EXPECT_EQ( stats.bytesTransferredToDevice, 16 * pageBytes );
    EXPECT_EQ( stats.deviceMemoryUsed, contextBytes + 16 * pageBytes );
    EXPECT_EQ( stats.numEvictions, 0u );
}

TEST_F( VmmStatisticsTest, SharedImagesAreCountedOnce )
{
    createLoader( false );
    const auto image = std::make_shared<TestImage>( 1024, 1024, 1, false, 0 );
    loader_->createTexture( image, TextureDescriptor{} );
    const uint32_t second = loader_->createTexture( image, TextureDescriptor{} );
    loadLevel0( loadTextureInfo( second ) );

    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numTextures, 2u );
    EXPECT_EQ( stats.numImageSources, 1u ) << "two ids of one image source count one time";
    EXPECT_EQ( stats.numTilesRead, 16u );
    EXPECT_EQ( stats.virtualTextureBytes, getTextureSizeInBytes( image->getInfo() ) );
}

// numImageSources is the number of different image sources of the textures.
TEST_F( VmmStatisticsTest, EachImageSourceCountsOneTime )
{
    createLoader( false );
    const auto first  = std::make_shared<TestImage>( 256, 256, 1, true, 1 );
    const auto second = std::make_shared<TestImage>( 256, 256, 1, true, 2 );
    loader_->createTexture( first, TextureDescriptor{} );
    loader_->createTexture( second, TextureDescriptor{} );
    loader_->createTexture( first, TextureDescriptor{} );

    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numTextures, 3u );
    EXPECT_EQ( stats.numImageSources, 2u );
}

// readTime is the sum of the read times of the image sources. An image source of two ids counts one time.
TEST_F( VmmStatisticsTest, ReadTimeIsTheSumOfTheImageSources )
{
    createLoader( false );
    const auto first = std::make_shared<TimedImage>( 0.25 );
    loader_->createTexture( first, TextureDescriptor{} );
    loader_->createTexture( std::make_shared<TimedImage>( 0.5 ), TextureDescriptor{} );
    loader_->createTexture( first, TextureDescriptor{} );

    EXPECT_EQ( loader_->getStatistics().readTime, 0.75 );
}

// The fields of the hardware backend stay 0 and false: the resident textures and their bytes, the number of
// requests of the last launch, and the overflow flag. The loader takes Options::maxRequests requests of a launch
// and gives no sign of more.
TEST_F( VmmStatisticsTest, TheFieldsOfTheHardwareBackendStayZero )
{
    Options options     = defaultOptions();
    options.maxRequests = 2;
    createLoader( options );
    const DeviceTextureInfo info =
        loadTextureInfo( loader_->createTexture( std::make_shared<TestImage>( 1024, 1024, 1, false, 0 ), TextureDescriptor{} ) );

    // The launch reads three tiles that are not resident. The pass takes two requests.
    std::vector<uint32_t> tiles;
    for( uint32_t x = 0; x < 3; ++x )
        tiles.push_back( pageResourceId( tilePageId( info, 0, x, 0 ) ) );
    Ticket ticket = requestResources( tiles );
    EXPECT_EQ( ticket.numTasksTotal(), 2 );

    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numTextures, 1u );
    EXPECT_EQ( stats.residentTileBytes, 2 * pageBytes ) << "the number of this backend for its resident memory";
    expectNoHardwareCount( stats );
}

// numFailedOpens is the number of the textures whose image did not open. Such a texture is loaded and empty: it is
// resident, and the next launch does not request it again. It is no failed request and no failed read. The texture
// stays registered: it counts in numTextures and in numImageSources.
// Before L14 an image that did not open was a failed request: 1 in numFailedRequests with each launch.
TEST_F( VmmStatisticsTest, AnImageThatDoesNotOpenIsAFailedOpen )
{
    createLoader( false );
    const auto     image    = std::make_shared<FailingOpenImage>( FailingOpenImage::Failure::Throws );
    const uint32_t texture  = loader_->createTexture( image, TextureDescriptor{} );
    const uint32_t resource = textureInfoResourceId( texture );
    EXPECT_EQ( image->numOpens(), 0u ) << "createTexture() does not open the image";

    hip_demand::test::LoaderLogCapture log;
    for( uint32_t launch = 1; launch <= 3; ++launch )
    {
        SCOPED_TRACE( testing::Message() << "launch " << launch );
        Ticket ticket = requestResources( { resource } );
        EXPECT_EQ( ticket.numTasksTotal(), launch == 1 ? 1 : 0 ) << "only the first launch requests the texture";
        EXPECT_EQ( ticket.numTasksRemaining(), 0 );
        EXPECT_TRUE( isResourceResident( resource ) );
        const Statistics stats = loader_->getStatistics();
        EXPECT_EQ( stats.numFailedOpens, 1u );
        EXPECT_EQ( stats.numFailedRequests, 0u );
        EXPECT_EQ( stats.numFailedReads, 0u );
        EXPECT_EQ( stats.numTextures, 1u );
        EXPECT_EQ( stats.numImageSources, 1u );
        EXPECT_EQ( stats.virtualTextureBytes, 0u ) << "the loader does not read the info of an image that did not open";
        EXPECT_EQ( stats.residentTileBytes, 0u );
        expectNoHardwareCount( stats );
    }
    const std::string logged = log.stop();
    EXPECT_EQ( hip_demand::test::countLines( logged, "the image of the test does not open" ), 1u ) << logged;
    EXPECT_EQ( image->numOpens(), 1u );
    EXPECT_EQ( image->numGetInfos(), 0u );
}

// Two textures of one image source that does not open: each texture is a failed open, and the image source counts
// one time. The loader opens the image one time, and the log has one line for each texture. A texture whose image
// opens is no failed open.
// Before L16 each texture opened its image: 2 calls of open().
TEST_F( VmmStatisticsTest, EachTextureWhoseImageDoesNotOpenCountsOneTime )
{
    createLoader( false );
    const auto     closed = std::make_shared<FailingOpenImage>( FailingOpenImage::Failure::StaysClosed );
    const auto     usable = std::make_shared<TestImage>( 256, 256, 1, true, 7 );
    const uint32_t first  = loader_->createTexture( closed, TextureDescriptor{} );
    const uint32_t good   = loader_->createTexture( usable, TextureDescriptor{} );
    const uint32_t second = loader_->createTexture( closed, TextureDescriptor{} );
    hip_demand::test::LoaderLogCapture log;
    requestResources( { textureInfoResourceId( first ), textureInfoResourceId( good ), textureInfoResourceId( second ) } );
    const std::string logged = log.stop();

    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numFailedOpens, 2u );
    EXPECT_EQ( stats.numTextures, 3u );
    EXPECT_EQ( stats.numImageSources, 2u );
    EXPECT_EQ( stats.numFailedRequests, 0u );
    EXPECT_EQ( stats.virtualTextureBytes, getTextureSizeInBytes( usable->getInfo() ) ) << "the image that opened, and "
                                                                                          "no other";
    EXPECT_EQ( closed->numOpens(), 1u ) << "the loader opens an image one time, also with two textures";
    EXPECT_EQ( closed->numGetInfos(), 0u );
    EXPECT_FALSE( readTextureInfo( good ).isEmpty() );
    EXPECT_TRUE( readTextureInfo( first ).isEmpty() );
    EXPECT_TRUE( readTextureInfo( second ).isEmpty() );

    // One line for each texture of the image.
    EXPECT_EQ( hip_demand::test::countLines( logged, "the image did not open, and the texture is empty" ), 2u ) << logged;
    EXPECT_EQ( hip_demand::test::countLines( logged, "vmm loader: texture " + std::to_string( first ) + ": the image did not open" ), 1u )
        << logged;
    EXPECT_EQ( hip_demand::test::countLines( logged, "vmm loader: texture " + std::to_string( second ) + ": the image did not open" ), 1u )
        << logged;
}

TEST_F( VmmStatisticsTest, EmptyUdimCellsAreNotTextures )
{
    createLoader( false );
    const auto image = std::make_shared<TestImage>( 1024, 1024, 1, false, 0 );
    impl_->createUdimTexture( { image, nullptr, nullptr, image }, std::vector<TextureDescriptor>( 4 ), 2, 2 );

    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numTextures, 2u );
    EXPECT_EQ( stats.numImageSources, 1u );
    EXPECT_EQ( stats.virtualTextureBytes, getTextureSizeInBytes( image->getInfo() ) );
}

TEST_F( VmmStatisticsTest, SharedWhiteTilesAreTransferredOnce )
{
    createLoader( true );
    const uint32_t texture = loader_->createTexture( std::make_shared<TestImage>( 1024, 1024, 1, true, 255 ), TextureDescriptor{} );
    const size_t   contextBytes = loader_->getStatistics().deviceMemoryUsed;
    loadLevel0( loadTextureInfo( texture ) );

    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numTilesRead, 16u );
    EXPECT_EQ( stats.bytesTransferredToDevice, pageBytes );
    EXPECT_EQ( stats.deviceMemoryUsed, contextBytes + pageBytes );
}

}  // namespace hip_demand::vmm::test
