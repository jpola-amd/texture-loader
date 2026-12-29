// SPDX-License-Identifier: MIT
// Tests for the VMM loader's request processing: decoding resource ids into tiles and mip tails, and the passes.

#include "VmmLoaderTestUtils.h"
#include <thread>
#include <type_traits>

namespace hip_demand::vmm::test {

namespace {

constexpr size_t pageBytes = PageSystem::PAGE_BYTES;

// An image with readMipLevel() and readTile() and no readMipTail(): the class takes the default of ImageSource,
// which reads the levels of the mip tail one after the other with readMipLevel().
// The image has 3 channels of 8 bits and each mip level. A texel is a hash of its level, its position and its
// channel, so each texel of each level says where it is from. The class records each call of readMipLevel().
class LevelAndTileImage : public ImageSource
{
  public:
    // One call of readMipLevel().
    struct LevelRead
    {
        unsigned int    level  = 0;
        unsigned int    width  = 0;
        unsigned int    height = 0;
        hipStream_t     stream = nullptr;
        std::thread::id thread;
    };

    static constexpr uint32_t NoLevel = UINT32_MAX;

    LevelAndTileImage( uint32_t width, uint32_t height )
    {
        info_.width        = width;
        info_.height       = height;
        info_.format       = HIP_AD_FORMAT_UNSIGNED_INT8;
        info_.numChannels  = Channels;
        info_.numMipLevels = calculateNumMipLevels( width, height );
        info_.isValid      = true;
        info_.isTiled      = true;
    }

    uint32_t levelWidth( uint32_t level ) const { return std::max( info_.width >> level, 1u ); }
    uint32_t levelHeight( uint32_t level ) const { return std::max( info_.height >> level, 1u ); }

    // The host reference: one channel of one texel.
    static uint8_t texel( uint32_t level, uint32_t x, uint32_t y, uint32_t channel )
    {
        uint32_t hash = level * 0x7FEB352Du ^ x * 0x85EBCA6Bu ^ y * 0xC2B2AE35u ^ channel * 0x27D4EB2Fu;
        hash ^= hash >> 15;
        hash *= 0x2C1B3C6Du;
        hash ^= hash >> 12;
        return static_cast<uint8_t>( hash );
    }

    // A switch of the test: from now on readMipLevel() returns false for this level.
    void failLevel( uint32_t level ) { failLevel_ = level; }

    void open( TextureInfo* info ) override
    {
        open_ = true;
        if( info )
            *info = info_;
    }
    void               close() override { open_ = false; }
    bool               isOpen() const override { return open_; }
    const TextureInfo& getInfo() const override { return info_; }

    bool readMipLevel( char* dest, unsigned int mipLevel, unsigned int width, unsigned int height, hipStream_t stream ) override
    {
        {
            std::lock_guard<std::mutex> lock( mutex_ );
            levelReads_.push_back( { mipLevel, width, height, stream, std::this_thread::get_id() } );
        }
        if( mipLevel == failLevel_ )
            return false;
        if( mipLevel >= info_.numMipLevels || width != levelWidth( mipLevel ) || height != levelHeight( mipLevel ) )
            return false;
        for( uint32_t y = 0; y < height; ++y )
        {
            for( uint32_t x = 0; x < width; ++x )
            {
                for( uint32_t channel = 0; channel < Channels; ++channel )
                    *dest++ = static_cast<char>( texel( mipLevel, x, y, channel ) );
            }
        }
        return true;
    }

    // The texels of the tile that are in the level. A texel outside the level gets 0xEE.
    bool readTile( char* dest, unsigned int mipLevel, const Tile& tile, hipStream_t ) override
    {
        if( mipLevel >= info_.numMipLevels )
            return false;
        for( uint32_t row = 0; row < tile.height; ++row )
        {
            for( uint32_t column = 0; column < tile.width; ++column )
            {
                const uint32_t x      = tile.x * tile.width + column;
                const uint32_t y      = tile.y * tile.height + row;
                const bool     inside = x < levelWidth( mipLevel ) && y < levelHeight( mipLevel );
                for( uint32_t channel = 0; channel < Channels; ++channel )
                    *dest++ = inside ? static_cast<char>( texel( mipLevel, x, y, channel ) ) : static_cast<char>( 0xEE );
            }
        }
        ++tileReads_;
        return true;
    }

    bool               readBaseColor( float4& ) override { return false; }
    unsigned long long getNumTilesRead() const override { return tileReads_; }
    unsigned long long getNumBytesRead() const override { return 0; }
    double             getTotalReadTime() const override { return 0.0; }

    std::vector<LevelRead> levelReads() const
    {
        std::lock_guard<std::mutex> lock( mutex_ );
        return levelReads_;
    }
    uint32_t tileReads() const { return tileReads_; }

    static constexpr uint32_t Channels = 3;

  private:
    TextureInfo            info_{};
    std::atomic<bool>      open_{ false };
    std::atomic<uint32_t>  failLevel_{ NoLevel };
    std::atomic<uint32_t>  tileReads_{ 0 };
    mutable std::mutex     mutex_;
    std::vector<LevelRead> levelReads_;
};

// The class has no readMipTail() of its own: the name is the member of ImageSource.
static_assert( std::is_same_v<decltype( &LevelAndTileImage::readMipTail ),
                              bool ( ImageSource::* )( char*, unsigned int, unsigned int, const uint2*, hipStream_t )>,
               "LevelAndTileImage must take the default readMipTail() of ImageSource" );

class VmmRequestTest : public VmmLoaderTest
{
  protected:
    std::shared_ptr<TestImage> tilesImage( uint32_t width = 1024, uint32_t height = 1024, uint32_t numMipLevels = 11 )
    {
        return std::make_shared<TestImage>( width, height, numMipLevels, TestImage::Pattern::Tiles );
    }

    // Loads one tile and returns its first bytes.
    std::vector<uint8_t> loadTile( const DeviceTextureInfo& info, uint32_t level, uint32_t x, uint32_t y )
    {
        const uint32_t pageId = tilePageId( info, level, x, y );
        requestResources( { pageResourceId( pageId ) } );
        EXPECT_TRUE( isResident( pageId ) ) << "tile " << level << ", " << x << ", " << y;
        return readPage( pageId, 4 );
    }

    // The image of the tests of the default readMipTail(): 300 x 200 texels and 9 levels. Level 0 has 180,000 bytes
    // and is tiled. The levels 1 to 8 have 59,880 bytes together, so they are the mip tail. The sizes are not powers
    // of two: 150 x 100, 75 x 50, 37 x 25, 18 x 12, 9 x 6, 4 x 3, 2 x 1 and 1 x 1.
    static std::shared_ptr<LevelAndTileImage> levelAndTileImage()
    {
        return std::make_shared<LevelAndTileImage>( 300, 200 );
    }

    void expectTheLayoutOfTheLevelAndTileImage( const DeviceTextureInfo& info )
    {
        ASSERT_EQ( info.mipCount(), 9u );
        ASSERT_EQ( info.mipTailFirstLevel(), 1u );
        ASSERT_EQ( info.bytesPerTexel(), LevelAndTileImage::Channels );
        ASSERT_NE( info.mipTailPage, INVALID_PAGE );
        ASSERT_EQ( info.mipTailLevelOffset( 9 ), 59880u );
    }

    // The default readMipTail() made one readMipLevel() for each level of the mip tail, the largest level first,
    // with the size of the level and with the stream of the loader.
    void expectOneReadOfEachTailLevel( const LevelAndTileImage& image, const DeviceTextureInfo& info, uint32_t endLevel )
    {
        const std::vector<LevelAndTileImage::LevelRead> reads = image.levelReads();
        ASSERT_EQ( reads.size(), endLevel - info.mipTailFirstLevel() );
        for( size_t i = 0; i < reads.size(); ++i )
        {
            const uint32_t level = info.mipTailFirstLevel() + static_cast<uint32_t>( i );
            EXPECT_EQ( reads[i].level, level ) << "read " << i;
            EXPECT_EQ( reads[i].width, image.levelWidth( level ) ) << "level " << level;
            EXPECT_EQ( reads[i].height, image.levelHeight( level ) ) << "level " << level;
            EXPECT_EQ( reads[i].stream, stream_ ) << "level " << level;
        }
    }

    // The page of the mip tail on the device has each texel of each level of the image, at the offset where the
    // sampler reads the level, and zeros after the last level.
    void expectTheTexelsOfTheTailLevels( const LevelAndTileImage& image, const DeviceTextureInfo& info )
    {
        const std::vector<uint8_t> page  = readPage( info.mipTailPage );
        size_t                     wrong = 0;
        for( uint32_t level = info.mipTailFirstLevel(); level < info.mipCount(); ++level )
        {
            const uint32_t begin  = info.mipTailLevelOffset( level );
            const uint32_t width  = image.levelWidth( level );
            const uint32_t height = image.levelHeight( level );
            ASSERT_EQ( info.mipTailLevelOffset( level + 1 ) - begin, width * height * LevelAndTileImage::Channels )
                << "level " << level;
            for( uint32_t y = 0; y < height; ++y )
            {
                for( uint32_t x = 0; x < width; ++x )
                {
                    for( uint32_t channel = 0; channel < LevelAndTileImage::Channels; ++channel )
                    {
                        const uint8_t expected = LevelAndTileImage::texel( level, x, y, channel );
                        const uint8_t actual =
                            page[begin + ( static_cast<size_t>( y ) * width + x ) * LevelAndTileImage::Channels + channel];
                        if( actual != expected && ++wrong <= 4 )
                            ADD_FAILURE() << "level " << level << ", texel " << x << ", " << y << ", channel " << channel
                                          << ": the page has " << int( actual ) << ", and the image has " << int( expected );
                    }
                }
            }
        }
        EXPECT_EQ( wrong, 0u ) << "bytes of the mip tail that are not the texel of the image";
        const uint32_t tailEnd = info.mipTailLevelOffset( info.mipCount() );
        EXPECT_TRUE( std::all_of( page.begin() + tailEnd, page.end(), []( uint8_t byte ) { return byte == 0; } ) );
    }
};

}  // namespace

TEST_F( VmmRequestTest, TilesDecodeToTheirLevelAndPosition )
{
    createLoader( defaultOptions() );
    const auto              imageA = tilesImage();
    const auto              imageB = tilesImage();
    const DeviceTextureInfo a      = loadTextureInfo( loader_->createTexture( imageA, TextureDescriptor{} ) );
    const DeviceTextureInfo b      = loadTextureInfo( loader_->createTexture( imageB, TextureDescriptor{} ) );

    EXPECT_EQ( loadTile( b, 1, 1, 0 ), TestImage::tileMarker( 1, 1, 0 ) );
    EXPECT_EQ( loadTile( a, 0, 3, 2 ), TestImage::tileMarker( 0, 3, 2 ) );
    EXPECT_EQ( loadTile( b, 2, 0, 0 ), TestImage::tileMarker( 2, 0, 0 ) );
    EXPECT_EQ( loadTile( a, 1, 1, 1 ), TestImage::tileMarker( 1, 1, 1 ) );
    EXPECT_EQ( imageA->getNumTilesRead(), 2u );
    EXPECT_EQ( imageB->getNumTilesRead(), 2u );
}

TEST_F( VmmRequestTest, EdgeTilesAreReadWhole )
{
    createLoader( defaultOptions() );
    // 1000x1000 with 256x256 tiles: the last tile of a row holds 232 visible texels and a ramp past the edge.
    const DeviceTextureInfo info = loadTextureInfo( loader_->createTexture( tilesImage( 1000, 1000, 1 ), TextureDescriptor{} ) );
    EXPECT_EQ( loadTile( info, 0, 3, 3 ), TestImage::tileMarker( 0, 3, 3 ) );
    const std::vector<uint8_t> page = readPage( tilePageId( info, 0, 3, 3 ) );
    EXPECT_EQ( page[232], static_cast<uint8_t>( 232 ) );  // row 0, the first texel past the edge
    EXPECT_EQ( loader_->getStatistics().bytesTransferredToDevice, pageBytes );
}

TEST_F( VmmRequestTest, MipTailIsReadPackedIntoOnePage )
{
    createLoader( defaultOptions() );
    const auto              image = tilesImage();
    const DeviceTextureInfo info  = loadTextureInfo( loader_->createTexture( image, TextureDescriptor{} ) );
    ASSERT_EQ( info.mipTailFirstLevel(), 3u );
    ASSERT_EQ( info.mipCount(), 11u );

    requestResources( { pageResourceId( info.mipTailPage ) } );
    EXPECT_TRUE( isResident( info.mipTailPage ) );

    // One readMipTail() with the tail levels and their sizes.
    const std::vector<TestImage::MipTailRead> reads = image->mipTailReads();
    ASSERT_EQ( reads.size(), 1u );
    EXPECT_EQ( reads[0].firstLevel, 3u );
    EXPECT_EQ( reads[0].numLevels, 11u );
    ASSERT_EQ( reads[0].levelDims.size(), 11u );
    for( uint32_t level = 3; level < 11; ++level )
    {
        EXPECT_EQ( reads[0].levelDims[level].x, 1024u >> level ) << "level " << level;
        EXPECT_EQ( reads[0].levelDims[level].y, 1024u >> level ) << "level " << level;
    }
    EXPECT_EQ( image->getNumTilesRead(), 0u );

    // The page holds the levels one after another, each filled with its number, and zeros after the last.
    const std::vector<uint8_t> page = readPage( info.mipTailPage );
    for( uint32_t level = 3; level < 11; ++level )
    {
        const uint32_t begin = info.mipTailLevelOffset( level );
        const uint32_t end   = info.mipTailLevelOffset( level + 1 );
        EXPECT_EQ( end - begin, ( 1024u >> level ) * ( 1024u >> level ) ) << "level " << level;
        EXPECT_TRUE( std::all_of( page.begin() + begin, page.begin() + end, [=]( uint8_t byte ) { return byte == level; } ) ) << "level " << level;
    }
    const uint32_t tailEnd = info.mipTailLevelOffset( 11 );
    EXPECT_EQ( tailEnd, 128u * 128 + 64 * 64 + 32 * 32 + 16 * 16 + 8 * 8 + 4 * 4 + 2 * 2 + 1 );
    EXPECT_TRUE( std::all_of( page.begin() + tailEnd, page.end(), []( uint8_t byte ) { return byte == 0; } ) );
    EXPECT_EQ( loader_->getStatistics().bytesTransferredToDevice, pageBytes );
}

// The default of ImageSource::readMipTail() through the VMM backend. The image has readMipLevel() and readTile() and
// no readMipTail(). A request for the mip tail makes it resident, and its page has the texels of each of its levels.
// A worker thread of the loader reads the levels through the default, with the stream of the pass. The level before
// the mip tail comes from readTile().
TEST_F( VmmRequestTest, TheMipTailOfAnImageWithNoReadMipTailHasTheTexelsOfItsLevels )
{
    createLoader( defaultOptions() );
    const auto              image = levelAndTileImage();
    const DeviceTextureInfo info  = loadTextureInfo( loader_->createTexture( image, TextureDescriptor{} ) );
    ASSERT_NO_FATAL_FAILURE( expectTheLayoutOfTheLevelAndTileImage( info ) );
    EXPECT_TRUE( image->levelReads().empty() ) << "the record of the texture needs no read of a level";
    EXPECT_FALSE( isResident( info.mipTailPage ) );

    EXPECT_EQ( requestResources( { pageResourceId( info.mipTailPage ) } ).numTasksTotal(), 1 );
    EXPECT_TRUE( isResident( info.mipTailPage ) );

    // One readMipLevel() for each of the levels 1 to 8, on a thread of the loader.
    ASSERT_NO_FATAL_FAILURE( expectOneReadOfEachTailLevel( *image, info, info.mipCount() ) );
    for( const LevelAndTileImage::LevelRead& read : image->levelReads() )
        EXPECT_NE( read.thread, std::this_thread::get_id() ) << "a worker of the loader reads level " << read.level;
    EXPECT_EQ( image->tileReads(), 0u ) << "the mip tail needs no tile";
    ASSERT_NO_FATAL_FAILURE( expectTheTexelsOfTheTailLevels( *image, info ) );

    // The mip tail stays resident: a second request has nothing to do and reads nothing.
    EXPECT_EQ( requestResources( { pageResourceId( info.mipTailPage ) } ).numTasksTotal(), 0 );
    EXPECT_EQ( image->levelReads().size(), 8u );

    // Level 0 is before the mip tail. Its 3 x 2 tiles of 128 x 128 texels come from readTile(), with no call of
    // readMipLevel(). The first texel of the tile ( 2, 1 ) is the texel ( 256, 128 ) of the level.
    ASSERT_EQ( info.tileWidth(), 128u );
    ASSERT_EQ( info.tileHeight(), 128u );
    const std::vector<uint32_t> tiles = loadLevel0( info );
    ASSERT_EQ( tiles.size(), 6u );
    for( uint32_t pageId : tiles )
        EXPECT_TRUE( isResident( pageId ) ) << "page " << pageId;
    EXPECT_EQ( image->tileReads(), 6u );
    EXPECT_EQ( image->levelReads().size(), 8u );
    const std::vector<uint8_t> tile = readPage( tilePageId( info, 0, 2, 1 ), LevelAndTileImage::Channels );
    for( uint32_t channel = 0; channel < LevelAndTileImage::Channels; ++channel )
        EXPECT_EQ( tile[channel], LevelAndTileImage::texel( 0, 256, 128, channel ) ) << "channel " << channel;

    const Statistics statistics = loader_->getStatistics();
    EXPECT_EQ( statistics.numFailedReads, 0u );
    EXPECT_EQ( statistics.numFailedRequests, 0u );
    EXPECT_EQ( statistics.numTilesRead, 6u );
}

// The same image with VmmOptions::preloadTextures. launchPrepare() reads the mip tail through the default
// readMipTail(), on the thread and with the stream of its caller.
TEST_F( VmmRequestTest, ThePreloadReadsTheMipTailOfAnImageWithNoReadMipTailOnTheThreadOfTheCaller )
{
    Options options             = defaultOptions();
    options.vmm.preloadTextures = true;
    createLoader( options );
    const auto     image   = levelAndTileImage();
    const uint32_t texture = loader_->createTexture( image, TextureDescriptor{} );
    EXPECT_FALSE( image->isOpen() ) << "createTexture() makes no call of the source";
    EXPECT_TRUE( image->levelReads().empty() );

    loader_->launchPrepare( stream_, block_ );
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_TRUE( image->isOpen() );
    const DeviceTextureInfo info = readTextureInfo( texture );
    ASSERT_TRUE( info.isLoaded() );
    ASSERT_NO_FATAL_FAILURE( expectTheLayoutOfTheLevelAndTileImage( info ) );
    ASSERT_TRUE( isResident( info.mipTailPage ) );

    ASSERT_NO_FATAL_FAILURE( expectOneReadOfEachTailLevel( *image, info, info.mipCount() ) );
    for( const LevelAndTileImage::LevelRead& read : image->levelReads() )
        EXPECT_EQ( read.thread, std::this_thread::get_id() ) << "the caller of launchPrepare() reads level " << read.level;
    EXPECT_EQ( image->tileReads(), 0u );
    ASSERT_NO_FATAL_FAILURE( expectTheTexelsOfTheTailLevels( *image, info ) );
    EXPECT_EQ( loader_->getStatistics().numFailedReads, 0u );
}

// A level of the mip tail whose read fails. The default readMipTail() returns false at that level and reads no level
// after it. The loader then makes the whole mip tail zero, also the levels that the default read before the failure.
// The mip tail is resident, so no launch requests it again, and the failed read counts one time.
TEST_F( VmmRequestTest, ALevelThatFailsInTheDefaultReadMipTailMakesTheWholeMipTailZero )
{
    createLoader( defaultOptions() );
    const auto image = levelAndTileImage();
    image->failLevel( 3 );
    const DeviceTextureInfo info = loadTextureInfo( loader_->createTexture( image, TextureDescriptor{} ) );
    ASSERT_NO_FATAL_FAILURE( expectTheLayoutOfTheLevelAndTileImage( info ) );

    EXPECT_EQ( requestResources( { pageResourceId( info.mipTailPage ) } ).numTasksTotal(), 1 );
    EXPECT_TRUE( isResident( info.mipTailPage ) );

    // The reads of the levels 1, 2 and 3, and none after the level that failed.
    ASSERT_NO_FATAL_FAILURE( expectOneReadOfEachTailLevel( *image, info, 4 ) );
    EXPECT_EQ( pageValue( info.mipTailPage ), 0 ) << "each byte of the page of the mip tail is zero";

    const Statistics statistics = loader_->getStatistics();
    EXPECT_EQ( statistics.numFailedReads, 1u );
    EXPECT_EQ( statistics.numFailedRequests, 0u );

    // The mip tail stays resident and zero: a second request has nothing to do and reads nothing.
    EXPECT_EQ( requestResources( { pageResourceId( info.mipTailPage ) } ).numTasksTotal(), 0 );
    EXPECT_EQ( image->levelReads().size(), 3u );
    EXPECT_EQ( loader_->getStatistics().numFailedReads, 1u );
}

TEST_F( VmmRequestTest, RequestsOutsideAnyTextureAreDropped )
{
    createLoader( defaultOptions() );
    const auto     image   = tilesImage();
    const uint32_t texture = loader_->createTexture( image, TextureDescriptor{} );

    // A page before its texture's metadata is loaded belongs to no level yet.
    requestResources( { pageResourceId( 0 ) } );
    EXPECT_FALSE( isResident( 0 ) );
    EXPECT_EQ( image->getNumTilesRead(), 0u );

    // A texture that does not exist, and a page no texture reaches.
    requestResources( { textureInfoResourceId( 5 ), pageResourceId( options_.vmm.maxVirtualPages - 1 ) } );
    EXPECT_FALSE( isResourceResident( textureInfoResourceId( 5 ) ) );
    EXPECT_FALSE( isResident( options_.vmm.maxVirtualPages - 1 ) );

    // Once the metadata is there, the page is a tile.
    const DeviceTextureInfo info = loadTextureInfo( texture );
    EXPECT_EQ( info.getMipLevel( 0 ).startPage, 0u );
    requestResources( { pageResourceId( 0 ) } );
    EXPECT_TRUE( isResident( 0 ) );
    EXPECT_EQ( readPage( 0, 4 ), TestImage::tileMarker( 0, 0, 0 ) );

    // A page past the texture's levels is dropped too.
    requestResources( { pageResourceId( info.mipTailPage + 1 ) } );
    EXPECT_FALSE( isResident( info.mipTailPage + 1 ) );
}

TEST_F( VmmRequestTest, ResidentResourcesAreNotRequestedAgain )
{
    createLoader( defaultOptions() );
    const auto                  image = tilesImage();
    const DeviceTextureInfo     info  = loadTextureInfo( loader_->createTexture( image, TextureDescriptor{} ) );
    const std::vector<uint32_t> pages = loadLevel0( info );
    EXPECT_EQ( image->getNumTilesRead(), 16u );

    std::vector<uint32_t> resources{ textureInfoResourceId( 0 ) };
    for( uint32_t pageId : pages )
        resources.push_back( pageResourceId( pageId ) );
    const Ticket ticket = requestResources( resources );
    EXPECT_EQ( ticket.numTasksTotal(), 0 );
    EXPECT_EQ( image->getNumTilesRead(), 16u );
}

TEST_F( VmmRequestTest, PassProcessesAtMostMaxRequests )
{
    Options options     = defaultOptions();
    options.maxRequests = 4;
    createLoader( options );
    EXPECT_EQ( context_.requestedResources.len, 4u );

    const auto              image = tilesImage();
    const DeviceTextureInfo info  = loadTextureInfo( loader_->createTexture( image, TextureDescriptor{} ) );
    std::vector<uint32_t>   resources;
    for( uint32_t y = 0; y < 4; ++y )
        for( uint32_t x = 0; x < 4; ++x )
            resources.push_back( pageResourceId( tilePageId( info, 0, x, y ) ) );

    const Ticket first = requestResources( resources );
    EXPECT_EQ( first.numTasksTotal(), 4 );
    EXPECT_EQ( first.numTasksRemaining(), 0 );
    EXPECT_EQ( image->getNumTilesRead(), 4u );

    uint32_t passes = 1;
    while( requestResources( resources ).numTasksTotal() > 0 )
    {
        ++passes;
        ASSERT_LE( passes, 8u );
    }
    EXPECT_EQ( passes, 4u );
    EXPECT_EQ( image->getNumTilesRead(), 16u );
    for( uint32_t y = 0; y < 4; ++y )
        for( uint32_t x = 0; x < 4; ++x )
            EXPECT_EQ( readPage( tilePageId( info, 0, x, y ), 4 ), TestImage::tileMarker( 0, x, y ) );
}

// The ids of one image source share the image: the two records have the same pages, and a tile has one read, one
// page and one mapping. A tile that one id requested is resident for the other.
// Before L16 the name of the test was TexturesOfOneImageLoadTheirOwnPages: each id had pages of its own.
TEST_F( VmmRequestTest, TexturesOfOneImageShareTheirPages )
{
    createLoader( defaultOptions() );
    const auto              image = tilesImage();
    const DeviceTextureInfo a     = loadTextureInfo( loader_->createTexture( image, TextureDescriptor{} ) );
    const DeviceTextureInfo b     = loadTextureInfo( loader_->createTexture( image, TextureDescriptor{} ) );
    EXPECT_EQ( a.getMipLevel( 0 ).startPage, b.getMipLevel( 0 ).startPage );
    EXPECT_TRUE( haveTheSameImage( a, b ) );

    EXPECT_EQ( loadTile( a, 0, 1, 1 ), TestImage::tileMarker( 0, 1, 1 ) );
    EXPECT_TRUE( isResident( tilePageId( b, 0, 1, 1 ) ) ) << "the tile that the first id loaded is resident for the "
                                                             "second";
    EXPECT_EQ( requestResources( { pageResourceId( tilePageId( b, 0, 1, 1 ) ) } ).numTasksTotal(), 0 );
    EXPECT_EQ( loadTile( b, 0, 1, 1 ), TestImage::tileMarker( 0, 1, 1 ) );
    EXPECT_EQ( image->getNumTilesRead(), 1u );
    EXPECT_EQ( impl_->physicalPageCount(), 1u );
    EXPECT_EQ( impl_->pageAllocationCount(), 1u );
    EXPECT_FALSE( isResident( tilePageId( a, 0, 0, 0 ) ) );
}

}  // namespace hip_demand::vmm::test
