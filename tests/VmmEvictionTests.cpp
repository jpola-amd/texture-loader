// SPDX-License-Identifier: MIT
// Tests for the VMM loader's memory budget (Options::maxTextureBytes): the eviction of tile pages that keeps to it,
// what happens when the tiles a launch reads do not fit, and tiles that cannot be read.

#include "VmmLoaderTestUtils.h"
#include <DemandLoading/vmm/Lru.h>

namespace hip_demand::vmm::test {

namespace {

constexpr size_t pageBytes = PageSystem::PAGE_BYTES;

// An image whose tiles cannot be read.
class UnreadableImage : public TestImage
{
  public:
    using TestImage::TestImage;
    bool readTile( char*, unsigned int, const Tile&, hipStream_t ) override { return false; }
};

class VmmEvictionTest : public VmmLoaderTest
{
  protected:
    static Options evictionOptions( uint32_t budgetPages, bool coalesceWhiteBlackTiles = false )
    {
        Options options                     = defaultOptions();
        options.maxTextureBytes             = pagesToBytes( budgetPages );
        options.enableEviction              = true;
        options.vmm.maxEvictedPages         = 64;
        options.vmm.coalesceWhiteBlackTiles = coalesceWhiteBlackTiles;
        return options;
    }

    uint32_t residentCount( const std::vector<uint32_t>& pageIds )
    {
        return static_cast<uint32_t>( std::count_if( pageIds.begin(), pageIds.end(), [&]( uint32_t pageId ) { return isResident( pageId ); } ) );
    }

    std::vector<uint32_t> resourceIds( const std::vector<uint32_t>& pageIds ) const
    {
        std::vector<uint32_t> ids;
        for( uint32_t pageId : pageIds )
            ids.push_back( pageResourceId( pageId ) );
        return ids;
    }

    // A 1024x1024 texture of 16 tiles, all loaded.
    std::vector<uint32_t> loadSixteenTiles( uint8_t value = 0xAA )
    {
        image_                      = std::make_shared<TestImage>( 1024, 1024, 1, true, value );
        const uint32_t texture      = loader_->createTexture( image_, TextureDescriptor{} );
        info_                       = loadTextureInfo( texture );
        std::vector<uint32_t> pages = loadLevel0( info_ );
        EXPECT_EQ( pages.size(), 16u );
        EXPECT_EQ( residentCount( pages ), 16u );
        return pages;
    }

    // A 256x256 texture, one page, with its metadata loaded. Returns its page.
    uint32_t createOnePageTexture( uint8_t value )
    {
        const uint32_t          texture = loader_->createTexture( std::make_shared<TestImage>( 256, 256, 1, true, value ), TextureDescriptor{} );
        const DeviceTextureInfo info    = loadTextureInfo( texture );
        return tilePageId( info, 0, 0, 0 );
    }

    std::shared_ptr<TestImage> image_;
    DeviceTextureInfo          info_{};
};

}  // namespace

// --- the budget in bytes ---

// No fixture: the conversion needs no device.
TEST( VmmBudget, BytesBecomePagesRoundedDown )
{
    static_assert( sizeof( size_t ) >= 8, "the test gives budgets of 2^48 bytes and more" );
    static_assert( std::is_same_v<decltype( DemandTextureLoaderImpl::Budget::pages ), uint64_t> );
    const auto budgetOf = []( size_t bytes ) {
        Options options{};
        options.backend         = Backend::Vmm;
        options.maxTextureBytes = bytes;
        return DemandTextureLoaderImpl::budgetOf( options );
    };

    // Zero is no limit, and it is the default.
    EXPECT_EQ( Options{}.maxTextureBytes, 0u );
    EXPECT_FALSE( budgetOf( 0 ).limited );
    EXPECT_EQ( budgetOf( 0 ).pages, 0u );

    // One page and more: the bytes divided by 65,536, rounded down.
    struct Case
    {
        size_t   bytes;
        uint64_t pages;
    };
    for( const Case& expected : { Case{ 65536, 1 }, Case{ 65537, 1 }, Case{ 131071, 1 }, Case{ 131072, 2 },
                                  Case{ 16 * pageBytes + 65535, 16 }, Case{ size_t{ 1024 } << 20, 16384 } } )
    {
        SCOPED_TRACE( testing::Message() << expected.bytes << " bytes" );
        EXPECT_TRUE( budgetOf( expected.bytes ).limited );
        EXPECT_EQ( budgetOf( expected.bytes ).pages, expected.pages );
    }

    // Above zero and below one page: an error. Rounded down it is no page, and it must not become "no limit".
    for( size_t bytes : { size_t{ 1 }, size_t{ 4096 }, size_t{ 65535 } } )
    {
        SCOPED_TRACE( testing::Message() << bytes << " bytes" );
        try
        {
            budgetOf( bytes );
            ADD_FAILURE() << "the budget was accepted";
        }
        catch( const std::invalid_argument& error )
        {
            const std::string text = error.what();
            EXPECT_NE( text.find( "Options::maxTextureBytes" ), std::string::npos ) << text;
            EXPECT_NE( text.find( std::to_string( bytes ) ), std::string::npos ) << text;
        }
    }

    // Each other value above zero is a limit, also one that no device can reach. 4,294,967,295 pages was the
    // "no limit" value of the page count of 32 bits that the loader had before.
    const size_t oldNoLimit = size_t{ 0xFFFFFFFFu } * pageBytes;
    EXPECT_TRUE( budgetOf( oldNoLimit ).limited );
    EXPECT_EQ( budgetOf( oldNoLimit ).pages, uint64_t{ 4294967295u } );
    EXPECT_TRUE( budgetOf( size_t{ 1 } << 48 ).limited );
    EXPECT_EQ( budgetOf( size_t{ 1 } << 48 ).pages, uint64_t{ 1 } << 32 );
    EXPECT_TRUE( budgetOf( SIZE_MAX ).limited );
    EXPECT_EQ( budgetOf( SIZE_MAX ).pages, ( uint64_t{ 1 } << 48 ) - 1 );
}

// The creation refuses a budget above zero and below one page, with the exception of a wrong option.
TEST_F( VmmEvictionTest, ABudgetBelowOnePageIsRefused )
{
    for( size_t bytes : { size_t{ 1 }, size_t{ 65535 } } )
    {
        SCOPED_TRACE( testing::Message() << bytes << " bytes" );
        Options options         = evictionOptions( 16 );
        options.maxTextureBytes = bytes;
        EXPECT_THROW( DemandTextureLoader loader( options ), std::invalid_argument );
    }
}

// The loader keeps the budget in pages: the bytes divided by the page size, rounded down. Three textures of one page
// each are requested one after the other. Each one becomes resident, and the loader evicts for it when the pages of
// the budget are in use.
TEST_F( VmmEvictionTest, TheBudgetInBytesIsKeptInPagesRoundedDown )
{
    struct Case
    {
        size_t   bytes;
        uint32_t pages;
    };
    for( const Case& expected : { Case{ pageBytes, 1 }, Case{ 2 * pageBytes - 1, 1 }, Case{ 2 * pageBytes, 2 },
                                  Case{ 3 * pageBytes - 1, 2 }, Case{ 3 * pageBytes, 3 } } )
    {
        SCOPED_TRACE( testing::Message() << expected.bytes << " bytes" );
        Options options         = evictionOptions( 0 );
        options.maxTextureBytes = expected.bytes;
        createLoader( options );
        EXPECT_TRUE( impl_->budget().limited );
        EXPECT_EQ( impl_->budget().pages, expected.pages );

        std::vector<uint32_t> pages;
        for( uint8_t value : { uint8_t{ 0x11 }, uint8_t{ 0x22 }, uint8_t{ 0x33 } } )
        {
            pages.push_back( createOnePageTexture( value ) );
            requestUntilResident( { pageResourceId( pages.back() ) } );
            EXPECT_TRUE( isResident( pages.back() ) ) << "texture " << pages.size();
            EXPECT_EQ( pageValue( pages.back() ), value ) << "texture " << pages.size();
        }
        EXPECT_EQ( residentCount( pages ), expected.pages );
        const Statistics stats = loader_->getStatistics();
        EXPECT_EQ( stats.residentTileBytes, expected.pages * pageBytes );
        EXPECT_EQ( stats.peakResidentTileBytes, expected.pages * pageBytes );
        EXPECT_EQ( stats.numEvictions, 3u - expected.pages );
        EXPECT_FALSE( stats.budgetExhausted );
    }
}

// With the budget 0 the loader has no limit: nothing is evicted and no request is refused, also with a strict limit.
TEST_F( VmmEvictionTest, ABudgetOfZeroBytesIsNoLimit )
{
    Options options                 = evictionOptions( 0 );
    options.vmm.strictPhysicalLimit = true;
    ASSERT_EQ( options.maxTextureBytes, 0u );
    createLoader( options );
    EXPECT_FALSE( impl_->budget().limited );

    const std::vector<uint32_t> pages     = loadSixteenTiles();
    const uint32_t              otherPage = createOnePageTexture( 0xBB );
    requestResources( { pageResourceId( otherPage ) } );
    EXPECT_TRUE( isResident( otherPage ) );
    for( uint32_t pass = 0; pass < 8; ++pass )
        runPass();
    EXPECT_EQ( residentCount( pages ), 16u );
    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numEvictions, 0u );
    EXPECT_EQ( stats.numDeniedRequests, 0u );
    EXPECT_FALSE( stats.budgetExhausted );
    EXPECT_EQ( stats.residentTileBytes, 17 * pageBytes );
}

// The VMM loader ignores Options::hardware. With minResidentFrames at its largest value the hardware loader evicts
// no texture. The VMM loader evicts as with each other value.
TEST_F( VmmEvictionTest, TheVmmLoaderIgnoresTheHardwareOptions )
{
    for( uint32_t minResidentFrames : { HardwareOptions{}.minResidentFrames, 0u, UINT32_MAX } )
    {
        SCOPED_TRACE( testing::Message() << "hardware.minResidentFrames " << minResidentFrames );
        Options options                    = evictionOptions( 1 );
        options.hardware.minResidentFrames = minResidentFrames;
        createLoader( options );
        const uint32_t first = createOnePageTexture( 0x11 );
        requestResources( { pageResourceId( first ) } );
        ASSERT_TRUE( isResident( first ) );

        // The budget is one page. The first pass for the second texture picks the first one as the victim, and the
        // second pass maps the page.
        const uint32_t second = createOnePageTexture( 0x22 );
        requestResources( { pageResourceId( second ) } );
        EXPECT_FALSE( isResident( second ) );
        requestResources( { pageResourceId( second ) } );
        EXPECT_TRUE( isResident( second ) );
        EXPECT_FALSE( isResident( first ) );
        EXPECT_EQ( loader_->getStatistics().numEvictions, 1u );
        EXPECT_EQ( loader_->getStatistics().residentTileBytes, pageBytes );
    }
}

TEST_F( VmmEvictionTest, NothingIsEvictedWhileTheBudgetHasRoom )
{
    createLoader( evictionOptions( 4096 ) );
    EXPECT_NE( context_.lru.ptr, nullptr );
    EXPECT_EQ( context_.evictionCandidates.len, 64u );
    EXPECT_TRUE( context_.requestIfResident );

    const std::vector<uint32_t> pages = loadSixteenTiles();
    for( uint32_t pageId : pages )
        EXPECT_EQ( lruValue( pageId ), 0u ) << "page " << pageId;

    for( uint32_t pass = 0; pass < 8; ++pass )
        runPass();
    for( uint32_t pageId : pages )
    {
        EXPECT_GE( lruValue( pageId ), 1u ) << "page " << pageId;
        EXPECT_TRUE( isResident( pageId ) ) << "page " << pageId;
    }
    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numEvictions, 0u );
    EXPECT_EQ( stats.numDeniedRequests, 0u );
    EXPECT_EQ( stats.residentTileBytes, 16 * pageBytes );
}

TEST_F( VmmEvictionTest, AnUnreadTileMakesRoomForARequest )
{
    createLoader( evictionOptions( 16 ) );
    const std::vector<uint32_t> pages     = loadSixteenTiles();
    const uint32_t              otherPage = createOnePageTexture( 0xBB );
    EXPECT_EQ( residentCount( pages ), 16u ) << "a pass with room evicts nothing";

    // The budget is full. The pass picks a victim among the tiles its launch did not read and puts the request off.
    requestResources( { pageResourceId( otherPage ) } );
    EXPECT_FALSE( isResident( otherPage ) );
    EXPECT_EQ( residentCount( pages ), 16u ) << "the victim stays resident until the next launch is prepared";
    EXPECT_EQ( loader_->getStatistics().numDeniedRequests, 1u );
    EXPECT_FALSE( loader_->getStatistics().budgetExhausted );

    // The next pass finds the victim gone and its page free.
    requestResources( { pageResourceId( otherPage ) } );
    EXPECT_TRUE( isResident( otherPage ) );
    EXPECT_EQ( pageValue( otherPage ), 0xBB );
    EXPECT_EQ( residentCount( pages ), 15u );

    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numEvictions, 1u );
    EXPECT_EQ( stats.numDeniedRequests, 1u );
    EXPECT_EQ( impl_->physicalPageCount(), 16u ) << "the evicted page was reused";
    EXPECT_EQ( stats.residentTileBytes, 16 * pageBytes );
    EXPECT_EQ( stats.peakResidentTileBytes, 16 * pageBytes );
    EXPECT_EQ( stats.bytesTransferredToDevice, 17 * pageBytes );
}

TEST_F( VmmEvictionTest, TheTileUnreadForLongestGoesFirst )
{
    createLoader( evictionOptions( 16 ) );
    const std::vector<uint32_t> pages     = loadSixteenTiles();
    const uint32_t              otherPage = createOnePageTexture( 0xBB );

    // The second half goes unread for some launches.
    const std::vector<uint32_t> recent( pages.begin(), pages.begin() + 8 );
    const std::vector<uint32_t> old( pages.begin() + 8, pages.end() );
    for( uint32_t pass = 0; pass < 5; ++pass )
        requestResources( resourceIds( recent ) );
    for( uint32_t pageId : recent )
        EXPECT_EQ( lruValue( pageId ), 0u ) << "page " << pageId;
    for( uint32_t pageId : old )
        EXPECT_GE( lruValue( pageId ), 2u ) << "page " << pageId;

    requestResources( { pageResourceId( otherPage ) } );
    requestResources( { pageResourceId( otherPage ) } );
    EXPECT_TRUE( isResident( otherPage ) );
    EXPECT_EQ( residentCount( recent ), 8u );
    EXPECT_EQ( residentCount( old ), 7u );
}

TEST_F( VmmEvictionTest, EvictedTilesAreReadAgainWhenRequested )
{
    createLoader( evictionOptions( 16 ) );
    const std::vector<uint32_t> pages     = loadSixteenTiles();
    const uint32_t              otherPage = createOnePageTexture( 0xBB );
    EXPECT_EQ( image_->getNumTilesRead(), 16u );

    requestResources( { pageResourceId( otherPage ) } );
    requestResources( { pageResourceId( otherPage ) } );
    const auto evicted = std::find_if( pages.begin(), pages.end(), [&]( uint32_t pageId ) { return !isResident( pageId ); } );
    ASSERT_NE( evicted, pages.end() );

    // The evicted tile comes back into its own page, for which another tile leaves.
    requestUntilResident( { pageResourceId( *evicted ) } );
    EXPECT_TRUE( isResident( *evicted ) );
    EXPECT_EQ( pageValue( *evicted ), 0xAA );
    EXPECT_EQ( image_->getNumTilesRead(), 17u );
    EXPECT_EQ( loader_->getStatistics().numEvictions, 2u );
    EXPECT_EQ( impl_->physicalPageCount(), 16u );
}

TEST_F( VmmEvictionTest, TilesTheLaunchReadAreNotEvictedAndTheBudgetIsExceeded )
{
    createLoader( evictionOptions( 16 ) );
    const std::vector<uint32_t> pages     = loadSixteenTiles();
    const uint32_t              otherPage = createOnePageTexture( 0xBB );

    // The launch reads all sixteen tiles and asks for one more: nothing can go, so the tile is mapped beyond the budget.
    std::vector<uint32_t> everything = resourceIds( pages );
    everything.push_back( pageResourceId( otherPage ) );
    requestResources( everything );
    EXPECT_TRUE( isResident( otherPage ) );
    EXPECT_EQ( residentCount( pages ), 16u );
    Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numDeniedRequests, 0u );
    EXPECT_EQ( stats.numEvictions, 0u );
    EXPECT_FALSE( stats.budgetExhausted );
    EXPECT_EQ( stats.residentTileBytes, 17 * pageBytes );
    EXPECT_EQ( stats.peakResidentTileBytes, 17 * pageBytes );

    // Once the launch reads fewer tiles, the excess goes without a request asking for room.
    requestResources( { pageResourceId( otherPage ) } );
    requestResources( { pageResourceId( otherPage ) } );
    EXPECT_TRUE( isResident( otherPage ) );
    EXPECT_EQ( residentCount( pages ), 15u );
}

TEST_F( VmmEvictionTest, AStrictLimitRefusesWhatDoesNotFit )
{
    Options options                 = evictionOptions( 16 );
    options.vmm.strictPhysicalLimit = true;
    createLoader( options );
    const std::vector<uint32_t> pages     = loadSixteenTiles();
    const uint32_t              otherPage = createOnePageTexture( 0xBB );

    std::vector<uint32_t> everything = resourceIds( pages );
    everything.push_back( pageResourceId( otherPage ) );
    for( uint32_t pass = 0; pass < 3; ++pass )
        requestResources( everything );
    EXPECT_FALSE( isResident( otherPage ) );
    EXPECT_EQ( residentCount( pages ), 16u );
    Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numDeniedRequests, 3u );
    EXPECT_TRUE( stats.budgetExhausted );
    EXPECT_EQ( stats.peakResidentTileBytes, 16 * pageBytes );

    // A launch that reads less leaves tiles to evict.
    requestResources( { pageResourceId( otherPage ) } );
    EXPECT_FALSE( loader_->getStatistics().budgetExhausted );
    requestResources( { pageResourceId( otherPage ) } );
    EXPECT_TRUE( isResident( otherPage ) );
    EXPECT_EQ( residentCount( pages ), 15u );
    EXPECT_EQ( loader_->getStatistics().peakResidentTileBytes, 16 * pageBytes );
}

TEST_F( VmmEvictionTest, MipTailIsEvictedLikeATile )
{
    createLoader( evictionOptions( 1 ) );
    const uint32_t          texture = loader_->createTexture( std::make_shared<TestImage>( 1024, 1024, 11, true, 0xAA ), TextureDescriptor{} );
    const DeviceTextureInfo info    = loadTextureInfo( texture );
    ASSERT_NE( info.mipTailPage, INVALID_PAGE );
    ASSERT_GT( info.mipTailFirstLevel(), 0u );
    requestResources( { pageResourceId( info.mipTailPage ) } );
    ASSERT_TRUE( isResident( info.mipTailPage ) );

    const uint32_t tile = tilePageId( info, 0, 0, 0 );
    requestResources( { pageResourceId( tile ) } );
    requestResources( { pageResourceId( tile ) } );
    EXPECT_TRUE( isResident( tile ) );
    EXPECT_FALSE( isResident( info.mipTailPage ) );
    // The texture's metadata is never evicted.
    EXPECT_TRUE( isResourceResident( textureInfoResourceId( texture ) ) );
    EXPECT_TRUE( readTextureInfo( texture ).isLoaded() );
}

TEST_F( VmmEvictionTest, SharedWhiteBlackPageSurvivesTheEvictionOfItsTiles )
{
    createLoader( evictionOptions( 2, true ) );
    const std::vector<uint32_t> white = loadSixteenTiles( 255 );
    ASSERT_EQ( impl_->physicalPageCount(), 1u );
    ASSERT_EQ( impl_->whiteBlackTileCount(), 1u );
    const uint32_t greyPage = createOnePageTexture( 128 );
    requestResources( { pageResourceId( greyPage ) } );
    ASSERT_TRUE( isResident( greyPage ) );
    ASSERT_EQ( impl_->physicalPageCount(), 2u );

    // A third page needs room. Evicting a white tile frees none, as the tiles share one retained page.
    const uint32_t otherPage = createOnePageTexture( 0x55 );
    requestUntilResident( { pageResourceId( otherPage ) }, 40 );
    EXPECT_TRUE( isResident( otherPage ) );
    EXPECT_EQ( pageValue( otherPage ), 0x55 );
    EXPECT_FALSE( isResident( greyPage ) );
    EXPECT_EQ( impl_->whiteBlackTileCount(), 1u );

    // The white tiles join their page again.
    requestUntilResident( resourceIds( white ), 40 );
    for( uint32_t pageId : white )
    {
        EXPECT_TRUE( isResident( pageId ) ) << "page " << pageId;
        EXPECT_EQ( pageValue( pageId ), 255 ) << "page " << pageId;
    }
    EXPECT_EQ( impl_->whiteBlackTileCount(), 1u );
}

TEST_F( VmmEvictionTest, WithoutEvictionTheBudgetIsExceeded )
{
    Options options             = evictionOptions( 16 );
    options.vmm.maxEvictedPages = 0;
    createLoader( options );
    EXPECT_EQ( context_.lru.ptr, nullptr );
    EXPECT_EQ( context_.evictionCandidates.len, 0u );
    EXPECT_FALSE( context_.requestIfResident );

    const std::vector<uint32_t> pages     = loadSixteenTiles();
    const uint32_t              otherPage = createOnePageTexture( 0xBB );
    requestResources( { pageResourceId( otherPage ) } );
    EXPECT_TRUE( isResident( otherPage ) );
    for( uint32_t pass = 0; pass < 8; ++pass )
        runPass();
    EXPECT_EQ( residentCount( pages ), 16u );
    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numEvictions, 0u );
    EXPECT_EQ( stats.residentTileBytes, 17 * pageBytes );
}

TEST_F( VmmEvictionTest, ATileThatCannotBeReadIsResidentAndReadsAsZero )
{
    createLoader( defaultOptions() );
    const uint32_t              texture = loader_->createTexture( std::make_shared<UnreadableImage>( 1024, 1024, 1, true, 0xAA ), TextureDescriptor{} );
    const std::vector<uint32_t> pages   = loadLevel0( loadTextureInfo( texture ) );
    ASSERT_EQ( pages.size(), 16u );
    for( uint32_t pageId : pages )
    {
        EXPECT_TRUE( isResident( pageId ) ) << "page " << pageId;
        EXPECT_EQ( pageValue( pageId ), 0 ) << "page " << pageId;
    }
    EXPECT_EQ( loader_->getStatistics().numFailedReads, 16u );

    // Resident tiles are not requested again.
    EXPECT_EQ( requestResources( resourceIds( pages ) ).numTasksTotal(), 0 );
}

// --- two ids of one image source ---

// The budget counts pages, and a tile that two ids share is one page. Here two ids of one image read the same 16
// tiles in one launch, with a budget of 16 pages and a strict limit: each tile fits, nothing is evicted and no
// request is refused. With pages of its own for each id, the launch would need 32 pages.
TEST_F( VmmEvictionTest, TheBudgetCountsTheSharedPagesOneTime )
{
    Options options                 = evictionOptions( 16 );
    options.vmm.strictPhysicalLimit = true;
    createLoader( options );
    const auto              image = std::make_shared<TestImage>( 1024, 1024, 1, true, 0xAA );
    const DeviceTextureInfo a     = loadTextureInfo( loader_->createTexture( image, TextureDescriptor{} ) );
    const DeviceTextureInfo b     = loadTextureInfo( loader_->createTexture( image, TextureDescriptor{} ) );

    // The tiles of the level 0 through the record of each id.
    std::vector<uint32_t> pages, resources;
    for( const DeviceTextureInfo* info : { &a, &b } )
    {
        for( uint32_t y = 0; y < 4; ++y )
        {
            for( uint32_t x = 0; x < 4; ++x )
            {
                pages.push_back( tilePageId( *info, 0, x, y ) );
                resources.push_back( pageResourceId( pages.back() ) );
            }
        }
    }
    ASSERT_EQ( pages.size(), 32u );
    EXPECT_EQ( requestResources( resources ).numTasksTotal(), 16 ) << "one request for each tile";
    EXPECT_EQ( residentCount( pages ), 32u ) << "each tile is resident through each id";

    // More launches that read the tiles through both ids.
    for( uint32_t pass = 0; pass < 4; ++pass )
        EXPECT_EQ( requestResources( resources ).numTasksTotal(), 0 ) << "pass " << pass;
    EXPECT_EQ( residentCount( pages ), 32u );
    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.residentTileBytes, 16 * pageBytes );
    EXPECT_EQ( stats.peakResidentTileBytes, 16 * pageBytes );
    EXPECT_EQ( stats.numEvictions, 0u );
    EXPECT_EQ( stats.numDeniedRequests, 0u );
    EXPECT_FALSE( stats.budgetExhausted );
    EXPECT_EQ( impl_->physicalPageCount(), 16u );
    EXPECT_EQ( image->getNumTilesRead(), 16u );
    for( uint32_t pageId : pages )
        EXPECT_EQ( pageValue( pageId ), 0xAA ) << "page " << pageId;
}

// A tile that the last launch read through one id is no victim: the page has one reference bit and one LRU value,
// for each id. Here the first id loaded 16 tiles, and the budget is full. The launches then read 15 of them
// through the second id only, and ask for a tile of another texture. The victim is the one tile that no id read.
TEST_F( VmmEvictionTest, ATileThatTheOtherIdReadIsNotEvicted )
{
    createLoader( evictionOptions( 16 ) );
    const auto                  image = std::make_shared<TestImage>( 1024, 1024, 1, true, 0xAA );
    const DeviceTextureInfo     a     = loadTextureInfo( loader_->createTexture( image, TextureDescriptor{} ) );
    const DeviceTextureInfo     b     = loadTextureInfo( loader_->createTexture( image, TextureDescriptor{} ) );
    const std::vector<uint32_t> pages = loadLevel0( a );
    ASSERT_EQ( residentCount( pages ), 16u );
    const uint32_t otherPage = createOnePageTexture( 0xBB );

    // Each tile but the last one, through the record of the second id, and the tile of the other texture.
    const uint32_t        unread = tilePageId( b, 0, 3, 3 );
    std::vector<uint32_t> readThroughB, resources;
    for( uint32_t y = 0; y < 4; ++y )
    {
        for( uint32_t x = 0; x < 4; ++x )
        {
            if( tilePageId( b, 0, x, y ) != unread )
                readThroughB.push_back( tilePageId( b, 0, x, y ) );
        }
    }
    ASSERT_EQ( readThroughB.size(), 15u );
    resources = resourceIds( readThroughB );
    resources.push_back( pageResourceId( otherPage ) );

    // The budget is full: the pass picks its victim and puts the request off. The next pass maps the page.
    requestResources( resources );
    EXPECT_FALSE( isResident( otherPage ) );
    requestResources( resources );
    EXPECT_TRUE( isResident( otherPage ) );
    EXPECT_EQ( pageValue( otherPage ), 0xBB );
    EXPECT_EQ( residentCount( readThroughB ), 15u ) << "a tile that the second id read was evicted";
    EXPECT_FALSE( isResident( unread ) );
    EXPECT_FALSE( isResident( tilePageId( a, 0, 3, 3 ) ) ) << "the tile is gone for the first id too";
    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numEvictions, 1u );
    EXPECT_EQ( stats.numDeniedRequests, 1u );
    EXPECT_EQ( stats.residentTileBytes, 16 * pageBytes );

    // The first id requests the tile again, and the loader reads it again.
    resources.push_back( pageResourceId( tilePageId( a, 0, 3, 3 ) ) );
    requestUntilResident( resources );
    EXPECT_TRUE( isResident( unread ) );
    EXPECT_EQ( pageValue( unread ), 0xAA );
    EXPECT_EQ( image->getNumTilesRead(), 17u );
}

}  // namespace hip_demand::vmm::test