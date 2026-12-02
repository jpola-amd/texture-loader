// SPDX-License-Identifier: MIT
// Tests for the runs of pages of the VMM loader: without a memory budget, the tiles of one pass whose pages are next
// to each other get one physical allocation and one mapping.

#include "VmmLoaderTestUtils.h"

namespace hip_demand::vmm::test {

namespace {

constexpr size_t pageBytes = PageSystem::PAGE_BYTES;

class VmmPageRunTest : public VmmLoaderTest
{
  protected:
    // No budget, and enough workers to ask for the pages of one run at the same time.
    static Options unlimitedOptions()
    {
        Options options         = defaultOptions();
        options.maxTextureBytes = 0;
        options.maxThreads      = 8;
        return options;
    }

    // A 1024x1024 8-bit texture of noise. Its tiles are 256x256, so the finest level has 4 by 4 of them.
    DeviceTextureInfo createNoiseTexture( uint32_t numMipLevels = 1 )
    {
        const uint32_t texture =
            loader_->createTexture( std::make_shared<TestImage>( 1024, 1024, numMipLevels, TestImage::Pattern::Noise ),
                                    TextureDescriptor{} );
        return loadTextureInfo( texture );
    }

    // Whether the page of a tile of the noise texture holds the texels of that tile.
    bool holdsTile( const DeviceTextureInfo& info, uint32_t level, uint32_t tileX, uint32_t tileY )
    {
        const std::vector<uint8_t> page = readPage( tilePageId( info, level, tileX, tileY ) );
        for( uint32_t y = 0; y < info.tileHeight(); ++y )
        {
            for( uint32_t x = 0; x < info.tileWidth(); ++x )
            {
                if( page[y * info.tileWidth() + x]
                    != TestImage::noiseTexel( level, tileX * info.tileWidth() + x, tileY * info.tileHeight() + y, 0 ) )
                    return false;
            }
        }
        return true;
    }

    void expectLevelLoaded( const DeviceTextureInfo& info, uint32_t level )
    {
        const DeviceMipLevel mip = info.getMipLevel( level );
        for( uint32_t y = 0; y < mip.tilesY; ++y )
        {
            for( uint32_t x = 0; x < mip.tilesX; ++x )
            {
                EXPECT_TRUE( isResident( tilePageId( info, level, x, y ) ) ) << "level " << level << " tile " << x << ", " << y;
                EXPECT_TRUE( holdsTile( info, level, x, y ) ) << "level " << level << " tile " << x << ", " << y;
            }
        }
    }
};

}  // namespace

TEST_F( VmmPageRunTest, NeighbouringTilesOfAPassShareAMapping )
{
    createLoader( unlimitedOptions() );
    const DeviceTextureInfo info = createNoiseTexture();
    ASSERT_EQ( info.getMipLevel( 0 ).tilesX, 4u );
    ASSERT_EQ( info.getMipLevel( 0 ).tilesY, 4u );

    // The first and the third row of tiles are two runs of four pages.
    const std::vector<uint32_t> rows = loadLevel0Tiles( info, []( uint32_t, uint32_t y ) { return y % 2 == 0; } );
    ASSERT_EQ( rows.size(), 8u );
    EXPECT_EQ( impl_->pageAllocationCount(), 2u );
    EXPECT_EQ( impl_->physicalPageCount(), 8u );

    // The rows between them come in a later pass and get runs of their own.
    loadLevel0Tiles( info, []( uint32_t, uint32_t y ) { return y % 2 == 1; } );
    EXPECT_EQ( impl_->pageAllocationCount(), 4u );
    EXPECT_EQ( impl_->physicalPageCount(), 16u );

    expectLevelLoaded( info, 0 );
    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.residentTileBytes, 16 * pageBytes );
    EXPECT_EQ( stats.peakResidentTileBytes, 16 * pageBytes );
    EXPECT_EQ( stats.bytesTransferredToDevice, 16 * pageBytes );
    EXPECT_EQ( stats.numEvictions, 0u );
}

TEST_F( VmmPageRunTest, AWholeTextureInOnePassIsMappedInRuns )
{
    createLoader( unlimitedOptions() );
    // Levels of 1024, 512 and 256 texels are tiled: 16, 4 and 1 tiles. The coarser levels are the mip tail.
    const DeviceTextureInfo info = createNoiseTexture( 11 );
    ASSERT_EQ( info.mipTailFirstLevel(), 3u );

    std::vector<uint32_t> resourceIds{ pageResourceId( info.mipTailPage ) };
    for( uint32_t level = 0; level < info.mipTailFirstLevel(); ++level )
    {
        const DeviceMipLevel mip = info.getMipLevel( level );
        for( uint32_t page = 0; page < mip.pageCount(); ++page )
            resourceIds.push_back( pageResourceId( mip.startPage + page ) );
    }
    ASSERT_EQ( resourceIds.size(), 22u );
    requestResources( resourceIds );

    // The 22 pages are neighbours. A run has a power of two pages: 16, 4 and 2.
    EXPECT_EQ( impl_->pageAllocationCount(), 3u );
    EXPECT_EQ( impl_->physicalPageCount(), 22u );
    EXPECT_TRUE( isResident( info.mipTailPage ) );
    for( uint32_t level = 0; level < info.mipTailFirstLevel(); ++level )
        expectLevelLoaded( info, level );
    // The mip tail starts with its finest level and ends with the coarsest one, of one texel.
    const std::vector<uint8_t> tail = readPage( info.mipTailPage );
    EXPECT_EQ( tail[0], TestImage::noiseTexel( 3, 0, 0, 0 ) );
    EXPECT_EQ( tail[info.mipTailLevelOffset( 10 )], TestImage::noiseTexel( 10, 0, 0, 0 ) );
}

TEST_F( VmmPageRunTest, WithABudgetEveryTileHasItsOwnMapping )
{
    // The memory of a run is freed only with its last page, so a budget, which must make room tile by tile, has none.
    createLoader( defaultOptions() );
    const DeviceTextureInfo info = createNoiseTexture();
    loadLevel0( info );
    EXPECT_EQ( impl_->pageAllocationCount(), 16u );
    EXPECT_EQ( impl_->physicalPageCount(), 16u );
    expectLevelLoaded( info, 0 );
}

// Each budget above zero is a limit, also one that no device can reach. The loader does not try to map that memory:
// the test loads 16 tiles. A loader with a limit gives each tile a mapping of its own. A loader with no limit maps
// the 16 neighbours of one pass in one run.
// The limit is strict here: the loader refuses each tile that does not fit. With these budgets each tile fits. A page
// count that lost its upper 32 bits is 0 pages for 2^48 bytes, and the loader then refuses each tile.
TEST_F( VmmPageRunTest, AVeryLargeBudgetIsStillALimit )
{
    static_assert( sizeof( size_t ) >= 8, "the test gives budgets of 2^48 bytes and more" );
    // 4,294,967,295 pages: the page count of 32 bits that was "no limit" before the budget was in bytes.
    const size_t oldNoLimit = size_t{ 0xFFFFFFFFu } * pageBytes;
    for( size_t bytes : { oldNoLimit, size_t{ 1 } << 48, size_t{ SIZE_MAX } } )
    {
        SCOPED_TRACE( testing::Message() << bytes << " bytes" );
        Options options                 = unlimitedOptions();
        options.maxTextureBytes         = bytes;
        options.vmm.strictPhysicalLimit = true;
        createLoader( options );
        EXPECT_TRUE( impl_->budget().limited );
        EXPECT_EQ( impl_->budget().pages, bytes / pageBytes );

        const DeviceTextureInfo info = createNoiseTexture();
        loadLevel0( info );
        EXPECT_EQ( impl_->pageAllocationCount(), 16u );
        EXPECT_EQ( impl_->physicalPageCount(), 16u );
        expectLevelLoaded( info, 0 );
        const Statistics stats = loader_->getStatistics();
        EXPECT_EQ( stats.residentTileBytes, 16 * pageBytes );
        EXPECT_EQ( stats.numDeniedRequests, 0u );
        EXPECT_EQ( stats.numEvictions, 0u );
        EXPECT_FALSE( stats.budgetExhausted );
    }

    // The control: the same pass with the budget 0, which is the one "no limit" value.
    createLoader( unlimitedOptions() );
    EXPECT_FALSE( impl_->budget().limited );
    const DeviceTextureInfo info = createNoiseTexture();
    loadLevel0( info );
    EXPECT_EQ( impl_->pageAllocationCount(), 1u );
    EXPECT_EQ( impl_->physicalPageCount(), 16u );
    expectLevelLoaded( info, 0 );
}

TEST_F( VmmPageRunTest, WhiteTilesShareOnePageWithoutABudget )
{
    // A tile that joins a shared page is an alias, which a page of a run cannot be: no runs with shared pages.
    Options options                     = unlimitedOptions();
    options.vmm.coalesceWhiteBlackTiles = true;
    createLoader( options );
    const uint32_t texture =
        loader_->createTexture( std::make_shared<TestImage>( 1024, 1024, 1, true, 255 ), TextureDescriptor{} );
    const DeviceTextureInfo     info  = loadTextureInfo( texture );
    const std::vector<uint32_t> pages = loadLevel0( info );
    ASSERT_EQ( pages.size(), 16u );

    EXPECT_EQ( impl_->physicalPageCount(), 1u );
    EXPECT_EQ( impl_->pageAllocationCount(), 1u );
    EXPECT_EQ( impl_->whiteBlackTileCount(), 1u );
    for( uint32_t pageId : pages )
    {
        EXPECT_TRUE( isResident( pageId ) ) << "page " << pageId;
        EXPECT_EQ( pageValue( pageId ), 255 ) << "page " << pageId;
    }
}

}  // namespace hip_demand::vmm::test
