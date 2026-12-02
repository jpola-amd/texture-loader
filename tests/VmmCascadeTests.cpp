// SPDX-License-Identifier: MIT
// Tests for the VMM loader's cascade textures (Options::enableCascades): pages given to mip levels on demand.

#include "VmmLoaderTestUtils.h"

namespace hip_demand::vmm::test {

namespace {

class VmmCascadeTest : public VmmLoaderTest
{
  protected:
    static Options cascadeOptions()
    {
        Options options            = defaultOptions();
        options.vmm.enableCascades = true;
        return options;
    }

    // A 1024x1024 8-bit texture with 256x256 tiles: levels 0..2 are tiled (16, 4 and 1 pages), levels 3..10 the tail.
    uint32_t createTexture( TestImage::Pattern pattern = TestImage::Pattern::Uniform )
    {
        return loader_->createTexture( std::make_shared<TestImage>( 1024, 1024, 11, pattern, 0xAA ), TextureDescriptor{} );
    }

    DeviceTextureInfo requestCascade( uint32_t texture, uint32_t level )
    {
        requestResources( { cascadeResourceId( texture, level ) } );
        return readTextureInfo( texture );
    }
};

}  // namespace

TEST_F( VmmCascadeTest, ResourceTableHasCascadesOnlyWhenEnabled )
{
    createLoader( defaultOptions() );
    EXPECT_EQ( context_.resourceTable.cascades.count, 0u );
    EXPECT_EQ( context_.resourceTable.count(), options_.vmm.maxVirtualPages + options_.maxTextures );

    createLoader( cascadeOptions() );
    EXPECT_EQ( context_.resourceTable.cascades.start, context_.resourceTable.textureInfos.end() );
    EXPECT_EQ( context_.resourceTable.cascades.count, options_.maxTextures * MAX_TILED_MIP_LEVELS );
}

TEST_F( VmmCascadeTest, LoadedTextureStartsWithTheMipTail )
{
    createLoader( cascadeOptions() );
    const uint32_t          texture = createTexture();
    const DeviceTextureInfo info    = loadTextureInfo( texture );
    EXPECT_EQ( info.mipTailFirstLevel(), 3u );
    EXPECT_EQ( info.cascadeLevel, 3u );
    EXPECT_EQ( info.mipTailPage, 0u );

    // The next texture's pages follow right after the one page of the tail.
    const uint32_t          next     = createTexture();
    const DeviceTextureInfo nextInfo = loadTextureInfo( next );
    EXPECT_EQ( nextInfo.cascadeLevel, 3u );
    EXPECT_EQ( nextInfo.mipTailPage, 1u );

    requestResources( { pageResourceId( info.mipTailPage ) } );
    EXPECT_TRUE( isResident( info.mipTailPage ) );
    EXPECT_EQ( pageValue( info.mipTailPage, info.mipTailLevelOffset( info.mipCount() ) ), 0xAA );
}

TEST_F( VmmCascadeTest, TextureHeldByItsTailNeedsNoCascade )
{
    createLoader( cascadeOptions() );
    // 64x64 8-bit: every level fits the tail.
    const uint32_t          texture = loader_->createTexture( std::make_shared<TestImage>( 64, 64, 7, true, 0xAA ), TextureDescriptor{} );
    const DeviceTextureInfo info    = loadTextureInfo( texture );
    EXPECT_EQ( info.mipTailFirstLevel(), 0u );
    EXPECT_EQ( info.cascadeLevel, 0u );
    EXPECT_EQ( info.mipTailPage, 0u );
}

TEST_F( VmmCascadeTest, CascadeRequestExtendsTheTextureToItsLevel )
{
    createLoader( cascadeOptions() );
    const uint32_t          texture = createTexture();
    const DeviceTextureInfo initial = loadTextureInfo( texture );
    ASSERT_EQ( initial.cascadeLevel, 3u );

    // Level 1 brings levels 1 and 2, in that order after the tail page.
    DeviceTextureInfo info = requestCascade( texture, 1 );
    EXPECT_TRUE( isResourceResident( cascadeResourceId( texture, 1 ) ) );
    EXPECT_EQ( info.cascadeLevel, 1u );
    EXPECT_EQ( info.mipTailPage, 0u );
    EXPECT_EQ( info.getMipLevel( 1 ).startPage, 1u );
    EXPECT_EQ( info.getMipLevel( 1 ).pageCount(), 4u );
    EXPECT_EQ( info.getMipLevel( 2 ).startPage, 5u );
    EXPECT_EQ( info.getMipLevel( 2 ).pageCount(), 1u );

    // A coarser request afterwards changes nothing.
    info = requestCascade( texture, 2 );
    EXPECT_TRUE( isResourceResident( cascadeResourceId( texture, 2 ) ) );
    EXPECT_EQ( info.cascadeLevel, 1u );
    EXPECT_EQ( info.getMipLevel( 1 ).startPage, 1u );
    EXPECT_EQ( info.getMipLevel( 2 ).startPage, 5u );

    // The finest level comes last and gets the pages after the others.
    info = requestCascade( texture, 0 );
    EXPECT_EQ( info.cascadeLevel, 0u );
    EXPECT_EQ( info.getMipLevel( 0 ).startPage, 6u );
    EXPECT_EQ( info.getMipLevel( 0 ).pageCount(), 16u );
    EXPECT_EQ( info.getMipLevel( 1 ).startPage, 1u );
    EXPECT_EQ( info.getMipLevel( 2 ).startPage, 5u );

    // The next texture's tail follows the extended one.
    EXPECT_EQ( loadTextureInfo( createTexture() ).mipTailPage, 22u );
}

TEST_F( VmmCascadeTest, CascadeRequestsOfOnePassExtendTheTextureOnce )
{
    createLoader( cascadeOptions() );
    const uint32_t texture = createTexture();
    loadTextureInfo( texture );

    requestResources( { cascadeResourceId( texture, 0 ), cascadeResourceId( texture, 2 ) } );
    const DeviceTextureInfo info = readTextureInfo( texture );
    EXPECT_EQ( info.cascadeLevel, 0u );
    EXPECT_TRUE( isResourceResident( cascadeResourceId( texture, 0 ) ) );
    EXPECT_TRUE( isResourceResident( cascadeResourceId( texture, 2 ) ) );

    // Whichever request came first, the levels got disjoint page ranges after the tail, 21 pages in all.
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    for( uint32_t level = 0; level < 3; ++level )
    {
        const DeviceMipLevel mip = info.getMipLevel( level );
        ranges.emplace_back( mip.startPage, mip.startPage + mip.pageCount() );
    }
    std::sort( ranges.begin(), ranges.end() );
    EXPECT_EQ( ranges[0].first, 1u );
    EXPECT_EQ( ranges[0].second, ranges[1].first );
    EXPECT_EQ( ranges[1].second, ranges[2].first );
    EXPECT_EQ( ranges[2].second, 22u );
}

TEST_F( VmmCascadeTest, TilesOfExtendedLevelsLoad )
{
    createLoader( cascadeOptions() );
    const uint32_t texture = createTexture( TestImage::Pattern::Tiles );
    loadTextureInfo( texture );

    // A tile of level 1 after the texture reaches it: decoded as its own level and position.
    DeviceTextureInfo info   = requestCascade( texture, 1 );
    const uint32_t    page11 = tilePageId( info, 1, 1, 0 );
    requestResources( { pageResourceId( page11 ) } );
    EXPECT_TRUE( isResident( page11 ) );
    EXPECT_EQ( readPage( page11, 4 ), TestImage::tileMarker( 1, 1, 0 ) );

    // Level 0 is added after level 1 and 2, so its pages come after theirs; its tiles decode all the same.
    info                  = requestCascade( texture, 0 );
    const uint32_t page32 = tilePageId( info, 0, 3, 2 );
    EXPECT_GT( page32, page11 );
    requestResources( { pageResourceId( page32 ) } );
    EXPECT_TRUE( isResident( page32 ) );
    EXPECT_EQ( readPage( page32, 4 ), TestImage::tileMarker( 0, 3, 2 ) );
    EXPECT_TRUE( isResident( page11 ) );
}

TEST_F( VmmCascadeTest, WithoutCascadesEveryLevelHasPagesAtOnce )
{
    createLoader( defaultOptions() );
    const uint32_t          texture = createTexture();
    const DeviceTextureInfo info    = loadTextureInfo( texture );
    EXPECT_EQ( info.cascadeLevel, 0u );
    EXPECT_EQ( info.getMipLevel( 0 ).startPage, 0u );
    EXPECT_EQ( info.getMipLevel( 1 ).startPage, 16u );
    EXPECT_EQ( info.getMipLevel( 2 ).startPage, 20u );
    EXPECT_EQ( info.mipTailPage, 21u );
}

// --- two ids of one image source ---

// The cascade level is one value of the image. A cascade request of one id extends the image, and the records of
// both ids get the new levels, with the same pages. Each record is built from the layout of the image and from the
// descriptor of its own id: the two ids differ in each field of a descriptor, and each device record has the
// fields of its own id before and after each extension.
TEST_F( VmmCascadeTest, ACascadeRequestOfOneIdExtendsTheRecordOfEachId )
{
    createLoader( cascadeOptions() );
    const auto              image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Tiles );
    const TextureDescriptor descriptorA{};
    const TextureDescriptor descriptorB = otherDescriptor();
    const uint32_t          a           = loader_->createTexture( image, descriptorA );
    const uint32_t          b           = loader_->createTexture( image, descriptorB );
    DeviceTextureInfo       infoA       = loadTextureInfo( a );
    DeviceTextureInfo       infoB       = loadTextureInfo( b );
    const auto              expectBoth  = [&]( const char* when ) {
        SCOPED_TRACE( when );
        EXPECT_TRUE( haveTheSameImage( infoA, infoB ) );
        {
            SCOPED_TRACE( "the record of the first id" );
            expectDescriptor( infoA, descriptorA );
        }
        {
            SCOPED_TRACE( "the record of the second id" );
            expectDescriptor( infoB, descriptorB );
        }
    };
    ASSERT_EQ( infoA.cascadeLevel, 3u );
    ASSERT_EQ( infoA.mipTailPage, 0u );
    expectBoth( "with the mip tail only" );

    // The first id asks for the level 1: the levels 1 and 2 get their pages, for both ids.
    infoA = requestCascade( a, 1 );
    infoB = readTextureInfo( b );
    EXPECT_TRUE( isResourceResident( cascadeResourceId( a, 1 ) ) );
    EXPECT_EQ( infoA.cascadeLevel, 1u );
    EXPECT_EQ( infoB.cascadeLevel, 1u );
    EXPECT_EQ( infoB.getMipLevel( 1 ).startPage, 1u );
    EXPECT_EQ( infoB.getMipLevel( 2 ).startPage, 5u );
    expectBoth( "after the request of the first id" );

    // The second id asks for the level 0, for both ids again.
    infoB = requestCascade( b, 0 );
    infoA = readTextureInfo( a );
    EXPECT_TRUE( isResourceResident( cascadeResourceId( b, 0 ) ) );
    EXPECT_EQ( infoA.cascadeLevel, 0u );
    EXPECT_EQ( infoB.cascadeLevel, 0u );
    EXPECT_EQ( infoA.getMipLevel( 0 ).startPage, 6u );
    EXPECT_EQ( infoA.getMipLevel( 1 ).startPage, 1u );
    expectBoth( "after the request of the second id" );

    // A tile of the level 0 through the record of each id is one page.
    const uint32_t page = tilePageId( infoA, 0, 3, 2 );
    EXPECT_EQ( tilePageId( infoB, 0, 3, 2 ), page );
    EXPECT_EQ( requestResources( { pageResourceId( page ) } ).numTasksTotal(), 1 );
    EXPECT_EQ( readPage( page, 4 ), TestImage::tileMarker( 0, 3, 2 ) );
    EXPECT_EQ( image->getNumTilesRead(), 1u );

    // The image took its 22 pages one time: the tail of the next image follows.
    EXPECT_EQ( loadTextureInfo( createTexture() ).mipTailPage, 22u );
    EXPECT_EQ( image->numOpens(), 1u );
}

// Cascade requests of two ids of one image in one pass extend the image one time: whichever request came first,
// the levels got 21 pages after the tail, and both records have them.
TEST_F( VmmCascadeTest, CascadeRequestsOfTwoIdsInOnePassExtendTheImageOnce )
{
    createLoader( cascadeOptions() );
    const auto     image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Tiles );
    const uint32_t a     = loader_->createTexture( image, TextureDescriptor{} );
    const uint32_t b     = loader_->createTexture( image, otherDescriptor() );
    loadTextureInfo( a );
    loadTextureInfo( b );

    EXPECT_EQ( requestResources( { cascadeResourceId( a, 0 ), cascadeResourceId( b, 2 ) } ).numTasksTotal(), 2 );
    EXPECT_TRUE( isResourceResident( cascadeResourceId( a, 0 ) ) );
    EXPECT_TRUE( isResourceResident( cascadeResourceId( b, 2 ) ) );
    const DeviceTextureInfo infoA = readTextureInfo( a );
    const DeviceTextureInfo infoB = readTextureInfo( b );
    EXPECT_EQ( infoA.cascadeLevel, 0u );
    EXPECT_EQ( infoB.cascadeLevel, 0u );
    EXPECT_TRUE( haveTheSameImage( infoA, infoB ) );
    {
        SCOPED_TRACE( "the record of the second id" );
        expectDescriptor( infoB, otherDescriptor() );
    }

    // Disjoint page ranges after the tail, 21 pages in all.
    std::vector<std::pair<uint32_t, uint32_t>> ranges;
    for( uint32_t level = 0; level < 3; ++level )
    {
        const DeviceMipLevel mip = infoB.getMipLevel( level );
        ranges.emplace_back( mip.startPage, mip.startPage + mip.pageCount() );
    }
    std::sort( ranges.begin(), ranges.end() );
    EXPECT_EQ( ranges[0].first, 1u );
    EXPECT_EQ( ranges[0].second, ranges[1].first );
    EXPECT_EQ( ranges[1].second, ranges[2].first );
    EXPECT_EQ( ranges[2].second, 22u );
    EXPECT_EQ( loadTextureInfo( createTexture() ).mipTailPage, 22u );
    EXPECT_EQ( loader_->getStatistics().numFailedRequests, 0u );
}

// A record that loads after an extension of its image is built from the layout, which has the new levels: an id
// whose record was not loaded at the extension, and an id that is registered after it.
TEST_F( VmmCascadeTest, ARecordThatLoadsAfterAnExtensionHasTheNewLevels )
{
    createLoader( cascadeOptions() );
    const auto     image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Tiles );
    const uint32_t a     = loader_->createTexture( image, TextureDescriptor{} );
    const uint32_t b     = loader_->createTexture( image, otherDescriptor() );
    loadTextureInfo( a );
    const DeviceTextureInfo infoA = requestCascade( a, 1 );
    ASSERT_EQ( infoA.cascadeLevel, 1u );
    EXPECT_FALSE( readTextureInfo( b ).isLoaded() ) << "the extension uploads no record of an id that has none";

    // The record of the second id loads now, and the record of a third id that is registered now.
    const DeviceTextureInfo infoB = loadTextureInfo( b );
    const uint32_t          c     = loader_->createTexture( image, TextureDescriptor{} );
    const DeviceTextureInfo infoC = loadTextureInfo( c );
    EXPECT_EQ( infoB.cascadeLevel, 1u );
    EXPECT_EQ( infoC.cascadeLevel, 1u );
    EXPECT_TRUE( haveTheSameImage( infoA, infoB ) );
    EXPECT_TRUE( haveTheSameImage( infoA, infoC ) );
    {
        SCOPED_TRACE( "the record of the second id" );
        expectDescriptor( infoB, otherDescriptor() );
    }

    // A lookup of the level 1 through such an id needs no cascade request: its tile is a page of the image.
    const uint32_t page = tilePageId( infoB, 1, 1, 0 );
    EXPECT_EQ( requestResources( { pageResourceId( page ) } ).numTasksTotal(), 1 );
    EXPECT_EQ( readPage( page, 4 ), TestImage::tileMarker( 1, 1, 0 ) );

    // No id took a page: the image has its tail and the levels 1 and 2, 6 pages.
    EXPECT_EQ( loadTextureInfo( createTexture() ).mipTailPage, 6u );
    EXPECT_EQ( image->numOpens(), 1u );
}

// A cascade request uploads the record of its id in each case, also when the image has the level already. The
// device record of an id can be older than the layout of its image: a copy of it failed in an extension. The
// lookups of that id then fall back and send its cascade request, and that request must repair the record.
// Here the test writes the record of before the extension to the device, as after such a copy. The test of a real
// failure is VmmSamplerTest.AFailureBetweenTwoRecordUploadsIsRepairedByTheLookups.
// Before L16 a request that found its level uploaded nothing: the cascade resource became resident, and the
// device record stayed without the level for good.
TEST_F( VmmCascadeTest, ACascadeRequestUploadsTheRecordOfItsId )
{
    createLoader( cascadeOptions() );
    const auto              image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Tiles );
    const uint32_t          a     = loader_->createTexture( image, TextureDescriptor{} );
    const uint32_t          b     = loader_->createTexture( image, otherDescriptor() );
    const DeviceTextureInfo old   = loadTextureInfo( b );
    loadTextureInfo( a );
    ASSERT_EQ( old.cascadeLevel, 3u );
    const DeviceTextureInfo infoA = requestCascade( a, 1 );
    ASSERT_EQ( infoA.cascadeLevel, 1u );
    ASSERT_EQ( readTextureInfo( b ).cascadeLevel, 1u );

    // The device record of the second id as it was before the extension.
    ASSERT_EQ( hipMemcpy( context_.textureInfos.ptr + b, &old, sizeof( old ), hipMemcpyHostToDevice ), hipSuccess );
    ASSERT_EQ( readTextureInfo( b ).cascadeLevel, 3u );

    // The cascade request of the second id, for a level that the image has.
    EXPECT_EQ( requestResources( { cascadeResourceId( b, 1 ) } ).numTasksTotal(), 1 );
    EXPECT_TRUE( isResourceResident( cascadeResourceId( b, 1 ) ) );
    const DeviceTextureInfo infoB = readTextureInfo( b );
    EXPECT_EQ( infoB.cascadeLevel, 1u ) << "the request did not upload the record of its id";
    EXPECT_TRUE( haveTheSameImage( infoA, infoB ) );
    {
        SCOPED_TRACE( "the record of the second id" );
        expectDescriptor( infoB, otherDescriptor() );
    }

    // The request gave no page: the image has its 6 pages.
    EXPECT_EQ( loadTextureInfo( createTexture() ).mipTailPage, 6u );
    EXPECT_EQ( loader_->getStatistics().numFailedRequests, 0u );
}

}  // namespace hip_demand::vmm::test
