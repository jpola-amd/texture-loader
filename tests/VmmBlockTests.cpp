// SPDX-License-Identifier: MIT
// Tests for the two calls of the VMM loader with a DeviceContextBlock: launchPrepare( stream, block ) fills the block,
// and processRequests( stream, block ) refuses a block that is not of this loader before it reads a pointer of it.

#include "VmmLoaderTestUtils.h"
#include <DemandLoading/DemandTextureLoader.h>
#include <DemandLoading/DeviceContextBlock.h>
#include <DemandLoading/TicketImpl.h>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace hip_demand::vmm::test {

namespace {

constexpr unsigned char oldByte = 0xA5;

// A block with content of before: each byte is oldByte.
DeviceContextBlock usedBlock()
{
    DeviceContextBlock block;
    std::memset( static_cast<void*>( &block ), oldByte, sizeof( block ) );
    return block;
}

bool sameBytes( const DeviceContextBlock& a, const DeviceContextBlock& b )
{
    return std::memcmp( &a, &b, sizeof( DeviceContextBlock ) ) == 0;
}

class VmmBlockTest : public VmmLoaderTest
{
  protected:
    // 1024x1024 with 11 levels and one channel: levels 0 to 2 are tiled, with 16, 4 and 1 tiles, and levels 3 to 10
    // are the mip tail.
    static std::shared_ptr<TestImage> tilesImage()
    {
        return std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Tiles );
    }

    void prepare( DeviceContextBlock& block )
    {
        loader_->launchPrepare( stream_, block );
        ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    }

    // Sets the reference bits of the resources, as a sampling kernel does, through the pointers of the context in
    // the block. The next request pass asks for those that are not resident.
    void reference( const DeviceContextBlock& block, const std::vector<uint32_t>& resourceIds )
    {
        const DeviceContext&  context = vmm::deviceContext( block );
        std::vector<uint32_t> words( context.referenceBits.len, 0 );
        for( uint32_t resourceId : resourceIds )
            words[resourceId / 32] |= 1u << ( resourceId % 32 );
        ASSERT_EQ( hipMemcpy( context.referenceBits.ptr, words.data(), words.size() * sizeof( uint32_t ), hipMemcpyHostToDevice ),
                   hipSuccess );
    }

    void writeWord( const DeviceSpan<uint32_t>& span, uint32_t word )
    {
        ASSERT_EQ( hipMemcpy( span.ptr, &word, sizeof( word ), hipMemcpyHostToDevice ), hipSuccess );
    }

    uint32_t readWord( const DeviceSpan<uint32_t>& span )
    {
        uint32_t word = 0;
        EXPECT_EQ( hipMemcpy( &word, span.ptr, sizeof( word ), hipMemcpyDeviceToHost ), hipSuccess );
        return word;
    }

    // One request pass through a block for the given resources. Returns its ticket, which is complete.
    Ticket requestThroughBlock( const std::vector<uint32_t>& resourceIds )
    {
        DeviceContextBlock block;
        loader_->launchPrepare( stream_, block );
        EXPECT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        EXPECT_TRUE( matches( block, Backend::Vmm ) );
        reference( block, resourceIds );
        Ticket ticket = loader_->processRequests( stream_, block );
        ticket.wait();
        EXPECT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        return ticket;
    }

    // A loader with one texture whose metadata is loaded, and a launch that referenced one tile of it. own is the
    // block of that launch. A request pass with own loads the tile.
    void createLoaderWithAPendingRequest( DeviceContextBlock& own )
    {
        createLoader( defaultOptions() );
        const DeviceTextureInfo info = loadTextureInfo( loader_->createTexture( tilesImage(), TextureDescriptor{} ) );
        pendingPage_                 = tilePageId( info, 0, 0, 0 );
        ASSERT_NO_FATAL_FAILURE( prepare( own ) );
        ASSERT_TRUE( matches( own, Backend::Vmm ) );
        ASSERT_NO_FATAL_FAILURE( reference( own, { pageResourceId( pendingPage_ ) } ) );
        // processRequests() sets the counters to zero before any other work with the context of the caller.
        ASSERT_NO_FATAL_FAILURE( writeWord( vmm::deviceContext( own ).counters, counterMarker ) );
    }

    // The loader must refuse the block. Each such block here has pointers that are valid or null, so a loader that
    // reads them does no harm: it sets the counters to zero, or it loads the tile, and the test fails.
    void expectRefused( const char* name, const DeviceContextBlock& refused, const DeviceContextBlock& own )
    {
        SCOPED_TRACE( name );
        ASSERT_FALSE( matches( refused, Backend::Vmm ) );
        const std::shared_ptr<TicketImpl> ticketBefore = impl_->lastPassTicket();
        const Statistics                  before       = loader_->getStatistics();

        EXPECT_THROW( loader_->processRequests( stream_, refused ), std::invalid_argument );

        // The pass of the refused call has a ticket of its own. It is complete and has no task.
        const std::shared_ptr<TicketImpl> ticket = impl_->lastPassTicket();
        ASSERT_NE( ticket, nullptr );
        EXPECT_NE( ticket, ticketBefore );
        EXPECT_EQ( ticket->numTasksTotal(), 0 );
        EXPECT_EQ( ticket->numTasksRemaining(), 0 );
        if( ticket->numTasksRemaining() == 0 )
            ticket->wait();
        EXPECT_EQ( impl_->passesInWork(), 0u );

        // The loader read no pointer of a block: the counters of the launch are as they were, and nothing loaded.
        ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        EXPECT_EQ( readWord( vmm::deviceContext( own ).counters ), counterMarker );
        EXPECT_FALSE( isResident( pendingPage_ ) );
        const Statistics after = loader_->getStatistics();
        EXPECT_EQ( after.numTilesRead, before.numTilesRead );
        EXPECT_EQ( after.bytesTransferredToDevice, before.bytesTransferredToDevice );
    }

    // The loader works after it refused a block: the block of the launch loads the tile.
    void expectOwnBlockLoadsTheTile( const DeviceContextBlock& own )
    {
        Ticket ticket = loader_->processRequests( stream_, own );
        ticket.wait();
        ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        EXPECT_EQ( ticket.numTasksTotal(), 1 );
        EXPECT_EQ( impl_->passesInWork(), 0u );
        // The tile is resident for the launch after the next launchPrepare().
        DeviceContextBlock next;
        ASSERT_NO_FATAL_FAILURE( prepare( next ) );
        EXPECT_TRUE( isResident( pendingPage_ ) );
    }

    static constexpr uint32_t counterMarker = 0xC0FFEE11u;
    uint32_t                  pendingPage_  = INVALID_PAGE;
};

}  // namespace

TEST_F( VmmBlockTest, LaunchPrepareFillsTheBlock )
{
    createLoader( defaultOptions() );
    for( int i = 0; i < 3; ++i )
        loader_->createTexture( tilesImage(), TextureDescriptor{} );

    DeviceContextBlock block = usedBlock();
    ASSERT_NO_FATAL_FAILURE( prepare( block ) );
    EXPECT_EQ( block.layoutVersion, DeviceContextBlockLayoutVersion );
    EXPECT_EQ( block.backend, Backend::Vmm );
    EXPECT_EQ( block.contextBytes, sizeof( DeviceContext ) );
    EXPECT_EQ( block.reserved, 0u );
    EXPECT_TRUE( matches( block, Backend::Vmm ) );
    EXPECT_FALSE( matches( block, Backend::HardwareTextures ) );

    // The bytes are the typed context of this loader: its page memory, its arrays, and the sizes of the options.
    // No byte of the block of before is left: the bytes after the context are zeros.
    const DeviceContext& context = vmm::deviceContext( block );
    const Options        options = defaultOptions();
    EXPECT_NE( context.pageMemory.ptr, nullptr );
    EXPECT_EQ( context.pageSize, PageSystem::PAGE_BYTES );
    EXPECT_NE( context.residenceBits.ptr, nullptr );
    EXPECT_NE( context.referenceBits.ptr, nullptr );
    EXPECT_NE( context.requestedResources.ptr, nullptr );
    EXPECT_EQ( context.requestedResources.len, options.maxRequests );
    EXPECT_NE( context.counters.ptr, nullptr );
    EXPECT_GT( context.resourceTable.count(), 0u );
    EXPECT_FALSE( context.requestIfResident );
    for( size_t i = sizeof( DeviceContext ); i < sizeof( block.context ); ++i )
        ASSERT_EQ( block.context[i], 0 ) << "byte " << i << " after the context";

    // The context has one record for each texture that is registered.
    EXPECT_NE( context.textureInfos.ptr, nullptr );
    EXPECT_EQ( context.textureInfos.len, 3u );

    // The block of the next launch follows a new texture. Its other fields are those of the block of before.
    const DeviceContext first = context;
    loader_->createTexture( tilesImage(), TextureDescriptor{} );
    block = usedBlock();
    ASSERT_NO_FATAL_FAILURE( prepare( block ) );
    EXPECT_TRUE( matches( block, Backend::Vmm ) );
    EXPECT_EQ( context.textureInfos.len, 4u );
    EXPECT_EQ( context.textureInfos.ptr, first.textureInfos.ptr );
    EXPECT_EQ( context.pageMemory.ptr, first.pageMemory.ptr );
    EXPECT_EQ( context.pageSize, first.pageSize );
    EXPECT_EQ( context.resourceTable.count(), first.resourceTable.count() );
    for( size_t i = sizeof( DeviceContext ); i < sizeof( block.context ); ++i )
        ASSERT_EQ( block.context[i], 0 ) << "byte " << i << " after the context";
}

// launchPrepare( stream, block ) prepares the launch: it clears the reference bits for the next launch, and it does
// the unloads that wait.
TEST_F( VmmBlockTest, LaunchPrepareWithABlockPreparesTheLaunch )
{
    createLoader( defaultOptions() );
    const uint32_t          texture = loader_->createTexture( tilesImage(), TextureDescriptor{} );
    const DeviceTextureInfo info    = loadTextureInfo( texture );
    const uint32_t          page    = tilePageId( info, 0, 0, 0 );
    requestResources( { pageResourceId( page ) } );
    ASSERT_TRUE( isResident( page ) );

    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE( prepare( block ) );
    ASSERT_NO_FATAL_FAILURE( writeWord( vmm::deviceContext( block ).referenceBits, 0xC0FFEE11u ) );
    loader_->unloadTexture( texture );
    ASSERT_EQ( impl_->pendingUnloadCount(), 1u );

    ASSERT_NO_FATAL_FAILURE( prepare( block ) );
    EXPECT_EQ( readWord( vmm::deviceContext( block ).referenceBits ), 0u );
    EXPECT_EQ( impl_->pendingUnloadCount(), 0u );
    EXPECT_FALSE( isResident( page ) );
}

TEST_F( VmmBlockTest, ProcessRequestsLoadsTheRequestsOfTheBlock )
{
    createLoader( defaultOptions() );
    const uint32_t texture = loader_->createTexture( tilesImage(), TextureDescriptor{} );

    // The metadata of the texture, then two tiles of its finest level.
    Ticket ticket = requestThroughBlock( { textureInfoResourceId( texture ) } );
    EXPECT_EQ( ticket.numTasksTotal(), 1 );
    EXPECT_EQ( ticket.numTasksRemaining(), 0 );
    const DeviceTextureInfo info = readTextureInfo( texture );
    ASSERT_TRUE( info.isLoaded() );

    const uint32_t first  = tilePageId( info, 0, 0, 0 );
    const uint32_t second = tilePageId( info, 0, 3, 2 );
    ticket                = requestThroughBlock( { pageResourceId( first ), pageResourceId( second ) } );
    EXPECT_EQ( ticket.numTasksTotal(), 2 );
    EXPECT_EQ( impl_->passesInWork(), 0u );

    // The launch after the next launchPrepare() finds the tiles resident, with the content of the image.
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE( prepare( block ) );
    EXPECT_TRUE( isResident( first ) );
    EXPECT_TRUE( isResident( second ) );
    const std::vector<uint8_t> marker = TestImage::tileMarker( 0, 3, 2 );
    EXPECT_EQ( readPage( second, marker.size() ), marker );
    EXPECT_EQ( loader_->getStatistics().numTilesRead, 2u );

    // A pass that finds each resource resident has no task.
    ticket = requestThroughBlock( { pageResourceId( first ), pageResourceId( second ) } );
    EXPECT_EQ( ticket.numTasksTotal(), 0 );
}

TEST_F( VmmBlockTest, ProcessRequestsRefusesAnEmptyBlock )
{
    DeviceContextBlock own;
    ASSERT_NO_FATAL_FAILURE( createLoaderWithAPendingRequest( own ) );

    // A block of zeros, and the block of this loader with no layout version.
    DeviceContextBlock noVersion = own;
    noVersion.layoutVersion      = 0;
    ASSERT_NO_FATAL_FAILURE( expectRefused( "zeros", DeviceContextBlock{}, own ) );
    ASSERT_NO_FATAL_FAILURE( expectRefused( "no layout version", noVersion, own ) );

    ASSERT_NO_FATAL_FAILURE( expectOwnBlockLoadsTheTile( own ) );
}

TEST_F( VmmBlockTest, ProcessRequestsRefusesTheBlockOfTheOtherBackend )
{
    DeviceContextBlock own;
    ASSERT_NO_FATAL_FAILURE( createLoaderWithAPendingRequest( own ) );

    // What the hardware loader fills, with an empty context.
    DeviceContextBlock hardwareBlock = usedBlock();
    hip_demand::internal::fillBlock( hardwareBlock, hip_demand::DeviceContext{} );
    ASSERT_TRUE( matches( hardwareBlock, Backend::HardwareTextures ) );
    // The header of a hardware block before the context of this loader.
    DeviceContextBlock hardwareHeader = own;
    hardwareHeader.backend            = Backend::HardwareTextures;
    hardwareHeader.contextBytes       = contextBytesOf( Backend::HardwareTextures );
    // The tag alone, and tags that name no backend.
    DeviceContextBlock hardwareTag = own;
    hardwareTag.backend            = Backend::HardwareTextures;
    DeviceContextBlock noTag       = own;
    noTag.backend                  = Backend::None;
    DeviceContextBlock unknownTag  = own;
    unknownTag.backend             = static_cast<Backend>( 3 );

    ASSERT_NO_FATAL_FAILURE( expectRefused( "the block of a hardware loader", hardwareBlock, own ) );
    ASSERT_NO_FATAL_FAILURE( expectRefused( "the header of a hardware block", hardwareHeader, own ) );
    ASSERT_NO_FATAL_FAILURE( expectRefused( "the tag of the hardware backend", hardwareTag, own ) );
    ASSERT_NO_FATAL_FAILURE( expectRefused( "the tag of no backend", noTag, own ) );
    ASSERT_NO_FATAL_FAILURE( expectRefused( "a tag that names no backend", unknownTag, own ) );

    ASSERT_NO_FATAL_FAILURE( expectOwnBlockLoadsTheTile( own ) );
}

TEST_F( VmmBlockTest, ProcessRequestsRefusesAnotherLayoutVersion )
{
    DeviceContextBlock own;
    ASSERT_NO_FATAL_FAILURE( createLoaderWithAPendingRequest( own ) );

    for( uint32_t version : { 2u, 256u, UINT32_MAX } )
    {
        DeviceContextBlock other = own;
        other.layoutVersion      = version;
        ASSERT_NO_FATAL_FAILURE( expectRefused( ( "layout version " + std::to_string( version ) ).c_str(), other, own ) );
    }
    // A client that was compiled with another size of the context.
    DeviceContextBlock otherSize = own;
    otherSize.contextBytes       = sizeof( DeviceContext ) + 8;
    ASSERT_NO_FATAL_FAILURE( expectRefused( "another context size", otherSize, own ) );

    ASSERT_NO_FATAL_FAILURE( expectOwnBlockLoadsTheTile( own ) );
}

// The exception names the reason, for the one error line of a client.
TEST_F( VmmBlockTest, TheExceptionOfARefusedBlockNamesTheReason )
{
    DeviceContextBlock own;
    ASSERT_NO_FATAL_FAILURE( createLoaderWithAPendingRequest( own ) );
    const auto message = [&]( const DeviceContextBlock& block ) -> std::string {
        try
        {
            loader_->processRequests( stream_, block );
        }
        catch( const std::invalid_argument& error )
        {
            return error.what();
        }
        return "no exception";
    };

    DeviceContextBlock hardwareTag  = own;
    hardwareTag.backend             = Backend::HardwareTextures;
    DeviceContextBlock otherVersion = own;
    otherVersion.layoutVersion      = 2;
    EXPECT_NE( message( DeviceContextBlock{} ).find( "is empty" ), std::string::npos );
    EXPECT_NE( message( hardwareTag ).find( "has the backend tag 1" ), std::string::npos );
    EXPECT_NE( message( otherVersion ).find( "has the layout version 2" ), std::string::npos );
}

// The field reserved is free for a later flag: the loader does not refuse a block for it.
TEST_F( VmmBlockTest, ProcessRequestsDoesNotReadTheReservedField )
{
    DeviceContextBlock own;
    ASSERT_NO_FATAL_FAILURE( createLoaderWithAPendingRequest( own ) );
    own.reserved = 0xFFFFFFFFu;
    ASSERT_NO_FATAL_FAILURE( expectOwnBlockLoadsTheTile( own ) );
}

// Two loaders in one process, one of each backend: each refuses the block that the other filled.
TEST_F( VmmBlockTest, EachLoaderRefusesTheBlockOfTheOther )
{
    DeviceContextBlock vmmBlock;
    ASSERT_NO_FATAL_FAILURE( createLoaderWithAPendingRequest( vmmBlock ) );

    hip_demand::Options hardwareOptions;
    hardwareOptions.maxTextures = 16;
    hardwareOptions.maxRequests = 16;
    hardwareOptions.maxThreads  = 1;
    hip_demand::DemandTextureLoader hardware( hardwareOptions );
    const unsigned char pixel[4]{ 1, 2, 3, 4 };
    const uint32_t textureId = hip_demand::test::hardwareImpl( hardware )->createTextureFromMemory( pixel, 1, 1, 4 );
    ASSERT_EQ( textureId, 0u );
    DeviceContextBlock hardwareBlock;
    hardware.launchPrepare( stream_, hardwareBlock );
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    ASSERT_TRUE( matches( hardwareBlock, Backend::HardwareTextures ) );
    ASSERT_FALSE( matches( hardwareBlock, Backend::Vmm ) );
    ASSERT_TRUE( matches( vmmBlock, Backend::Vmm ) );
    ASSERT_FALSE( matches( vmmBlock, Backend::HardwareTextures ) );

    // One request for the texture of the hardware loader, as a lookup records it.
    const hip_demand::DeviceContext& hardwareContext = hip_demand::deviceContext( hardwareBlock );
    const uint32_t                   one             = 1;
    ASSERT_EQ( hipMemcpy( hardwareContext.requests, &textureId, sizeof( textureId ), hipMemcpyHostToDevice ), hipSuccess );
    ASSERT_EQ( hipMemcpy( hardwareContext.requestCount, &one, sizeof( one ), hipMemcpyHostToDevice ), hipSuccess );

    // The VMM loader refuses the block of the hardware loader.
    ASSERT_NO_FATAL_FAILURE( expectRefused( "the block of the hardware loader", hardwareBlock, vmmBlock ) );

    // The hardware loader refuses the block of the VMM loader, with the same exception.
    EXPECT_THROW( hardware.processRequests( stream_, vmmBlock ), std::invalid_argument );
    EXPECT_EQ( hardware.getStatistics().numRequests, 0u );
    EXPECT_EQ( hardware.getStatistics().numResidentTextures, 0u );
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_EQ( readWord( vmm::deviceContext( vmmBlock ).counters ), counterMarker );

    // Each loader does the pass of its own block.
    Ticket hardwareTicket = hardware.processRequests( stream_, hardwareBlock );
    EXPECT_EQ( hardwareTicket.numTasksTotal(), 1 );
    EXPECT_EQ( hardwareTicket.numTasksRemaining(), 0 );
    EXPECT_EQ( hardware.getStatistics().numResidentTextures, 1u );
    ASSERT_NO_FATAL_FAILURE( expectOwnBlockLoadsTheTile( vmmBlock ) );
}

// After abort() the loader leaves a block as it is, and it does not examine the block of a request pass.
TEST_F( VmmBlockTest, AnAbortedLoaderLeavesTheBlockAsItIs )
{
    DeviceContextBlock filled;
    ASSERT_NO_FATAL_FAILURE( createLoaderWithAPendingRequest( filled ) );
    // launchPrepare() sets the reference bits to zero.
    const uint32_t marker = 0xBADC0DE5u;
    ASSERT_NO_FATAL_FAILURE( writeWord( vmm::deviceContext( filled ).referenceBits, marker ) );

    loader_->abort();
    ASSERT_TRUE( loader_->isAborted() );

    // A block with other content, the block of the last launch, and an empty block.
    DeviceContextBlock used = usedBlock();
    loader_->launchPrepare( stream_, used );
    EXPECT_TRUE( sameBytes( used, usedBlock() ) );
    DeviceContextBlock again = filled;
    loader_->launchPrepare( stream_, again );
    EXPECT_TRUE( sameBytes( again, filled ) );
    DeviceContextBlock empty{};
    loader_->launchPrepare( stream_, empty );
    EXPECT_TRUE( sameBytes( empty, DeviceContextBlock{} ) );
    EXPECT_FALSE( matches( empty, Backend::Vmm ) );

    // processRequests() gives a complete ticket with no task for each of them. It refuses no block.
    for( const DeviceContextBlock* block : { &used, &again, &empty } )
    {
        Ticket ticket;
        ASSERT_NO_THROW( ticket = loader_->processRequests( stream_, *block ) );
        EXPECT_EQ( ticket.numTasksTotal(), 0 );
        EXPECT_EQ( ticket.numTasksRemaining(), 0 );
        ticket.wait();
    }
    EXPECT_EQ( impl_->passesInWork(), 0u );

    // No HIP call wrote to the device.
    ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
    EXPECT_EQ( readWord( vmm::deviceContext( filled ).referenceBits ), marker );
    EXPECT_EQ( readWord( vmm::deviceContext( filled ).counters ), counterMarker );
    EXPECT_FALSE( isResident( pendingPage_ ) );
}

}  // namespace hip_demand::vmm::test
