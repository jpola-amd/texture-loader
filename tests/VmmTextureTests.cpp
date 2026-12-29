// SPDX-License-Identifier: MIT
// Tests for the VMM loader's texture creation, image validation and the page layout of a loaded texture.

#include "TestUtils.h"
#include "VmmLoaderTestUtils.h"
#include <DemandLoading/Internal/HipCalls.h>
#include <climits>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace hip_demand::vmm::test {

using hip_demand::internal::HipFaultState;
using hip_demand::internal::HipOperation;

namespace {

class VmmTextureTest : public VmmLoaderTest
{
  protected:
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

    // The steps of a registration that came to their place for a test and were not made to fail.
    size_t registrationSteps() const
    {
        size_t count = 0;
        for( const auto& record : faults_->records() )
            count += record.operation == HipOperation::VmmRegistration && !record.injected ? 1 : 0;
        return count;
    }

    std::shared_ptr<HipFaultState> faults_ = std::make_shared<HipFaultState>();
};

std::shared_ptr<TestImage> image1024( uint32_t numChannels = 1, uint32_t numMipLevels = 11 )
{
    return std::make_shared<TestImage>( 1024, 1024, numMipLevels, true, 0xAA, numChannels );
}

// Names the type that a member function returns. For decltype() only: the function has no body.
template <typename Result, typename Class, typename... Arguments>
Result returnTypeOf( Result ( Class::* )( Arguments... ) );

}  // namespace

// --- default options ---

TEST_F( VmmTextureTest, DefaultOptionsReserve256GiB )
{
    createLoader( vmmDefaults() );
    EXPECT_EQ( options_.vmm.maxVirtualPages, 4u * 1024u * 1024u );
    EXPECT_EQ( context_.pageSize, size_t( 64 ) * 1024 );
    EXPECT_NE( context_.pageMemory.ptr, nullptr );
    EXPECT_EQ( context_.pageMemory.len, size_t( 256 ) << 30 );
    EXPECT_EQ( context_.resourceTable.textureTiles.count, options_.vmm.maxVirtualPages );
    // The common defaults: 4096 textures, 8192 requests, and no memory budget.
    EXPECT_EQ( context_.resourceTable.textureInfos.count, 4096u );
    EXPECT_EQ( context_.requestedResources.len, 8192u );
    EXPECT_FALSE( impl_->budget().limited );
}

TEST_F( VmmTextureTest, LoaderWithDefaultOptionsLoadsATexture )
{
    createLoader( vmmDefaults() );
    const DeviceTextureInfo     info    = loadTextureInfo( loader_->createTexture( image1024(), TextureDescriptor{} ) );
    const std::vector<uint32_t> pageIds = loadLevel0( info );
    ASSERT_EQ( pageIds.size(), 16u );
    for( uint32_t pageId : pageIds )
    {
        EXPECT_TRUE( isResident( pageId ) ) << "page " << pageId;
        EXPECT_EQ( pageValue( pageId ), 0xAA ) << "page " << pageId;
    }
}

TEST_F( VmmTextureTest, VirtualPageCountOutsideTheLimitsIsRejected )
{
    // Without the check HIP refuses zero pages with another exception, and it reserves one page more than 1 TiB.
    Options options             = defaultOptions();
    options.vmm.maxVirtualPages = 0;
    EXPECT_THROW( DemandTextureLoader loader( options ), std::invalid_argument );
    options.vmm.maxVirtualPages = PageSystem::MAX_VIRTUAL_PAGES + 1;
    EXPECT_THROW( DemandTextureLoader loader( options ), std::invalid_argument );
}

// --- the tag of the backend ---

// No fixture: the check needs no device.
TEST( VmmOptionsTag, OnlyTheTagOfTheVmmBackendIsTaken )
{
    Options options{};
    // The default tag is that of the hardware backend.
    ASSERT_EQ( options.backend, Backend::HardwareTextures );
    for( Backend backend : { Backend::HardwareTextures, Backend::None, static_cast<Backend>( 7 ) } )
    {
        SCOPED_TRACE( testing::Message() << "backend " << static_cast<uint32_t>( backend ) );
        options.backend = backend;
        try
        {
            DemandTextureLoaderImpl::requireVmmBackend( options );
            ADD_FAILURE() << "the tag was accepted";
        }
        catch( const std::invalid_argument& error )
        {
            const std::string text = error.what();
            EXPECT_NE( text.find( "Options::backend" ), std::string::npos ) << text;
            EXPECT_NE( text.find( "got " + std::to_string( static_cast<uint32_t>( backend ) ) ), std::string::npos ) << text;
        }
    }
    options.backend = Backend::Vmm;
    EXPECT_EQ( &DemandTextureLoaderImpl::requireVmmBackend( options ), &options );
}

// The implementation examines the tag first, then the budget, then the number of virtual pages. It examines each
// option before the first HIP call of the creation (VmmOptionsCheck.OneFunctionExaminesEachOptionInOrder). The texts
// show the order.
// The one class selects the implementation by the tag, so it gives this implementation no other tag: the test makes
// the implementation alone. LoaderClassTest has the tags of the class.
TEST_F( VmmTextureTest, OptionsOfAnotherBackendAreRefusedFirst )
{
    const auto errorOf = []( const Options& options ) -> std::string {
        try
        {
            DemandTextureLoaderImpl loader( options );
        }
        catch( const std::invalid_argument& error )
        {
            return error.what();
        }
        return "no std::invalid_argument";
    };

    // The defaults of Options have the tag of the hardware backend.
    EXPECT_NE( errorOf( Options{} ).find( "Options::backend" ), std::string::npos ) << errorOf( Options{} );

    for( Backend backend : { Backend::HardwareTextures, Backend::None } )
    {
        SCOPED_TRACE( testing::Message() << "backend " << static_cast<uint32_t>( backend ) );
        Options options = defaultOptions();
        options.backend = backend;
        EXPECT_NE( errorOf( options ).find( "Options::backend" ), std::string::npos ) << errorOf( options );

        // Three wrong fields: the text names the tag.
        options.maxTextureBytes     = 1;
        options.vmm.maxVirtualPages = 0;
        EXPECT_NE( errorOf( options ).find( "Options::backend" ), std::string::npos ) << errorOf( options );
    }

    // With the tag of this backend: the budget comes before the number of virtual pages.
    Options options             = defaultOptions();
    options.maxTextureBytes     = 1;
    options.vmm.maxVirtualPages = 0;
    EXPECT_NE( errorOf( options ).find( "Options::maxTextureBytes" ), std::string::npos ) << errorOf( options );
    options.maxTextureBytes = 0;
    EXPECT_NE( errorOf( options ).find( "maxVirtualPages" ), std::string::npos ) << errorOf( options );

    // The control: the same options with valid values make a loader.
    EXPECT_NO_THROW( createLoader( defaultOptions() ) );
}

// Each check of the options is in one function, which makes no HIP call. The constructor of the implementation calls
// it for its first member that reads the options, before the page system makes the first HIP call of the loader: read
// in vmm/DemandTextureLoaderImpl.cpp. The VMM loader has no hook that counts its HIP calls, so this test shows the
// function and the order of its checks, and the test below shows that the creation gives the same texts.
// No fixture: the function needs no device.
TEST( VmmOptionsCheck, OneFunctionExaminesEachOptionInOrder )
{
    const auto errorOf = []( const Options& options ) -> std::string {
        try
        {
            DemandTextureLoaderImpl::requireValidOptions( options );
        }
        catch( const std::invalid_argument& error )
        {
            return error.what();
        }
        return "no std::invalid_argument";
    };
    const auto names = [&]( const Options& options, const char* field ) {
        const std::string text = errorOf( options );
        return testing::AssertionResult( text.find( field ) != std::string::npos ) << "the text is: " << text;
    };

    Options valid{};
    valid.backend             = Backend::Vmm;
    valid.vmm.maxVirtualPages = 4096;
    EXPECT_EQ( &DemandTextureLoaderImpl::requireValidOptions( valid ), &valid );

    // Each wrong option alone.
    Options options = valid;
    options.backend = Backend::HardwareTextures;
    EXPECT_TRUE( names( options, "Options::backend" ) );
    options                 = valid;
    options.maxTextureBytes = 65535;
    EXPECT_TRUE( names( options, "Options::maxTextureBytes" ) );
    options                     = valid;
    options.vmm.maxVirtualPages = 0;
    EXPECT_TRUE( names( options, "maxVirtualPages" ) );
    options.vmm.maxVirtualPages = PageSystem::MAX_VIRTUAL_PAGES + 1;
    EXPECT_TRUE( names( options, "maxVirtualPages" ) );
    options             = valid;
    options.maxTextures = 0;
    EXPECT_TRUE( names( options, "maxTextures" ) );
    options.maxTextures = 1024 * 1024 + 1;
    EXPECT_TRUE( names( options, "maxTextures" ) );
    options             = valid;
    options.maxRequests = 0;
    EXPECT_TRUE( names( options, "Options::maxRequests" ) );

    // The order: each option is wrong, and the checks come one after the other as the wrong ones are corrected.
    options                     = valid;
    options.backend             = Backend::None;
    options.maxTextureBytes     = 1;
    options.vmm.maxVirtualPages = 0;
    options.maxTextures         = 0;
    options.maxRequests         = 0;
    EXPECT_TRUE( names( options, "Options::backend" ) );
    options.backend = Backend::Vmm;
    EXPECT_TRUE( names( options, "Options::maxTextureBytes" ) );
    options.maxTextureBytes = 0;
    EXPECT_TRUE( names( options, "maxVirtualPages" ) );
    options.vmm.maxVirtualPages = 4096;
    EXPECT_TRUE( names( options, "maxTextures" ) );
    options.maxTextures = 16;
    EXPECT_TRUE( names( options, "Options::maxRequests" ) );
    options.maxRequests = 1;
    EXPECT_EQ( errorOf( options ), "no std::invalid_argument" );

    // The group of the other backend is not examined.
    options.hardware.minResidentFrames = ~0u;
    EXPECT_EQ( errorOf( options ), "no std::invalid_argument" );
}

// The creation refuses a wrong maxTextures and a maxRequests of 0 with std::invalid_argument, as it refuses the tag,
// the budget and the number of virtual pages. The text is that of the check: the creation did not come to a later
// step. Before, the loader examined these two fields after its first HIP calls.
TEST_F( VmmTextureTest, TheNumberOfTexturesAndOfRequestsIsExaminedWithTheOtherOptions )
{
    const auto errorOf = []( const Options& options ) -> std::string {
        try
        {
            DemandTextureLoader loader( options );
        }
        catch( const std::invalid_argument& error )
        {
            return error.what();
        }
        catch( const std::exception& error )
        {
            return std::string( "another exception: " ) + error.what();
        }
        return "no exception";
    };

    Options options     = defaultOptions();
    options.maxTextures = 0;
    EXPECT_NE( errorOf( options ).find( "maxTextures" ), std::string::npos ) << errorOf( options );
    options.maxTextures = 1024 * 1024 + 1;
    EXPECT_NE( errorOf( options ).find( "maxTextures" ), std::string::npos ) << errorOf( options );
    options             = defaultOptions();
    options.maxRequests = 0;
    EXPECT_NE( errorOf( options ).find( "Options::maxRequests" ), std::string::npos ) << errorOf( options );

    // The number of virtual pages comes before the number of textures, and that one before the number of requests.
    options                     = defaultOptions();
    options.vmm.maxVirtualPages = 0;
    options.maxTextures         = 0;
    options.maxRequests         = 0;
    EXPECT_NE( errorOf( options ).find( "maxVirtualPages" ), std::string::npos ) << errorOf( options );
    options.vmm.maxVirtualPages = 4096;
    EXPECT_NE( errorOf( options ).find( "maxTextures" ), std::string::npos ) << errorOf( options );

    // The control: the same options with valid values make a loader.
    EXPECT_NO_THROW( createLoader( defaultOptions() ) );
}

// --- the resource ids of the options ---

// No fixture: the function needs no device. Options whose resources do not fit 32 bits are a wrong argument. The
// creation of a loader does not come there: it refuses such a number of virtual pages first.
TEST( VmmResourceTable, OptionsWhoseResourcesDoNotFitAreAWrongArgument )
{
    Options options{};
    options.backend             = Backend::Vmm;
    options.maxTextures         = 16;
    options.vmm.maxVirtualPages = 4096;
    const ResourceTable table   = DemandTextureLoaderImpl::resourceTableOf( options );
    EXPECT_EQ( table.textureTiles.count, 4096u );
    EXPECT_EQ( table.textureInfos.count, 16u );
    EXPECT_EQ( table.cascades.count, 0u );
    EXPECT_EQ( table.count(), 4096u + 16u );

    options.vmm.maxVirtualPages = ~0u;
    EXPECT_THROW( DemandTextureLoaderImpl::resourceTableOf( options ), std::invalid_argument );
    options.vmm.maxVirtualPages = ~0u - 16u;
    EXPECT_NO_THROW( DemandTextureLoaderImpl::resourceTableOf( options ) );
    options.vmm.enableCascades = true;
    EXPECT_THROW( DemandTextureLoaderImpl::resourceTableOf( options ), std::invalid_argument );

    options.vmm.maxVirtualPages = 4096;
    options.maxTextures         = 0;
    EXPECT_THROW( DemandTextureLoaderImpl::resourceTableOf( options ), std::invalid_argument );
    options.maxTextures = 1024 * 1024 + 1;
    EXPECT_THROW( DemandTextureLoaderImpl::resourceTableOf( options ), std::invalid_argument );
    options.maxTextures = 1024 * 1024;
    EXPECT_EQ( DemandTextureLoaderImpl::resourceTableOf( options ).cascades.count, 1024u * 1024u * MAX_TILED_MIP_LEVELS );
}

// --- creation ---

TEST_F( VmmTextureTest, TexturesGetSequentialIds )
{
    createLoader( defaultOptions() );
    for( uint32_t i = 0; i < options_.maxTextures; ++i )
        EXPECT_EQ( loader_->createTexture( image1024(), TextureDescriptor{} ), i );
    EXPECT_EQ( loader_->getStatistics().numTextures, options_.maxTextures );
}

// The two functions return the id, and no object that the caller must ask for the id. The public class has
// createTexture(). Only the VMM implementation has createUdimTexture().
static_assert( std::is_same_v<decltype( returnTypeOf( &DemandTextureLoader::createTexture ) ), uint32_t> );
static_assert( std::is_same_v<decltype( returnTypeOf( &DemandTextureLoaderImpl::createTexture ) ), uint32_t> );
static_assert( std::is_same_v<decltype( returnTypeOf( &DemandTextureLoaderImpl::createUdimTexture ) ), uint32_t> );

TEST_F( VmmTextureTest, EachCallThatReturnsUsesTheNextIds )
{
    createLoader( defaultOptions() );
    const auto image = image1024();
    EXPECT_EQ( loader_->createTexture( image, TextureDescriptor{} ), 0u );
    // The same image source again gets a new id.
    EXPECT_EQ( loader_->createTexture( image, TextureDescriptor{} ), 1u );
    // A call that throws uses no id.
    EXPECT_THROW( loader_->createTexture( nullptr, TextureDescriptor{} ), std::invalid_argument );

    // A grid returns the id of its first entry. Each entry takes one id, also an empty cell.
    const std::vector<std::shared_ptr<ImageSource>> cells{ image, nullptr, nullptr, image };
    const uint32_t grid = impl_->createUdimTexture( cells, std::vector<TextureDescriptor>( 4 ), 2, 2 );
    EXPECT_EQ( grid, 2u );
    const uint32_t last = loader_->createTexture( image, TextureDescriptor{} );
    EXPECT_EQ( last, 6u );
    // The statistics do not count the two empty cells.
    EXPECT_EQ( loader_->getStatistics().numTextures, 5u );

    // The device has the same ids: the last entry of the grid, and the texture after the grid.
    requestResources( { textureInfoResourceId( grid + 3 ), textureInfoResourceId( last ) } );
    EXPECT_TRUE( readTextureInfo( grid + 3 ).isLoaded() );
    EXPECT_EQ( readTextureInfo( grid + 3 ).udimStartTexture, grid );
    EXPECT_TRUE( readTextureInfo( last ).isLoaded() );
    EXPECT_FALSE( readTextureInfo( last ).isUdim() );
}

TEST_F( VmmTextureTest, NullImageIsRejected )
{
    createLoader( defaultOptions() );
    EXPECT_THROW( loader_->createTexture( nullptr, TextureDescriptor{} ), std::invalid_argument );
}

TEST_F( VmmTextureTest, TextureCountIsLimited )
{
    createLoader( defaultOptions() );
    for( uint32_t i = 0; i < options_.maxTextures; ++i )
        loader_->createTexture( image1024(), TextureDescriptor{} );
    EXPECT_THROW( loader_->createTexture( image1024(), TextureDescriptor{} ), std::runtime_error );
    // Nor does a UDIM grid fit any more.
    EXPECT_THROW( impl_->createUdimTexture( { image1024() }, { TextureDescriptor{} }, 1, 1 ), std::runtime_error );
}

TEST_F( VmmTextureTest, UdimGridIsValidated )
{
    createLoader( defaultOptions() );
    const std::vector<std::shared_ptr<ImageSource>> images( 4, image1024() );
    const std::vector<TextureDescriptor>            descriptors( 4 );

    EXPECT_THROW( impl_->createUdimTexture( images, descriptors, 0, 4 ), std::invalid_argument );
    EXPECT_THROW( impl_->createUdimTexture( images, descriptors, 4, 0 ), std::invalid_argument );
    EXPECT_THROW( impl_->createUdimTexture( images, descriptors, 0x10000, 1 ), std::invalid_argument );
    EXPECT_THROW( impl_->createUdimTexture( images, descriptors, 1, 0x10000 ), std::invalid_argument );
    EXPECT_THROW( impl_->createUdimTexture( images, descriptors, 2, 2, 0 ), std::invalid_argument );
    EXPECT_THROW( impl_->createUdimTexture( images, descriptors, 2, 2, 256 ), std::invalid_argument );
    // One image and one descriptor per cell and channel.
    EXPECT_THROW( impl_->createUdimTexture( images, descriptors, 2, 1 ), std::invalid_argument );
    EXPECT_THROW( impl_->createUdimTexture( images, descriptors, 2, 2, 2 ), std::invalid_argument );
    EXPECT_THROW( impl_->createUdimTexture( images, std::vector<TextureDescriptor>( 3 ), 2, 2 ), std::invalid_argument );
    // 3x3 cells of 2 channels exceed the 16 textures.
    EXPECT_THROW( impl_->createUdimTexture( std::vector<std::shared_ptr<ImageSource>>( 18, image1024() ),
                                            std::vector<TextureDescriptor>( 18 ), 3, 3, 2 ),
                  std::runtime_error );

    // Subtextures must use normalized coordinates; an empty cell's descriptor is not looked at.
    std::vector<TextureDescriptor> unnormalized( 4 );
    unnormalized[3].normalizedCoords = false;
    EXPECT_THROW( impl_->createUdimTexture( images, unnormalized, 2, 2 ), std::invalid_argument );
    std::vector<std::shared_ptr<ImageSource>> withEmptyCell = images;
    withEmptyCell[3]                                        = nullptr;
    EXPECT_NO_THROW( impl_->createUdimTexture( withEmptyCell, unnormalized, 2, 2 ) );

    // Nothing was created by the rejected calls.
    EXPECT_EQ( loader_->createTexture( image1024(), TextureDescriptor{} ), 4u );
}

TEST_F( VmmTextureTest, UdimCellsCarryTheGrid )
{
    createLoader( defaultOptions() );
    loader_->createTexture( image1024(), TextureDescriptor{} );  // Texture 0, so the grid does not start at 0.

    // A 2x1 grid of 2 channels: cell 1's second channel is empty.
    const std::vector<std::shared_ptr<ImageSource>> images{ image1024(), image1024( 4 ), image1024(), nullptr };
    const uint32_t entry = impl_->createUdimTexture( images, std::vector<TextureDescriptor>( 4 ), 2, 1, 2 );
    EXPECT_EQ( entry, 1u );
    EXPECT_EQ( loader_->getStatistics().numTextures, 4u );

    for( uint32_t id = 1; id <= 4; ++id )
    {
        requestResources( { textureInfoResourceId( id ) } );
        const DeviceTextureInfo info = readTextureInfo( id );
        EXPECT_TRUE( isResourceResident( textureInfoResourceId( id ) ) ) << "texture " << id;
        EXPECT_TRUE( info.isLoaded() ) << "texture " << id;
        EXPECT_TRUE( info.isUdim() ) << "texture " << id;
        EXPECT_EQ( info.udimStartTexture, 1u ) << "texture " << id;
        EXPECT_EQ( info.udim(), 2u ) << "texture " << id;
        EXPECT_EQ( info.vdim(), 1u ) << "texture " << id;
        EXPECT_EQ( info.udimChannels(), 2u ) << "texture " << id;
        EXPECT_EQ( info.isEmpty(), id == 4 ) << "texture " << id;
    }
    const DeviceTextureInfo empty = readTextureInfo( 4 );
    EXPECT_EQ( empty.mipCount(), 0u );
    EXPECT_EQ( empty.mipTailPage, INVALID_PAGE );
    EXPECT_EQ( empty.width, 0u );
    EXPECT_EQ( readTextureInfo( 2 ).numChannels(), 4u );

    // A plain texture is not part of a grid.
    requestResources( { textureInfoResourceId( 0 ) } );
    EXPECT_FALSE( readTextureInfo( 0 ).isUdim() );
}

TEST_F( VmmTextureTest, AllEmptyUdimGridIsValid )
{
    createLoader( defaultOptions() );
    const uint32_t entry = impl_->createUdimTexture( { nullptr, nullptr }, std::vector<TextureDescriptor>( 2 ), 2, 1 );
    EXPECT_EQ( loader_->getStatistics().numTextures, 0u );
    requestResources( { textureInfoResourceId( entry ) } );
    const DeviceTextureInfo info = readTextureInfo( entry );
    EXPECT_TRUE( info.isLoaded() );
    EXPECT_TRUE( info.isEmpty() );
    EXPECT_TRUE( info.isUdim() );
    EXPECT_EQ( info.udim(), 2u );
}

// --- an image that does not open ---

// An image source whose open() fails, in each way: it throws, it returns with the source not open, or it returns an
// info that is not valid. The texture is loaded and empty, the state of an empty cell of a UDIM grid: its record is
// resident, so no launch requests the texture again. The loop of the test launches until nothing is requested, and
// it ends. The statistics count one failed open, and the log has one line for the texture.
// Before L14 the texture was never resident, and each launch requested it again.
TEST_F( VmmTextureTest, AnImageThatDoesNotOpenMakesTheTextureLoadedAndEmpty )
{
    for( FailingOpenImage::Failure failure : FailingOpenImage::eachFailure() )
    {
        SCOPED_TRACE( FailingOpenImage::nameOf( failure ) );
        createLoader( defaultOptions() );
        loader_->createTexture( image1024(), TextureDescriptor{} );  // Texture 0, so the texture of the test is not 0.
        const auto     image    = std::make_shared<FailingOpenImage>( failure );
        const uint32_t texture  = loader_->createTexture( image, TextureDescriptor{} );
        const uint32_t resource = textureInfoResourceId( texture );
        ASSERT_EQ( texture, 1u );
        EXPECT_EQ( image->numOpens(), 0u ) << "createTexture() does not open the image";
        EXPECT_FALSE( readTextureInfo( texture ).isLoaded() );

        // The launches of a client: until a launch requests nothing. The limit makes a loop with no end a failed test.
        hip_demand::test::LoaderLogCapture log;
        const int                          maxLaunches = 8;
        std::vector<int>                   requests;
        for( int launch = 0; launch < maxLaunches; ++launch )
        {
            Ticket ticket = requestResources( { resource } );
            EXPECT_EQ( ticket.numTasksRemaining(), 0 );
            requests.push_back( ticket.numTasksTotal() );
            if( requests.back() == 0 )
                break;
        }
        const std::string logged = log.stop();
        EXPECT_EQ( requests, ( std::vector<int>{ 1, 0 } ) ) << "the first launch requests the texture, and the second "
                                                               "one requests nothing";

        EXPECT_TRUE( isResourceResident( resource ) );
        EXPECT_TRUE( isEmptyRecord( readTextureInfo( texture ) ) );
        EXPECT_EQ( image->numOpens(), 1u );
        EXPECT_EQ( image->getNumTilesRead(), 0u );

        const Statistics stats = loader_->getStatistics();
        EXPECT_EQ( stats.numFailedOpens, 1u );
        EXPECT_EQ( stats.numFailedRequests, 0u );
        EXPECT_EQ( stats.numFailedReads, 0u );
        EXPECT_EQ( stats.numTextures, 2u ) << "the texture stays registered";
        EXPECT_EQ( stats.residentTileBytes, 0u ) << "an empty texture has no page";
        EXPECT_EQ( image->numGetInfos(), 0u ) << "the loader read the info of an image that did not open";

        // One line, and it names the texture. For open() that throws a std::exception it has the text of the image.
        EXPECT_EQ( hip_demand::test::countLines( logged, "the image did not open" ), 1u ) << logged;
        EXPECT_EQ( hip_demand::test::countLines( logged,
                                                 "vmm loader: texture 1: the image did not open, and the texture is "
                                                 "empty" ),
                   1u )
            << logged;
        EXPECT_EQ( hip_demand::test::countLines( logged, "vmm loader: resource" ), 0u )
            << "no line of a failed request: " << logged;
        if( failure == FailingOpenImage::Failure::Throws )
            EXPECT_EQ( hip_demand::test::countLines( logged, "the image of the test does not open" ), 1u ) << logged;

        // The end of this loader, before the loop makes the next one.
        loader_.reset();
    }
}

// A texture whose image did not open stays empty until the loader is destroyed. unloadTexture() and unloadAll() have
// nothing to unload, and a launch after them does not request the texture: the loader does not open the image again.
// The loader goes on with the textures whose image opens.
TEST_F( VmmTextureTest, ATextureWhoseImageDidNotOpenStaysEmpty )
{
    createLoader( defaultOptions() );
    const auto     image    = std::make_shared<FailingOpenImage>( FailingOpenImage::Failure::Throws );
    const uint32_t texture  = loader_->createTexture( image, TextureDescriptor{} );
    const uint32_t resource = textureInfoResourceId( texture );
    requestUntilResident( { resource } );
    ASSERT_TRUE( isResourceResident( resource ) );
    ASSERT_EQ( image->numOpens(), 1u );

    hip_demand::test::LoaderLogCapture log;
    loader_->unloadTexture( texture );
    EXPECT_EQ( requestResources( { resource } ).numTasksTotal(), 0 ) << "the launch after unloadTexture()";
    EXPECT_EQ( impl_->pendingUnloadCount(), 0u );
    loader_->unloadAll();
    EXPECT_EQ( requestResources( { resource } ).numTasksTotal(), 0 ) << "the launch after unloadAll()";
    EXPECT_TRUE( isResourceResident( resource ) );
    EXPECT_TRUE( isEmptyRecord( readTextureInfo( texture ) ) );
    EXPECT_EQ( image->numOpens(), 1u ) << "the loader opened the image again";
    Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numFailedOpens, 1u );
    EXPECT_EQ( stats.numUnloadedPages, 0u );
    EXPECT_EQ( stats.numFailedRequests, 0u );
    const std::string logged = log.stop();
    EXPECT_EQ( hip_demand::test::countLines( logged, "the image did not open" ), 0u ) << "a second line: " << logged;

    // A texture that comes later gets its pages from the first page: the empty texture has none.
    const uint32_t          valid = loader_->createTexture( image1024(), TextureDescriptor{} );
    const DeviceTextureInfo info  = loadTextureInfo( valid );
    EXPECT_FALSE( info.isEmpty() );
    EXPECT_EQ( info.getMipLevel( 0 ).startPage, 0u );
    EXPECT_EQ( loadLevel0( info ).size(), 16u );
    stats = loader_->getStatistics();
    EXPECT_EQ( stats.numFailedOpens, 1u );
    EXPECT_EQ( stats.numTextures, 2u );
}

// --- validation ---

// An image whose info the loader cannot serve does not open: its texture is loaded and empty, and no launch requests
// it again. The info is not valid, or it has a size, a count of mip levels, a count of channels or a format that the
// loader does not serve.
// Before L14 the name of the test was InvalidImagesDoNotLoad: such a texture was never resident, and each launch
// requested it again.
TEST_F( VmmTextureTest, InvalidImagesAreEmptyTextures )
{
    createLoader( defaultOptions() );
    const auto broken = []( auto&& change ) {
        auto image = image1024();
        change( image->mutableInfo() );
        return image;
    };
    const std::vector<std::shared_ptr<TestImage>> images{
        broken( []( TextureInfo& info ) { info.isValid = false; } ),
        broken( []( TextureInfo& info ) { info.width = 0; } ),
        broken( []( TextureInfo& info ) { info.height = 0; } ),
        broken( []( TextureInfo& info ) { info.numMipLevels = 0; } ),
        broken( []( TextureInfo& info ) { info.numChannels = 0; } ),
        broken( []( TextureInfo& info ) { info.numChannels = 5; } ),
        broken( []( TextureInfo& info ) { info.format = static_cast<hipArray_Format>( 0xFF ); } ),
    };
    hip_demand::test::LoaderLogCapture log;
    for( const auto& image : images )
    {
        const uint32_t texture = loader_->createTexture( image, TextureDescriptor{} );
        SCOPED_TRACE( testing::Message() << "texture " << texture );
        EXPECT_EQ( requestResources( { textureInfoResourceId( texture ) } ).numTasksTotal(), 1 );
        EXPECT_TRUE( isResourceResident( textureInfoResourceId( texture ) ) );
        EXPECT_TRUE( isEmptyRecord( readTextureInfo( texture ) ) );
        EXPECT_EQ( requestResources( { textureInfoResourceId( texture ) } ).numTasksTotal(), 0 ) << "the second launch";
    }
    const std::string logged = log.stop();
    EXPECT_EQ( hip_demand::test::countLines( logged, "the image did not open, and the texture is empty" ), images.size() ) << logged;
    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numFailedOpens, images.size() );
    EXPECT_EQ( stats.numFailedRequests, 0u );
    EXPECT_EQ( stats.numTextures, images.size() );

    // The loader goes on serving valid textures, from the first page: the failed ones got none.
    const uint32_t          texture = loader_->createTexture( image1024(), TextureDescriptor{} );
    const DeviceTextureInfo info    = loadTextureInfo( texture );
    EXPECT_EQ( info.getMipLevel( 0 ).startPage, 0u );
    EXPECT_EQ( loadLevel0( info ).size(), 16u );
}

TEST_F( VmmTextureTest, TextureBeyondTheVirtualPagesDoesNotLoad )
{
    Options options             = defaultOptions();
    options.vmm.maxVirtualPages = 8;
    createLoader( options );

    // 16 pages do not fit; after the failure, a texture of 4 pages and one of 1 do, and the next 4 do not.
    const uint32_t large = loader_->createTexture( std::make_shared<TestImage>( 1024, 1024, 1, true, 0xAA ), TextureDescriptor{} );
    requestResources( { textureInfoResourceId( large ) } );
    EXPECT_FALSE( isResourceResident( textureInfoResourceId( large ) ) );
    EXPECT_FALSE( readTextureInfo( large ).isLoaded() );

    const uint32_t          medium     = loader_->createTexture( std::make_shared<TestImage>( 512, 512, 1, true, 0xAA ), TextureDescriptor{} );
    const DeviceTextureInfo mediumInfo = loadTextureInfo( medium );
    EXPECT_EQ( mediumInfo.getMipLevel( 0 ).startPage, 0u );
    EXPECT_EQ( loadLevel0( mediumInfo ).size(), 4u );

    const uint32_t          small     = loader_->createTexture( std::make_shared<TestImage>( 256, 256, 1, true, 0xAA ), TextureDescriptor{} );
    const DeviceTextureInfo smallInfo = loadTextureInfo( small );
    EXPECT_EQ( smallInfo.mipTailPage, 4u );

    const uint32_t last = loader_->createTexture( std::make_shared<TestImage>( 512, 512, 1, true, 0xAA ), TextureDescriptor{} );
    requestResources( { textureInfoResourceId( last ) } );
    EXPECT_FALSE( readTextureInfo( last ).isLoaded() );

    // A limit is no failed open: the image opened. The request is a failed request, and it stays not resident.
    const Statistics stats = loader_->getStatistics();
    EXPECT_EQ( stats.numFailedOpens, 0u );
    EXPECT_EQ( stats.numFailedRequests, 2u );
}

// --- layout ---

TEST_F( VmmTextureTest, DescriptorIsEncodedInTheTextureInfo )
{
    createLoader( defaultOptions() );
    TextureDescriptor descriptor{};
    descriptor.addressMode[0]   = hipAddressModeClamp;
    descriptor.addressMode[1]   = hipAddressModeMirror;
    descriptor.filterMode       = hipFilterModePoint;
    descriptor.mipmapFilterMode = hipFilterModePoint;
    descriptor.normalizedCoords = false;
    descriptor.maxAnisotropy    = 8;
    descriptor.sRGB             = true;
    const DeviceTextureInfo info = loadTextureInfo( loader_->createTexture( image1024(), descriptor ) );
    EXPECT_EQ( info.addressMode( 0 ), static_cast<uint32_t>( hipAddressModeClamp ) );
    EXPECT_EQ( info.addressMode( 1 ), static_cast<uint32_t>( hipAddressModeMirror ) );
    EXPECT_EQ( info.filterMode(), static_cast<uint32_t>( hipFilterModePoint ) );
    EXPECT_EQ( info.mipmapFilterMode(), static_cast<uint32_t>( hipFilterModePoint ) );
    EXPECT_FALSE( info.normalizedCoords() );
    EXPECT_EQ( info.maxAnisotropy(), 8u );
    EXPECT_TRUE( info.sRGB() );
    EXPECT_FALSE( info.wideOffsets() );
    EXPECT_FALSE( info.isEmpty() );
    EXPECT_EQ( info.width, 1024u );
    EXPECT_EQ( info.height, 1024u );

    const DeviceTextureInfo defaults = loadTextureInfo( loader_->createTexture( image1024(), TextureDescriptor{} ) );
    EXPECT_EQ( defaults.addressMode( 0 ), static_cast<uint32_t>( hipAddressModeWrap ) );
    EXPECT_EQ( defaults.addressMode( 1 ), static_cast<uint32_t>( hipAddressModeWrap ) );
    EXPECT_EQ( defaults.filterMode(), static_cast<uint32_t>( hipFilterModeLinear ) );
    EXPECT_EQ( defaults.mipmapFilterMode(), static_cast<uint32_t>( hipFilterModeLinear ) );
    EXPECT_TRUE( defaults.normalizedCoords() );
    EXPECT_EQ( defaults.maxAnisotropy(), 16u );
    EXPECT_FALSE( defaults.sRGB() );
}

TEST_F( VmmTextureTest, SrgbFlagIsSetFor8BitUnsignedImagesOnly )
{
    createLoader( defaultOptions() );
    TextureDescriptor descriptor{};
    descriptor.sRGB = true;

    // With any number of channels.
    for( uint32_t channels = 1; channels <= 4; ++channels )
        EXPECT_TRUE( loadTextureInfo( loader_->createTexture( image1024( channels ), descriptor ) ).sRGB() ) << channels << " channels";

    // The sampler does not decode another format, so the record does not ask for it.
    for( hipArray_Format format : { HIP_AD_FORMAT_SIGNED_INT8, HIP_AD_FORMAT_UNSIGNED_INT16, HIP_AD_FORMAT_HALF, HIP_AD_FORMAT_FLOAT } )
    {
        const auto image             = image1024( 4 );
        image->mutableInfo().format  = format;
        const DeviceTextureInfo info = loadTextureInfo( loader_->createTexture( image, descriptor ) );
        EXPECT_EQ( info.format(), format );
        EXPECT_FALSE( info.sRGB() ) << "format " << format;
    }
}

// A maxAnisotropy outside 1 to 16 is not refused: createTexture() and createUdimTexture() make 0 into 1 and a value
// above 16 into 16, and the record has that value. It has 5 bits for it: 32 and 33 must not arrive as 0 and 1. The
// hardware loader has the same rule (RegistrationErrors.MaxAnisotropyOutside1To16IsClampedInEachCall).
TEST_F( VmmTextureTest, AnisotropyOutside1To16IsClamped )
{
    const std::pair<unsigned int, uint32_t> values[] = { { 0u, 1u },   { 1u, 1u },   { 16u, 16u }, { 17u, 16u },
                                                         { 32u, 16u }, { 33u, 16u }, { 40u, 16u }, { UINT_MAX, 16u } };
    // Each value registers three textures: one of createTexture() and the two cells of a grid.
    Options options     = defaultOptions();
    options.maxTextures = static_cast<uint32_t>( 3 * std::size( values ) );
    createLoader( options );
    for( const auto& [value, stored] : values )
    {
        SCOPED_TRACE( ::testing::Message() << "maxAnisotropy " << value );
        TextureDescriptor descriptor{};
        descriptor.maxAnisotropy = value;
        uint32_t texture = InvalidTextureId;
        ASSERT_NO_THROW( texture = loader_->createTexture( image1024(), descriptor ) );
        EXPECT_EQ( loadTextureInfo( texture ).maxAnisotropy(), stored );

        // Each cell of a grid has its own descriptor: the second cell has the value 2.
        std::vector<TextureDescriptor> descriptors( 2, descriptor );
        descriptors[1].maxAnisotropy = 2;
        uint32_t grid = InvalidTextureId;
        ASSERT_NO_THROW( grid = impl_->createUdimTexture( { image1024(), image1024() }, descriptors, 2, 1 ) );
        EXPECT_EQ( loadTextureInfo( grid ).maxAnisotropy(), stored );
        EXPECT_EQ( loadTextureInfo( grid + 1 ).maxAnisotropy(), 2u );
    }
}

// A wrong descriptor: an address mode or a filter mode that HIP does not name. createTexture() and
// createUdimTexture() examine each descriptor first, and throw std::invalid_argument with the name of the field. The call registers nothing and uses no id. The hardware loader has the same rule
// (RegistrationErrors.WrongDescriptorIsRefusedFirstAndUsesNoId).
TEST_F( VmmTextureTest, WrongDescriptorIsRefusedFirstAndUsesNoId )
{
    struct Wrong
    {
        const char*       field;
        TextureDescriptor descriptor;
    };
    std::vector<Wrong> cases;
    const auto add = [&cases]( const char* field, void ( *change )( TextureDescriptor& ) ) {
        TextureDescriptor descriptor{};
        change( descriptor );
        cases.push_back( { field, descriptor } );
    };
    // HIP names the address modes 0 to 3, and the filter modes 0 and 1. The device record keeps two bits of an address
    // mode and one bit of a filter mode: 4 would be wrap there, and 2 would be the point filter.
    add( "addressMode[0]", []( TextureDescriptor& d ) { d.addressMode[0] = static_cast<hipTextureAddressMode>( 4 ); } );
    add( "addressMode[0]", []( TextureDescriptor& d ) { d.addressMode[0] = static_cast<hipTextureAddressMode>( -1 ); } );
    add( "addressMode[1]", []( TextureDescriptor& d ) { d.addressMode[1] = static_cast<hipTextureAddressMode>( 4 ); } );
    add( "filterMode", []( TextureDescriptor& d ) { d.filterMode = static_cast<hipTextureFilterMode>( 2 ); } );
    add( "filterMode", []( TextureDescriptor& d ) { d.filterMode = static_cast<hipTextureFilterMode>( -1 ); } );
    add( "mipmapFilterMode", []( TextureDescriptor& d ) { d.mipmapFilterMode = static_cast<hipTextureFilterMode>( 2 ); } );

    // The text of the std::invalid_argument that the call throws.
    const auto refusal = []( const std::function<void()>& call ) -> std::string {
        try
        {
            call();
        }
        catch( const std::invalid_argument& e )
        {
            return e.what();
        }
        catch( const std::exception& e )
        {
            ADD_FAILURE() << "the call threw another type of exception: " << e.what();
            return {};
        }
        ADD_FAILURE() << "the call threw nothing";
        return {};
    };

    Options options     = defaultOptions();
    options.maxTextures = 6;
    createLoader( options );
    const auto image = image1024();
    for( const Wrong& wrong : cases )
    {
        SCOPED_TRACE( wrong.field );
        const std::string field = std::string( "TextureDescriptor::" ) + wrong.field;
        std::string       text  = refusal( [&] { loader_->createTexture( image, wrong.descriptor ); } );
        EXPECT_NE( text.find( field ), std::string::npos ) << text;
        // The descriptor comes first: with no image source too, the exception names the descriptor.
        text = refusal( [&] { loader_->createTexture( nullptr, wrong.descriptor ); } );
        EXPECT_NE( text.find( field ), std::string::npos ) << text;

        // A grid of 2 x 2 with two empty cells. The wrong descriptor is that of a cell with an image (0), or that of
        // an empty cell (1).
        const std::vector<std::shared_ptr<ImageSource>> cells{ image, nullptr, nullptr, image };
        for( size_t cell : { size_t( 0 ), size_t( 1 ) } )
        {
            std::vector<TextureDescriptor> descriptors( 4 );
            descriptors[cell] = wrong.descriptor;
            text              = refusal( [&] { impl_->createUdimTexture( cells, descriptors, 2, 2 ); } );
            EXPECT_NE( text.find( field ), std::string::npos ) << "cell " << cell << ": " << text;
            // With a wrong grid size too, the exception names the descriptor.
            text = refusal( [&] { impl_->createUdimTexture( cells, descriptors, 0, 2 ); } );
            EXPECT_NE( text.find( field ), std::string::npos ) << "cell " << cell << ": " << text;
        }
    }
    // The loader kept no reference to the image of a refused call, and did not open it.
    EXPECT_EQ( image.use_count(), 1 );
    EXPECT_FALSE( image->isOpen() );
    EXPECT_EQ( loader_->getStatistics().numTextures, 0u );

    // No refused call used an id or a place of maxTextures: the loader has its six ids, 0 to 5.
    EXPECT_EQ( loader_->createTexture( image, TextureDescriptor{} ), 0u );
    const std::vector<std::shared_ptr<ImageSource>> cells{ image, nullptr, nullptr, image };
    EXPECT_EQ( impl_->createUdimTexture( cells, std::vector<TextureDescriptor>( 4 ), 2, 2 ), 1u );
    EXPECT_EQ( loader_->createTexture( image, TextureDescriptor{} ), 5u );
    EXPECT_THROW( loader_->createTexture( image, TextureDescriptor{} ), std::runtime_error );
}

// A registration is all or nothing, also when an allocation of the loader fails: createTexture() then throws
// std::bad_alloc, registers nothing and uses no id. The loader has a place before each step of a registration that
// allocates, and the test makes the step number 1, 2 and so on throw there. The steps of a new image source: its
// image record, the entry of the record in the map, the texture, the room in the list of the textures, and the
// room in the list of the image record. An image source that has an id has the last three.
// After each call that throws, the loader is as before: the textures, the image sources, the reference to the
// image source, and the ids of the image. The call that returns gives the id that the calls that threw did not use.
TEST_F( VmmTextureTest, ACreateTextureWhoseAllocationFailsRegistersNothing )
{
    struct Case
    {
        const char* name;
        bool        hasAnId;
        size_t      steps;
    };
    for( const Case& c : { Case{ "a new image source", false, 5 }, Case{ "an image source that has an id", true, 3 } } )
    {
        SCOPED_TRACE( c.name );
        createLoaderWithFaults( defaultOptions() );
        ASSERT_NE( impl_, nullptr );
        // The texture 0 is of another image. Its record is not loaded, so that image has no page.
        EXPECT_EQ( loader_->createTexture( image1024(), TextureDescriptor{} ), 0u );
        const auto image = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Tiles );
        if( c.hasAnId )
            EXPECT_EQ( loader_->createTexture( image, TextureDescriptor{} ), 1u );
        const uint32_t   nextId      = c.hasAnId ? 2 : 1;
        const Statistics before      = loader_->getStatistics();
        const long       usersBefore = image.use_count();
        ASSERT_EQ( usersBefore, c.hasAnId ? 2 : 1 );
        ASSERT_EQ( impl_->sharedIdCount( 1 ), c.hasAnId ? 1u : 0u );

        TextureDescriptor clamp{};
        clamp.addressMode[0] = clamp.addressMode[1] = hipAddressModeClamp;
        for( size_t step = 1; step <= c.steps; ++step )
        {
            SCOPED_TRACE( testing::Message() << "the step " << step << " throws" );
            faults_->fail( HipOperation::VmmRegistration, hipErrorOutOfMemory, step );
            EXPECT_THROW( loader_->createTexture( image, clamp ), std::bad_alloc );
            const Statistics stats = loader_->getStatistics();
            EXPECT_EQ( stats.numTextures, before.numTextures );
            EXPECT_EQ( stats.numImageSources, before.numImageSources );
            EXPECT_EQ( image.use_count(), usersBefore ) << "the loader keeps a reference of a call that threw";
            EXPECT_EQ( impl_->sharedIdCount( 1 ), c.hasAnId ? 1u : 0u );
            EXPECT_EQ( impl_->sharedIdCount( nextId ), 0u ) << "a texture has the id of a call that threw";
        }

        // The call that returns. It came to each step, so no step lost its place for the test.
        const size_t stepsBefore = registrationSteps();
        EXPECT_EQ( loader_->createTexture( image, clamp ), nextId ) << "a call that threw used an id";
        EXPECT_EQ( registrationSteps() - stepsBefore, c.steps );
        EXPECT_EQ( image.use_count(), 2 ) << "the loader holds one reference to the image source";
        EXPECT_EQ( impl_->sharedIdCount( nextId ), c.hasAnId ? 2u : 1u );
        const Statistics after = loader_->getStatistics();
        EXPECT_EQ( after.numTextures, before.numTextures + 1 );
        EXPECT_EQ( after.numImageSources, before.numImageSources + ( c.hasAnId ? 0 : 1 ) );

        // The record of the new id loads, with its descriptor and with the pages of its image. The image got its
        // pages one time, from the first page, and it was opened one time.
        const DeviceTextureInfo info = loadTextureInfo( nextId );
        EXPECT_FALSE( info.isEmpty() );
        EXPECT_EQ( info.addressMode( 0 ), static_cast<uint32_t>( hipAddressModeClamp ) );
        EXPECT_EQ( info.getMipLevel( 0 ).startPage, 0u );
        EXPECT_EQ( info.mipTailPage, 21u );
        if( c.hasAnId )
        {
            const DeviceTextureInfo first = loadTextureInfo( 1 );
            EXPECT_TRUE( haveTheSameImage( first, info ) );
            EXPECT_EQ( first.addressMode( 0 ), static_cast<uint32_t>( hipAddressModeWrap ) );
        }
        EXPECT_EQ( image->numOpens(), 1u );
        EXPECT_EQ( loadTextureInfo( 0 ).getMipLevel( 0 ).startPage, 22u ) << "the pages of the next image";
    }
}

// The same for a UDIM grid: a call that throws std::bad_alloc registers no cell, and it keeps no image record of
// a new image source. The grid of 2 x 2 has the entries X, X, an empty cell, and Y. X is a new image source, and
// Y has an id. The steps: the image record of X and its entry in the map (2), the textures of the four cells (4),
// the room in the list of the textures (1), and the room in the lists of the image records of X and of Y (2).
// Before L16 an allocation that failed at one cell left the cells before it registered.
TEST_F( VmmTextureTest, ACreateUdimTextureWhoseAllocationFailsRegistersNothing )
{
    createLoaderWithFaults( defaultOptions() );
    ASSERT_NE( impl_, nullptr );
    const auto y = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Tiles );
    const auto x = std::make_shared<TestImage>( 1024, 1024, 11, TestImage::Pattern::Tiles );
    ASSERT_EQ( loader_->createTexture( y, TextureDescriptor{} ), 0u );
    const std::vector<std::shared_ptr<ImageSource>> cells{ x, x, nullptr, y };
    const std::vector<TextureDescriptor>            descriptors( 4 );
    const Statistics                                before   = loader_->getStatistics();
    const long                                      usersOfX = x.use_count();
    const long                                      usersOfY = y.use_count();
    ASSERT_EQ( before.numTextures, 1u );
    ASSERT_EQ( before.numImageSources, 1u );

    constexpr size_t steps = 9;
    for( size_t step = 1; step <= steps; ++step )
    {
        SCOPED_TRACE( testing::Message() << "the step " << step << " throws" );
        faults_->fail( HipOperation::VmmRegistration, hipErrorOutOfMemory, step );
        EXPECT_THROW( impl_->createUdimTexture( cells, descriptors, 2, 2 ), std::bad_alloc );
        const Statistics stats = loader_->getStatistics();
        EXPECT_EQ( stats.numTextures, 1u ) << "a cell of a call that threw is registered";
        EXPECT_EQ( stats.numImageSources, 1u ) << "the loader keeps an image record of a call that threw";
        EXPECT_EQ( x.use_count(), usersOfX ) << "the loader keeps a reference of a call that threw";
        EXPECT_EQ( y.use_count(), usersOfY );
        EXPECT_EQ( impl_->sharedIdCount( 0 ), 1u ) << "the list of the image record of Y changed";
        for( uint32_t id = 1; id <= 4; ++id )
            EXPECT_EQ( impl_->sharedIdCount( id ), 0u ) << "id " << id;
    }

    // The call that returns: its first id is the next id, and it came to each step.
    const size_t stepsBefore = registrationSteps();
    EXPECT_EQ( impl_->createUdimTexture( cells, descriptors, 2, 2 ), 1u ) << "a call that threw used an id";
    EXPECT_EQ( registrationSteps() - stepsBefore, steps );
    EXPECT_EQ( x.use_count(), usersOfX + 1 ) << "one image record for the two cells of X";
    EXPECT_EQ( y.use_count(), usersOfY );
    EXPECT_EQ( impl_->sharedIdCount( 1 ), 2u );
    EXPECT_EQ( impl_->sharedIdCount( 2 ), 2u );
    EXPECT_EQ( impl_->sharedIdCount( 3 ), 0u ) << "an empty cell has no image";
    EXPECT_EQ( impl_->sharedIdCount( 4 ), 2u );
    EXPECT_EQ( impl_->sharedIdCount( 0 ), 2u ) << "the texture of Y and the cell of Y";
    const Statistics after = loader_->getStatistics();
    EXPECT_EQ( after.numTextures, 4u );
    EXPECT_EQ( after.numImageSources, 2u );

    // Each cell has its grid, and the pages of its image.
    requestResources( { textureInfoResourceId( 0 ), textureInfoResourceId( 1 ), textureInfoResourceId( 2 ),
                        textureInfoResourceId( 3 ), textureInfoResourceId( 4 ) } );
    for( uint32_t id = 1; id <= 4; ++id )
    {
        const DeviceTextureInfo info = readTextureInfo( id );
        EXPECT_TRUE( info.isLoaded() ) << "id " << id;
        EXPECT_EQ( info.udimStartTexture, 1u ) << "id " << id;
        EXPECT_EQ( info.udim(), 2u ) << "id " << id;
        EXPECT_EQ( info.vdim(), 2u ) << "id " << id;
    }
    EXPECT_TRUE( readTextureInfo( 3 ).isEmpty() );
    EXPECT_TRUE( haveTheSameImage( readTextureInfo( 1 ), readTextureInfo( 2 ) ) );
    EXPECT_TRUE( haveTheSameImage( readTextureInfo( 0 ), readTextureInfo( 4 ) ) );
    EXPECT_FALSE( haveTheSameImage( readTextureInfo( 0 ), readTextureInfo( 1 ) ) );
    EXPECT_FALSE( readTextureInfo( 0 ).isUdim() );
    EXPECT_EQ( x->numOpens(), 1u );
    EXPECT_EQ( y->numOpens(), 1u );
}

TEST_F( VmmTextureTest, TileShapeFollowsTheTexelSize )
{
    createLoader( defaultOptions() );
    struct Case
    {
        uint32_t channels, tileWidth, tileHeight, mipTailFirstLevel;
    };
    // A tile fills a 64 KiB page, as square as a power of two allows; an rgb8 tile fills 48 KiB of it.
    // The tail starts at the first level whose chain of coarser levels fits a page.
    const Case cases[] = { { 1, 256, 256, 3 }, { 2, 256, 128, 3 }, { 3, 128, 128, 3 }, { 4, 128, 128, 4 } };
    for( const Case& c : cases )
    {
        const DeviceTextureInfo info = loadTextureInfo( loader_->createTexture( image1024( c.channels ), TextureDescriptor{} ) );
        EXPECT_EQ( info.numChannels(), c.channels );
        EXPECT_EQ( info.bytesPerTexel(), c.channels );
        EXPECT_EQ( info.format(), HIP_AD_FORMAT_UNSIGNED_INT8 );
        EXPECT_EQ( info.tileWidth(), c.tileWidth ) << c.channels << " channels";
        EXPECT_EQ( info.tileHeight(), c.tileHeight ) << c.channels << " channels";
        EXPECT_EQ( info.mipCount(), 11u );
        EXPECT_EQ( info.mipTailFirstLevel(), c.mipTailFirstLevel ) << c.channels << " channels";
        EXPECT_LE( info.mipTailLevelOffset( info.mipCount() ), PageSystem::PAGE_BYTES );
    }
}

TEST_F( VmmTextureTest, TextureWithoutMipLevelsHasNoTail )
{
    createLoader( defaultOptions() );
    const DeviceTextureInfo info = loadTextureInfo( loader_->createTexture( image1024( 1, 1 ), TextureDescriptor{} ) );
    EXPECT_EQ( info.mipCount(), 1u );
    EXPECT_EQ( info.mipTailFirstLevel(), 1u );
    EXPECT_EQ( info.mipTailPage, INVALID_PAGE );
    EXPECT_EQ( info.getMipLevel( 0 ).pageCount(), 16u );

    // A level that fits a page on its own is a tail.
    const DeviceTextureInfo tiny = loadTextureInfo( loader_->createTexture( std::make_shared<TestImage>( 256, 256, 1, true, 0 ), TextureDescriptor{} ) );
    EXPECT_EQ( tiny.mipTailFirstLevel(), 0u );
    EXPECT_EQ( tiny.mipTailPage, 16u );
}

TEST_F( VmmTextureTest, LevelsOfTexturesArePackedInOrder )
{
    createLoader( defaultOptions() );
    // 1024x1024 with 256x256 tiles: 16, 4 and 1 pages, then the tail. 512x512: 4 and 1 pages, then the tail.
    const DeviceTextureInfo a = loadTextureInfo( loader_->createTexture( image1024(), TextureDescriptor{} ) );
    const DeviceTextureInfo b = loadTextureInfo( loader_->createTexture( std::make_shared<TestImage>( 512, 512, 10, true, 0 ), TextureDescriptor{} ) );

    EXPECT_EQ( a.cascadeLevel, 0u );
    EXPECT_EQ( a.getMipLevel( 0 ).startPage, 0u );
    EXPECT_EQ( a.getMipLevel( 0 ).tilesX, 4u );
    EXPECT_EQ( a.getMipLevel( 0 ).tilesY, 4u );
    EXPECT_EQ( a.getMipLevel( 1 ).startPage, 16u );
    EXPECT_EQ( a.getMipLevel( 2 ).startPage, 20u );
    EXPECT_EQ( a.mipTailPage, 21u );
    EXPECT_TRUE( a.getMipLevel( 3 ).mipTail );
    EXPECT_EQ( a.getMipLevel( 3 ).startPage, 21u );

    EXPECT_EQ( b.mipTailFirstLevel(), 2u );
    EXPECT_EQ( b.getMipLevel( 0 ).startPage, 22u );
    EXPECT_EQ( b.getMipLevel( 1 ).startPage, 26u );
    EXPECT_EQ( b.mipTailPage, 27u );
}

TEST_F( VmmTextureTest, EdgeTilesCountTowardsTheLevel )
{
    createLoader( defaultOptions() );
    // 1000x600 with 256x256 tiles: 4x3 tiles on level 0, 2x2 on level 1 (500x300); level 2 (250x150) and down fit the tail.
    const DeviceTextureInfo info = loadTextureInfo( loader_->createTexture( std::make_shared<TestImage>( 1000, 600, 10, true, 0 ), TextureDescriptor{} ) );
    EXPECT_EQ( info.getMipLevel( 0 ).tilesX, 4u );
    EXPECT_EQ( info.getMipLevel( 0 ).tilesY, 3u );
    EXPECT_EQ( info.getMipLevel( 0 ).pageCount(), 12u );
    EXPECT_EQ( info.getMipLevel( 1 ).width, 500u );
    EXPECT_EQ( info.getMipLevel( 1 ).height, 300u );
    EXPECT_EQ( info.getMipLevel( 1 ).pageCount(), 4u );
    EXPECT_EQ( info.getMipLevel( 1 ).startPage, 12u );
    EXPECT_EQ( info.mipTailFirstLevel(), 2u );
    EXPECT_EQ( info.mipTailPage, 16u );
}

TEST_F( VmmTextureTest, MoreTiledLevelsThanWordsAreClamped )
{
    // Virtual pages are only reserved: 2^19 pages are 32 GiB of address space.
    Options options             = defaultOptions();
    options.vmm.maxVirtualPages = 1u << 19;
    options.maxTextures         = 2;
    createLoader( options );

    // 131072x131072 8-bit: levels 0..9 would be tiled (level 9 is one 256x256 tile), so the texture keeps its first
    // nine levels and loses the tail. Its finest level spans 16 GiB, more than 32-bit offsets reach.
    const uint32_t          texture = loader_->createTexture( std::make_shared<TestImage>( 131072, 131072, 18, true, 0 ), TextureDescriptor{} );
    const DeviceTextureInfo info    = loadTextureInfo( texture );
    EXPECT_EQ( info.mipCount(), MAX_TILED_MIP_LEVELS );
    EXPECT_EQ( info.mipTailFirstLevel(), MAX_TILED_MIP_LEVELS );
    EXPECT_EQ( info.mipTailPage, INVALID_PAGE );
    EXPECT_TRUE( info.wideOffsets() );
    uint32_t page = 0;
    for( uint32_t level = 0; level < MAX_TILED_MIP_LEVELS; ++level )
    {
        const DeviceMipLevel mip = info.getMipLevel( level );
        EXPECT_FALSE( mip.mipTail ) << "level " << level;
        EXPECT_EQ( mip.startPage, page ) << "level " << level;
        EXPECT_EQ( mip.tilesX, 512u >> level ) << "level " << level;
        page += mip.pageCount();
    }
    EXPECT_EQ( page, 349524u );

    const DeviceTextureInfo small = loadTextureInfo( loader_->createTexture( image1024(), TextureDescriptor{} ) );
    EXPECT_EQ( small.getMipLevel( 0 ).startPage, page );
    EXPECT_FALSE( small.wideOffsets() );
}

}  // namespace hip_demand::vmm::test
