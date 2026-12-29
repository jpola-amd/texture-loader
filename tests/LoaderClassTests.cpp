// SPDX-License-Identifier: MIT
// Tests of the one loader class: its constructor selects the backend, and it refuses a client that was compiled with
// another header. The destructor keeps an aborted implementation of each backend alive.
//
// The suites LoaderClass and LoaderClassTest run with the tests of the hardware loader ("--gtest_filter=-Vmm*"). Their
// tests make a loader of each backend, and they destroy each loader.
// The suite VmmLoaderClassTest runs with the tests of the VMM loader ("--gtest_filter=Vmm*"). Its test leaves an
// aborted implementation of each backend alive, as the VMM lifecycle tests do. No test of that run resets the device.

#include "TestUtils.h"
#include <DemandLoading/DeviceContext.h>
#include <DemandLoading/Internal/HipCalls.h>
#include <DemandLoading/LoaderImpl.h>
#include <DemandLoading/VmmDeviceContext.h>
#include <ImageSource/ImageSource.h>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

// LoaderHeaderAlone.cpp: the code of a client, with the HIP header and the header of the loader class only.
int loaderHeaderAloneClient( bool useVmm, hipStream_t stream );

namespace hip_demand {
namespace test {
namespace {

// The hook of the hardware loader for this thread: each HIP call that goes through it leaves a record.
struct ScopedHipRecords
{
    std::shared_ptr<internal::HipFaultState> state = std::make_shared<internal::HipFaultState>();
    ScopedHipRecords() { internal::setHipFaultState( state ); }
    ~ScopedHipRecords() { internal::setHipFaultState( nullptr ); }
};

// One level of 64 x 64 texels with one channel, each texel 0x5A. Both backends take it.
class OneLevelImage : public ImageSource
{
  public:
    OneLevelImage()
    {
        info_.width        = 64;
        info_.height       = 64;
        info_.numChannels  = 1;
        info_.format       = HIP_AD_FORMAT_UNSIGNED_INT8;
        info_.numMipLevels = 1;
        info_.isTiled      = true;
        info_.isValid      = true;
    }
    void open( TextureInfo* info ) override
    {
        open_ = true;
        if( info )
            *info = info_;
    }
    void               close() override { open_ = false; }
    bool               isOpen() const override { return open_; }
    const TextureInfo& getInfo() const override { return info_; }
    bool readMipLevel( char* dest, unsigned int mipLevel, unsigned int width, unsigned int height, hipStream_t ) override
    {
        if( mipLevel != 0 )
            return false;
        std::memset( dest, 0x5A, static_cast<size_t>( width ) * height );
        return true;
    }
    bool readTile( char* dest, unsigned int mipLevel, const Tile& tile, hipStream_t ) override
    {
        if( mipLevel != 0 )
            return false;
        std::memset( dest, 0x5A, static_cast<size_t>( tile.width ) * tile.height );
        return true;
    }
    bool               readBaseColor( float4& ) override { return false; }
    unsigned long long getNumBytesRead() const override { return 0; }
    double             getTotalReadTime() const override { return 0.0; }

  private:
    TextureInfo info_{};
    bool        open_ = false;
};

// Small options of a backend.
Options optionsOf( Backend backend )
{
    Options options;
    options.backend     = backend;
    options.maxTextures = 4;
    options.maxRequests = 16;
    options.maxThreads  = 1;
    if( backend == Backend::Vmm )
        options.vmm.maxVirtualPages = 256;
    return options;
}

const char* nameOf( Backend backend )
{
    return backend == Backend::Vmm ? "Backend::Vmm" : "Backend::HardwareTextures";
}

// The text of the std::invalid_argument of a call. Another exception and no exception give a text that names it.
template <class Call>
std::string refusalOf( Call&& call )
{
    try
    {
        call();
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
}

// A device that can make a loader of each backend, and one stream. The fixture does not reset the device at its
// end, as the fixture of the VMM tests: a test can leave an aborted implementation alive.
class LoaderClassTest : public ::testing::Test
{
  protected:
    void SetUp() override
    {
        int device = 0;
        ASSERT_NO_THROW( device = parseTestDevice( std::getenv( "HIP_DEMAND_TEST_DEVICE" ) ) );
        int deviceCount = 0;
        ASSERT_EQ( hipGetDeviceCount( &deviceCount ), hipSuccess );
        ASSERT_LT( device, deviceCount );
        ASSERT_EQ( hipSetDevice( device ), hipSuccess );
        int vmmSupported = 0;
        ASSERT_EQ( hipDeviceGetAttribute( &vmmSupported, hipDeviceAttributeVirtualMemoryManagementSupported, device ), hipSuccess );
        if( !vmmSupported )
            GTEST_SKIP() << "No virtual memory management: the device cannot make a VMM loader";
        ASSERT_EQ( hipStreamCreate( &stream_ ), hipSuccess );
    }

    void TearDown() override
    {
        if( stream_ )
            ASSERT_EQ( hipStreamDestroy( stream_ ), hipSuccess );
    }

    hipStream_t stream_ = nullptr;
};

// The same fixture with a name of the VMM run.
class VmmLoaderClassTest : public LoaderClassTest
{
};

}  // namespace

// The public class has no virtual function and takes no copy. A client makes it with options only.
TEST( LoaderClass, TheClassIsPlainAndHasOneConstructor )
{
    static_assert( !std::is_polymorphic_v<DemandTextureLoader> );
    static_assert( !std::is_copy_constructible_v<DemandTextureLoader> && !std::is_copy_assignable_v<DemandTextureLoader> );
    static_assert( !std::is_move_constructible_v<DemandTextureLoader> && !std::is_move_assignable_v<DemandTextureLoader> );
    static_assert( std::is_constructible_v<DemandTextureLoader, const Options&> );
    // No default constructor: the options have the backend. No conversion from options.
    static_assert( !std::is_default_constructible_v<DemandTextureLoader> );
    static_assert( !std::is_convertible_v<const Options&, DemandTextureLoader> );
    // The constructor with the version and the size is private: a client cannot name another version.
    static_assert( !std::is_constructible_v<DemandTextureLoader, const Options&, uint32_t, size_t> );
    // The class is one pointer to the implementation.
    static_assert( sizeof( DemandTextureLoader ) == sizeof( void* ) );
    SUCCEED();
}

// The structs and the defaults of InterfaceVersion 2. A client that was compiled with another layout is refused by
// the size of Options or by the version. So a change of a struct or of a default of the public header needs a new
// InterfaceVersion, and this test names the sizes of version 2. Version 2 changed the default of
// TextureDescriptor::maxAnisotropy from 1 to 16; the sizes are those of version 1.
TEST( LoaderClass, TheStructsOfInterfaceVersion2 )
{
    EXPECT_EQ( InterfaceVersion, 2u );
    EXPECT_EQ( TextureDescriptor{}.maxAnisotropy, 16u );
    static_assert( std::is_same_v<decltype( InterfaceVersion ), const uint32_t> );
#if defined( _WIN64 ) || defined( __x86_64__ ) || defined( __aarch64__ )
    static_assert( sizeof( HardwareOptions ) == 4 );
    static_assert( sizeof( VmmOptions ) == 16 );
    static_assert( sizeof( Options ) == 56 );
    static_assert( sizeof( TextureDescriptor ) == 24 );
    static_assert( sizeof( Statistics ) == 168 );
    static_assert( sizeof( Ticket ) == 16 );
#endif
    static_assert( sizeof( DeviceContextBlock ) == 256 );
}

// A loader of each backend comes from the one constructor, with Options::backend.
TEST_F( LoaderClassTest, TheConstructorMakesTheBackendOfTheOptions )
{
    for( Backend backend : { Backend::HardwareTextures, Backend::Vmm } )
    {
        SCOPED_TRACE( nameOf( backend ) );
        const Backend other = backend == Backend::Vmm ? Backend::HardwareTextures : Backend::Vmm;
        {
            std::unique_ptr<DemandTextureLoader> created;
            ASSERT_NO_THROW( created = std::make_unique<DemandTextureLoader>( optionsOf( backend ) ) );
            DemandTextureLoader& loader = *created;

            // The implementation behind the class is that of the backend.
            EXPECT_EQ( internal::LoaderAccess::impl( loader ).backend(), backend );
            EXPECT_EQ( hardwareImpl( loader ) != nullptr, backend == Backend::HardwareTextures );
            EXPECT_EQ( vmmImpl( loader ) != nullptr, backend == Backend::Vmm );

            // The same client code for both: a texture, a launch with no request, a pass, the counters.
            EXPECT_EQ( loader.createTexture( std::make_shared<OneLevelImage>(), TextureDescriptor{} ), 0u );
            EXPECT_EQ( loader.createTexture( std::make_shared<OneLevelImage>(), TextureDescriptor{} ), 1u );
            DeviceContextBlock block;
            loader.launchPrepare( stream_, block );
            ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
            EXPECT_TRUE( matches( block, backend ) ) << "the block has the tag " << static_cast<uint32_t>( block.backend );
            EXPECT_FALSE( matches( block, other ) );
            Ticket ticket = loader.processRequests( stream_, block );
            ticket.wait();
            EXPECT_EQ( ticket.numTasksTotal(), 0 );
            EXPECT_EQ( ticket.numTasksRemaining(), 0 );
            EXPECT_EQ( loader.getStatistics().numTextures, 2u );
            EXPECT_FALSE( loader.isAborted() );
            loader.unloadTexture( 0 );
            loader.unloadAll();

            // The end of a loader: each ticket is complete, and the stream is synchronized.
            ASSERT_EQ( hipStreamSynchronize( stream_ ), hipSuccess );
        }
    }
}

// A client includes the HIP header and DemandTextureLoader.h, and no other header of the loader. Its code is the same
// for both backends: the tag of the options is the one difference.
TEST_F( LoaderClassTest, AClientNeedsTheHipHeaderAndTheLoaderHeaderOnly )
{
    for( bool useVmm : { false, true } )
    {
        SCOPED_TRACE( useVmm ? "Backend::Vmm" : "Backend::HardwareTextures" );
        int failedStep = -1;
        ASSERT_NO_THROW( failedStep = loaderHeaderAloneClient( useVmm, stream_ ) );
        EXPECT_EQ( failedStep, 0 );
    }
}

// Options with no backend, and with a value that names no backend, are refused before a HIP call. The hook of the
// hardware loader counts the HIP calls: it has no record. The VMM implementation is not made at all for such a tag.
TEST_F( LoaderClassTest, OptionsWithNoBackendAreRefused )
{
    ScopedHipRecords records;
    for( Backend backend : { Backend::None, static_cast<Backend>( 3 ), static_cast<Backend>( 7 ), static_cast<Backend>( ~0u ) } )
    {
        SCOPED_TRACE( testing::Message() << "backend " << static_cast<uint32_t>( backend ) );
        Options options  = optionsOf( Backend::HardwareTextures );
        options.backend  = backend;
        std::string text = refusalOf( [&] { DemandTextureLoader loader( options ); } );
        EXPECT_NE( text.find( "Options::backend" ), std::string::npos ) << text;
        EXPECT_NE( text.find( std::to_string( static_cast<uint32_t>( backend ) ) ), std::string::npos ) << text;

        // The tag comes before each other field: the text names the tag also when the other fields are wrong.
        options.maxTextures         = 0;
        options.maxRequests         = 0;
        options.maxTextureBytes     = 1;
        options.vmm.maxVirtualPages = 0;
        text                        = refusalOf( [&] { DemandTextureLoader loader( options ); } );
        EXPECT_NE( text.find( "Options::backend" ), std::string::npos ) << text;
    }
    EXPECT_TRUE( records.state->records().empty() );
}

// The guard of the constructor. A client passes the InterfaceVersion and the sizeof( Options ) of its header through
// the inline constructor. This test passes other values through internal::LoaderAccess::create(), as a client with
// another header does. Each is refused before the options are read and before a HIP call.
TEST_F( LoaderClassTest, AClientWithAnotherHeaderIsRefused )
{
    for( Backend backend : { Backend::HardwareTextures, Backend::Vmm } )
    {
        SCOPED_TRACE( nameOf( backend ) );
        const Options    options = optionsOf( backend );
        ScopedHipRecords records;
        const auto       refused = [&]( uint32_t version, size_t bytes ) {
            const std::string text = refusalOf( [&] { internal::LoaderAccess::create( options, version, bytes ); } );
            return testing::AssertionResult( text.find( "another header" ) != std::string::npos ) << "the text is: " << text;
        };

        // Another InterfaceVersion.
        EXPECT_TRUE( refused( InterfaceVersion + 1, sizeof( Options ) ) );
        EXPECT_TRUE( refused( 0, sizeof( Options ) ) );
        // A client of the header of version 1: the same sizeof( Options ), and another default of maxAnisotropy.
        EXPECT_TRUE( refused( 1, sizeof( Options ) ) );
        // Another sizeof( Options ): a client with a field more, and one with a field less.
        EXPECT_TRUE( refused( InterfaceVersion, sizeof( Options ) + 8 ) );
        EXPECT_TRUE( refused( InterfaceVersion, sizeof( Options ) - 4 ) );
        EXPECT_TRUE( refused( InterfaceVersion, 0 ) );
        // Both.
        EXPECT_TRUE( refused( InterfaceVersion + 1, sizeof( Options ) + 8 ) );

        // The guard comes before the options: with a wrong tag and wrong fields the text is still that of the guard.
        // The library must not read options of another layout.
        Options wrong     = options;
        wrong.backend     = Backend::None;
        wrong.maxTextures = 0;
        const std::string text =
            refusalOf( [&] { internal::LoaderAccess::create( wrong, InterfaceVersion + 1, sizeof( Options ) ); } );
        EXPECT_NE( text.find( "another header" ), std::string::npos ) << text;

        // No refused call made a HIP call that the hook of the hardware loader counts.
        EXPECT_TRUE( records.state->records().empty() );

        // The control: the values of this header make a loader of the backend.
        std::unique_ptr<DemandTextureLoader> loader;
        ASSERT_NO_THROW( loader = internal::LoaderAccess::create( options, InterfaceVersion, sizeof( Options ) ) );
        ASSERT_NE( loader, nullptr );
        EXPECT_EQ( internal::LoaderAccess::impl( *loader ).backend(), backend );
    }
}

// The destructor of the class after abort(). The loader keeps each image source until it is destroyed, so a weak
// pointer to an image source says whether the implementation was destroyed.
// An aborted implementation of each backend stays alive, with all that it holds: its destructor makes HIP calls and
// joins the threads of the loader, and a thread of the loader or the stream callback of a pass can still come to it.
// An implementation that is not aborted is destroyed.
TEST_F( VmmLoaderClassTest, TheDestructorKeepsAnAbortedImplementationAlive )
{
    for( Backend backend : { Backend::HardwareTextures, Backend::Vmm } )
    {
        for( bool aborted : { false, true } )
        {
            SCOPED_TRACE( testing::Message() << nameOf( backend ) << ( aborted ? ", aborted" : ", not aborted" ) );
            std::weak_ptr<ImageSource> image;
            {
                DemandTextureLoader loader( optionsOf( backend ) );
                auto                source = std::make_shared<OneLevelImage>();
                image                      = source;
                ASSERT_EQ( loader.createTexture( std::move( source ), TextureDescriptor{} ), 0u );
                ASSERT_FALSE( image.expired() ) << "the loader keeps the image source";
                if( aborted )
                {
                    loader.abort();
                    EXPECT_TRUE( loader.isAborted() );
                }
            }
            EXPECT_EQ( !image.expired(), aborted );
        }
    }
}

}  // namespace test
}  // namespace hip_demand
