// SPDX-License-Identifier: MIT
// Host tests of DeviceContextBlock: the layout, an empty block and matches(). They need no GPU.

#include <DemandLoading/DeviceContextBlock.h>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <cstring>
#include <type_traits>

// DeviceContextBlockHeaderAlone.cpp makes sure that this name is not defined after DeviceContextBlock.h. That check
// shows nothing if the include guard of the HIP header gets another name.
#if !defined( HIP_INCLUDE_HIP_HIP_RUNTIME_H )
#error "The include guard of <hip/hip_runtime.h> has another name. Correct DeviceContextBlockHeaderAlone.cpp."
#endif

// In DeviceContextBlockHeaderAlone.cpp, which includes DeviceContextBlock.h and no other header.
bool deviceContextBlockHeaderAlone();

namespace {

using hip_demand::Backend;
using hip_demand::contextBytesOf;
using hip_demand::DeviceContextBlock;
using hip_demand::DeviceContextBlockLayoutVersion;
using hip_demand::matches;

static_assert( std::is_standard_layout<DeviceContextBlock>::value, "offsetof needs a standard layout" );
static_assert( std::is_trivially_copyable<DeviceContextBlock>::value, "a launch copies the block as bytes" );
static_assert( std::is_same<std::underlying_type<Backend>::type, uint32_t>::value, "the tag is 4 bytes" );

// The header of a block that a loader of this backend filled. The context bytes stay zeros.
constexpr DeviceContextBlock filledBlock( Backend backend )
{
    return DeviceContextBlock{ DeviceContextBlockLayoutVersion, backend, contextBytesOf( backend ), 0, {} };
}

// matches() is a constant expression.
static_assert( matches( filledBlock( Backend::HardwareTextures ), Backend::HardwareTextures ) );
static_assert( matches( filledBlock( Backend::Vmm ), Backend::Vmm ) );
static_assert( !matches( filledBlock( Backend::Vmm ), Backend::HardwareTextures ) );
static_assert( !matches( DeviceContextBlock{}, Backend::Vmm ) );

const Backend backends[] = { Backend::HardwareTextures, Backend::Vmm };

Backend otherBackend( Backend backend )
{
    return backend == Backend::Vmm ? Backend::HardwareTextures : Backend::Vmm;
}

}  // namespace

TEST( DeviceContextBlock, HeaderCompilesAloneWithNoHipHeader )
{
    EXPECT_TRUE( deviceContextBlockHeaderAlone() );
}

TEST( DeviceContextBlock, LayoutIs256BytesWithTheContextAtOffset16 )
{
    EXPECT_EQ( sizeof( DeviceContextBlock ), 256u );
    EXPECT_EQ( alignof( DeviceContextBlock ), 8u );
    EXPECT_EQ( offsetof( DeviceContextBlock, layoutVersion ), 0u );
    EXPECT_EQ( offsetof( DeviceContextBlock, backend ), 4u );
    EXPECT_EQ( offsetof( DeviceContextBlock, contextBytes ), 8u );
    EXPECT_EQ( offsetof( DeviceContextBlock, reserved ), 12u );
    EXPECT_EQ( offsetof( DeviceContextBlock, context ), 16u );
    EXPECT_EQ( sizeof( DeviceContextBlock::context ), 240u );
    EXPECT_EQ( sizeof( Backend ), 4u );

    EXPECT_EQ( static_cast<uint32_t>( Backend::None ), 0u );
    EXPECT_EQ( static_cast<uint32_t>( Backend::HardwareTextures ), 1u );
    EXPECT_EQ( static_cast<uint32_t>( Backend::Vmm ), 2u );
    EXPECT_EQ( DeviceContextBlockLayoutVersion, 1u );
}

TEST( DeviceContextBlock, ContextSizesAreThoseOfTheTwoBackends )
{
    EXPECT_EQ( contextBytesOf( Backend::HardwareTextures ), 56u );
    EXPECT_EQ( contextBytesOf( Backend::Vmm ), 184u );
    EXPECT_EQ( contextBytesOf( Backend::None ), 0u );
    EXPECT_EQ( contextBytesOf( static_cast<Backend>( 3 ) ), 0u );
    for( Backend backend : backends )
        EXPECT_LE( contextBytesOf( backend ), sizeof( DeviceContextBlock::context ) );
}

TEST( DeviceContextBlock, ANewBlockIsZeros )
{
    const unsigned char zeros[sizeof( DeviceContextBlock )] = {};

    const DeviceContextBlock block;
    EXPECT_EQ( std::memcmp( &block, zeros, sizeof( block ) ), 0 );
    EXPECT_EQ( block.layoutVersion, 0u );
    EXPECT_EQ( block.backend, Backend::None );
    EXPECT_EQ( block.contextBytes, 0u );

    // Storage that starts as zeros is an empty block.
    DeviceContextBlock fromZeros = filledBlock( Backend::Vmm );
    std::memcpy( &fromZeros, zeros, sizeof( fromZeros ) );
    EXPECT_EQ( fromZeros.backend, Backend::None );
    for( Backend backend : backends )
        EXPECT_FALSE( matches( fromZeros, backend ) );
}

TEST( DeviceContextBlock, AnEmptyBlockMatchesNoBackend )
{
    const DeviceContextBlock block;
    EXPECT_FALSE( matches( block, Backend::HardwareTextures ) );
    EXPECT_FALSE( matches( block, Backend::Vmm ) );
    EXPECT_FALSE( matches( block, Backend::None ) );

    // A tag and a size with no layout version: the block is still empty.
    for( Backend backend : backends )
    {
        DeviceContextBlock noVersion = filledBlock( backend );
        noVersion.layoutVersion      = 0;
        EXPECT_FALSE( matches( noVersion, backend ) );
    }
}

TEST( DeviceContextBlock, AFilledBlockMatchesItsBackendOnly )
{
    for( Backend backend : backends )
    {
        const DeviceContextBlock block = filledBlock( backend );
        EXPECT_TRUE( matches( block, backend ) );
        EXPECT_FALSE( matches( block, otherBackend( backend ) ) );
        EXPECT_FALSE( matches( block, Backend::None ) );
    }
}

TEST( DeviceContextBlock, TheContextBytesAndTheReservedFieldDoNotChangeTheResult )
{
    for( Backend backend : backends )
    {
        DeviceContextBlock block = filledBlock( backend );
        std::memset( block.context, 0xFF, sizeof( block.context ) );
        block.reserved = UINT32_MAX;
        EXPECT_TRUE( matches( block, backend ) );
        EXPECT_FALSE( matches( block, otherBackend( backend ) ) );
    }
}

TEST( DeviceContextBlock, AnotherLayoutVersionDoesNotMatch )
{
    for( Backend backend : backends )
    {
        for( uint32_t version : { 0u, DeviceContextBlockLayoutVersion + 1, 256u, UINT32_MAX } )
        {
            DeviceContextBlock block = filledBlock( backend );
            block.layoutVersion      = version;
            EXPECT_FALSE( matches( block, backend ) ) << "version " << version;
        }
    }
}

TEST( DeviceContextBlock, AnotherContextSizeDoesNotMatch )
{
    for( Backend backend : backends )
    {
        const uint32_t own = contextBytesOf( backend );
        for( uint32_t bytes : { 0u, own - 1, own + 1, own - 8, own + 8, contextBytesOf( otherBackend( backend ) ), 240u, UINT32_MAX } )
        {
            DeviceContextBlock block = filledBlock( backend );
            block.contextBytes       = bytes;
            EXPECT_FALSE( matches( block, backend ) ) << "size " << bytes;
        }
    }

    // The tag of one backend with the context size of the other matches neither.
    DeviceContextBlock mixed = filledBlock( Backend::HardwareTextures );
    mixed.contextBytes       = contextBytesOf( Backend::Vmm );
    EXPECT_FALSE( matches( mixed, Backend::HardwareTextures ) );
    EXPECT_FALSE( matches( mixed, Backend::Vmm ) );
}

TEST( DeviceContextBlock, ATagThatNamesNoBackendMatchesNothing )
{
    // The layout version is set, and the tag is None with no context.
    DeviceContextBlock none = filledBlock( Backend::None );
    EXPECT_EQ( none.contextBytes, 0u );
    EXPECT_FALSE( matches( none, Backend::None ) );
    EXPECT_FALSE( matches( none, Backend::HardwareTextures ) );
    EXPECT_FALSE( matches( none, Backend::Vmm ) );

    // A tag value that this header does not know, with each size that this header knows.
    const Backend unknown = static_cast<Backend>( 3 );
    for( uint32_t bytes : { 0u, contextBytesOf( Backend::HardwareTextures ), contextBytesOf( Backend::Vmm ) } )
    {
        DeviceContextBlock block = filledBlock( unknown );
        block.contextBytes       = bytes;
        EXPECT_FALSE( matches( block, unknown ) ) << "size " << bytes;
        EXPECT_FALSE( matches( block, Backend::HardwareTextures ) ) << "size " << bytes;
        EXPECT_FALSE( matches( block, Backend::Vmm ) ) << "size " << bytes;
    }
}
