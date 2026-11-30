// SPDX-License-Identifier: MIT
// Host tests of DeviceContextBlock: the layout, an empty block, matches() and the two deviceContext() functions.
// They need no GPU.

#include <DemandLoading/DeviceContextBlock.h>

#include <DemandLoading/DeviceContext.h>
#include <DemandLoading/VmmDeviceContext.h>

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

// The address of the block plus 16.
const void* contextAddress( const DeviceContextBlock& block )
{
    return reinterpret_cast<const unsigned char*>( &block ) + 16;
}

// A pointer value for a context field. No test reads through it.
template <typename T>
T* fakePointer( uintptr_t value )
{
    return reinterpret_cast<T*>( value );
}

static_assert( std::is_same<decltype( hip_demand::deviceContext( std::declval<const DeviceContextBlock&>() ) ), const hip_demand::DeviceContext&>::value,
               "hip_demand::deviceContext() gives the hardware context" );
static_assert( std::is_same<decltype( hip_demand::vmm::deviceContext( std::declval<const DeviceContextBlock&>() ) ), const hip_demand::vmm::DeviceContext&>::value,
               "hip_demand::vmm::deviceContext() gives the VMM context" );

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

TEST( DeviceContextBlock, TheTypedContextsHaveTheSizesOfTheHeader )
{
    EXPECT_EQ( sizeof( hip_demand::DeviceContext ), contextBytesOf( Backend::HardwareTextures ) );
    EXPECT_EQ( sizeof( hip_demand::vmm::DeviceContext ), contextBytesOf( Backend::Vmm ) );
    EXPECT_EQ( alignof( hip_demand::DeviceContext ), 8u );
    EXPECT_EQ( alignof( hip_demand::vmm::DeviceContext ), 8u );
}

TEST( DeviceContextBlock, TheHardwareContextIsAtOffset16 )
{
    hip_demand::DeviceContext stored{};
    stored.residentFlags   = fakePointer<uint32_t>( 0x1010 );
    stored.textures        = fakePointer<hip_demand::TextureObject>( 0x2020 );
    stored.requests        = fakePointer<uint32_t>( 0x3030 );
    stored.requestCount    = fakePointer<uint32_t>( 0x4040 );
    stored.requestOverflow = fakePointer<uint32_t>( 0x5050 );
    stored.maxTextures     = 6060;
    stored.maxRequests     = 7070;
    stored.samplers        = fakePointer<hip_demand::TextureSampler>( 0x8080 );

    DeviceContextBlock block = filledBlock( Backend::HardwareTextures );
    std::memcpy( block.context, &stored, sizeof( stored ) );

    const hip_demand::DeviceContext& context = hip_demand::deviceContext( block );
    EXPECT_EQ( static_cast<const void*>( &context ), contextAddress( block ) );
    EXPECT_EQ( context.residentFlags, stored.residentFlags );
    EXPECT_EQ( context.textures, stored.textures );
    EXPECT_EQ( context.requests, stored.requests );
    EXPECT_EQ( context.requestCount, stored.requestCount );
    EXPECT_EQ( context.requestOverflow, stored.requestOverflow );
    EXPECT_EQ( context.maxTextures, stored.maxTextures );
    EXPECT_EQ( context.maxRequests, stored.maxRequests );
    EXPECT_EQ( context.samplers, stored.samplers );
}

TEST( DeviceContextBlock, TheVmmContextIsAtOffset16 )
{
    namespace vmm = hip_demand::vmm;

    vmm::DeviceContext stored{};
    stored.resourceTable.textureTiles = vmm::ResourceTable::Range( 11, 12 );
    stored.resourceTable.textureInfos = vmm::ResourceTable::Range( 13, 14 );
    stored.resourceTable.cascades     = vmm::ResourceTable::Range( 15, 16 );
    stored.pageMemory                 = hip_demand::DeviceSpan<uint8_t>( fakePointer<uint8_t>( 0x1010 ), 21 );
    stored.residenceBits              = hip_demand::DeviceSpan<uint32_t>( fakePointer<uint32_t>( 0x2020 ), 22 );
    stored.textureInfos = hip_demand::DeviceSpan<vmm::DeviceTextureInfo>( fakePointer<vmm::DeviceTextureInfo>( 0x3030 ), 23 );
    stored.referenceBits      = hip_demand::DeviceSpan<uint32_t>( fakePointer<uint32_t>( 0x4040 ), 24 );
    stored.requestedResources = hip_demand::DeviceSpan<uint32_t>( fakePointer<uint32_t>( 0x5050 ), 25 );
    stored.evictionCandidates =
        hip_demand::DeviceSpan<vmm::EvictionCandidate>( fakePointer<vmm::EvictionCandidate>( 0x6060 ), 26 );
    stored.processedResources = hip_demand::DeviceSpan<uint32_t>( fakePointer<uint32_t>( 0x7070 ), 27 );
    stored.lru                = hip_demand::DeviceSpan<uint32_t>( fakePointer<uint32_t>( 0x8080 ), 28 );
    stored.counters           = hip_demand::DeviceSpan<uint32_t>( fakePointer<uint32_t>( 0x9090 ), 29 );
    stored.pageSize           = 65536;
    stored.requestIfResident  = true;

    DeviceContextBlock block = filledBlock( Backend::Vmm );
    std::memcpy( block.context, &stored, sizeof( stored ) );

    const vmm::DeviceContext& context = vmm::deviceContext( block );
    EXPECT_EQ( static_cast<const void*>( &context ), contextAddress( block ) );
    EXPECT_EQ( context.resourceTable.textureTiles.start, 11u );
    EXPECT_EQ( context.resourceTable.textureTiles.count, 12u );
    EXPECT_EQ( context.resourceTable.textureInfos.start, 13u );
    EXPECT_EQ( context.resourceTable.textureInfos.count, 14u );
    EXPECT_EQ( context.resourceTable.cascades.start, 15u );
    EXPECT_EQ( context.resourceTable.cascades.count, 16u );
    EXPECT_EQ( context.pageMemory.ptr, stored.pageMemory.ptr );
    EXPECT_EQ( context.pageMemory.len, 21u );
    EXPECT_EQ( context.residenceBits.ptr, stored.residenceBits.ptr );
    EXPECT_EQ( context.residenceBits.len, 22u );
    EXPECT_EQ( context.textureInfos.ptr, stored.textureInfos.ptr );
    EXPECT_EQ( context.textureInfos.len, 23u );
    EXPECT_EQ( context.referenceBits.ptr, stored.referenceBits.ptr );
    EXPECT_EQ( context.referenceBits.len, 24u );
    EXPECT_EQ( context.requestedResources.ptr, stored.requestedResources.ptr );
    EXPECT_EQ( context.requestedResources.len, 25u );
    EXPECT_EQ( context.evictionCandidates.ptr, stored.evictionCandidates.ptr );
    EXPECT_EQ( context.evictionCandidates.len, 26u );
    EXPECT_EQ( context.processedResources.ptr, stored.processedResources.ptr );
    EXPECT_EQ( context.processedResources.len, 27u );
    EXPECT_EQ( context.lru.ptr, stored.lru.ptr );
    EXPECT_EQ( context.lru.len, 28u );
    EXPECT_EQ( context.counters.ptr, stored.counters.ptr );
    EXPECT_EQ( context.counters.len, 29u );
    EXPECT_EQ( context.pageSize, 65536u );
    EXPECT_TRUE( context.requestIfResident );

    // The largest context leaves the last bytes of the block as they were.
    for( size_t i = sizeof( stored ); i < sizeof( block.context ); ++i )
        ASSERT_EQ( block.context[i], 0u ) << "byte " << i;
}

TEST( DeviceContextBlock, TheDeviceFunctionsDoNoCheck )
{
    // Each function is a cast. It gives the same address for an empty block and for a block of the other backend.
    const DeviceContextBlock empty;
    EXPECT_EQ( static_cast<const void*>( &hip_demand::deviceContext( empty ) ), contextAddress( empty ) );
    EXPECT_EQ( static_cast<const void*>( &hip_demand::vmm::deviceContext( empty ) ), contextAddress( empty ) );

    const DeviceContextBlock hardware = filledBlock( Backend::HardwareTextures );
    const DeviceContextBlock vmm      = filledBlock( Backend::Vmm );
    EXPECT_EQ( static_cast<const void*>( &hip_demand::vmm::deviceContext( hardware ) ), contextAddress( hardware ) );
    EXPECT_EQ( static_cast<const void*>( &hip_demand::deviceContext( vmm ) ), contextAddress( vmm ) );
}