#pragma once

/// @file DeviceContextBlock.h
/// @brief One block that holds the device context of each backend, with a backend tag.
/// @note This header includes <cstdint> and <cstddef> only. It needs no HIP header: an application can include it
/// where the vector types of HIP cannot be declared.

#include <cstddef>
#include <cstdint>

namespace hip_demand {

/// The backend of a loader. It is also the tag of a block.
enum class Backend : uint32_t
{
    None             = 0,  // No backend. The tag of an empty block.
    HardwareTextures = 1,  // Whole textures in hardware texture objects. The context is hip_demand::DeviceContext.
    Vmm              = 2   // Tiles in virtual memory. The context is hip_demand::vmm::DeviceContext.
};

/// The layout version of DeviceContextBlock that this header has. 0 is no version: it marks an empty block.
constexpr uint32_t DeviceContextBlockLayoutVersion = 1;

/// The size in bytes of the typed context of a backend. 0 for a value that names no backend.
/// This header cannot include the device headers, so the sizes are numbers here. The device header of each backend
/// has a static_assert that its context has this size: DeviceContext.h and VmmDeviceContext.h.
constexpr uint32_t contextBytesOf( Backend backend ) noexcept
{
    return backend == Backend::HardwareTextures ? 64u : ( backend == Backend::Vmm ? 184u : 0u );
}

/// The device context of one loader for one launch: a header of 16 bytes, then the typed context of the backend.
///
/// A block of zeros is an empty block. Its tag is Backend::None.
/// Only a loader writes the four fields of the header: its launchPrepare( stream, block ) fills the block. A client
/// compares the block with matches() before the launch, and gives it to processRequests( stream, block ) of the same
/// loader after the launch. A loader refuses a block there that matches() is false for.
/// The block holds device pointers. It is valid for the launch that follows the launchPrepare() that filled it, and
/// for no other launch.
///
/// The layout is a device layout: 256 bytes, alignment 8, the context at offset 16. Device code takes the typed
/// context out of the block with hip_demand::deviceContext() of DeviceContext.h or with
/// hip_demand::vmm::deviceContext() of VmmDeviceContext.h. Those functions do no check.
struct alignas( 8 ) DeviceContextBlock
{
    uint32_t      layoutVersion = 0;  // 0: the block holds no context. 1: this layout.
    Backend       backend       = Backend::None;
    uint32_t      contextBytes  = 0;   // Size of the typed context that the loader stored.
    uint32_t      reserved      = 0;   // Fills the header to 16 bytes. Free for a later flag.
    unsigned char context[240]  = {};  // hip_demand::DeviceContext or hip_demand::vmm::DeviceContext.
};

static_assert( sizeof( DeviceContextBlock ) == 256 && alignof( DeviceContextBlock ) == 8,
               "DeviceContextBlock is a device layout: 256 bytes with alignment 8" );
static_assert( offsetof( DeviceContextBlock, layoutVersion ) == 0 && offsetof( DeviceContextBlock, backend ) == 4
                   && offsetof( DeviceContextBlock, contextBytes ) == 8
                   && offsetof( DeviceContextBlock, reserved ) == 12 && offsetof( DeviceContextBlock, context ) == 16,
               "DeviceContextBlock is a device layout: four fields of 4 bytes, then the context at offset 16" );
static_assert( sizeof( DeviceContextBlock::context ) == 240, "DeviceContextBlock has 240 bytes for the context" );

/// True when the block is filled, has the layout that this header knows, and holds the context of this backend.
/// The function does three checks:
///  - layoutVersion: false for an empty block, and for a block of another layout.
///  - backend: false for a block that a loader of another backend filled.
///  - contextBytes: false when the loader that filled the block has a context of another size than this header.
///    That is a client that was compiled with other headers of the loader than the library that it runs with.
/// False for Backend::None and for a value that names no backend: no block holds such a context.
/// The host calls this function before a launch. Device code does no check.
constexpr bool matches( const DeviceContextBlock& block, Backend backend ) noexcept
{
    return block.layoutVersion == DeviceContextBlockLayoutVersion && block.backend == backend
           && contextBytesOf( backend ) != 0 && block.contextBytes == contextBytesOf( backend );
}

}  // namespace hip_demand
