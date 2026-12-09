#pragma once

/// @file DeviceContext.h
/// @brief Device context for GPU texture sampling.
/// @note No HIP headers required. This header uses platform-agnostic types.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "DemandLoading/DeviceContextBlock.h"
#include "DemandLoading/TextureSampler.h"

namespace hip_demand {

/// Platform-agnostic texture object handle.
/// This is binary-compatible with hipTextureObject_t (unsigned long long).
using TextureObject = unsigned long long;

// Device context passed to kernels
// This structure contains GPU-accessible data for texture sampling
struct DeviceContext {
    uint32_t* residentFlags;      // Bit flags for texture residency
    TextureObject* textures;      // Array of texture objects
    uint32_t* requests;           // Request buffer
    uint32_t* requestCount;       // Atomic counter for requests
    uint32_t* requestOverflow;    // Flag set when request buffer overflows
    // The limit of the texture ids: the number of registered textures. An id at or above it is an
    // id that no texture has. It is not the capacity of the loader (Options::maxTextures):
    // the arrays have one element for each id below the capacity, and the capacity is not less
    // than this limit. An empty context has 0 here.
    uint32_t maxTextures;
    uint32_t maxRequests;
    // Appended after the original fields so their offsets stay unchanged.
    // Entry N is valid only while the resident flag for texture N is set.
    TextureSampler* samplers;     // Array of sampler records, one for each id below the capacity
    // One bit for each id below the capacity, cleared before each launch: the ids that the launch
    // has put in the request list. With it each id takes one entry of the list, and not one for
    // each wave that samples it. Null: no such bits, each wave records its own request.
    uint32_t* requestedFlags;
};

// A DeviceContextBlock holds this context at its offset 16. matches() compares with the size of contextBytesOf().
static_assert( sizeof( DeviceContext ) == contextBytesOf( Backend::HardwareTextures ),
               "DeviceContext has another size: correct contextBytesOf() in DeviceContextBlock.h" );
static_assert( sizeof( DeviceContext ) <= sizeof( DeviceContextBlock::context )
                   && offsetof( DeviceContextBlock, context ) % alignof( DeviceContext ) == 0
                   && alignof( DeviceContext ) <= alignof( DeviceContextBlock ),
               "DeviceContext must fit into the context bytes of DeviceContextBlock, at its alignment" );
static_assert( std::is_trivially_copyable<DeviceContext>::value, "A DeviceContextBlock holds DeviceContext as bytes" );

/// The context of the hardware-texture loader that a block holds: a cast of the bytes at offset 16.
/// The function does no check. The host makes sure of the block before the launch, with
/// matches( block, Backend::HardwareTextures ).
#if defined( __clang__ ) && defined( __HIP__ )
// Device code of HIP calls this function. The attributes need no HIP header.
__attribute__( ( host ) ) __attribute__( ( device ) ) __attribute__( ( always_inline ) )
#endif
inline const DeviceContext& deviceContext( const DeviceContextBlock& block )
{
    return *reinterpret_cast<const DeviceContext*>( block.context );
}

} // namespace hip_demand
