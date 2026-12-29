// SPDX-License-Identifier: MIT
// Shared by DeviceContextBlockTestKernel.hip and DeviceContextBlockDeviceTests.cpp: the layout that the host
// compile and each device compile must see, and the result of the test kernels.

#pragma once

#include <DemandLoading/DeviceContext.h>
#include <DemandLoading/DeviceContextBlock.h>
#include <DemandLoading/VmmDeviceContext.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace hip_demand {
namespace test {

// The block. The kernel compile evaluates these asserts for each target, and the test compile for the host.
static_assert( sizeof( DeviceContextBlock ) == 256 && alignof( DeviceContextBlock ) == 8, "the size of the block" );
static_assert( offsetof( DeviceContextBlock, layoutVersion ) == 0 && offsetof( DeviceContextBlock, backend ) == 4
                   && offsetof( DeviceContextBlock, contextBytes ) == 8
                   && offsetof( DeviceContextBlock, reserved ) == 12 && offsetof( DeviceContextBlock, context ) == 16,
               "the offsets of the block" );
static_assert( sizeof( DeviceContextBlock::context ) == 240 && sizeof( Backend ) == 4, "the fields of the block" );
static_assert( std::is_standard_layout<DeviceContextBlock>::value && std::is_trivially_copyable<DeviceContextBlock>::value,
               "a launch copies the block as bytes" );
static_assert( static_cast<uint32_t>( Backend::None ) == 0 && static_cast<uint32_t>( Backend::HardwareTextures ) == 1
                   && static_cast<uint32_t>( Backend::Vmm ) == 2 && DeviceContextBlockLayoutVersion == 1,
               "the values of the tag and of the layout version" );

// The context of the hardware-texture loader.
static_assert( sizeof( DeviceContext ) == 64 && alignof( DeviceContext ) == 8
                   && sizeof( DeviceContext ) == contextBytesOf( Backend::HardwareTextures ),
               "the size of the hardware context" );
static_assert( offsetof( DeviceContext, residentFlags ) == 0 && offsetof( DeviceContext, textures ) == 8
                   && offsetof( DeviceContext, requests ) == 16 && offsetof( DeviceContext, requestCount ) == 24
                   && offsetof( DeviceContext, requestOverflow ) == 32 && offsetof( DeviceContext, maxTextures ) == 40
                   && offsetof( DeviceContext, maxRequests ) == 44 && offsetof( DeviceContext, samplers ) == 48
                   && offsetof( DeviceContext, requestedFlags ) == 56,
               "the offsets of the hardware context" );
static_assert( std::is_standard_layout<DeviceContext>::value && std::is_trivially_copyable<DeviceContext>::value,
               "the block holds the hardware context as bytes" );

// The context of the VMM loader.
static_assert( sizeof( vmm::DeviceContext ) == 184 && alignof( vmm::DeviceContext ) == 8
                   && sizeof( vmm::DeviceContext ) == contextBytesOf( Backend::Vmm ),
               "the size of the VMM context" );
static_assert( sizeof( vmm::ResourceTable ) == 24 && sizeof( DeviceSpan<uint32_t> ) == 16
                   && offsetof( DeviceSpan<uint32_t>, ptr ) == 0 && offsetof( DeviceSpan<uint32_t>, len ) == 8,
               "the parts of the VMM context" );
static_assert( offsetof( vmm::DeviceContext, resourceTable ) == 0 && offsetof( vmm::DeviceContext, pageMemory ) == 24
                   && offsetof( vmm::DeviceContext, residenceBits ) == 40 && offsetof( vmm::DeviceContext, textureInfos ) == 56
                   && offsetof( vmm::DeviceContext, referenceBits ) == 72 && offsetof( vmm::DeviceContext, requestedResources ) == 88
                   && offsetof( vmm::DeviceContext, evictionCandidates ) == 104
                   && offsetof( vmm::DeviceContext, processedResources ) == 120 && offsetof( vmm::DeviceContext, lru ) == 136
                   && offsetof( vmm::DeviceContext, counters ) == 152 && offsetof( vmm::DeviceContext, pageSize ) == 168
                   && offsetof( vmm::DeviceContext, requestIfResident ) == 176,
               "the offsets of the VMM context" );
static_assert( std::is_standard_layout<vmm::DeviceContext>::value && std::is_trivially_copyable<vmm::DeviceContext>::value,
               "the block holds the VMM context as bytes" );

// matches() with the sizes that this compile sees.
static_assert( matches( DeviceContextBlock{ DeviceContextBlockLayoutVersion,
                                            Backend::HardwareTextures,
                                            static_cast<uint32_t>( sizeof( DeviceContext ) ),
                                            0,
                                            {} },
                        Backend::HardwareTextures ),
               "a hardware block matches" );
static_assert( matches( DeviceContextBlock{ DeviceContextBlockLayoutVersion, Backend::Vmm, static_cast<uint32_t>( sizeof( vmm::DeviceContext ) ), 0, {} },
                        Backend::Vmm ),
               "a VMM block matches" );

// The number of values that a test kernel writes for one typed context. The VMM context has the most: 6 values of
// the resource table, 9 spans of 2 values, the page size and one flag.
constexpr uint32_t BlockFieldCount = 26;

// What a test kernel writes. It reads the block two times: as its argument, and from device memory.
struct BlockDeviceResult
{
    uint64_t argumentContextOffset           = 0;  // The address of the typed context minus the address of the block.
    uint64_t memoryContextOffset             = 0;
    uint32_t blockBytes                      = 0;   // sizeof( DeviceContextBlock ) in device code.
    uint32_t contextBytes                    = 0;   // sizeof the typed context in device code.
    uint32_t argumentHeader[4]               = {};  // layoutVersion, backend, contextBytes, reserved.
    uint32_t memoryHeader[4]                 = {};
    uint64_t argumentFields[BlockFieldCount] = {};  // Each field of the typed context, in the order of the struct.
    uint64_t memoryFields[BlockFieldCount]   = {};
};

}  // namespace test
}  // namespace hip_demand
