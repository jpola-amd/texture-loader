// SPDX-License-Identifier: MIT
// Kernels that take the typed context of each backend out of a DeviceContextBlock, in device code.
// DeviceContextBlockTestData.h has the layout asserts. This compile evaluates them for each target.
// No kernel reads through a pointer of a context: the tests store pointer values that point to nothing.

#include <hip/hip_runtime.h>

#include "DeviceContextBlockTestData.h"

using hip_demand::DeviceContextBlock;
using hip_demand::test::BlockDeviceResult;

namespace {

__device__ uint64_t byteDistance( const void* context, const DeviceContextBlock* block )
{
    return static_cast<uint64_t>( static_cast<const char*>( context ) - reinterpret_cast<const char*>( block ) );
}

__device__ void storeHeader( const DeviceContextBlock& block, uint32_t* header )
{
    header[0] = block.layoutVersion;
    header[1] = static_cast<uint32_t>( block.backend );
    header[2] = block.contextBytes;
    header[3] = block.reserved;
}

template <typename T>
__device__ uint64_t value( T* pointer )
{
    return reinterpret_cast<uint64_t>( pointer );
}

template <typename T>
__device__ void storeSpan( const hip_demand::DeviceSpan<T>& span, uint64_t*& fields )
{
    *fields++ = value( span.ptr );
    *fields++ = span.len;
}

__device__ void storeFields( const hip_demand::DeviceContext& context, uint64_t* fields )
{
    *fields++ = value( context.residentFlags );
    *fields++ = value( context.textures );
    *fields++ = value( context.requests );
    *fields++ = value( context.requestCount );
    *fields++ = value( context.requestOverflow );
    *fields++ = context.maxTextures;
    *fields++ = context.maxRequests;
    *fields++ = value( context.samplers );
}

__device__ void storeFields( const hip_demand::vmm::DeviceContext& context, uint64_t* fields )
{
    *fields++ = context.resourceTable.textureTiles.start;
    *fields++ = context.resourceTable.textureTiles.count;
    *fields++ = context.resourceTable.textureInfos.start;
    *fields++ = context.resourceTable.textureInfos.count;
    *fields++ = context.resourceTable.cascades.start;
    *fields++ = context.resourceTable.cascades.count;
    storeSpan( context.pageMemory, fields );
    storeSpan( context.residenceBits, fields );
    storeSpan( context.textureInfos, fields );
    storeSpan( context.referenceBits, fields );
    storeSpan( context.requestedResources, fields );
    storeSpan( context.evictionCandidates, fields );
    storeSpan( context.processedResources, fields );
    storeSpan( context.lru, fields );
    storeSpan( context.counters, fields );
    *fields++ = context.pageSize;
    *fields++ = context.requestIfResident ? 1u : 0u;
}

}  // namespace

extern "C" __global__ void readHardwareBlock( DeviceContextBlock block, const DeviceContextBlock* blockInMemory, BlockDeviceResult* result )
{
    const hip_demand::DeviceContext& fromArgument = hip_demand::deviceContext( block );
    const hip_demand::DeviceContext& fromMemory   = hip_demand::deviceContext( *blockInMemory );

    result->argumentContextOffset = byteDistance( &fromArgument, &block );
    result->memoryContextOffset   = byteDistance( &fromMemory, blockInMemory );
    result->blockBytes            = sizeof( DeviceContextBlock );
    result->contextBytes          = sizeof( hip_demand::DeviceContext );
    storeHeader( block, result->argumentHeader );
    storeHeader( *blockInMemory, result->memoryHeader );
    storeFields( fromArgument, result->argumentFields );
    storeFields( fromMemory, result->memoryFields );
}

extern "C" __global__ void readVmmBlock( DeviceContextBlock block, const DeviceContextBlock* blockInMemory, BlockDeviceResult* result )
{
    const hip_demand::vmm::DeviceContext& fromArgument = hip_demand::vmm::deviceContext( block );
    const hip_demand::vmm::DeviceContext& fromMemory   = hip_demand::vmm::deviceContext( *blockInMemory );

    result->argumentContextOffset = byteDistance( &fromArgument, &block );
    result->memoryContextOffset   = byteDistance( &fromMemory, blockInMemory );
    result->blockBytes            = sizeof( DeviceContextBlock );
    result->contextBytes          = sizeof( hip_demand::vmm::DeviceContext );
    storeHeader( block, result->argumentHeader );
    storeHeader( *blockInMemory, result->memoryHeader );
    storeFields( fromArgument, result->argumentFields );
    storeFields( fromMemory, result->memoryFields );
}
