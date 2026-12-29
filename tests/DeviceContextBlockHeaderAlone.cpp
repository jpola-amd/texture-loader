// SPDX-License-Identifier: MIT
// This source includes DeviceContextBlock.h and no other header. It shows that the header compiles alone, and that
// it brings no HIP header. Add no other include to this file.

#include <DemandLoading/DeviceContextBlock.h>

#if defined( HIP_INCLUDE_HIP_HIP_RUNTIME_H ) || defined( HIP_INCLUDE_HIP_HIP_COMMON_H )
#error "DeviceContextBlock.h must not include a HIP header"
#endif

// Uses each name of the header with no other include. DeviceContextBlockTests.cpp calls this function.
bool deviceContextBlockHeaderAlone()
{
    hip_demand::DeviceContextBlock block;
    const bool                     empty = !hip_demand::matches( block, hip_demand::Backend::HardwareTextures )
                       && !hip_demand::matches( block, hip_demand::Backend::Vmm )
                       && !hip_demand::matches( block, hip_demand::Backend::None );

    block.layoutVersion = hip_demand::DeviceContextBlockLayoutVersion;
    block.backend       = hip_demand::Backend::Vmm;
    block.contextBytes  = hip_demand::contextBytesOf( hip_demand::Backend::Vmm );

    const uint32_t headerBytes = static_cast<uint32_t>( offsetof( hip_demand::DeviceContextBlock, context ) );
    return empty && hip_demand::matches( block, hip_demand::Backend::Vmm ) && headerBytes == 16
           && sizeof( block ) == headerBytes + sizeof( block.context );
}
