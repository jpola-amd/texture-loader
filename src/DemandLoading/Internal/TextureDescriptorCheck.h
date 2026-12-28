// SPDX-License-Identifier: MIT
// The check of a TextureDescriptor, for the hardware loader and for the VMM loader.

#pragma once

#include <hip/hip_runtime.h>
#include <DemandLoading/DemandTextureLoader.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace hip_demand {
namespace internal {

/// Returns the descriptor that the loader keeps: a copy with maxAnisotropy clamped to 1 to 16, as
/// the device records of both loaders hold the value in 5 bits.
/// Throws std::invalid_argument for a descriptor that is wrong:
///  - an address mode that HIP does not name: wrap, clamp, mirror and border are valid,
///  - a filter mode or a mip filter mode that HIP does not name: point and linear are valid.
/// `function` is the name of the function of the loader, for the text of the exception.
///
/// Each function of a loader that takes a descriptor calls this first: before it takes a lock, and
/// before it reads another argument or changes a state. So a call that this function refuses
/// registers nothing, uses no id, and makes no HIP call. The caller then uses the copy only.
inline TextureDescriptor checkedDescriptor( const TextureDescriptor& descriptor, const char* function )
{
    const auto refuse = [function]( const char* field, long long value, const char* rule ) {
        throw std::invalid_argument( std::string( "hip_demand: " ) + function + ": TextureDescriptor::" + field + " is "
                                     + std::to_string( value ) + ". " + rule );
    };
    const auto requireAddressMode = [&]( hipTextureAddressMode mode, const char* field ) {
        if( mode != hipAddressModeWrap && mode != hipAddressModeClamp && mode != hipAddressModeMirror && mode != hipAddressModeBorder )
            refuse( field, static_cast<long long>( mode ), "It is not an address mode of HIP" );
    };
    const auto requireFilterMode = [&]( hipTextureFilterMode mode, const char* field ) {
        if( mode != hipFilterModePoint && mode != hipFilterModeLinear )
            refuse( field, static_cast<long long>( mode ), "It is not a filter mode of HIP" );
    };
    requireAddressMode( descriptor.addressMode[0], "addressMode[0]" );
    requireAddressMode( descriptor.addressMode[1], "addressMode[1]" );
    requireFilterMode( descriptor.filterMode, "filterMode" );
    requireFilterMode( descriptor.mipmapFilterMode, "mipmapFilterMode" );
    TextureDescriptor checked = descriptor;
    checked.maxAnisotropy     = std::clamp( descriptor.maxAnisotropy, 1u, 16u );
    return checked;
}

}  // namespace internal
}  // namespace hip_demand
