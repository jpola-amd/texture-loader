// SPDX-License-Identifier: MIT
// The types that the kernel of the contract tests and the tests share.

#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace hip_demand {
namespace test {

// One lookup of a launch: a texture, a point in normalized coordinates and a mip level.
struct ContractLookup
{
    uint32_t textureId = 0;
    float    u         = 0.0f;
    float    v         = 0.0f;
    float    lod       = 0.0f;
};

// What a lookup gave.
struct ContractSample
{
    float4   value    = { 0.0f, 0.0f, 0.0f, 0.0f };
    uint32_t resident = 0;
    // The tag of the sampler that made the lookup: a value of hip_demand::Backend. 0: the block had the tag of no
    // backend, and the kernel made no lookup.
    uint32_t sampler = 0;
    uint32_t padding[2]{};
};

static_assert( std::is_trivially_copyable_v<ContractLookup> && sizeof( ContractLookup ) == 16 );
static_assert( std::is_trivially_copyable_v<ContractSample> && sizeof( ContractSample ) == 32 );
static_assert( offsetof( ContractSample, resident ) == 16 && offsetof( ContractSample, sampler ) == 20 );

}  // namespace test
}  // namespace hip_demand
