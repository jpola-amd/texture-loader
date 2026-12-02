// SPDX-License-Identifier: MIT
// The kernel of the contract tests of the one loader class (LoaderContractTests.cpp). It is the launch of a client
// that serves both backends: it takes the block of the launch, and it samples through the sampler of the backend
// that filled the block.

#include <hip/hip_runtime.h>

#include "LoaderContractTestData.h"
#include <DemandLoading/TextureSampling.h>
#include <DemandLoading/VmmTextureSampling.h>

using hip_demand::Backend;
using hip_demand::test::ContractLookup;
using hip_demand::test::ContractSample;

// One lookup at an explicit mip level for each thread. A block with the tag of no backend gets no lookup: the sample
// then keeps the values of the host.
extern "C" __global__ void sampleThroughBlock( hip_demand::DeviceContextBlock block,
                                               const ContractLookup*          lookups,
                                               uint32_t                       count,
                                               ContractSample*                samples )
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if( i >= count )
        return;
    const ContractLookup lookup   = lookups[i];
    bool                 resident = false;
    if( block.backend == Backend::HardwareTextures )
    {
        samples[i].value = hip_demand::tex2DLod<float4>( hip_demand::deviceContext( block ), lookup.textureId, lookup.u,
                                                         lookup.v, lookup.lod, &resident );
    }
    else if( block.backend == Backend::Vmm )
    {
        samples[i].value = hip_demand::vmm::tex2DLod<float4>( hip_demand::vmm::deviceContext( block ), lookup.textureId,
                                                              lookup.u, lookup.v, lookup.lod, resident );
    }
    else
        return;
    samples[i].resident = resident ? 1u : 0u;
    samples[i].sampler  = static_cast<uint32_t>( block.backend );
}
