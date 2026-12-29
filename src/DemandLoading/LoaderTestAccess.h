#pragma once

// The way in for the tests of the loader. This header is not installed.
//
// hip_demand::DemandTextureLoader makes each loader, also in a test. A test that needs the implementation behind a
// loader gets it here: the inner state of the VMM loader, and the functions that only one backend has. The header
// adds no code to the library: each function is inline.

// The layout of each implementation depends on this define: internal::HipCalls and TicketImpl have a member only
// with it. The library has the define when the tests are on. A target without it sees another layout.
#ifndef HIP_DEMAND_TEST_HOOKS
#error "LoaderTestAccess.h is for a test target. Define HIP_DEMAND_TEST_HOOKS, as the library does."
#endif

#include "DemandTextureLoaderImpl.h"      // hardware::DemandTextureLoaderImpl
#include "LoaderImpl.h"
#include "vmm/DemandTextureLoaderImpl.h"  // vmm::DemandTextureLoaderImpl

namespace hip_demand::test {

// The implementation of a hardware loader. Null for a loader of the other backend.
inline hardware::DemandTextureLoaderImpl* hardwareImpl( DemandTextureLoader& loader )
{
    internal::LoaderAccess::Impl& impl = internal::LoaderAccess::impl( loader );
    return impl.backend() == Backend::HardwareTextures ? static_cast<hardware::DemandTextureLoaderImpl*>( &impl ) : nullptr;
}

// The implementation of a VMM loader. Null for a loader of the other backend.
inline vmm::DemandTextureLoaderImpl* vmmImpl( DemandTextureLoader& loader )
{
    internal::LoaderAccess::Impl& impl = internal::LoaderAccess::impl( loader );
    return impl.backend() == Backend::Vmm ? static_cast<vmm::DemandTextureLoaderImpl*>( &impl ) : nullptr;
}

}  // namespace hip_demand::test
