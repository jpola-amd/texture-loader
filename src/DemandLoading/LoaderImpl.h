#pragma once

// The seam of the one loader class. This header is not installed.
//
// hip_demand::DemandTextureLoader holds one implementation behind its private name Impl: that of the hardware
// backend, or that of the VMM backend. Impl is the abstract class of both. It has the functions of the public class,
// and each function of the public class forwards to it. The header comment of each function is in
// DemandLoading/DemandTextureLoader.h.

#include <hip/hip_runtime.h>

#include <DemandLoading/DemandTextureLoader.h>
#include <memory>

namespace hip_demand {

class DemandTextureLoader::Impl
{
  public:
    virtual ~Impl() = default;
    // The backend of the implementation: Backend::HardwareTextures or Backend::Vmm. Never Backend::None.
    virtual Backend    backend() const                                                                    = 0;
    virtual uint32_t   createTexture( std::shared_ptr<ImageSource> image, const TextureDescriptor& desc ) = 0;
    virtual void       launchPrepare( hipStream_t stream, DeviceContextBlock& block )                     = 0;
    virtual Ticket     processRequests( hipStream_t stream, const DeviceContextBlock& block )             = 0;
    virtual Statistics getStatistics() const                                                              = 0;
    virtual void       unloadTexture( uint32_t textureId )                                                = 0;
    virtual void       unloadAll()                                                                        = 0;
    virtual void       abort()                                                                            = 0;
    virtual bool       isAborted() const                                                                  = 0;
};

namespace internal {

// The way to the private parts of DemandTextureLoader, for the implementations and for the tests of the loader. The
// public class names this struct as its one friend.
struct LoaderAccess
{
    // The implementations derive from this name: Impl is a private name of the public class.
    using Impl = DemandTextureLoader::Impl;
    // The implementation behind a loader.
    static Impl& impl( DemandTextureLoader& loader ) { return *loader.impl_; }
    // The private constructor, for the test of the guard: a client with another header gives another version or
    // another size of Options.
    static std::unique_ptr<DemandTextureLoader> create( const Options& options, uint32_t interfaceVersion, size_t optionsBytes )
    {
        return std::unique_ptr<DemandTextureLoader>( new DemandTextureLoader( options, interfaceVersion, optionsBytes ) );
    }
};

}  // namespace internal

}  // namespace hip_demand
