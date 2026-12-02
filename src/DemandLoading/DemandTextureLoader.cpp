// SPDX-License-Identifier: MIT
// The one loader class: it makes the implementation of a backend, and forwards each call to it.

#include <hip/hip_runtime.h>

#include "DemandTextureLoaderImpl.h"
#include "LoaderImpl.h"
#include "vmm/DemandTextureLoaderImpl.h"
#include <DemandLoading/DemandTextureLoader.h>
#include <stdexcept>
#include <string>

namespace hip_demand {

DemandTextureLoader::DemandTextureLoader( const Options& options, uint32_t interfaceVersion, size_t optionsBytes )
{
    // The guard comes first. A client that was compiled with another header can have another layout of Options: the
    // library must not read a field of such options, also not the tag.
    if( interfaceVersion != InterfaceVersion || optionsBytes != sizeof( Options ) )
        throw std::invalid_argument(
            "hip_demand: the client was compiled with another header of the loader: it has InterfaceVersion "
            + std::to_string( interfaceVersion ) + " and " + std::to_string( optionsBytes )
            + " bytes of Options, and the library has InterfaceVersion " + std::to_string( InterfaceVersion ) + " and "
            + std::to_string( sizeof( Options ) ) + " bytes" );

    // The one place that selects the backend. Each implementation examines its options before its first HIP call,
    // and it still refuses a tag that is not its own.
    switch( options.backend )
    {
        case Backend::HardwareTextures:
            impl_ = std::make_unique<hardware::DemandTextureLoaderImpl>( options );
            break;
        case Backend::Vmm: {
            // The two steps of the VMM implementation. If init() throws, the destructor of the implementation frees
            // what the constructor made.
            auto loader = std::make_unique<vmm::DemandTextureLoaderImpl>( options );
            loader->init();
            impl_ = std::move( loader );
            break;
        }
        default:
            throw std::invalid_argument( "hip_demand: Options::backend names no backend, got "
                                         + std::to_string( static_cast<uint32_t>( options.backend ) ) );
    }
}

DemandTextureLoader::~DemandTextureLoader()
{
    // An aborted VMM implementation stays alive, with all that it holds. Its destructor makes HIP calls and joins
    // the workers, and a worker or the stream callback of a pass can still come to it after abort().
    // The hardware implementation is destroyed also after abort(): its abort() freed the textures with HIP calls and
    // stopped its threads, and its destructor frees the rest.
    if( impl_ && impl_->backend() == Backend::Vmm && impl_->isAborted() )
        (void)impl_.release();
}

uint32_t DemandTextureLoader::createTexture( std::shared_ptr<ImageSource> imageSource, const TextureDescriptor& desc )
{
    return impl_->createTexture( std::move( imageSource ), desc );
}

void DemandTextureLoader::launchPrepare( hipStream_t stream, DeviceContextBlock& block )
{
    impl_->launchPrepare( stream, block );
}

Ticket DemandTextureLoader::processRequests( hipStream_t stream, const DeviceContextBlock& block )
{
    return impl_->processRequests( stream, block );
}

Statistics DemandTextureLoader::getStatistics() const
{
    return impl_->getStatistics();
}

void DemandTextureLoader::unloadTexture( uint32_t textureId )
{
    impl_->unloadTexture( textureId );
}

void DemandTextureLoader::unloadAll()
{
    impl_->unloadAll();
}

void DemandTextureLoader::abort()
{
    impl_->abort();
}

bool DemandTextureLoader::isAborted() const
{
    return impl_->isAborted();
}

}  // namespace hip_demand
