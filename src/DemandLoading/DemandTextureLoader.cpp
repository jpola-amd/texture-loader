// SPDX-License-Identifier: MIT
// DemandTextureLoader public API implementation

#include <hip/hip_runtime.h>
#include <DemandLoading/DemandTextureLoader.h>
#include "DemandTextureLoaderImpl.h"
#include "LoaderImpl.h"
namespace hip_demand {

// -----------------------------------------------------------------------------
// Public API - Forward to Impl
// -----------------------------------------------------------------------------

DemandTextureLoader::DemandTextureLoader(const Options& options)
    : impl_(std::make_unique<hardware::DemandTextureLoaderImpl>(options)) {}

DemandTextureLoader::~DemandTextureLoader() = default;

uint32_t DemandTextureLoader::createTexture(std::shared_ptr<ImageSource> imageSource,
                                            const TextureDescriptor& desc) {
    return impl_->createTexture(std::move(imageSource), desc);
}

void DemandTextureLoader::launchPrepare(hipStream_t stream, DeviceContextBlock& block) {
    impl_->launchPrepare(stream, block);
}

Ticket DemandTextureLoader::processRequests(hipStream_t stream, const DeviceContextBlock& block) {
    return impl_->processRequests(stream, block);
}

Statistics DemandTextureLoader::getStatistics() const {
    return impl_->getStatistics();
}

void DemandTextureLoader::unloadTexture(uint32_t textureId) {
    impl_->unloadTexture(textureId);
}

void DemandTextureLoader::unloadAll() {
    impl_->unloadAll();
}

void DemandTextureLoader::abort() {
    impl_->abort();
}

bool DemandTextureLoader::isAborted() const {
    return impl_->isAborted();
}

} // namespace hip_demand
