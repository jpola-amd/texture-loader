// SPDX-License-Identifier: MIT
// DemandTextureLoader public API implementation

#include <hip/hip_runtime.h>
#include <DemandLoading/DemandTextureLoader.h>
#include "DemandTextureLoaderImpl.h"
#include "LoaderImpl.h"
namespace hip_demand {

namespace {
// For the functions of the class that only the hardware backend has. The constructor makes the
// implementation of that backend only.
hardware::DemandTextureLoaderImpl& hardwareOf(internal::LoaderAccess::Impl& impl) {
    return static_cast<hardware::DemandTextureLoaderImpl&>(impl);
}
}

// -----------------------------------------------------------------------------
// Public API - Forward to Impl
// -----------------------------------------------------------------------------

DemandTextureLoader::DemandTextureLoader(const Options& options)
    : impl_(std::make_unique<hardware::DemandTextureLoaderImpl>(options)) {}

DemandTextureLoader::~DemandTextureLoader() = default;

uint32_t DemandTextureLoader::createTexture(const std::string& filename,
                                            const TextureDescriptor& desc) {
    return hardwareOf(*impl_).createTexture(filename, desc);
}

uint32_t DemandTextureLoader::createTexture(std::shared_ptr<ImageSource> imageSource,
                                            const TextureDescriptor& desc) {
    return impl_->createTexture(std::move(imageSource), desc);
}

uint32_t DemandTextureLoader::createTextureFromMemory(const void* data,
                                                      int width, int height, int channels,
                                                      const TextureDescriptor& desc) {
    return hardwareOf(*impl_).createTextureFromMemory(data, width, height, channels, desc);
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

void DemandTextureLoader::enableEviction(bool enable) {
    hardwareOf(*impl_).enableEviction(enable);
}

void DemandTextureLoader::setMaxTextureMemory(size_t bytes) {
    hardwareOf(*impl_).setMaxTextureMemory(bytes);
}

size_t DemandTextureLoader::getMaxTextureMemory() const {
    return hardwareOf(*impl_).getMaxTextureMemory();
}

void DemandTextureLoader::updateEvictionPriority(uint32_t textureId, EvictionPriority priority) {
    hardwareOf(*impl_).updateEvictionPriority(textureId, priority);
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
