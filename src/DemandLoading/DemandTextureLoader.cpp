// SPDX-License-Identifier: MIT
// DemandTextureLoader public API implementation

#include <hip/hip_runtime.h>
#include <DemandLoading/DemandTextureLoader.h>
#include "DemandTextureLoaderImpl.h"
namespace hip_demand {

// -----------------------------------------------------------------------------
// Public API - Forward to Impl
// -----------------------------------------------------------------------------

DemandTextureLoader::DemandTextureLoader(const LoaderOptions& options)
    : impl_(std::make_unique<Impl>(options)) {}

DemandTextureLoader::~DemandTextureLoader() = default;

uint32_t DemandTextureLoader::createTexture(const std::string& filename,
                                            const TextureDescriptor& desc) {
    return impl_->createTexture(filename, desc);
}

uint32_t DemandTextureLoader::createTexture(std::shared_ptr<ImageSource> imageSource,
                                            const TextureDescriptor& desc) {
    return impl_->createTexture(std::move(imageSource), desc);
}

uint32_t DemandTextureLoader::createTextureFromMemory(const void* data,
                                                      int width, int height, int channels,
                                                      const TextureDescriptor& desc) {
    return impl_->createTextureFromMemory(data, width, height, channels, desc);
}

void DemandTextureLoader::launchPrepare(hipStream_t stream) {
    impl_->launchPrepare(stream);
}

DeviceContext DemandTextureLoader::getDeviceContext() const {
    return impl_->getDeviceContext();
}

void DemandTextureLoader::launchPrepare(hipStream_t stream, DeviceContextBlock& block) {
    impl_->launchPrepare(stream, block);
}

size_t DemandTextureLoader::processRequests(hipStream_t stream, const DeviceContextBlock& block) {
    return impl_->processRequests(stream, block);
}

size_t DemandTextureLoader::processRequests(hipStream_t stream, const DeviceContext& deviceContext) {
    return impl_->processRequests(stream, deviceContext);
}

Ticket DemandTextureLoader::processRequestsAsync(hipStream_t stream, const DeviceContext& deviceContext) {
    return impl_->processRequestsAsync(stream, deviceContext);
}

size_t DemandTextureLoader::getResidentTextureCount() const {
    return impl_->getResidentTextureCount();
}

size_t DemandTextureLoader::getTotalTextureMemory() const {
    return impl_->getTotalTextureMemory();
}

size_t DemandTextureLoader::getRequestCount() const {
    return impl_->getRequestCount();
}

bool DemandTextureLoader::hadRequestOverflow() const {
    return impl_->hadRequestOverflow();
}

void DemandTextureLoader::enableEviction(bool enable) {
    impl_->enableEviction(enable);
}

void DemandTextureLoader::setMaxTextureMemory(size_t bytes) {
    impl_->setMaxTextureMemory(bytes);
}

size_t DemandTextureLoader::getMaxTextureMemory() const {
    return impl_->getMaxTextureMemory();
}

void DemandTextureLoader::updateEvictionPriority(uint32_t textureId, EvictionPriority priority) {
    impl_->updateEvictionPriority(textureId, priority);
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
