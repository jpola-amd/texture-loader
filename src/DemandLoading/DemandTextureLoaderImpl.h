// SPDX-License-Identifier: MIT
// The implementation of the hardware backend of DemandTextureLoader. This header is not installed.

#pragma once

#include <DemandLoading/DemandTextureLoader.h>
#include <DemandLoading/DeviceContext.h>
#include <ImageSource/ImageSource.h>
#include "Internal/TextureMetadata.h"
#include "Internal/ThreadPool.h"
#include "Internal/Utils.h"
#include "Internal/ImageData.h"
#include "Internal/HipCalls.h"
#include "LoaderImpl.h"
#include "TicketImpl.h"

#include <hip/hip_runtime.h>

#include <atomic>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace hip_demand {
namespace hardware {

/// The implementation of the hardware backend: whole textures in hardware texture objects.
/// DemandTextureLoader holds it behind its hidden Impl (LoaderImpl.h).
class DemandTextureLoaderImpl final : public internal::LoaderAccess::Impl {
public:
    explicit DemandTextureLoaderImpl(const Options& options);
    ~DemandTextureLoaderImpl() override;

    // Non-copyable
    DemandTextureLoaderImpl(const DemandTextureLoaderImpl&) = delete;
    DemandTextureLoaderImpl& operator=(const DemandTextureLoaderImpl&) = delete;

    // The functions of the hidden Impl
    Backend backend() const override { return Backend::HardwareTextures; }
    uint32_t createTexture(std::shared_ptr<ImageSource> imageSource, const TextureDescriptor& desc) override;
    void launchPrepare(hipStream_t stream, DeviceContextBlock& block) override;
    Ticket processRequests(hipStream_t stream, const DeviceContextBlock& block) override;
    Statistics getStatistics() const override;
    void unloadTexture(uint32_t texId) override;
    void unloadAll() override;
    void abort() override;
    bool isAborted() const override;

    // The functions that only this backend has. The public class does not have them: Arnold
    // calls none of them. The tests of the loader call them here, through LoaderTestAccess.h.
    //
    // The two functions below register a texture and return its id, as createTexture() of an
    // image source does: the first id is 0, and each new id is the last one plus 1. The pixels
    // are not loaded until a launch requests them. Each of them throws std::invalid_argument
    // for a wrong argument or a wrong descriptor, and std::runtime_error when
    // Options::maxTextures textures exist. A call that throws registers nothing and uses no id.
    // Each texture starts with EvictionPriority::Normal: see updateEvictionPriority().

    /// Registers the image of a file. The call does not open the file: a file that cannot be
    /// read fails later, when a launch requests the texture.
    /// The texture has one mip level. In a build with OpenImageIO it has the mip levels of the file.
    /// Throws std::invalid_argument for a file name that is empty or has a NUL character.
    /// The same file name gets the id of the first call.
    uint32_t createTexture(const std::string& filename,
                           const TextureDescriptor& desc = TextureDescriptor());

    /// Registers pixels in memory: 8 bits for each channel, 1 to 4 channels. The loader copies them.
    /// The texture has one mip level.
    /// Throws std::invalid_argument for no data and for a width, a height or a channel count
    /// that is not valid.
    uint32_t createTextureFromMemory(const void* data, int width, int height, int channels,
                                     const TextureDescriptor& desc = TextureDescriptor());

    /// Turns the eviction of Options::enableEviction on or off after the creation.
    void enableEviction(bool enable);
    /// Changes the budget of Options::maxTextureBytes after the creation. 0 is no limit.
    void setMaxTextureMemory(size_t bytes);
    /// The budget now, in bytes. 0 is no limit.
    size_t getMaxTextureMemory() const;

    /// Changes the eviction priority of a texture.
    /// Use this to adjust priorities based on camera distance, LOD importance, etc.
    /// The descriptor has no field for the priority: this function is the one way to set it.
    /// An id that no texture has is ignored. The loader logs the first one.
    void updateEvictionPriority(uint32_t texId, EvictionPriority priority);

private:
    void initialize();
    void releaseResources() noexcept;
    void requireFreeId() const;
    uint32_t commitRegistration(internal::TextureMetadata&& info,
                                unsigned long long contentHash = 0);
    bool cleanupTextureResources(internal::TextureMetadata& info);

    // Dirty tracking helpers (require mutex_ held)
    void markAllDirty();
    void clearDirtyLocked();
    void markTextureDirtyLocked(uint32_t texId);
    void markResidentWordDirtyLocked(uint32_t wordIdx);

    // Core loading/unloading
    bool loadTexture(uint32_t texId);
    bool destroyTexture(uint32_t texId, bool report = true);
    void evictIfNeeded(size_t requiredMemory);
    void reportLoadFailureOnce(uint32_t texId, const char* message) noexcept;
    void reportLoadFailureLocked(uint32_t texId, const char* message);

    // The two steps of launchPrepare(). queueLaunchUploads() queues the uploads of the device
    // state. launchContext() gives the context for the block: deviceContext_, with the number of
    // registered textures of the moment of the call.
    void queueLaunchUploads(hipStream_t stream);
    DeviceContext launchContext() const;

    // Request processing
    void processRequestsHost(uint32_t requestCount, const uint32_t* requests);

    // The mip levels of the image source
    bool uploadSourceMipLevels(hipMipmappedArray_t mipmapArray, const internal::ImageData& baseImage,
                               int numLevels, ImageSource& source, bool sourceSRGB, hipError_t& error);

    // Configuration
    Options options_;
    internal::HipCalls hipCalls_;
    int device_;
    bool deviceKnown_ = false;
    mutable std::mutex mutex_;

    // Device context with all device pointers
    DeviceContext deviceContext_{};
    internal::RequestStats* d_requestStats_ = nullptr;

    // Host pinned buffers
    uint32_t* h_residentFlags_ = nullptr;
    TextureObject* h_textures_ = nullptr;  // Binary-compatible with hipTextureObject_t
    TextureSampler* h_samplers_ = nullptr;  // Uploaded with the texture dirty range
    uint32_t* h_requests_ = nullptr;
    internal::RequestStats* h_requestStats_ = nullptr;
    size_t flagWordCount_ = 0;

    // Dirty tracking for deviceContext_ updates (requires mutex_)
    bool residentFlagsDirty_ = false;
    bool texturesDirty_ = false;
    size_t dirtyResidentWordBegin_ = std::numeric_limits<size_t>::max();
    size_t dirtyResidentWordEnd_ = 0;
    size_t dirtyTextureBegin_ = std::numeric_limits<size_t>::max();
    size_t dirtyTextureEnd_ = 0;

    // Texture storage
    std::vector<internal::TextureMetadata> textures_;
    uint32_t nextTextureId_ = 0;
    uint32_t currentFrame_ = 0;
    size_t totalMemoryUsage_ = 0;

    // Texture deduplication maps (requires mutex_)
    std::unordered_map<ImageSource*, uint32_t> imageSourceToTextureId_;  // ImageSource* -> textureId
    std::unordered_map<std::string, uint32_t> filenameToTextureId_;
    std::unordered_map<unsigned long long, uint32_t> contentHashToTextureId_;

    // Statistics. The first two are of the last request pass that read the counters of the device.
    std::atomic<size_t> lastRequestCount_{0};
    std::atomic<bool> lastRequestOverflow_{false};
    // The requests that a thread of the loader left with an error that is no failed read: the
    // loads that threw on a thread of the pool. One for each texture and pass. Such a texture is
    // not resident, and the next launch requests it again. Statistics::numFailedRequests.
    std::atomic<size_t> failedRequests_{0};

    // The abort state of the loader. Each ticket of the loader shares it. abort() sets aborted_
    // first, for good, and isAborted() reads it: the loader has no other abort flag.
    const std::shared_ptr<AbortState> abortState_ = std::make_shared<AbortState>();
    std::atomic<bool>& aborted_ = abortState_->aborted;

    // Thread pool for parallel texture loading
    std::unique_ptr<internal::ThreadPool> threadPool_;

    // unloadTexture() and updateEvictionPriority() log the first id that no texture has (requires mutex_)
    bool unknownUnloadIdReported_ = false;
    bool unknownPriorityIdReported_ = false;

    // Mipmap capability detection (requires mutex_)
    bool mipmapsSupportChecked_ = false;
    bool mipmapsSupported_ = true;
};

} // namespace hardware
} // namespace hip_demand
