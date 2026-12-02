// SPDX-License-Identifier: MIT
// Internal implementation header for DemandTextureLoader

#pragma once

#include <DemandLoading/DemandTextureLoader.h>
#include <DemandLoading/DeviceContext.h>
#include <DemandLoading/Ticket.h>
#include <ImageSource/ImageSource.h>
#include "Internal/TextureMetadata.h"
#include "Internal/HipEventPool.h"
#include "Internal/PinnedMemoryPool.h"
#include "Internal/ThreadPool.h"
#include "Internal/Utils.h"
#include "Internal/ImageData.h"
#include "Internal/HipCalls.h"

#include <hip/hip_runtime.h>

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace hip_demand {

/// Implementation class for DemandTextureLoader (PIMPL pattern)
class DemandTextureLoader::Impl {
public:
    explicit Impl(const Options& options);
    ~Impl();

    // Non-copyable
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;

    // Public API implementations
    uint32_t createTexture(const std::string& filename, const TextureDescriptor& desc);
    uint32_t createTexture(std::shared_ptr<ImageSource> imageSource, const TextureDescriptor& desc);
    uint32_t createTextureFromMemory(const void* data, int width, int height,
                                     int channels, const TextureDescriptor& desc);
    void launchPrepare(hipStream_t stream, DeviceContextBlock& block);
    size_t processRequests(hipStream_t stream, const DeviceContextBlock& block);
    Ticket processRequestsAsync(hipStream_t stream, const DeviceContext& deviceContext);
    size_t getResidentTextureCount() const;
    size_t getTotalTextureMemory() const;
    size_t getRequestCount() const;
    bool hadRequestOverflow() const;
    void enableEviction(bool enable);
    void setMaxTextureMemory(size_t bytes);
    size_t getMaxTextureMemory() const;
    void updateEvictionPriority(uint32_t texId, EvictionPriority priority);
    void unloadTexture(uint32_t texId);
    void unloadAll();
    void abort();
    bool isAborted() const;

private:
    void initialize();
    void releaseResources() noexcept;
    void requireFreeId() const;
    uint32_t commitRegistration(internal::TextureMetadata&& info,
                                unsigned long long contentHash = 0);
    bool cleanupTextureResources(internal::TextureMetadata& info);
    // RAII guard for async operations
    struct AsyncGuard {
        DemandTextureLoader::Impl* self;
        bool committed = false;
        ~AsyncGuard();
    };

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
    size_t processRequestsHost(uint32_t requestCount, const uint32_t* requests, bool callerThread);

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

    hipStream_t requestCopyStream_ = nullptr;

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

    // Statistics
    std::atomic<size_t> lastRequestCount_{0};
    std::atomic<bool> lastRequestOverflow_{false};

    // Async operation coordination
    std::atomic<int> inFlightAsync_{0};
    std::atomic<bool> destroying_{false};
    std::atomic<bool> aborted_{false};
    mutable std::mutex asyncMutex_;
    mutable std::condition_variable asyncCv_;

    // Thread pool for parallel texture loading
    std::unique_ptr<internal::ThreadPool> threadPool_;

    // Pinned memory pool for async request processing
    std::unique_ptr<internal::PinnedMemoryPool> pinnedMemoryPool_;

    // HIP event pool for async operations
    std::unique_ptr<internal::HipEventPool> hipEventPool_;

    // unloadTexture() and updateEvictionPriority() log the first id that no texture has (requires mutex_)
    bool unknownUnloadIdReported_ = false;
    bool unknownPriorityIdReported_ = false;

    // Mipmap capability detection (requires mutex_)
    bool mipmapsSupportChecked_ = false;
    bool mipmapsSupported_ = true;
};

} // namespace hip_demand
