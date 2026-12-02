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
/// DemandTextureLoader holds it behind its hidden Impl (LoaderImpl.h), for options with
/// Backend::HardwareTextures. The comment of each function of the class is in
/// DemandLoading/DemandTextureLoader.h. This header says what this backend does more.
class DemandTextureLoaderImpl final : public internal::LoaderAccess::Impl {
public:
    /// Creates the loader on the HIP device that is current.
    /// Throws std::invalid_argument for an Options::backend that is not Backend::HardwareTextures,
    /// and for a maxTextures or a maxRequests of 0. It throws them before its first HIP call.
    /// The loader does not examine Options::vmm.
    /// Options::maxTextureBytes is the budget at the start: 0 is no limit. See
    /// setMaxTextureMemory().
    /// Throws std::runtime_error for a HIP error. A constructor that throws leaves no HIP resource
    /// and no thread.
    explicit DemandTextureLoaderImpl(const Options& options);
    /// Frees each resource of the loader, with HIP calls, also after abort().
    ~DemandTextureLoaderImpl() override;

    // Non-copyable
    DemandTextureLoaderImpl(const DemandTextureLoaderImpl&) = delete;
    DemandTextureLoaderImpl& operator=(const DemandTextureLoaderImpl&) = delete;

    // The functions of the hidden Impl
    Backend backend() const override { return Backend::HardwareTextures; }

    /// Registers an image source. The call opens the image, and it throws std::runtime_error
    /// when the image does not open or when getHash() of the source throws.
    /// Throws std::invalid_argument for no image source, for metadata that is not valid and for
    /// a wrong descriptor, and std::runtime_error when Options::maxTextures textures exist.
    /// The same source object, or a source with the same nonzero getHash(), gets the id of the
    /// first call.
    /// The texture has the mip levels of the image source, and the loader builds no other level.
    /// A source with one level gives a texture with one level. A source with a part of the chain
    /// gives a texture with that part. A source that names more levels than the full chain of its
    /// size gives the full chain.
    /// The ImageSource is retained for the lifetime of the texture.
    uint32_t createTexture(std::shared_ptr<ImageSource> imageSource, const TextureDescriptor& desc) override;

    /// Prepares the next launch and fills the block.
    /// The call queues the uploads of the device state on the stream.
    /// The context in the block is a hip_demand::DeviceContext: see deviceContext() of
    /// DeviceContext.h. Its maxTextures is the number of textures that are registered at this
    /// call, not Options::maxTextures. On the device, an id at or above that number is an id that
    /// no texture has. So a block of before a registration does not have the new id: prepare the
    /// launch after the last registration.
    /// Throws std::runtime_error for a HIP error. The block is then as it was before the call,
    /// and the next call queues the uploads again.
    /// After abort() the call still does its work and fills the block.
    void launchPrepare(hipStream_t stream, DeviceContextBlock& block) override;

    /// Processes the texture requests of the launch that used this block, and returns the ticket
    /// of the pass. The pass does its work in the call: the ticket is complete when the call
    /// returns, and the loader starts no thread for it. Its numTasksTotal() is the number of
    /// requests that the pass took from the launch: 0 says that the launch asked for nothing.
    /// A request is one entry of the request list of the launch, and two entries can name one
    /// texture. The number is not the number of textures that the pass loaded.
    /// Throws std::invalid_argument for a block that is empty, that has another layout version or
    /// that the other backend filled. The loader then reads no pointer of the block.
    /// Throws std::runtime_error for a HIP error on the thread of the caller. The pass evicts on
    /// that thread, and it loads one texture on that thread: a HIP error of the eviction or of
    /// that load throws too. The texture of that load is then not resident, and the next launch
    /// requests it again.
    /// Two failures do not make the call throw:
    ///  - A read that the image source failed. The texture is not resident, and the loader logs
    ///    the failure one time for the texture.
    ///  - An error on a thread of the loader. The pass loads two or more textures on these
    ///    threads. The error goes to the log of the loader one time for each texture, and into
    ///    Statistics::numFailedRequests. The texture is not resident, and the next launch
    ///    requests it again.
    /// After abort() the call returns a complete ticket with no request, and the loader does not
    /// examine the block.
    Ticket processRequests(hipStream_t stream, const DeviceContextBlock& block) override;

    /// Returns the counters of the loader. The call makes no HIP call.
    /// The call takes the lock of the loader. So it waits while another thread is inside a
    /// function of the loader that holds the lock during its HIP calls: launchPrepare(), an
    /// eviction of processRequests(), unloadTexture() and unloadAll().
    /// This loader fills the fields of both backends and the fields of the hardware backend. It
    /// gives 0 and false for the fields of the VMM backend, and 0 for numFailedOpens and
    /// numFailedReads.
    /// The fields are not one moment of the loader when another thread has a request pass in
    /// work: the loader reads them one after the other.
    Statistics getStatistics() const override;

    /// Frees the device memory of one texture, in the call. The texture stays registered and
    /// keeps its id. A launch that samples it requests it again.
    /// An id that no texture has is ignored, with no HIP call. The loader logs the first one.
    void unloadTexture(uint32_t texId) override;
    /// unloadTexture() for each texture that is registered now.
    void unloadAll() override;

    /// Stops the loader after a GPU fault, when a HIP call can never return. The call sets the
    /// abort flag of the loader, which each ticket of the loader shares. It makes no HIP call, it
    /// waits for no thread and for no lock that a thread holds during a HIP call, and it frees
    /// nothing. The threads of the pool stay.
    /// After it, processRequests() returns a complete ticket with no request, and no load of a
    /// texture starts. launchPrepare(), unloadTexture() and unloadAll() still do their work.
    /// A load that a thread has in work when abort() comes goes on to its end.
    /// Safe to call from any thread. A second call does nothing.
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
