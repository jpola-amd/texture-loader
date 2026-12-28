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
#include <memory>
#include <mutex>
#include <string>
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
    /// Frees each resource of the loader, with HIP calls, and waits for the threads of the pool.
    /// The one loader class does not call it for an aborted loader: see abort().
    ~DemandTextureLoaderImpl() override;

    // Non-copyable
    DemandTextureLoaderImpl(const DemandTextureLoaderImpl&) = delete;
    DemandTextureLoaderImpl& operator=(const DemandTextureLoaderImpl&) = delete;

    // The functions of the hidden Impl
    Backend backend() const override { return Backend::HardwareTextures; }

    /// Registers an image source. Each call returns a new id, also for a source that the loader
    /// has: such a call throws std::runtime_error too when Options::maxTextures textures exist.
    /// The first call with a source opens the image, and it throws std::runtime_error when the
    /// image does not open. It registers nothing then, and the next call with the source opens
    /// the image again. A later call with a source that the loader has makes no call of the
    /// source: no open(), no getInfo() and no getHash(). The loader does not call getHash().
    /// Throws std::invalid_argument for no image source, for metadata that is not valid and for
    /// a wrong descriptor.
    /// The ids of one image source object share one pixel memory, with one read of the image.
    /// Each id has a texture object of its own on it, with the address modes, the filters, the
    /// anisotropy and the kind of coordinates of its descriptor. The kind of the source is the
    /// format of its first open:
    ///  - HIP_AD_FORMAT_UNSIGNED_INT8: one pixel memory for the ids with sRGB and without it. The
    ///    texture object of an id with sRGB has the sRGB flag. A read of such a source that gives
    ///    another format is a read that failed.
    ///  - Each other format: the loader converts the pixels from sRGB on the host. The ids with
    ///    sRGB share one pixel memory, and the ids without it share another one.
    /// When the pixels of an image load, each id of the image that is registered at that moment
    /// gets its object and becomes resident. An id that is registered later is requested by the
    /// launch that first samples it: the pass makes its object and reads nothing.
    /// HIP refuses a texture object with coordinates that are not normalized on an image with
    /// mip levels. Such an id is not resident, and a request for it is a HIP error of the pass.
    /// The texture has the mip levels of the image source, and the loader builds no other level.
    /// A source with one level gives a texture with one level. A source with a part of the chain
    /// gives a texture with that part. A source that names more levels than the full chain of its
    /// size gives the full chain.
    /// The ImageSource is retained for the lifetime of the texture.
    /// After abort() the call still registers the image, and it makes no HIP call, as before
    /// abort(). The texture does not become resident.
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
    /// After abort() the call makes no HIP call and leaves the block as it is.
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
    /// The work of a pass is on images: two ids of one image in one pass give one read and one
    /// copy. A pass with one id to load does its work on the thread of the caller. A pass with
    /// two ids or more gives each image to a thread of the loader.
    /// A HIP error of the texture object of an id that the pass did not request does nothing:
    /// that id stays not resident, and the other ids of its image are resident.
    /// Two failures do not make the call throw:
    ///  - A read that the image source failed: readMipLevel() returns false, or a call of the
    ///    image source in the load throws an exception of each type, also std::bad_alloc. The
    ///    texture is resident and reads as zero: the loader gives it one texel of zero in place
    ///    of the image, for each level and each format of the image. The failure counts in
    ///    Statistics::numFailedReads, and the log of the loader has it one time for the texture.
    ///    A read that fails for one mip level makes the whole texture zero.
    ///    A HIP error of the texture of zeros is a HIP error of the load: the rules of this
    ///    comment for a HIP error hold, the texture is not resident, and the failed read has its
    ///    count and its log line.
    ///  - An error on a thread of the loader. The pass loads two or more textures on these
    ///    threads. The error goes to the log of the loader one time for each texture, and into
    ///    Statistics::numFailedRequests. The texture is not resident, and the next launch
    ///    requests it again.
    /// An allocation of the loader that fails in a load is no failed read: its std::bad_alloc
    /// leaves the call on the thread of the caller, and it is an error on a thread of the loader.
    /// After abort() the call returns a complete ticket with no request, and the loader does not
    /// examine the block.
    Ticket processRequests(hipStream_t stream, const DeviceContextBlock& block) override;

    /// Returns the counters of the loader. The call makes no HIP call.
    /// The call takes the lock of the loader. So it waits while another thread is inside a
    /// function of the loader that holds the lock during its HIP calls: launchPrepare(), an
    /// eviction of processRequests(), unloadTexture(), unloadAll(), and the test of the mip
    /// support in the first load of a texture with mip levels. That holds after abort() too.
    /// This loader fills the fields of both backends and the fields of the hardware backend. It
    /// gives 0 and false for the fields of the VMM backend, and 0 for numFailedOpens.
    /// numTextures counts ids, and numImageSources counts the images that they come from: the
    /// image source objects, the file names, and the images of pixels in memory.
    /// numResidentTextures counts resident ids, and residentTextureBytes counts each pixel
    /// memory one time. An image source of a format that the loader converts on the host, with
    /// ids of both sRGB values, counts 1 in numImageSources, and its bytes count for each of its
    /// two pixel memories.
    /// numFailedReads counts 1 for each load of the pixels of an image whose read failed. An
    /// image that is unloaded or evicted and loaded again counts again when its read fails
    /// again. Each id on a texel of zero counts in numResidentTextures, and the one texel has 4
    /// bytes in residentTextureBytes.
    /// The fields are not one moment of the loader when another thread has a request pass in
    /// work: the loader reads them one after the other.
    Statistics getStatistics() const override;

    /// Frees the device memory of the image of one texture, in the call: the pixels of each id
    /// of that image. Each of these ids stays registered and keeps its id. A launch that
    /// samples one of them requests it again, and the pass reads the image one time.
    /// While another thread loads the texture in a request pass, the call frees nothing and makes
    /// no HIP call: that thread frees the memory at the end of its load, before its
    /// processRequests() returns.
    /// That holds for a texture that reads as zero after a read that failed: the call frees its
    /// texel, and the next request reads the image again. The eviction takes such a texture as
    /// each other texture, with the same result.
    /// An id that no texture has is ignored, with no HIP call. The loader logs the first one.
    /// After abort() the call does nothing: it frees nothing and logs nothing.
    void unloadTexture(uint32_t texId) override;
    /// unloadTexture() for each texture that is registered now. After abort() it does nothing.
    void unloadAll() override;

    /// Stops the loader after a GPU fault, when a HIP call can never return. The call sets the
    /// abort flag of the loader, which each ticket of the loader shares. It makes no HIP call, it
    /// waits for no thread and for no lock that a thread holds during a HIP call, and it frees
    /// nothing. The threads of the pool stay. A second call does nothing.
    /// The loader has no ticket to complete: the ticket of a pass is complete when
    /// processRequests() returns.
    ///
    /// After it, each function of the loader reads the flag at its start and returns with no HIP
    /// call. launchPrepare() leaves its block as it is, processRequests() returns a complete
    /// ticket with no request, unloadTexture() and unloadAll() do nothing, and Ticket::wait()
    /// records no event. No load of a texture starts, and nothing is freed.
    /// getStatistics(), createTexture() and the functions that only this backend has make no HIP
    /// call before abort() and after it. They take the lock of the loader, so they wait for a
    /// thread that holds it inside a HIP call.
    ///
    /// What abort() cannot stop: a thread that is inside a function of the loader when abort()
    /// comes. The thread ends that function, and it makes each HIP call that the function has
    /// left. A load of a texture goes on to its end: the texture becomes resident in the host
    /// state of the loader, with its device memory. launchPrepare() does nothing after abort(),
    /// so the device does not get it. A pool thread reads the flag before its next load.
    ///
    /// The destructor of the one loader class does not destroy an aborted implementation. So it
    /// makes no HIP call and waits for no thread. It frees nothing: the textures, the device
    /// buffers and the pinned buffers, the threads of the pool and the host state with the image
    /// sources all stay.
    /// Safe to call from any thread.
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
    /// read is a read that fails, when a launch requests the texture. The texture then reads as
    /// zero: see processRequests().
    /// The texture has one mip level. In a build with OpenImageIO it has the mip levels of the file.
    /// Throws std::invalid_argument for a file name that is empty or has a NUL character.
    /// Each call returns a new id. The ids of one file name with one sRGB value share one pixel
    /// memory. The ids of one file name with sRGB and without it have pixels of their own, for
    /// each format: the format of a file is not known at each registration.
    uint32_t createTexture(const std::string& filename,
                           const TextureDescriptor& desc = TextureDescriptor());

    /// Registers pixels in memory: 8 bits for each channel, 1 to 4 channels. The loader copies them.
    /// Each call is an image of its own, with its copy of the pixels.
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
    /// The priority is a value of the id. The eviction takes whole images, and the priority of
    /// an image is the strongest priority of its ids: KeepResident, then High, then Normal, then
    /// Low. A new id starts with Normal, so an image whose one id has Low is Normal again when
    /// a second id is registered.
    /// An id that no texture has is ignored. The loader logs the first one.
    void updateEvictionPriority(uint32_t texId, EvictionPriority priority);

private:
    void initialize();
    void releaseResources() noexcept;
    void requireFreeId() const;

    // The entry of an image source object, or of a file name, in its map: the image records of
    // its ids. An image source has one pixel memory or two, and never more:
    //  - An image source whose first open gave HIP_AD_FORMAT_UNSIGNED_INT8 has one image record,
    //    records[0], for the ids of both sRGB values.
    //  - An image source of each other format, and a file name, have records[1] for the ids with
    //    TextureDescriptor::sRGB and records[0] for the others.
    // A place is null until an id needs it.
    struct ImageEntry {
        // The info of the first open of an image source. Not for a file name.
        TextureInfo info{};
        internal::ImageRecord* records[2] = {nullptr, nullptr};
    };
    // The guard of one registration: see its destructor.
    struct Registration {
        explicit Registration(DemandTextureLoaderImpl& loader) : self(loader) {}
        ~Registration();
        Registration(const Registration&) = delete;
        Registration& operator=(const Registration&) = delete;

        DemandTextureLoaderImpl& self;
        // The call put a new image record at the end of the list of the loader.
        bool listed = false;
        // The keys of the entries that the call put into the maps.
        ImageSource* source = nullptr;
        const std::string* filename = nullptr;
        // The place of an entry of before that the call gave a new image record.
        internal::ImageRecord** place = nullptr;
        // The texture has its id. The guard takes nothing back.
        bool committed = false;
    };
    // The steps of a registration, in the order of their calls (require mutex_).
    std::unique_ptr<internal::ImageRecord> makeFileImage(const std::string& filename, const TextureDescriptor& desc);
    internal::ImageRecord& listImage(std::unique_ptr<internal::ImageRecord> image, Registration& registration);
    uint32_t registerTexture(internal::ImageRecord& image, const TextureDescriptor& desc, Registration& registration);


    // Dirty tracking helpers (require mutex_ held)
    void markAllDirty();
    void clearDirtyLocked();
    void markTextureDirtyLocked(uint32_t texId);
    void markResidentWordDirtyLocked(uint32_t wordIdx);

    // One id of an image that gets its texture object in a work on the image.
    struct ObjectWork {
        uint32_t id = 0;
        TextureDescriptor desc{};
        // A request of the pass names this id.
        bool requested = false;
        // The object that HIP made, or the HIP error.
        hipTextureObject_t object = 0;
        hipError_t error = hipSuccess;
    };
    // What a load of the pixels of an image gives to the step that publishes them.
    struct PixelLoad {
        // The bytes of the pixel memory.
        size_t bytes = 0;
        // The size and the bytes for each pixel of the image that was read.
        unsigned int width = 0;
        unsigned int height = 0;
        unsigned int uploadBytesPerPixel = 4;
        // The read failed, and why: the pixel memory is then the texel of zero.
        bool readFailed = false;
        std::string readFailure;
    };

    // Core loading/unloading. The work is on an image record: see Internal/TextureMetadata.h.
    size_t loadImage(internal::ImageRecord& image, const std::vector<uint32_t>& requested);
    PixelLoad loadPixels(internal::ImageRecord& image, const std::string& where);
    void makeObjects(const internal::ImageRecord& image, std::vector<ObjectWork>& work);
    void publishTextureLocked(uint32_t texId, hipTextureObject_t object);
    void reportFailedReadLocked(uint32_t texId, const std::string& readFailure);
    bool freeImage(internal::ImageRecord& image, bool report = true);
    void unloadImageLocked(internal::ImageRecord& image);
    bool freePixelMemory(internal::ImageRecord& image);
    void evictIfNeeded(size_t requiredMemory, const std::unordered_map<internal::ImageRecord*, size_t>& namedByThePass);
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
                               int numLevels, ImageSource& source, bool sourceSRGB, hipError_t& error,
                               std::string& failure);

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

    // Texture storage. textures_ has one record for each id below Options::maxTextures, from the
    // creation of the loader: a record has an address that does not change. images_ has the
    // image records in the order of their creation (requires mutex_).
    std::vector<internal::TextureMetadata> textures_;
    std::vector<std::unique_ptr<internal::ImageRecord>> images_;
    uint32_t nextTextureId_ = 0;
    uint32_t currentFrame_ = 0;
    size_t totalMemoryUsage_ = 0;

    // The maps that find the image of a registration (requires mutex_): from an image source
    // object and from a file name to its entry. Pixels in memory have no map: each call is an
    // image of its own, and memoryImages_ counts them.
    std::unordered_map<ImageSource*, ImageEntry> sources_;
    std::unordered_map<std::string, ImageEntry> files_;
    size_t memoryImages_ = 0;

    // Statistics. The first two are of the last request pass that read the counters of the device.
    std::atomic<size_t> lastRequestCount_{0};
    std::atomic<bool> lastRequestOverflow_{false};
    // The requests that a thread of the loader left with an error that is no failed read: the
    // loads that threw on a thread of the pool. One for each texture and pass. Such a texture is
    // not resident, and the next launch requests it again. Statistics::numFailedRequests.
    std::atomic<size_t> failedRequests_{0};
    // The loads whose read of the image failed: 1 for each such load, counted when the load finds
    // the failed read, before the HIP calls of the texture of zeros. Statistics::numFailedReads.
    std::atomic<size_t> failedReads_{0};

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
