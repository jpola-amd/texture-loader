#pragma once

#include "../Internal/HipCalls.h"
#include "../Internal/HipCheck.h"
#include "../Internal/Utils.h"
#include "../LoaderImpl.h"
#include "Lru.h"
#include "PageSystem.h"
#include "PinnedUploadPool.h"
#include "RequestProcessor.h"
#include <DemandLoading/VmmDeviceContext.h>
#include <ImageSource/ImageSource.h>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace hip_demand::vmm {

struct Resource
{
    enum class Type
    {
        TextureId,
        Tile,
        MipTail,
        Cascade
    };

    struct Tile
    {
        uint32_t textureId = 0;
        uint32_t mipLevel  = 0;
        uint32_t tileX     = 0;
        uint32_t tileY     = 0;
        uint32_t pageId    = 0;
    };

    struct MipTail
    {
        uint32_t textureId = 0;
        uint32_t pageId    = 0;
    };

    // A request for the texture to get pages down to the given mip level; see DeviceTextureInfo::cascadeLevel.
    struct Cascade
    {
        uint32_t textureId = 0;
        uint32_t level     = 0;
    };

    Type type;
    union
    {
        uint32_t textureId;
        Tile     tile;
        MipTail  mipTail;
        Cascade  cascade;
    };

    explicit Resource( uint32_t id )
        : type( Type::TextureId )
        , textureId( id )
    {
    }

    explicit Resource( Tile value )
        : type( Type::Tile )
        , tile( value )
    {
    }

    explicit Resource( MipTail value )
        : type( Type::MipTail )
        , mipTail( value )
    {
    }

    explicit Resource( Cascade value )
        : type( Type::Cascade )
        , cascade( value )
    {
    }
};

struct ResourceBits
{
    mutable std::mutex mutex;
    Bitset             residence;
    Bitset             loading;

    explicit ResourceBits( uint32_t resourceCount )
        : residence( resourceCount )
        , loading( resourceCount )
    {
    }

    uint32_t wordCount() const { return residence.wordCount(); }
    uint32_t bitCount() const { return residence.bitCount(); }
};

class DemandTextureImpl : NonCopyble
{
  public:
    // The UDIM grid a texture is an entry point to; see DeviceTextureInfo::udimStartTexture.
    struct UdimGrid
    {
        uint32_t startTexture = INVALID_TEXTURE;
        uint32_t udim         = 0;
        uint32_t vdim         = 0;
        uint32_t channels     = 1;  // Textures per cell.

        bool isUdim() const { return startTexture != INVALID_TEXTURE; }
    };

    DemandTextureImpl( uint32_t textureId, std::shared_ptr<ImageSource> imageSource, const TextureDescriptor& textureDescriptor )
        : id( textureId )
        , image( std::move( imageSource ) )
        , descriptor( textureDescriptor )
    {
    }
    // An empty cell of a UDIM grid: the texture has no image.
    bool isEmpty() const { return image == nullptr; }

    uint32_t                     id = INVALID_TEXTURE;
    std::shared_ptr<ImageSource> image{};
    TextureDescriptor            descriptor{};
    DeviceTextureInfo            info{};
    UdimGrid                     udim{};
    // The image did not open: see DemandTextureLoaderImpl::openImage(). Set one time, for good. The texture is then
    // loaded and empty, as an empty cell is, and the loader does not open its image again.
    std::atomic<bool> openFailed{ false };
};

/// The implementation of the VMM backend: tiles in virtual memory. hip_demand::DemandTextureLoader holds it behind
/// its hidden Impl (LoaderImpl.h), for options with Backend::Vmm. The comment of each function of the class is in
/// DemandLoading/DemandTextureLoader.h. This header says what this backend does more.
///
/// The descriptor (TextureDescriptor). The VMM sampler obeys each field:
///  - maxAnisotropy is the most samples that tex2DGrad takes along the long axis of the footprint of a pixel, like
///    hipTextureDesc::maxAnisotropy.
///  - sRGB: the sampler decodes the first three channels of a texel to linear before it filters, like
///    hipTextureDesc::sRGB. A fourth channel is alpha and is not decoded. Only for images of
///    HIP_AD_FORMAT_UNSIGNED_INT8. The flag has no effect on another format: the image source must give linear
///    values for it.
/// The texture has the mip levels of its image source. The loader builds no level.
///
/// The ticket (Ticket). Both counts of the ticket are -1 from processRequests() until the stream reaches the pass.
/// The ticket completes also when the pass fails, and after abort().
///
/// The options (Options). The loader reads the common fields and Options::vmm:
///  - maxTextures is 1 to 1,048,576.
///  - The memory budget, Options::maxTextureBytes, is in bytes. The loader divides it by the page size of 64 KiB and
///    rounds down. 0 is no limit. 1 to 65,535 is an error. Each other value is a limit.
///  - The loader does not examine Options::hardware.
///
/// The counters (Statistics). The loader fills the fields of both backends and the fields of the VMM backend. It
/// gives 0 and false for the fields of the hardware backend. numFailedOpens is the number of the textures whose
/// image did not open.
///
/// An image that does not open. The loader opens the image of a texture on a worker, when a launch first samples
/// the texture, or in launchPrepare() with VmmOptions::preloadTextures. The open fails when open() of the
/// image source throws, when the source is not open after it (isOpen()), or when its info is not valid: isValid is
/// not set, or a size, a format or a count of mip levels or of channels is one that the loader does not serve.
/// The texture is then loaded and empty, as an empty cell of a UDIM grid is: a lookup returns zero and says
/// "resident", and no launch requests the texture again. The loader logs the failure one time for the texture and
/// counts the texture in Statistics::numFailedOpens. It is no failed request.
/// Such a texture stays empty until the loader is destroyed. The loader does not open its image again, also not
/// after unloadTexture(), which has nothing to unload: the texture has no tile and no mip tail. The loader does not
/// read getInfo() of such an image source.
class DemandTextureLoaderImpl final : public internal::LoaderAccess::Impl, NonCopyble
{
  public:
    /// The memory budget of the tiles, from Options::maxTextureBytes. "No limit" is the flag, and not a page count:
    /// each page count is a limit, also one that no device can reach. The count has 64 bits, because a budget in
    /// bytes can be more pages than 32 bits hold.
    struct Budget
    {
        bool     limited = false;  // Options::maxTextureBytes != 0
        uint64_t pages   = 0;      // Options::maxTextureBytes / 65536. 1 or more when limited.
    };

    /// Examines each option that this backend reads, and returns the options. Throws std::invalid_argument for the
    /// first wrong one, in this order: the tag (requireVmmBackend()), the budget (budgetOf()),
    /// VmmOptions::maxVirtualPages (PageSystem::validateVirtualPageCount()), Options::maxTextures and the resource
    /// ids (resourceTableOf()), and an Options::maxRequests of 0. Makes no HIP call and does not examine
    /// Options::hardware.
    /// The constructor calls it for its first member that reads the options. So each check of the options comes
    /// before the first HIP call of the loader, which the page system makes.
    static const Options& requireValidOptions( const Options& options );
    /// Refuses options that came to the wrong loader: a backend tag that is not Backend::Vmm. Throws
    /// std::invalid_argument. Makes no HIP call and does not examine Options::hardware. Returns the options.
    static const Options& requireVmmBackend( const Options& options );
    /// The budget of the options: the bytes divided by the page size, rounded down. Throws std::invalid_argument for
    /// 1 to 65,535 bytes: rounded down that is no page, and it must not become "no limit". Makes no HIP call.
    static Budget budgetOf( const Options& options );
    /// The ranges of the resource ids of the options. Throws std::invalid_argument for a maxTextures outside 1 to
    /// 1,048,576, and for options whose resources do not fit 32 bits. Makes no HIP call.
    static ResourceTable resourceTableOf( const Options& options );

    /// The first step of the creation, on the HIP device that is current. It examines the options first
    /// (requireValidOptions()), and throws std::invalid_argument for a wrong one before its first HIP call. Then it
    /// reserves the virtual addresses and starts the workers. Throws std::runtime_error for a HIP error, and for a
    /// device with no virtual memory management.
    explicit DemandTextureLoaderImpl( const Options& options );
    /// Stops the workers, waits for the uploads of the pool, and frees each resource, with HIP calls. The one loader
    /// class does not call it for an aborted loader: see abort().
    ~DemandTextureLoaderImpl() override;

    /// The second step of the creation: it loads the kernels and allocates the buffers of the device and of the
    /// host. Call it one time, after the constructor. Throws std::runtime_error for a HIP error.
    void init();

    Backend backend() const override { return Backend::Vmm; }

    /// Registers an image and returns the id of its texture. The first id is 0, and each texture takes the next id.
    /// Each call returns a new id, also for the same image source. The call does not open the image: see "An image
    /// that does not open" above.
    /// Throws std::invalid_argument for a wrong descriptor (see TextureDescriptor) and for no image source, and
    /// std::runtime_error when Options::maxTextures ids are in use. A call that throws one of them registers nothing
    /// and uses no id.
    uint32_t createTexture( std::shared_ptr<ImageSource> imageSource, const TextureDescriptor& textureDesc ) override;

    /// Only this backend has the function. The public class does not have it: Arnold does not call it. The tests of
    /// the loader call it here, through LoaderTestAccess.h.
    /// Registers the textures of a UDIM grid and returns the id of the first one. The shaders sample the grid with
    /// that id. Each entry of imageSources takes one id, also a null entry, which is an empty cell. The entry of
    /// cell ( u, v ) and channel c is at ( v * udim + u ) * numChannels + c, and its id is the returned id plus
    /// that number.
    /// Throws std::invalid_argument for a wrong argument, and std::runtime_error when the ids do not fit in
    /// Options::maxTextures. A call that throws one of them registers nothing and uses no id.
    /// A wrong descriptor is a wrong argument (see TextureDescriptor), also the descriptor of an empty cell.
    uint32_t createUdimTexture( const std::vector<std::shared_ptr<ImageSource>>& imageSources,
                                const std::vector<TextureDescriptor>&            textureDescs,
                                uint32_t                                         udim,
                                uint32_t                                         vdim,
                                uint32_t                                         numChannels = 1 );

    /// Prepares the next launch and fills the block.
    /// The call does the unloads that wait, loads the metadata and the mip tail of each new texture when
    /// VmmOptions::preloadTextures is set, and clears the reference bits for the launch. The context in the block is a
    /// hip_demand::vmm::DeviceContext: see deviceContext() of VmmDeviceContext.h. It has one record for each texture
    /// that is registered at this call.
    /// Throws std::runtime_error for a HIP error. After abort() it leaves the block as it is.
    void launchPrepare( hipStream_t stream, DeviceContextBlock& block ) override;

    /// Starts the request pass for the launch that used this block, and returns its ticket.
    /// Throws std::invalid_argument for a block that is empty, that has another layout version or that the other
    /// backend filled. The loader then reads no pointer of the block, and the pass has no request.
    /// Throws std::runtime_error for a HIP error on the thread of the caller. The pass then has no request.
    /// An error on a thread of the loader does not make the call throw, and the ticket completes. A request that
    /// fails there, and is not a failed read, is not resident: the next launch requests it again. The loader logs
    /// it one time for its resource and counts it in Statistics::numFailedRequests. A read that the image source
    /// failed is resident and reads as zero: see Statistics::numFailedReads. An image that does not open is no
    /// failed request either: its texture is loaded and empty, see Statistics::numFailedOpens.
    /// After abort(): a ticket that is complete and has no task. The loader does not examine the block.
    Ticket processRequests( hipStream_t stream, const DeviceContextBlock& block ) override;

    /// Returns the counters of the loader. The call makes no HIP call. It takes the lock of the loader, so it
    /// waits for a caller that is inside launchPrepare() or processRequests(): see abort().
    /// The fields are not one moment of the loader while the workers have a pass in work: the loader reads them
    /// one after the other.
    Statistics getStatistics() const override;

    /// Schedules the tiles and the mip tail of a texture to be unloaded by the next launchPrepare(), which clears
    /// their residence on the device and frees their memory. The call itself makes no HIP call. The texture stays
    /// registered and its metadata stays loaded: a launch that samples the texture afterwards requests its tiles
    /// again. In a UDIM grid only the texture with this id is unloaded.
    /// An id that no texture has is ignored. The first one is logged.
    ///
    /// Before that launchPrepare() the caller completes the ticket of the last processRequests(), and no launch that
    /// samples the textures of this loader may be running. launchPrepare() then waits for its stream, where the last
    /// pass may have left copies to the pages. While a ticket is not complete, the unloads wait for a later
    /// launchPrepare().
    /// The texture keeps its page addresses, its id and its image source.
    void unloadTexture( uint32_t textureId ) override;
    /// unloadTexture() for every texture that is registered now.
    void unloadAll() override;

    /// Stops demand loading, for use after a GPU fault, when a HIP call may never return. abort() makes no HIP call
    /// and waits for no thread and for no lock that a thread holds during a HIP call. It drops the requests that
    /// wait for a worker, completes every ticket that is not complete, so that Ticket::wait() returns, and cancels
    /// the unloads that wait. A second call does nothing.
    ///
    /// Afterwards the loader starts no HIP call. launchPrepare() leaves its block as it is,
    /// processRequests() returns a ticket that is complete and has no task, unloadTexture() and unloadAll() do
    /// nothing, and Ticket::wait() records no event. Nothing becomes resident any more and nothing is freed.
    ///
    /// What abort() cannot stop: a thread that is inside a HIP call or inside a read of an image source. A worker
    /// ends that call and then leaves its request. A caller that is inside launchPrepare() or processRequests()
    /// ends that function. getStatistics(), createTexture() and createUdimTexture() make no HIP call, but they
    /// wait for such a caller.
    ///
    /// The destructor of the one loader class does not destroy an aborted implementation. So it makes no HIP call
    /// and waits for no thread either. It frees nothing: the memory and the mappings of the tiles, the reserved
    /// addresses, the device buffers and the pinned buffers, the kernel module, the worker threads and the host
    /// state with the image sources all stay, because a worker or the stream may still use them. A program that
    /// goes on after abort() has lost them for good.
    void abort() override;
    bool isAborted() const override { return aborted_.load(); }

    // The boundaries of a request pass. Each one owns its failures: it catches each type of exception, logs, counts
    // in Statistics::numFailedRequests, and brings the ticket of the pass to its end. No exception leaves a thread
    // of the loader or goes into the HIP runtime.
    /// The stream callback of a pass: it plans the pass and gives its requests to the workers. A failure ends the
    /// ticket with the number of requests of the launch as its total and with none that remains, and counts that
    /// number.
    void processRequestsCallback( Ticket ticket ) noexcept;
    /// One request, on a worker. A failure counts 1 and is logged the first time for the resource. The resource
    /// stays not resident, and the next launch requests it again.
    void processRequest( hipStream_t stream, uint32_t resourceId ) noexcept;
    /// For a request that failed, also one that did not come to processRequest(). It throws nothing.
    void failRequest( uint32_t resourceId, const char* message ) noexcept;
    /// The last publication of a pass: it tells the device which resources the workers loaded. It throws for a HIP
    /// error. The resources then stay in the list, and the next launchPrepare() or processRequests() publishes them.
    void updateProcessedResources( hipStream_t stream );
    /// For a last publication that failed on a worker: it counts the resources of the list. It throws nothing.
    void failPublication( const char* message ) noexcept;
    int  device() const { return pageSystem_.device(); }
    const internal::HipCalls& hipCalls() const { return hipCalls_; }

    /// The number of requests that wait for a worker.
    size_t queuedRequestCount() const { return requestProcessor_.queuedRequestCount(); }

    Budget   budget() const { return budget_; }
    uint32_t physicalPageCount() const { return pageSystem_.physicalPageCount(); }
    uint32_t pageAllocationCount() const { return pageSystem_.allocationCount(); }
    uint32_t whiteBlackTileCount() const;
    /// Textures whose unload waits for the next launchPrepare(). A texture named twice counts twice.
    uint32_t pendingUnloadCount() const;
    /// Passes whose ticket is not complete.
    uint32_t passesInWork();
    /// The ticket of the last pass that processRequests() started, also of a call that threw. Null when the loader
    /// holds no ticket: before the first pass, after abort(), and after passesInWork() removed a complete ticket.
    std::shared_ptr<TicketImpl> lastPassTicket();

  private:
    struct PageRange
    {
        uint32_t           startPage = INVALID_PAGE;
        uint32_t           level     = 0;
        DemandTextureImpl* texture   = nullptr;
    };

    Resource           decodeResource( uint32_t resourceId ) const;
    DemandTextureImpl& getTexture( uint32_t textureId );
    DeviceTextureInfo  textureInfo( const DemandTextureImpl& texture ) const;
    void          setUdimFields( DeviceTextureInfo& info, const DemandTextureImpl::UdimGrid& udim ) const;
    void          clearEvictedPages( hipStream_t stream );
    void          releaseEvictedPages( uint32_t reusablePageCount );
    uint32_t      planEvictions( uint32_t requestCount, uint32_t evictableCount );
    void          planPageRuns( uint32_t requestCount );
    bool          acquirePage();
    void          releasePage();
    void          notePagesInUse();
    void          reportOnce( uint32_t resourceId, const char* message );
    void          planAndSubmitPass( uint32_t requestCount, Ticket ticket );
    void          failPass( Ticket& ticket, uint32_t requestCount, const char* message ) noexcept;
    // Leaves a request, by an exception, when the loader is aborted. Called before each HIP call of a request.
    void          throwIfAborted() const;
    // Runs a read of an image source. One that fails or throws is counted, and logged for the first of its texture.
    template <class Read>
    bool readOrReport( uint32_t textureId, const char* what, Read&& read );
    // Claims a resource for loading; false when it is resident or being loaded. endLoading() gives it back.
    bool          beginLoading( uint32_t resourceId );
    void          endLoading( uint32_t resourceId, bool resident );
    void          preloadTextures( hipStream_t stream, uint32_t firstTexture, uint32_t endTexture );
    void          unloadPendingTextures( hipStream_t stream );
    void          publishResources( hipStream_t stream, const HostSpan<uint32_t>& resourceIds, uint32_t count );
    // Loads the record of a texture: it opens the image, gives the levels their pages and uploads the record. A
    // texture with no image, and one whose image does not open, gets the record of an empty texture.
    void          processTextureInfo( hipStream_t stream, DemandTextureImpl& texture );
    // Opens the image of a texture and examines its info. False for an image that does not open. The first time it
    // logs the failure and sets DemandTextureImpl::openFailed. Later calls do not open the image again.
    bool          openImage( DemandTextureImpl& texture, TextureInfo& image );
    bool          processTile( hipStream_t stream, const Resource::Tile& tile );
    void          processMipTail( hipStream_t stream, const DemandTextureImpl& texture, uint32_t pageId );
    void          processCascade( hipStream_t stream, const Resource::Cascade& cascade );
    void          assignLevelPages( DemandTextureImpl& texture, uint32_t firstLevel, uint32_t endLevel );
    void          addTransferredBytes( size_t bytes );

    mutable std::mutex mutex_;
    // The first member that reads the options: requireValidOptions() examines each option here, before pageSystem_
    // makes the first HIP call of the loader.
    Options            options_{};
    Budget             budget_{};
    PageSystem         pageSystem_;
    // The places of a request pass where a test makes a failure (Internal/HipCalls.h). Without the test hooks it
    // has no state. Before requestProcessor_: a worker reads it when it starts.
    internal::HipCalls hipCalls_;

    // The abort state of the loader. Each ticket of the loader shares it: a ticket that was complete before abort()
    // then records no event either. aborted_ is its flag, and the loader has no other one.
    // Set by abort(), for good. Every function that makes HIP calls reads it before it takes a lock: after a GPU
    // fault a thread can hold any of the loader's locks inside a HIP call that does not return.
    const std::shared_ptr<AbortState> abortState_ = std::make_shared<AbortState>();
    std::atomic<bool>&                aborted_    = abortState_->aborted;

    std::vector<std::unique_ptr<DemandTextureImpl>> textures_{};
    // Textures before this one have been through preloadTextures() (VmmOptions::preloadTextures).
    uint32_t preloadedTextureCount_ = 0;

    // The textures of unloadTexture() and unloadAll() since the last launchPrepare(). Guarded by mutex_.
    struct
    {
        std::vector<uint32_t> textures;
        bool                  unknownIdReported = false;
    } unload_{};

    // Guards the layout of textures over the virtual pages: pageTable_.textureTiles.nextAvailablePage (the page
    // allocator), pageRanges_, and DemandTextureImpl::info of every texture, which encodes that layout for the device.
    // resourceTable_ is fixed at construction and needs no lock.
    mutable std::mutex metadataMutex_;
    ResourceTable      resourceTable_{};
    PageTable          pageTable_{};
    // Levels get their pages from one growing range, when their texture's metadata is loaded or when the texture is
    // extended to finer levels (processCascade), so the list is ordered by startPage, which decodeResource() relies on.
    std::vector<PageRange> pageRanges_{};

    RequestProcessor requestProcessor_;
    PinnedUploadPool uploadPool_;

    // The tickets of the passes in work: from processRequests() until the last request of the pass is processed.
    // The loader does not own a pass through them. It reads from them whether its workers and the stream callback
    // are at rest. The mutex is not held during a HIP call.
    struct
    {
        std::mutex                               mutex;
        std::vector<std::shared_ptr<TicketImpl>> inWork;
    } tickets_{};
    struct
    {
        hipModule_t   module;
        hipFunction_t collectRequests;
        hipFunction_t updateProcessedResources;
        hipFunction_t updateEvictedPages;
        hipFunction_t updateUnloadedResources;
    } kernels_{};
    uint32_t launchNum_ = 0;

    DeviceContext      deviceContext_{};
    HostSpan<uint32_t> requestedResources_{};
    HostSpan<uint32_t> counters_{};

    ResourceBits bits_;

    // Eviction serves the memory budget (Options::maxTextureBytes) and is pipelined over passes. A pass that cannot
    // map all the tiles requested picks victims among the tiles its launch did not read. Their residence bits are
    // cleared on the device before the next launch (clearEvictedPages), and they are unmapped on the host after that
    // launch's requests are read back, when no kernel that saw them resident can still run.
    struct
    {
        mutable std::mutex          mutex;
        HostSpan<EvictionCandidate> candidates;             // The device's list of the last pass.
        HostSpan<EvictionCandidate> victims;                // The tiles picked from it.
        uint32_t                    clearCount        = 0;  // Victims awaiting residence-bit clearing.
        uint32_t                    pendingUnmapCount = 0;  // Cleared victims awaiting the next host copy.
    } eviction_{};

    // Pages that may still be mapped: by the workers of the current pass (see planEvictions()), and by
    // preloadTextures() between passes, which finds here what the last pass left of the budget, or the whole budget
    // before the first pass.
    std::atomic<int64_t> mapAllowance_{ std::numeric_limits<int64_t>::max() };

    // Resources loaded by the workers since the last device update. The loader expects one stream and a completed ticket
    // before the next processRequests(), so a pass never adds more than maxRequests resources, and the copy from this
    // buffer runs on the stream before the next pass's workers can overwrite it.
    struct
    {
        mutable std::mutex mutex;
        HostSpan<uint32_t> resources;
        uint32_t           count = 0;
    } processed_{};

    // The physical pages shared by the white and black tiles (VmmOptions::coalesceWhiteBlackTiles), by texel. They are
    // retained in the page system, so they outlive the eviction of any page mapped to them.
    struct
    {
        mutable std::mutex                        mutex;
        std::unordered_map<std::string, uint32_t> pages;
    } whiteBlack_{};

    struct
    {
        mutable std::mutex mutex;
        size_t             bytesTransferredToDevice = 0;
        size_t             deniedRequests           = 0;
        size_t             failedReads              = 0;
        // Statistics::numFailedRequests. Requests that a thread of the loader left with an error that is no failed
        // read: a request that failed on a worker (1), the requests of a pass whose stream callback failed, and the
        // resources of a last publication that failed. A request that fails with each launch counts with each launch.
        size_t failedRequests = 0;
        // A pass or a last publication that failed was logged as an error already. The next ones go to the debug
        // log: a failure that comes again with each launch must not fill the log.
        bool               passFailureReported      = false;
        size_t             unloadedPages            = 0;
        uint32_t           peakPagesInUse           = 0;
        bool               budgetExhausted          = false;
        // Resources and textures whose failure was reported already.
        std::unordered_set<uint32_t> reportedResources;
        std::unordered_set<uint32_t> reportedTextures;
    } stats_{};
};

}  // namespace hip_demand::vmm
