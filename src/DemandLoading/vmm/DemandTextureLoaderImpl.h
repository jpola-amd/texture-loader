#pragma once

#include "../Internal/HipCalls.h"
#include "../Internal/HipCheck.h"
#include "../Internal/Utils.h"
#include "../LoaderImpl.h"
#include "Lru.h"
#include "PageSystem.h"
#include "PinnedUploadPool.h"
#include "RequestProcessor.h"
#include <DemandLoading/VmmDemandTextureLoader.h>
#include <atomic>
#include <cassert>
#include <limits>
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
    bool isEmpty() const { return image == nullptr; }

    uint32_t                     id = INVALID_TEXTURE;
    std::shared_ptr<ImageSource> image{};
    TextureDescriptor            descriptor{};
    DeviceTextureInfo            info{};
    UdimGrid                     udim{};
};

/// The implementation of the VMM backend: tiles in virtual memory. The one loader class holds it behind its hidden
/// Impl (LoaderImpl.h).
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

    explicit DemandTextureLoaderImpl( const Options& options );
    ~DemandTextureLoaderImpl() override;

    void init();

    Backend  backend() const override { return Backend::Vmm; }
    uint32_t createTexture( std::shared_ptr<ImageSource> imageSource, const TextureDescriptor& textureDesc ) override;
    // Only this backend has the function. Its comment is in DemandLoading/VmmDemandTextureLoader.h.
    uint32_t createUdimTexture( const std::vector<std::shared_ptr<ImageSource>>& imageSources,
                                const std::vector<TextureDescriptor>&            textureDescs,
                                uint32_t                                         udim,
                                uint32_t                                         vdim,
                                uint32_t                                         numChannels );
    void   launchPrepare( hipStream_t stream, DeviceContextBlock& block ) override;
    Ticket processRequests( hipStream_t stream, const DeviceContextBlock& block ) override;
    Statistics getStatistics() const override;
    void       unloadTexture( uint32_t textureId ) override;
    void       unloadAll() override;
    void       abort() override;
    bool       isAborted() const override { return aborted_.load(); }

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
    void          processTextureInfo( hipStream_t stream, DemandTextureImpl& texture );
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

// What createDemandTextureLoader() returns: the owner of a loader, to which it forwards every call. Its destructor
// destroys the loader, except after abort(). The destructor of the loader makes HIP calls and joins the workers,
// and a worker or the stream callback of a pass can still come to the loader after abort(). So an aborted loader is
// left alive, with everything it holds.
class DemandTextureLoaderOwner final : public DemandTextureLoader, NonCopyble
{
  public:
    explicit DemandTextureLoaderOwner( std::unique_ptr<DemandTextureLoaderImpl> loader )
        : loader_( std::move( loader ) )
    {
    }

    ~DemandTextureLoaderOwner() override
    {
        if( loader_ && loader_->isAborted() )
            (void)loader_.release();
    }

    uint32_t createTexture( std::shared_ptr<ImageSource> imageSource, const TextureDescriptor& textureDesc ) override
    {
        return loader_->createTexture( std::move( imageSource ), textureDesc );
    }
    uint32_t createUdimTexture( const std::vector<std::shared_ptr<ImageSource>>& imageSources,
                                const std::vector<TextureDescriptor>&            textureDescs,
                                uint32_t                                         udim,
                                uint32_t                                         vdim,
                                uint32_t                                         numChannels ) override
    {
        return loader_->createUdimTexture( imageSources, textureDescs, udim, vdim, numChannels );
    }
    void launchPrepare( hipStream_t stream, DeviceContextBlock& block ) override
    {
        loader_->launchPrepare( stream, block );
    }
    Ticket processRequests( hipStream_t stream, const DeviceContextBlock& block ) override
    {
        return loader_->processRequests( stream, block );
    }
    Statistics getStatistics() const override { return loader_->getStatistics(); }
    void       unloadTexture( uint32_t textureId ) override { loader_->unloadTexture( textureId ); }
    void       unloadAll() override { loader_->unloadAll(); }
    void       abort() override { loader_->abort(); }
    bool       isAborted() const override { return loader_->isAborted(); }

    DemandTextureLoaderImpl& impl() { return *loader_; }

  private:
    std::unique_ptr<DemandTextureLoaderImpl> loader_;
};

}  // namespace hip_demand::vmm
