#pragma once

#include "../Internal/HipCheck.h"
#include "../Internal/Utils.h"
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

class DemandTextureLoaderImpl : public DemandTextureLoader, NonCopyble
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

    uint32_t createTexture( std::shared_ptr<ImageSource> imageSource, const TextureDescriptor& textureDesc ) override;
    uint32_t createUdimTexture( const std::vector<std::shared_ptr<ImageSource>>& imageSources,
                                const std::vector<TextureDescriptor>&            textureDescs,
                                uint32_t                                         udim,
                                uint32_t                                         vdim,
                                uint32_t                                         numChannels ) override;
    void   launchPrepare( hipStream_t stream, DeviceContext& deviceContext ) override;
    Ticket processRequests( hipStream_t stream, const DeviceContext& deviceContext ) override;
    void   launchPrepare( hipStream_t stream, DeviceContextBlock& block ) override;
    Ticket processRequests( hipStream_t stream, const DeviceContextBlock& block ) override;
    Statistics getStatistics() const override;
    void       unloadTexture( uint32_t textureId ) override;
    void       unloadAll() override;
    void       abort() override;
    bool       isAborted() const override { return aborted_.load(); }

    void processRequestsCallback( Ticket ticket );
    void processRequest( hipStream_t stream, uint32_t resourceId );
    void updateProcessedResources( hipStream_t stream );
    int  device() const { return pageSystem_.device(); }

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

    // The work of launchPrepare(). True when it filled the context. False when the loader is aborted: the context
    // is then as it was.
    bool prepareLaunch( hipStream_t stream, DeviceContext& deviceContext );
    // The work of processRequests(). contextOfCaller() gives the context of the launch. It runs after the ticket of
    // the pass is in the list of the loader, so a pass that it ends with an exception has a complete ticket.
    template <class ContextOfCaller>
    Ticket startPass( hipStream_t stream, ContextOfCaller&& contextOfCaller );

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
    Options            options_{};
    // Before pageSystem_: the tag and the budget are examined before the first HIP call, which the page system makes.
    Budget             budget_{};
    PageSystem         pageSystem_;

    // Set by abort(), for good. Every function that makes HIP calls reads it before it takes a lock: after a GPU
    // fault a thread can hold any of the loader's locks inside a HIP call that does not return.
    std::atomic<bool> aborted_{ false };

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
    void launchPrepare( hipStream_t stream, DeviceContext& deviceContext ) override
    {
        loader_->launchPrepare( stream, deviceContext );
    }
    Ticket processRequests( hipStream_t stream, const DeviceContext& deviceContext ) override
    {
        return loader_->processRequests( stream, deviceContext );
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
