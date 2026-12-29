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
#include <ImageSource/TextureInfo.h>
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

class DemandTextureImpl;
struct ImageRecord;

struct Resource
{
    enum class Type
    {
        TextureId,
        Tile,
        MipTail,
        Cascade
    };

    // A tile and a mip tail are pages of an image. They name no texture: each texture of the image has them.
    struct Tile
    {
        ImageRecord* image    = nullptr;
        uint32_t     mipLevel = 0;
        uint32_t     tileX    = 0;
        uint32_t     tileY    = 0;
        uint32_t     pageId   = 0;
    };

    struct MipTail
    {
        ImageRecord* image  = nullptr;
        uint32_t     pageId = 0;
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

/// The host record of one image source. The ids of one image source share it: two calls of createTexture() or
/// two cells of createUdimTexture() with the same ImageSource object give two textures that point to one image
/// record. It has what does not depend on the descriptor of a texture: the image source and its open, and the
/// place of the image in the virtual pages. So the textures of one image source have one set of pages.
/// The loader keeps an image record until it is destroyed, at an address that does not change.
struct ImageRecord : NonCopyble
{
    enum class OpenState
    {
        NotOpened,
        Open,
        Failed
    };

    explicit ImageRecord( std::shared_ptr<ImageSource> imageSource )
        : source( std::move( imageSource ) )
    {
    }

    // The reference of the loader to the image source. A texture holds none of its own.
    const std::shared_ptr<ImageSource> source;

    // The open of the image: DemandTextureLoaderImpl::openImage(). The loader opens an image one time, and the
    // result is for good. openMutex guards the three members after it, and a worker holds it during open() of the
    // source. It is held during no HIP call. openState is atomic too: getStatistics() reads it with no lock.
    std::mutex             openMutex;
    std::atomic<OpenState> openState{ OpenState::NotOpened };
    TextureInfo            info{};     // Of an image that is open: what open() gave.
    std::string            openError;  // Of an image that did not open: why.

    // What the device knows of the image: the size, the texel, the tiles and the levels, the first page of each
    // level, the page of the mip tail, the cascade level, and the bit of the wide offsets. It has no field of a
    // descriptor and no field of a UDIM grid. Its loaded bit says that the levels have their pages. The levels get
    // them one time, and they keep them until the loader is destroyed.
    // Guarded by DemandTextureLoaderImpl::metadataMutex_.
    DeviceTextureInfo layout{};

    // The textures of the image, in the order of their registration. A texture comes into the list as the last
    // step of its registration, so the list has no texture of a call that throws.
    // texturesMutex guards the list and readFailure. It is held for a change or a copy of them only: during no
    // HIP call, no call of an image source and no log line.
    std::mutex                      texturesMutex;
    std::vector<DemandTextureImpl*> textures;
    // The text of the first read of the image that failed. Empty while no read failed. A texture that is
    // registered after that read gets its log line from this text: DemandTextureLoaderImpl::processTextureInfo().
    std::string readFailure;

    // For unloadPendingTextures() only, which sets the mark and takes it away in one call: the pages of the image
    // go in this unload. Guarded by DemandTextureLoaderImpl::mutex_.
    bool unloadMarked = false;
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

    DemandTextureImpl( uint32_t textureId, ImageRecord* imageRecord, const TextureDescriptor& textureDescriptor )
        : id( textureId )
        , image( imageRecord )
        , descriptor( textureDescriptor )
    {
    }
    // An empty cell of a UDIM grid: the texture has no image.
    bool isEmpty() const { return image == nullptr; }

    uint32_t id = INVALID_TEXTURE;
    // The record of the image of the texture. Null for an empty cell of a UDIM grid. The loader owns the record,
    // and the textures of one image source point to one record.
    ImageRecord* const image = nullptr;
    TextureDescriptor  descriptor{};
    // The host copy of the device record of the texture: the layout of its image, with the fields of its
    // descriptor and of its UDIM grid. Its loaded bit says that the record was built. Guarded by
    // DemandTextureLoaderImpl::metadataMutex_.
    DeviceTextureInfo info{};
    UdimGrid          udim{};
    // The log has the line of this texture for an image that did not open. Set one time.
    std::atomic<bool> openFailureReported{ false };
};

/// The implementation of the VMM backend: tiles in virtual memory. hip_demand::DemandTextureLoader holds it behind
/// its hidden Impl (LoaderImpl.h), for options with Backend::Vmm. The comment of each function of the class is in
/// DemandLoading/DemandTextureLoader.h. This header says what this backend does more.
///
/// The descriptor (TextureDescriptor). The VMM sampler obeys each field:
///  - maxAnisotropy is the most samples that tex2DGrad takes along the long axis of the footprint of a pixel, like
///    hipTextureDesc::maxAnisotropy. A value outside 1 to 16 is clamped.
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
/// The ids of one image source share the image. The same image source is the same ImageSource object: two calls
/// have the same image source when their two pointers hold one object. getHash() has no part: two objects are two
/// image sources, also when their hashes are equal. A wrapper around a source is another object, so it is another
/// image source than the source inside it.
/// Each call returns a new id, with a device record of its own that has its descriptor and its place in a UDIM
/// grid. The records of the ids of one image source hold the same page numbers. So the image has one set of
/// addresses, and each tile and the mip tail have one read, one copy, one mapping and one residence bit: a tile
/// that one id loaded is resident for the other. The cascade level is one value of the image too. The loader
/// holds one reference to the image source, and it opens the image one time. No id is the first one with a role
/// of its own: the image record (ImageRecord) owns what the ids share.
///
/// An image that does not open. The loader opens an image on a worker, when a launch first samples one of its
/// textures, or in launchPrepare() with VmmOptions::preloadTextures. The open fails when open() of the
/// image source throws, when the source is not open after it (isOpen()), or when its info is not valid: isValid is
/// not set, or a size, a format or a count of mip levels or of channels is one that the loader does not serve.
/// Each texture of the image is then loaded and empty, as an empty cell of a UDIM grid is: a lookup returns zero
/// and says "resident", and no launch requests the texture again. The loader logs the failure one time for each
/// texture of the image and counts each of them in Statistics::numFailedOpens, also a texture that is registered
/// after the failure. It is no failed request.
/// Such a texture stays empty until the loader is destroyed. The loader does not open its image again, also not
/// after unloadTexture(), which has nothing to unload: the image has no tile and no mip tail. The loader does not
/// read getInfo() of such an image source.
///
/// A read that fails. A tile or a mip tail of an image is one resource of each id of the image, so the read is
/// one. It counts 1 in Statistics::numFailedReads, and the log has one line for each id of the image, one time
/// for each id until the loader is destroyed. The ids are the textures of the image that are registered when the
/// read fails. An id that is registered later gets its line when its record is loaded, with the text of the first
/// read of the image that failed. The count does not change then.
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
    /// Each call returns a new id, also for the same image source. The ids of one image source share the image:
    /// see the comment of the class. The call does not open the image: see "An image that does not open" above.
    /// It makes no call of the image source, also not getHash().
    /// Throws std::invalid_argument for a wrong descriptor (see TextureDescriptor) and for no image source, and
    /// std::runtime_error when Options::maxTextures ids are in use. A call that throws registers nothing and uses
    /// no id, also a call that throws std::bad_alloc: the loader then holds no reference to a new image source.
    uint32_t createTexture( std::shared_ptr<ImageSource> imageSource, const TextureDescriptor& textureDesc ) override;

    /// Only this backend has the function. The public class does not have it: Arnold does not call it. The tests of
    /// the loader call it here, through LoaderTestAccess.h.
    /// Registers the textures of a UDIM grid and returns the id of the first one. The shaders sample the grid with
    /// that id. Each entry of imageSources takes one id, also a null entry, which is an empty cell. The entry of
    /// cell ( u, v ) and channel c is at ( v * udim + u ) * numChannels + c, and its id is the returned id plus
    /// that number.
    /// A cell is an id as each other id. Two cells with one image source, and a cell and a texture outside the grid
    /// with one image source, share the image: see the comment of the class. The fields of the grid are of the id.
    /// Throws std::invalid_argument for a wrong argument, and std::runtime_error when the ids do not fit in
    /// Options::maxTextures. A call that throws registers nothing and uses no id, also a call that throws
    /// std::bad_alloc: no cell is registered then.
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

    /// Schedules the tiles and the mip tail of the image of a texture to be unloaded by the next launchPrepare(),
    /// which clears their residence on the device and frees their memory. The call itself makes no HIP call. The
    /// texture stays registered and its metadata stays loaded: a launch that samples the texture afterwards
    /// requests its tiles again.
    /// The pages belong to the image, and no id owns them. So with two ids of one image source, the memory that
    /// goes is that of both ids: the other id requests its tiles again too. The record of each id stays loaded.
    /// The call does the same for each id of the image, and two ids of one image in one launchPrepare() free each
    /// page one time. The memory of each other image stays. In a UDIM grid only the image of the cell with this id
    /// is unloaded: another cell with the same image source loses its tiles too.
    /// An id that no texture has is ignored. The first one is logged.
    ///
    /// Before that launchPrepare() the caller completes the ticket of the last processRequests(), and no launch that
    /// samples the textures of this loader may be running. launchPrepare() then waits for its stream, where the last
    /// pass may have left copies to the pages. While a ticket is not complete, the unloads wait for a later
    /// launchPrepare().
    /// The texture keeps its id. The image keeps its page addresses, its image source, the result of its open and
    /// its cascade level, also after each id of the image was unloaded: an id that is registered later with the
    /// same image source shares that image, and the loader does not open the image again.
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
    /// ends that call and then leaves its request. A worker that waits for the open of an image by another worker
    /// starts no call of the image source after abort(): it leaves its request when the other worker is back.
    /// A caller that is inside launchPrepare() or processRequests() ends that function. getStatistics(),
    /// createTexture() and createUdimTexture() make no HIP call, but they wait for such a caller.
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
    /// The number of the textures that share the image of this texture, with this texture: the ids of its image
    /// source. 0 for an empty cell of a UDIM grid and for an id that no texture has. For the tests.
    uint32_t sharedIdCount( uint32_t textureId ) const;
    uint32_t whiteBlackTileCount() const;
    /// Textures whose unload waits for the next launchPrepare(). A texture named twice counts twice.
    uint32_t pendingUnloadCount() const;
    /// Passes whose ticket is not complete.
    uint32_t passesInWork();
    /// The ticket of the last pass that processRequests() started, also of a call that threw. Null when the loader
    /// holds no ticket: before the first pass, after abort(), and after passesInWork() removed a complete ticket.
    std::shared_ptr<TicketImpl> lastPassTicket();

  private:
    // The pages of one level of an image, or the page of its mip tail.
    struct PageRange
    {
        uint32_t     startPage = INVALID_PAGE;
        uint32_t     level     = 0;
        ImageRecord* image     = nullptr;
    };

    Resource           decodeResource( uint32_t resourceId ) const;
    DemandTextureImpl& getTexture( uint32_t textureId );
    // A copy of the layout of an image.
    DeviceTextureInfo  imageLayout( const ImageRecord& image ) const;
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
    // The image record of an image source, for a registration. It makes the record and its entry of images_ for a
    // source that has none, and the guard of the call notes that entry. With mutex_ held.
    class NewImages;
    ImageRecord&  findOrMakeImage( const std::shared_ptr<ImageSource>& imageSource, NewImages& newImages );
    // Runs a read of an image source. One that fails or throws is counted one time, and logged one time for each
    // texture of the image.
    template <class Read>
    bool readOrReport( ImageRecord& image, const char* what, Read&& read );
    void reportFailedRead( const std::vector<uint32_t>& textureIds, const std::string& text );
    // Claims a resource for loading; false when it is resident or being loaded. endLoading() gives it back.
    bool          beginLoading( uint32_t resourceId );
    void          endLoading( uint32_t resourceId, bool resident );
    void          preloadTextures( hipStream_t stream, uint32_t firstTexture, uint32_t endTexture );
    void          unloadPendingTextures( hipStream_t stream );
    void          publishResources( hipStream_t stream, const HostSpan<uint32_t>& resourceIds, uint32_t count );
    // Loads the record of a texture: it opens the image when no request opened it before, gives the levels of the
    // image their pages when they have none, and uploads the record. A texture with no image, and one whose image
    // does not open, gets the record of an empty texture.
    void          processTextureInfo( hipStream_t stream, DemandTextureImpl& texture );
    // Opens an image and examines its info, one time for the image. True for an image that is open: info then has
    // what open() gave. False for an image that did not open: error then says why. A later call makes no call of
    // the image source and gives the result of the first one.
    bool          openImage( ImageRecord& image, TextureInfo& info, std::string& error );
    // Computes the layout of an image that is open, and gives its levels their pages. With metadataMutex_ held.
    void          buildLayout( ImageRecord& image, TextureInfo info );
    // The device record of a texture: the layout of its image, and the fields of its descriptor and of its UDIM
    // grid. The record of an empty texture for a texture with no image and for an image with no layout. With
    // metadataMutex_ held.
    DeviceTextureInfo buildRecord( const DemandTextureImpl& texture ) const;
    // Builds the record of a texture, stores it in the texture, and queues its copy to the device from the buffer.
    // With metadataMutex_ held: the copies of one record are then on the stream in the order of the lock.
    void          queueRecord( hipStream_t stream, DemandTextureImpl& texture, HostSpan<DeviceTextureInfo> buffer );
    bool          processTile( hipStream_t stream, const Resource::Tile& tile );
    void          processMipTail( hipStream_t stream, ImageRecord& image, uint32_t pageId );
    void          processCascade( hipStream_t stream, const Resource::Cascade& cascade );
    // Gives the levels firstLevel to endLevel of a layout their pages. The layout is that of the image, or a
    // layout that becomes it.
    void          assignLevelPages( ImageRecord& image, DeviceTextureInfo& layout, uint32_t firstLevel, uint32_t endLevel );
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
    // The image records, by the address of their image source: one record for each ImageSource object that a
    // texture has. The map owns the records. The address is a safe key: the record holds a reference to its
    // source, and no entry goes before the loader is destroyed, so no other object can get that address. Only a
    // registration that throws takes its own new entries back. Guarded by mutex_.
    using ImageMap = std::unordered_map<const ImageSource*, std::unique_ptr<ImageRecord>>;
    ImageMap images_{};
    // Textures before this one have been through preloadTextures() (VmmOptions::preloadTextures).
    uint32_t preloadedTextureCount_ = 0;

    // The textures of unloadTexture() and unloadAll() since the last launchPrepare(). Guarded by mutex_.
    struct
    {
        std::vector<uint32_t> textures;
        bool                  unknownIdReported = false;
    } unload_{};

    // Guards the layout of the images over the virtual pages: pageTable_.textureTiles.nextAvailablePage (the page
    // allocator), pageRanges_, ImageRecord::layout of every image, and DemandTextureImpl::info of every texture,
    // which encodes that layout for the device. A copy of a record to the device is queued with this lock held.
    // resourceTable_ is fixed at construction and needs no lock.
    mutable std::mutex metadataMutex_;
    ResourceTable      resourceTable_{};
    PageTable          pageTable_{};
    // Levels get their pages from one growing range, when the layout of their image is built or when the image is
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
