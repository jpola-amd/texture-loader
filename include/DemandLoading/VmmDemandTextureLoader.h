#pragma once

#include <DemandLoading/VmmDeviceContext.h>
// TextureDescriptor. This include is here until the one loader class has each type. It stays after
// VmmDeviceContext.h, which includes the HIP header that DemandTextureLoader.h needs.
#include <DemandLoading/DemandTextureLoader.h>
#include <ImageSource/ImageSource.h>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <utility>
#include <vector>

namespace hip_demand::vmm {

// The descriptor of a texture is hip_demand::TextureDescriptor of DemandTextureLoader.h, for this loader and for the
// hardware loader. The VMM sampler obeys each field:
//  - maxAnisotropy is the most samples that tex2DGrad takes along the long axis of the footprint of a pixel, like
//    hipTextureDesc::maxAnisotropy.
//  - sRGB: the sampler decodes the first three channels of a texel to linear before it filters, like
//    hipTextureDesc::sRGB. A fourth channel is alpha and is not decoded. Only for images of
//    HIP_AD_FORMAT_UNSIGNED_INT8. The flag has no effect on another format: the image source must give linear
//    values for it.
// The texture has the mip levels of its image source. The loader builds no level.

// Declared here, so that the names in Ticket mean this class also where hip_demand::TicketImpl of Ticket.h is visible.
class TicketImpl;

class Ticket
{
  public:
    Ticket() {}
    int  numTasksTotal() const;
    int  numTasksRemaining() const;
    void wait( hipEvent_t* event = nullptr );

  private:
    std::shared_ptr<TicketImpl> impl_;
    friend class TicketImpl;
    Ticket( std::shared_ptr<TicketImpl>&& impl )
        : impl_( std::move( impl ) )
    {
    }
};

struct Options
{
    /// Number of 64 KiB pages of virtual addresses that the loader reserves when it is created, for the image tiles
    /// and the mip tails of all textures. The default reserves 256 GiB. Reserved addresses take no device memory,
    /// but every page has two bits on the device, and four more with enableEviction, and the request pass after
    /// every launch reads the bits of all pages.
    /// A texture takes the addresses of every mip level when its metadata is loaded (with enableCascades: level by
    /// level, as the levels are sampled), and it keeps them until the loader is destroyed, also when it is unloaded.
    /// A texture that the addresses left have no room for is not loaded.
    /// The value is 1 to 16 * 1024 * 1024 pages, 1 TiB. createDemandTextureLoader() refuses another value with
    /// std::invalid_argument before it calls HIP: a size that the HIP runtime cannot reserve crashes the process
    /// inside hipMemAddressReserve() and returns no error, and that size depends on the runtime. Measured on
    /// Windows with gfx1201, one process per size: amdhip64_7.dll 10.0.3688 (HIP 7.18, of the ROCm SDK) reserves up
    /// to 4095 GiB and crashes from 4 TiB on. amdhip64_7.dll 10.0.3683 (in the system folder, of the display
    /// driver) reserves up to 255 GiB and crashes from 256 GiB on, so the default needs the runtime of the SDK.
    uint32_t maxVirtualPages = 4 * 1024 * 1024;

    /// Memory budget of the image tiles, in 64 KiB pages. ~0u applies no limit. When the tiles a pass asks for do
    /// not fit, tiles that the last launch did not read are evicted, least recently used first, and the requests
    /// they make room for are served by the next pass. Nothing is evicted while the budget has room.
    uint32_t maxPhysicalPages = ~0u;

    /// What happens when the tiles that the last launch read do not fit in maxPhysicalPages by themselves, so that
    /// nothing can be evicted for a request. False: the loader maps beyond the budget, so that the launch can
    /// complete; Statistics::peakResidentTileBytes shows by how much. True: such requests are refused and counted in
    /// Statistics::numDeniedRequests, and Statistics::budgetExhausted is set; a renderer that relaunches until every
    /// tile is resident has to stop on it.
    bool strictPhysicalLimit = false;

    /// Maximum number of demand textures that can be registered with the loader.
    uint32_t maxTextures = 256 * 1024;

    /// Maximum number of missing-resource requests collected and queued in one processing pass.
    uint32_t maxRequests = 8192;

    /// Enables LRU tracking and the eviction of resident image-tile pages to stay within maxPhysicalPages. Texture
    /// metadata is not evicted.
    bool enableEviction = true;

    /// Gives textures virtual pages for their mip levels on demand, starting from the mip tail, instead of for all
    /// levels at once. Saves virtual pages on textures seen only from afar; costs one extra pass the first time a
    /// finer level is sampled.
    bool enableCascades = false;

    /// Maximum number of tiles one pass can evict. A value of zero disables eviction.
    uint32_t maxEvictedPages = 8192;

    /// Number of CPU request-processing threads. Zero selects hardware concurrency.
    uint32_t maxThreads = 0;

    /// Backs all white and all black tiles with one shared physical page per texel value.
    bool coalesceWhiteBlackTiles = false;

    /// Loads a texture's metadata and mip tail at the first launchPrepare() after its creation, on the caller's
    /// thread and stream, which opens its image. The first launch that samples the texture then finds a sample in
    /// the mip tail resident and asks for the tiles of a finer one at once; otherwise it spends one pass on the
    /// metadata before it can ask for either. The mip tail takes one page of maxPhysicalPages and is evicted like
    /// a tile; one that the budget has no room for is loaded when a launch requests it.
    /// False: an image is opened only when a launch samples its texture.
    bool preloadTextures = false;
};

struct Statistics
{
    size_t       numTilesRead             = 0;
    size_t       numBytesRead             = 0;
    double       readTime                 = 0.0;
    size_t       numTextures              = 0;
    size_t       virtualTextureBytes      = 0;
    size_t       deviceMemoryUsed         = 0;
    size_t       bytesTransferredToDevice = 0;
    unsigned int numEvictions             = 0;
    /// Memory of the image tiles that are mapped now, and the most it has been.
    size_t residentTileBytes     = 0;
    size_t peakResidentTileBytes = 0;
    /// Tile requests a pass did not serve for lack of room, over all passes. With room made by eviction they are
    /// served by a later pass; see Options::strictPhysicalLimit for those that are not.
    size_t numDeniedRequests = 0;
    /// The last pass refused requests and had no tile to evict for them (Options::strictPhysicalLimit).
    bool budgetExhausted = false;
    /// Tiles and mip tails that the image source failed to read. They are resident and read as zero.
    size_t numFailedReads = 0;
    /// Tiles and mip tails that unloadTexture() and unloadAll() took away. They do not count in numEvictions.
    size_t numUnloadedPages = 0;
};

class DemandTextureLoader
{
  public:
    virtual ~DemandTextureLoader() = default;

    /// Registers an image and returns the id of its texture. The first id is 0, and each texture takes the next id.
    /// Each call returns a new id, also for the same image source. The call does not open the image.
    /// Throws std::invalid_argument for a wrong descriptor (see TextureDescriptor) and for no image source, and
    /// std::runtime_error when Options::maxTextures ids are in use. A call that throws one of them registers nothing
    /// and uses no id.
    virtual uint32_t createTexture( std::shared_ptr<ImageSource> imageSource, const TextureDescriptor& textureDesc ) = 0;

    /// Registers the textures of a UDIM grid and returns the id of the first one. The shaders sample the grid with
    /// that id. Each entry of imageSources takes one id, also a null entry, which is an empty cell. The entry of
    /// cell ( u, v ) and channel c is at ( v * udim + u ) * numChannels + c, and its id is the returned id plus
    /// that number.
    /// Throws std::invalid_argument for a wrong argument, and std::runtime_error when the ids do not fit in
    /// Options::maxTextures. A call that throws one of them registers nothing and uses no id.
    /// A wrong descriptor is a wrong argument (see TextureDescriptor), also the descriptor of an empty cell.
    virtual uint32_t createUdimTexture( const std::vector<std::shared_ptr<ImageSource>>& imageSources,
                                        const std::vector<TextureDescriptor>&            textureDescs,
                                        uint32_t                                         udim,
                                        uint32_t                                         vdim,
                                        uint32_t numChannels = 1 ) = 0;
    virtual void   launchPrepare( hipStream_t stream, DeviceContext& deviceContext )         = 0;
    virtual Ticket processRequests( hipStream_t stream, const DeviceContext& deviceContext ) = 0;

    /// Prepares the next launch and fills the block. Give the block to the shaders, and after the launch to
    /// processRequests(). The block holds device pointers: it is valid for the launch that follows, and for no other.
    /// The call does the work of launchPrepare( stream, deviceContext ), and stores that context in the block.
    /// Throws std::runtime_error for a HIP error. After abort() it leaves the block as it is.
    virtual void launchPrepare( hipStream_t stream, DeviceContextBlock& block ) = 0;

    /// Starts the request pass for the launch that used this block, and returns its ticket.
    /// Throws std::invalid_argument for a block that is empty, that has another layout version or that the other
    /// backend filled. The loader then reads no pointer of the block, and the pass has no request.
    /// After abort(): a ticket that is complete and has no task. The loader does not examine the block.
    virtual Ticket processRequests( hipStream_t stream, const DeviceContextBlock& block ) = 0;

    virtual Statistics getStatistics() const                                               = 0;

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
    virtual void unloadTexture( uint32_t textureId ) = 0;
    /// unloadTexture() for every texture that is registered now.
    virtual void unloadAll() = 0;

    /// Stops demand loading, for use after a GPU fault, when a HIP call may never return. abort() makes no HIP call
    /// and waits for no thread and for no lock that a thread holds during a HIP call. It drops the requests that
    /// wait for a worker, completes every ticket that is not complete, so that Ticket::wait() returns, and cancels
    /// the unloads that wait. A second call does nothing.
    ///
    /// Afterwards the loader starts no HIP call. launchPrepare() leaves its device context or its block as it is,
    /// processRequests() returns a ticket that is complete and has no task, unloadTexture() and unloadAll() do
    /// nothing, and Ticket::wait() records no event. Nothing becomes resident any more and nothing is freed.
    ///
    /// What abort() cannot stop: a thread that is inside a HIP call or inside a read of an image source. A worker
    /// ends that call and then leaves its request. A caller that is inside launchPrepare() or processRequests()
    /// ends that function. getStatistics(), createTexture() and createUdimTexture() make no HIP call, but they
    /// wait for such a caller.
    ///
    /// The destructor of an aborted loader makes no HIP call and waits for no thread either. It frees nothing: the
    /// memory and the mappings of the tiles, the reserved addresses, the device buffers and the pinned buffers, the
    /// kernel module, the worker threads and the host state with the image sources all stay, because a worker or
    /// the stream may still use them. A program that goes on after abort() has lost them for good.
    virtual void abort() = 0;
    virtual bool isAborted() const = 0;
};

std::unique_ptr<DemandTextureLoader> createDemandTextureLoader( const Options& options );

}  // namespace hip_demand::vmm
