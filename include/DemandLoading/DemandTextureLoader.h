#pragma once

/// @file DemandTextureLoader.h
/// @brief Demand texture loading API for HIP applications.
/// @note This header requires HIP types. Include <hip/hip_runtime.h> before this header.
///
/// Errors. The constructor, createTexture(), launchPrepare() and processRequests() throw
/// std::invalid_argument for a wrong option or argument, and std::runtime_error for a HIP error or
/// a limit. An error on a thread of the loader cannot reach the caller: it goes to the log of the
/// loader, one time for each texture, and into Statistics::numFailedRequests. The loader has no
/// error code and no "last error".
/// std::bad_alloc leaves each function as it is: the loader does not change it into another type.

#include "DemandLoading/DeviceContext.h"
#include <string>
#include <memory>
#include <utility>
#include <vector>
#include <cstddef>
#include <cstdint>

namespace hip_demand {

class ImageSource;  // Forward declaration
class TicketImpl;   // In the source tree.
namespace internal {
struct LoaderAccess;  // In the source tree. For the implementations and the tests of the loader.
}

// Forward declarations
class TextureRegistry;
class RequestBuffer;
class ImageReader;

// Eviction priority for textures
enum class EvictionPriority {
    Normal = 0,    // Default - standard LRU eviction
    Low = 1,       // Evict first (temporary/preview textures)
    High = 2,      // Evict last (important textures)
    KeepResident = 3  // Never evict (UI, hero textures)
};

/// Options of the hardware backend. The VMM backend ignores them.
struct HardwareOptions
{
    /// The loader does not evict a texture that became resident less than this number of
    /// launches before. This prevents that a texture is loaded and evicted in turn.
    uint32_t minResidentFrames = 3;
};

/// Options of the VMM backend. The hardware backend ignores them: it does not examine them, and
/// a value that the VMM backend refuses is no error for it.
struct VmmOptions
{
    /// Number of 64 KiB pages of virtual addresses that the loader reserves when it is created, for the image tiles
    /// and the mip tails of all textures. The default reserves 256 GiB. Reserved addresses take no device memory,
    /// but every page has two bits on the device, and four more with enableEviction, and the request pass after
    /// every launch reads the bits of all pages.
    /// A texture takes the addresses of every mip level when its metadata is loaded (with enableCascades: level by
    /// level, as the levels are sampled), and it keeps them until the loader is destroyed, also when it is unloaded.
    /// A texture that the addresses left have no room for is not loaded.
    /// The value is 1 to 16 * 1024 * 1024 pages, 1 TiB. The creation of the loader refuses another value with
    /// std::invalid_argument before it calls HIP: a size that the HIP runtime cannot reserve crashes the process
    /// inside hipMemAddressReserve() and returns no error, and that size depends on the runtime. Measured on
    /// Windows with gfx1201, one process per size: amdhip64_7.dll 10.0.3688 (HIP 7.18, of the ROCm SDK) reserves up
    /// to 4095 GiB and crashes from 4 TiB on. amdhip64_7.dll 10.0.3683 (in the system folder, of the display
    /// driver) reserves up to 255 GiB and crashes from 256 GiB on, so the default needs the runtime of the SDK.
    uint32_t maxVirtualPages = 4 * 1024 * 1024;

    /// What happens when the tiles that the last launch read do not fit in Options::maxTextureBytes by themselves,
    /// so that nothing can be evicted for a request. False: the loader maps beyond the budget, so that the launch
    /// can complete; Statistics::peakResidentTileBytes shows by how much. True: such requests are refused and
    /// counted in Statistics::numDeniedRequests, and Statistics::budgetExhausted is set; a renderer that relaunches
    /// until every tile is resident has to stop on it.
    bool strictPhysicalLimit = false;

    /// Maximum number of tiles one pass can evict. A value of zero disables eviction.
    uint32_t maxEvictedPages = 8192;

    /// Gives textures virtual pages for their mip levels on demand, starting from the mip tail, instead of for all
    /// levels at once. Saves virtual pages on textures seen only from afar; costs one extra pass the first time a
    /// finer level is sampled.
    bool enableCascades = false;

    /// Backs all white and all black tiles with one shared physical page per texel value.
    bool coalesceWhiteBlackTiles = false;

    /// Loads a texture's metadata and mip tail at the first launchPrepare() after its creation, on the caller's
    /// thread and stream, which opens its image. The first launch that samples the texture then finds a sample in
    /// the mip tail resident and asks for the tiles of a finer one at once; otherwise it spends one pass on the
    /// metadata before it can ask for either. The mip tail takes one page of Options::maxTextureBytes and is
    /// evicted like a tile; one that the budget has no room for is loaded when a launch requests it.
    /// False: an image is opened only when a launch samples its texture.
    bool preloadTextures = false;
};

/// The options of a loader, for both backends. The first six fields are common. Each of the
/// groups `hardware` and `vmm` has the fields that only one backend has: the other backend
/// ignores that group.
struct Options
{
    /// The backend of the loader. A loader refuses options with the tag of another backend and
    /// with Backend::None: its creation throws std::invalid_argument before it calls HIP.
    /// DemandTextureLoader of this header takes Backend::HardwareTextures.
    /// vmm::createDemandTextureLoader() of VmmDemandTextureLoader.h takes Backend::Vmm.
    Backend backend = Backend::HardwareTextures;

    /// The most textures that the loader can register. 1 or more.
    /// Hardware textures: up to UINT32_MAX. VMM: up to 1,048,576, and each cell of a UDIM grid
    /// counts.
    /// The loader allocates device memory and pinned memory for this number of texture records
    /// when it is created.
    uint32_t maxTextures = 4096;

    /// The most requests that one request pass takes from one launch. 1 or more.
    /// Hardware textures: a request is one texture. VMM: a request is one resource, which is a
    /// tile, a mip tail, the metadata of a texture or a cascade.
    /// The requests of a launch that have no room are lost. A later launch records them again.
    uint32_t maxRequests = 8192;

    /// The memory budget of the textures, in bytes. 0: no limit.
    /// The number has another meaning in each backend.
    /// Hardware textures: bytes of whole textures, counted as the bytes of their texels. The
    /// loader evicts whole textures to stay in the budget, when enableEviction is set. With
    /// enableEviction false the budget does nothing.
    /// VMM: bytes of tiles. The loader rounds the value down to pages of 64 KiB. A value from 1 to
    /// 65,535 is an error: the creation throws std::invalid_argument. Each other value above 0 is
    /// a limit, also a very large one. When the tiles that a pass asks for do not fit, the loader
    /// evicts tiles that the last launch did not read, least recently used first, and the next
    /// pass serves the requests that they make room for. Nothing is evicted while the budget has
    /// room. The tiles of one launch can go beyond the budget: see
    /// VmmOptions::strictPhysicalLimit. With a budget each tile has a memory mapping of its own.
    /// With no limit the loader maps the tiles of a pass in runs, which is faster.
    size_t maxTextureBytes = 0;

    /// The loader evicts to stay in maxTextureBytes: whole textures (hardware textures), or tiles
    /// that the last launch did not read (VMM).
    /// VMM: the flag also turns on the tracking of the least recently used tiles on the device.
    /// The metadata of a texture is not evicted. With the flag false the loader evicts nothing: it
    /// maps the tiles that do not fit beyond the budget, or refuses them with
    /// VmmOptions::strictPhysicalLimit.
    bool enableEviction = true;

    /// The number of threads that load textures. 0: the backend selects the number.
    /// Hardware textures: half of the hardware threads, and one at the least. VMM: the number of
    /// the hardware threads.
    uint32_t maxThreads = 0;

    HardwareOptions hardware;
    VmmOptions      vmm;
};

/// How the shaders sample one texture. Each backend obeys each field.
/// The struct has no field for the mip levels. A texture has the mip levels of its image: no
/// loader builds a level. For an image with one level and a full chain, give the image in a
/// MipMapImageSource (createMipMapImageSource() of ImageSource/MipMapImageSource.h).
/// Each function that takes a descriptor examines it first. It throws std::invalid_argument for
/// an address mode or a filter mode that HIP does not name, and for a maxAnisotropy outside 1 to
/// 16. The call then registers nothing and uses no id.
struct TextureDescriptor
{
    hipTextureAddressMode addressMode[2]   = { hipAddressModeWrap, hipAddressModeWrap };
    hipTextureFilterMode  filterMode       = hipFilterModeLinear;
    hipTextureFilterMode  mipmapFilterMode = hipFilterModeLinear;
    bool                  normalizedCoords = true;
    /// The image is sRGB encoded. The sampler gives linear values.
    /// VMM: only for images of HIP_AD_FORMAT_UNSIGNED_INT8.
    bool sRGB = false;
    /// The most samples along the long axis of the footprint of a pixel, 1 to 16.
    /// 1 selects isotropic filtering. Hardware textures: the loader stores the value in the
    /// sampler record.
    /// createTexture() refuses another value. It does not clamp it.
    unsigned int maxAnisotropy = 1;
};

inline bool operator==( const TextureDescriptor& a, const TextureDescriptor& b )
{
    return a.addressMode[0] == b.addressMode[0] && a.addressMode[1] == b.addressMode[1]
           && a.filterMode == b.filterMode && a.mipmapFilterMode == b.mipmapFilterMode
           && a.normalizedCoords == b.normalizedCoords && a.sRGB == b.sRGB && a.maxAnisotropy == b.maxAnisotropy;
}
inline bool operator!=( const TextureDescriptor& a, const TextureDescriptor& b ) { return !( a == b ); }

/// The loader gives this id to no texture. createTexture() never returns it.
inline constexpr uint32_t InvalidTextureId = UINT32_MAX;

/// The counters of one loader, from getStatistics(). Each loader returns this struct. A field
/// that a backend does not count is 0 or false for that backend.
struct Statistics
{
    // Both backends.

    /// Textures that are registered. VMM: without the empty cells of a UDIM grid.
    size_t numTextures = 0;
    /// Different image sources of these textures. Two ids of one image source count one time.
    /// Hardware textures: each id has an image of its own, so the number is numTextures.
    size_t numImageSources = 0;
    /// Images that did not open after createTexture(). No backend counts them yet: 0.
    /// Hardware textures: createTexture() opens the image of an image source, and it throws
    /// when the image does not open.
    /// VMM: an image that does not open is a failed request. See numFailedRequests.
    size_t numFailedOpens = 0;
    /// Reads that the image source failed.
    /// VMM: tiles and mip tails. What failed is resident and reads as zero.
    /// Hardware textures: 0. The loader does not count a failed read. The texture is not
    /// resident, and the log of the loader has the failure one time for the texture.
    size_t numFailedReads = 0;
    /// Requests that a thread of the loader left with another error: a HIP error or a limit.
    /// Such a request is not resident. The next launch requests it again, and it counts again.
    /// A count that grows with each launch says that the cause stays.
    /// Hardware textures: 1 for each texture whose load failed on a thread of the loader.
    /// VMM: 1 for each request that failed on a worker. Two more failures count:
    ///  - A pass that failed before a worker got its requests: each request of the pass.
    ///  - A pass whose last update of the device failed: each resource that the pass loaded.
    ///    Such a resource is not lost. It is loaded, and the device does not know it yet. It
    ///    becomes resident with the next launchPrepare() or processRequests(), and a launch
    ///    after that does not request it again.
    /// A failure on the thread of the caller does not count: the call throws it.
    size_t numFailedRequests = 0;

    // Hardware textures. The VMM backend gives 0 and false.

    /// Textures that are resident now.
    size_t numResidentTextures = 0;
    /// Bytes of the texels of the textures that are resident now. A texture whose device
    /// memory a HIP error did not let the loader free counts until a later call frees it.
    /// Options::maxTextureBytes limits this number.
    size_t residentTextureBytes = 0;
    /// Requests of the last launch, as the device counted them: the number that the last
    /// processRequests() read. Can be more than Options::maxRequests.
    size_t numRequests = 0;
    /// The last launch had more requests than Options::maxRequests.
    bool requestOverflow = false;

    // VMM. The hardware backend gives 0 and false.

    /// Tiles and bytes that the image sources read, and the time of these reads in seconds.
    size_t numTilesRead = 0;
    size_t numBytesRead = 0;
    double readTime     = 0.0;
    /// Bytes of each mip level of each image source.
    size_t virtualTextureBytes = 0;
    /// Device memory of the loader: the pages of the tiles and the buffers of the loader.
    size_t deviceMemoryUsed = 0;
    /// Bytes of the tiles and the mip tails that the loader copied to the device.
    size_t bytesTransferredToDevice = 0;
    /// Tiles that the loader evicted.
    unsigned int numEvictions = 0;
    /// Memory of the tiles that are mapped now, and the largest value so far.
    /// Options::maxTextureBytes limits this number.
    size_t residentTileBytes     = 0;
    size_t peakResidentTileBytes = 0;
    /// Requests for a tile that a pass did not serve because the budget had no room, over all
    /// passes. A later pass serves them when an eviction made room. See
    /// VmmOptions::strictPhysicalLimit for those that no pass serves.
    size_t numDeniedRequests = 0;
    /// The last pass refused requests and had no tile to evict (VmmOptions::strictPhysicalLimit).
    bool budgetExhausted = false;
    /// Tiles and mip tails that unloadTexture() and unloadAll() took. Not a part of numEvictions.
    size_t numUnloadedPages = 0;
};

/// The state of one request pass. A copy shares the state. Each loader returns this type from
/// processRequests().
/// A ticket with no pass has both counts at 0, and wait() returns at once.
/// A complete ticket says that the pass is at its end. It does not say that a texture is
/// resident: a request can fail, or wait for a later pass. Each ticket completes, also when its
/// pass fails and after abort() of its loader.
/// A ticket can live longer than its loader. Its counts stay valid. The DLL of the loader must
/// stay loaded until the last copy of each ticket is destroyed: a ticket owns memory that the
/// DLL made.
class Ticket
{
  public:
    Ticket() = default;

    /// The number of requests of the pass. 0: the launch asked for nothing.
    /// -1 while the pass does not know the number yet (VMM).
    /// A pass that fails before a thread of the loader gets its requests keeps their number here.
    int numTasksTotal() const;
    /// The number of requests that are not done. 0: the ticket is complete.
    /// -1 while numTasksTotal() is -1.
    int numTasksRemaining() const;
    /// Waits until the pass is complete. With an event, it then records the event on the stream
    /// of the pass. That stream must be valid then, also after the loader is destroyed.
    /// After abort() of the loader it records nothing and makes no HIP call. That holds for
    /// each ticket of the loader and for each copy, also for a ticket that was complete before
    /// abort(). A ticket with no pass records nothing.
    /// One exception: a wait( event ) that another thread has in work when abort() comes can
    /// still record its event. That is one HIP call. abort() does not wait for it.
    void wait( hipEvent_t* event = nullptr );

  private:
    std::shared_ptr<TicketImpl> impl_;
    friend class TicketImpl;
    explicit Ticket( std::shared_ptr<TicketImpl> impl )
        : impl_( std::move( impl ) )
    {
    }
};

class DemandTextureLoader {
public:
    /// Creates the loader on the HIP device that is current.
    /// Throws std::invalid_argument for an Options::backend that is not Backend::HardwareTextures,
    /// and for a maxTextures or a maxRequests of 0. It throws them before its first HIP call.
    /// The loader does not examine Options::vmm.
    /// Options::maxTextureBytes is the budget at the start: 0 is no limit. See
    /// setMaxTextureMemory().
    /// Throws std::runtime_error for a HIP error. A constructor that throws leaves no HIP resource
    /// and no thread.
    explicit DemandTextureLoader(const Options& options = Options());
    ~DemandTextureLoader();

    // Disable copy
    DemandTextureLoader(const DemandTextureLoader&) = delete;
    DemandTextureLoader& operator=(const DemandTextureLoader&) = delete;

    // The three functions below register a texture and return its id. The first id is 0, and each
    // new id is the last one plus 1. The pixels are not loaded until a launch requests them.
    // Each of them throws std::invalid_argument for a wrong argument or a wrong descriptor, and
    // std::runtime_error when Options::maxTextures textures exist. A call that throws
    // registers nothing and uses no id.
    // Each texture starts with EvictionPriority::Normal: see updateEvictionPriority().

    /// Registers the image of a file. The call does not open the file: a file that cannot be
    /// read fails later, when a launch requests the texture.
    /// The texture has one mip level. In a build with OpenImageIO it has the mip levels of the file.
    /// Throws std::invalid_argument for a file name that is empty or has a NUL character.
    uint32_t createTexture(const std::string& filename,
                           const TextureDescriptor& desc = TextureDescriptor());

    /// Registers an image source. The call opens the image, and it throws std::runtime_error
    /// when the image does not open or when getHash() of the source throws.
    /// Throws std::invalid_argument for no image source and for metadata that is not valid.
    /// The same source object, or a source with the same nonzero getHash(), gets the id of the
    /// first call.
    /// The texture has the mip levels of the image source, and the loader builds no other level.
    /// A source with one level gives a texture with one level. A source with a part of the chain
    /// gives a texture with that part. A source that names more levels than the full chain of its
    /// size gives the full chain.
    /// The ImageSource is retained for the lifetime of the texture.
    uint32_t createTexture(std::shared_ptr<ImageSource> imageSource,
                           const TextureDescriptor& desc = TextureDescriptor());

    /// Registers pixels in memory: 8 bits for each channel, 1 to 4 channels. The loader copies them.
    /// The texture has one mip level.
    /// Throws std::invalid_argument for no data and for a width, a height or a channel count
    /// that is not valid.
    uint32_t createTextureFromMemory(const void* data,
                                     int width, int height, int channels,
                                     const TextureDescriptor& desc = TextureDescriptor());

    /// Prepares the next launch and fills the block. Give the block to the shaders, and after
    /// the launch to processRequests(). The block holds device pointers: it is valid for the
    /// launch that follows, and for no other.
    /// The call queues the uploads of the device state on the stream.
    /// The context in the block is a hip_demand::DeviceContext: see deviceContext() of
    /// DeviceContext.h. Its maxTextures is the number of textures that are registered at this
    /// call, not Options::maxTextures. On the device, an id at or above that number is an id that
    /// no texture has. So a block of before a registration does not have the new id: prepare the
    /// launch after the last registration.
    /// Throws std::runtime_error for a HIP error. The block is then as it was before the call,
    /// and the next call queues the uploads again.
    void launchPrepare(hipStream_t stream, DeviceContextBlock& block);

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
    Ticket processRequests(hipStream_t stream, const DeviceContextBlock& block);

    /// Returns the counters of the loader. The call makes no HIP call.
    /// The call takes the lock of the loader. So it waits while another thread is inside a
    /// function of the loader that holds the lock during its HIP calls: launchPrepare(), an
    /// eviction of processRequests(), unloadTexture() and unloadAll().
    /// This loader fills the fields of both backends and the fields of the hardware backend. It
    /// gives 0 and false for the fields of the VMM backend, and 0 for numFailedOpens and
    /// numFailedReads.
    /// The fields are not one moment of the loader when another thread has a request pass in
    /// work: the loader reads them one after the other.
    Statistics getStatistics() const;

    // Eviction control
    void enableEviction(bool enable);
    /// Changes the budget of Options::maxTextureBytes after the creation. 0 is no limit.
    void setMaxTextureMemory(size_t bytes);
    /// The budget now, in bytes. 0 is no limit.
    size_t getMaxTextureMemory() const;
    
    /// Update the eviction priority for a texture dynamically.
    /// Use this to adjust priorities based on camera distance, LOD importance, etc.
    /// The descriptor has no field for the priority: this function is the one way to set it.
    /// An id that no texture has is ignored. The loader logs the first one.
    void updateEvictionPriority(uint32_t textureId, EvictionPriority priority);

    /// Frees the device memory of one texture, in the call. The texture stays registered and
    /// keeps its id. A launch that samples it requests it again.
    /// An id that no texture has is ignored, with no HIP call. The loader logs the first one.
    void unloadTexture(uint32_t textureId);
    /// unloadTexture() for each texture that is registered now.
    void unloadAll();

    /// OptiX Toolkit-style name for unloadTexture(). Unlike the OptiX Toolkit, which defers the
    /// unload to the next launchPrepare(), the texture is unloaded immediately.
    void unloadTextureTiles(unsigned int textureId) { unloadTexture(textureId); }

    /// Abort all pending operations and halt the loader gracefully.
    /// After calling abort(), no new requests will be processed.
    /// Safe to call from any thread. Blocks until all in-flight operations complete.
    void abort();

    /// Check if the loader has been aborted.
    bool isAborted() const;

private:
    class Impl;  // The implementation of the backend, inside the library.
    std::unique_ptr<Impl> impl_;
    friend struct internal::LoaderAccess;
};

} // namespace hip_demand
