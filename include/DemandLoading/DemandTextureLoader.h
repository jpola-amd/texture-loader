#pragma once

/// @file DemandTextureLoader.h
/// The host interface of the demand texture loader. One class serves both backends.
/// Include <hip/hip_runtime.h> before this header.

#include <DemandLoading/DeviceContextBlock.h>  // Backend, DeviceContextBlock, matches()
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

namespace hip_demand {

class ImageSource;  // ImageSource/ImageSource.h
class TicketImpl;   // In the source tree.
namespace internal {
struct LoaderAccess;  // In the source tree. For the implementations and the tests of the loader.
}

/// The loader gives this id to no texture. createTexture() never returns it.
inline constexpr uint32_t InvalidTextureId = UINT32_MAX;

/// The version of the structs and of the defaults of this header. The constructor of the loader
/// refuses a client that was compiled with another version.
inline constexpr uint32_t InterfaceVersion = 2;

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
/// A change of this struct, of a default, of TextureDescriptor or of Statistics needs a new
/// InterfaceVersion.
struct Options
{
    /// The backend of the loader. Backend::None is an error, and so is a value that names no
    /// backend: the constructor of the loader throws std::invalid_argument before it calls HIP.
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
    /// pixels that the ids of one image source share count one time. The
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
/// an address mode or a filter mode that HIP does not name. The call then registers nothing and
/// uses no id.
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
    /// 1 selects isotropic filtering. The default is 16, as in the OptiX Toolkit. The loader
    /// clamps another value: 0 gives 1, and a value above 16 gives 16.
    /// Hardware textures: the texture object and the sampler record have the value. The HIP SDK
    /// must have texture anisotropy (10.3.0a20261124 or newer): with an older runtime, a texture
    /// does not load (hipErrorNotSupported).
    unsigned int maxAnisotropy = 16;
};

inline bool operator==( const TextureDescriptor& a, const TextureDescriptor& b )
{
    return a.addressMode[0] == b.addressMode[0] && a.addressMode[1] == b.addressMode[1]
           && a.filterMode == b.filterMode && a.mipmapFilterMode == b.mipmapFilterMode
           && a.normalizedCoords == b.normalizedCoords && a.sRGB == b.sRGB && a.maxAnisotropy == b.maxAnisotropy;
}
inline bool operator!=( const TextureDescriptor& a, const TextureDescriptor& b ) { return !( a == b ); }

/// Counters of one loader, from getStatistics(). A field that a backend does not count is 0 or
/// false for that backend.
struct Statistics
{
    // Both backends.

    /// Textures that are registered. VMM: without the empty cells of a UDIM grid.
    size_t numTextures = 0;
    /// Different image sources of these textures. Two ids of one image source count one time.
    size_t numImageSources = 0;
    /// Images that did not open after createTexture(). Each such texture is empty.
    /// Hardware textures: 0, because createTexture() opens the image and throws.
    /// VMM: the textures whose image did not open. Such a texture is no failed request, and
    /// no launch requests it again.
    size_t numFailedOpens = 0;
    /// Reads that the image source failed. What failed is resident and reads as zero.
    /// VMM: tiles and mip tails. Hardware textures: images, 1 for each load of the pixels of an
    /// image whose read failed. The log of the loader has the failure one time for each texture.
    /// A read that fails for what the ids of one image source share counts 1, and the log has
    /// it for each of these ids.
    /// Hardware textures: a read of an image that was of HIP_AD_FORMAT_UNSIGNED_INT8 at its
    /// first createTexture() and that gives another format is a read that failed.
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

    /// Textures that are resident now. Two resident ids of one image source count 2.
    size_t numResidentTextures = 0;
    /// Bytes of the texels of the textures that are resident now. The pixels that the ids of
    /// one image source share count one time. A texture whose device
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

/// The state of one request pass. A copy shares the state.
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

/// Loads textures on demand for the shaders of a client. Options::backend selects hardware
/// textures or the VMM backend. The client code is the same for both.
///
/// For each launch:
///     loader.launchPrepare( stream, block );             // The loader fills the block.
///     if( !matches( block, backend ) ) ...               // The client compares it.
///     ... the launch: the shaders sample through the block ...
///     ticket = loader.processRequests( stream, block );  // The loader loads what was missing.
///     ticket.wait();                                     // Before the next launchPrepare().
///
/// Errors. A function throws std::invalid_argument for a wrong option or argument, and
/// std::runtime_error for a HIP error or a limit. An error on a thread of the loader cannot reach
/// the caller. It goes to the log of the loader one time for each texture, and into the
/// statistics. The loader has no error code and no "last error".
/// std::bad_alloc leaves each function as it is: the loader does not change it into another type.
///
/// An id that no texture has. unloadTexture() ignores it. On the device, a lookup with such an
/// id returns zero and says "resident", and records no request. Both samplers do this. The
/// OptiX Toolkit has no such rule: this is a deliberate difference.
///
/// The loader uses the HIP device that is current when it is created.
///
/// One stream. Give the same stream to each launchPrepare() and to each processRequests() of
/// one loader. The loader is not made for more than one stream: the work that it queues for
/// one pass must run before the work of the next pass.
///
/// The end of a loader. Do these steps before the destructor of a loader that is not aborted:
///  - Complete the ticket of each pass with Ticket::wait().
///  - Synchronize the stream of the loader. The loader queues copies and kernels of its own on
///    that stream. A complete ticket does not say that this work ran.
///  - Make sure that no other thread is inside a function of the loader.
/// The destructor does not make sure of these steps. Without them, work that is still queued
/// uses memory that the destructor frees.
/// The code of each image source must stay loaded until the loader is destroyed: the loader
/// keeps the image sources. The DLL of the loader must stay loaded until the loader and each
/// ticket are destroyed. After abort() the threads of the loader are not stopped. Then the DLL
/// and the code of the image sources must stay loaded until the process ends.
class DemandTextureLoader
{
  public:
    /// Creates the loader of options.backend.
    /// Throws std::invalid_argument for Backend::None, for maxTextures or maxRequests of 0, for a
    /// field of the selected backend outside its range, and for a client that was compiled with
    /// another InterfaceVersion. It throws each of them before its first HIP call. The loader
    /// does not examine the group of the other backend: Options::hardware or Options::vmm.
    /// Throws std::runtime_error for a HIP error, and for a device with no virtual memory
    /// management when the backend is Backend::Vmm. A constructor that throws leaves no HIP
    /// resource and no thread.
    explicit DemandTextureLoader( const Options& options )
        : DemandTextureLoader( options, InterfaceVersion, sizeof( Options ) )
    {
    }
    /// Frees each resource of the loader.
    /// It waits for the threads of the loader. It does not wait for a ticket, and it does not
    /// synchronize a stream: see "The end of a loader" above.
    /// After abort() it frees nothing. It then makes no HIP call and waits for no thread: see
    /// abort().
    ~DemandTextureLoader();
    DemandTextureLoader( const DemandTextureLoader& )            = delete;
    DemandTextureLoader& operator=( const DemandTextureLoader& ) = delete;

    /// Registers an image and returns the id of its texture. The first id is 0, and each new id
    /// is the last one plus 1. The pixels are not loaded until a launch requests them.
    /// The call can open the image, and it throws when that fails. A backend that opens the image
    /// later logs the failure one time and makes the texture empty: a lookup returns zero and
    /// says "resident".
    /// Each call returns a new id, also for the same image source. Another descriptor gives
    /// another texture. The ids of one image source share the image: the loader reads it and
    /// holds it on the device one time, and each id samples with its own descriptor. The same
    /// image source is the same ImageSource object. getHash() has no part: two objects are two
    /// image sources, also when their hashes are equal. A wrapper around a source is another
    /// image source.
    /// VMM: the loader reads, copies and maps each tile and the mip tail of an image source one
    /// time, and a tile that one id loaded is resident for the other. The loader opens the image one time.
    /// The call does not open the image: the loader opens it when a launch first samples one of
    /// its textures, or in launchPrepare() with VmmOptions::preloadTextures. An image does not
    /// open when open() of the source throws, when the source is not open after it, or when its
    /// info is not one that the loader serves. Each texture of the image is then empty until
    /// the loader is destroyed: no launch requests it again, and the loader does not open the
    /// image again, also not after unloadTexture(). See Statistics::numFailedOpens.
    /// Hardware textures: the first call with an image source opens the image. It throws
    /// std::runtime_error when the image does not open, and std::invalid_argument for metadata
    /// of the image that is not valid. A later call with the same image source makes no call of
    /// the source. Each id has a texture object of its own on the pixels of the image. When the
    /// pixels load, each id of the image that is registered then becomes resident. An id that
    /// is registered later is requested when a launch first samples it, and the loader then
    /// reads nothing. For an image that is not of HIP_AD_FORMAT_UNSIGNED_INT8 the loader
    /// converts the pixels from sRGB itself, so the ids of such an image with
    /// TextureDescriptor::sRGB and its ids without it have pixels of their own, also in
    /// unloadTexture() and in the budget, where the VMM backend lets them share.
    /// Throws std::invalid_argument for no image source and for a wrong descriptor. A wrong
    /// descriptor has an address mode or a filter mode that HIP does not name. A maxAnisotropy
    /// outside 1 to 16 is not wrong: the loader clamps it. A call that throws registers nothing
    /// and uses no id.
    /// Throws std::runtime_error when Options::maxTextures textures exist.
    /// The loader keeps the image source until the loader is destroyed.
    /// After abort() the call still registers the image and returns its id, with no HIP call.
    /// The texture does not become resident. The call takes a lock of the loader, as
    /// getStatistics() does.
    uint32_t createTexture( std::shared_ptr<ImageSource> image, const TextureDescriptor& desc );

    /// Prepares the next launch and fills the block. Give the block to the shaders, and after
    /// the launch to processRequests(). The block holds device pointers: it is valid for the
    /// launch that follows, and for no other.
    /// The block has the textures that are registered at this call. So prepare the launch after
    /// the last createTexture().
    /// VMM: the call does the unloads of unloadTexture() that wait, and it takes the tiles that
    /// the last pass evicted out of the device state. Hardware textures: the call queues the
    /// uploads of the device state that changed.
    /// Throws std::runtime_error for a HIP error. After abort() it leaves the block as it is.
    void launchPrepare( hipStream_t stream, DeviceContextBlock& block );

    /// Starts the request pass for the launch that used this block, and returns its ticket.
    /// Hardware textures: the pass does its work in the call, and the ticket is complete.
    /// VMM: the pass runs on the threads of the loader.
    /// Throws std::invalid_argument for a block that is empty, that has another layout version or
    /// that the other backend filled. The loader then reads no pointer of the block.
    /// Throws std::runtime_error for a HIP error or a limit on the thread of the caller. Hardware
    /// textures: the pass evicts on that thread, and it can load a texture on that thread, so an
    /// error of the eviction or of that load throws too.
    /// Two failures do not make the call throw:
    ///  - A read that the image source failed. What failed is resident and reads as zero.
    ///    See Statistics::numFailedReads.
    ///  - An error on a thread of the loader. It goes to the log of the loader one time for each
    ///    texture, and into Statistics::numFailedRequests. The request is not resident, and
    ///    the next launch requests it again.
    /// After abort(): a complete ticket with no request. The loader does not read the block.
    Ticket processRequests( hipStream_t stream, const DeviceContextBlock& block );

    /// Returns the counters. The call makes no HIP call.
    /// The call takes a lock of the loader. So it waits while another thread is inside a
    /// function of the loader that holds that lock during its HIP calls, also after abort().
    /// The fields are not one moment of the loader while a request pass is in work: the loader
    /// reads them one after the other.
    Statistics getStatistics() const;

    /// Frees the memory of one texture: the pixels (hardware textures), or the tiles and the mip
    /// tail (VMM). The memory is free at the latest after the next launchPrepare(). The texture
    /// stays registered and keeps its id. A launch that samples it requests it again.
    /// Hardware textures: the call frees the memory, with HIP calls. While another thread loads
    /// the image in a request pass, the free waits for the end of that load. A texture that reads as
    /// zero after a read that failed is freed too, and the next request reads its image again.
    /// VMM: the call makes no HIP call. The next launchPrepare() clears the residence on the
    /// device and frees the memory. While a ticket is not complete, the unload waits for a later
    /// launchPrepare(). The metadata of the texture stays loaded.
    /// With two ids of one image source, the memory that goes is that of both ids. The other
    /// id requests it again. The memory of each other image source stays.
    /// An id that no texture has is ignored, with no HIP call. The loader logs the first one.
    /// Complete the ticket of the last pass before the launchPrepare() that follows, and have no
    /// launch in work that samples the textures of this loader.
    void unloadTexture( uint32_t textureId );
    /// unloadTexture() for each texture that is registered now.
    void unloadAll();

    /// Stops the loader after a GPU fault, when a HIP call can never return. abort() makes no HIP
    /// call, waits for no thread and frees nothing. It completes each ticket, so that
    /// Ticket::wait() returns. A second call does nothing.
    /// After it, each function returns with no HIP call: launchPrepare() leaves the block as it
    /// is, processRequests() returns a complete ticket, and unloadTexture() and unloadAll() do
    /// nothing. Nothing becomes resident, and nothing is freed.
    /// The destructor of an aborted loader frees nothing: the memory of the loader is lost. A
    /// program that only wants the memory back destroys the loader and does not call abort().
    /// abort() cannot stop a thread that is inside a HIP call or inside a read of an image
    /// source.
    /// A thread that is inside a function of the loader when abort() comes ends that function.
    /// It can make each HIP call that its function has left. abort() does not wait for it.
    /// The block of such a launchPrepare() is not for a launch. The ticket of such a
    /// processRequests() is complete.
    /// A Ticket::wait( event ) that another thread has in work when abort() comes can still
    /// record its event: see Ticket::wait(). abort() does not wait for it either.
    void abort();
    /// True after abort().
    bool isAborted() const;

  private:
    /// The constructor inside the library. The inline constructor gives it the InterfaceVersion
    /// and the sizeof( Options ) of the header of the client. It throws std::invalid_argument
    /// for a value that is not its own.
    DemandTextureLoader( const Options& options, uint32_t interfaceVersion, size_t optionsBytes );

    class Impl;  // The hardware implementation or the VMM implementation, inside the library.
    std::unique_ptr<Impl> impl_;
    friend struct internal::LoaderAccess;
};

}  // namespace hip_demand
