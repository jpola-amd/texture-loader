#pragma once

#include <DemandLoading/VmmDeviceContext.h>
// TextureDescriptor and Options. This include is here until the one loader class has each type. It stays after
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

// The ticket of a request pass is hip_demand::Ticket of DemandTextureLoader.h, for this loader and for the hardware
// loader. Both counts of the ticket are -1 from processRequests() until the stream reaches the pass. The ticket
// completes also when the pass fails, and after abort().

// The options of this loader are hip_demand::Options of DemandTextureLoader.h, for this loader and for the hardware
// loader. This loader takes options with Options::backend = Backend::Vmm. The default tag is the hardware backend, so
// a client sets the tag.
//  - The common fields: maxTextures (1 to 1,048,576), maxRequests, maxTextureBytes, enableEviction, maxThreads.
//  - The memory budget, Options::maxTextureBytes, is in bytes. The loader divides it by the page size of 64 KiB and
//    rounds down. 0 is no limit. 1 to 65,535 is an error. Each other value is a limit.
//  - The fields of this backend only are in Options::vmm (VmmOptions).
//  - The loader does not examine Options::hardware.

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
    /// served by a later pass; see VmmOptions::strictPhysicalLimit for those that are not.
    size_t numDeniedRequests = 0;
    /// The last pass refused requests and had no tile to evict for them (VmmOptions::strictPhysicalLimit).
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

    /// Prepares the next launch and fills the block. Give the block to the shaders, and after the launch to
    /// processRequests(). The block holds device pointers: it is valid for the launch that follows, and for no other.
    /// The call does the unloads that wait, loads the metadata and the mip tail of each new texture when
    /// VmmOptions::preloadTextures is set, and clears the reference bits for the launch. The context in the block is a
    /// hip_demand::vmm::DeviceContext: see deviceContext() of VmmDeviceContext.h. It has one record for each texture
    /// that is registered at this call.
    /// Throws std::runtime_error for a HIP error. After abort() it leaves the block as it is.
    virtual void launchPrepare( hipStream_t stream, DeviceContextBlock& block ) = 0;

    /// Starts the request pass for the launch that used this block, and returns its ticket.
    /// Throws std::invalid_argument for a block that is empty, that has another layout version or that the other
    /// backend filled. The loader then reads no pointer of the block, and the pass has no request.
    /// Throws std::runtime_error for a HIP error on the thread of the caller. The pass then has no request.
    /// An error on a thread of the loader does not make the call throw, and the ticket completes. A request that
    /// fails there, and is not a failed read, is not resident: the next launch requests it again. The loader logs
    /// it one time for its resource. A read that the image source failed is resident and reads as zero.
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
    /// Afterwards the loader starts no HIP call. launchPrepare() leaves its block as it is,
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

/// Creates the loader on the HIP device that is current.
/// Throws std::invalid_argument for a wrong option. Before its first HIP call it refuses, in this order: an
/// Options::backend that is not Backend::Vmm, an Options::maxTextureBytes from 1 to 65,535, and a
/// VmmOptions::maxVirtualPages outside 1 to 16,777,216. It also refuses a maxTextures outside 1 to 1,048,576 and a
/// maxRequests of 0. The loader does not examine Options::hardware.
/// Throws std::runtime_error for a HIP error, and for a device with no virtual memory management.
std::unique_ptr<DemandTextureLoader> createDemandTextureLoader( const Options& options );

}  // namespace hip_demand::vmm
