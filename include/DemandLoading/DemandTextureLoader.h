#pragma once

/// @file DemandTextureLoader.h
/// @brief Demand texture loading API for HIP applications.
/// @note This header requires HIP types. Include <hip/hip_runtime.h> before this header.
///
/// Errors. The constructor, createTexture(), launchPrepare() and processRequests() throw
/// std::invalid_argument for a wrong option or argument, and std::runtime_error for a HIP error or
/// a limit. An error on a thread of the loader cannot reach the caller: it goes to the log of the
/// loader, one time for each texture. The loader has no error code and no "last error".
/// std::bad_alloc leaves each function as it is: the loader does not change it into another type.

#include "DemandLoading/DeviceContext.h"
#include "DemandLoading/Ticket.h"
#include <string>
#include <memory>
#include <vector>
#include <cstdint>

namespace hip_demand {

class ImageSource;  // Forward declaration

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

// Configuration options
struct LoaderOptions {
    size_t maxTextureMemory = 2ULL * 1024 * 1024 * 1024;  // 2 GB default
    size_t maxTextures = 4096;  // 1..UINT32_MAX; UINT32_MAX is never a texture ID
    size_t maxRequestsPerLaunch = 1024;  // 1..UINT32_MAX
    bool enableEviction = true;
    unsigned int maxThreads = 0;  // 0 = auto
    unsigned int minResidentFrames = 3;  // Thrashing prevention: don't evict textures younger than this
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

class DemandTextureLoader {
public:
    /// Creates the loader on the HIP device that is current.
    /// Throws std::invalid_argument for maxTextures or maxRequestsPerLaunch outside 1 to UINT32_MAX.
    /// Throws std::runtime_error for a HIP error. A constructor that throws leaves no HIP resource
    /// and no thread.
    explicit DemandTextureLoader(const LoaderOptions& options = LoaderOptions());
    ~DemandTextureLoader();

    // Disable copy
    DemandTextureLoader(const DemandTextureLoader&) = delete;
    DemandTextureLoader& operator=(const DemandTextureLoader&) = delete;

    // The three functions below register a texture and return its id. The first id is 0, and each
    // new id is the last one plus 1. The pixels are not loaded until a launch requests them.
    // Each of them throws std::invalid_argument for a wrong argument or a wrong descriptor, and
    // std::runtime_error when LoaderOptions::maxTextures textures exist. A call that throws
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

    /// Prepares the next launch: queues the uploads of the device context on the stream.
    /// Throws std::runtime_error for a HIP error. The next call then queues the uploads again.
    void launchPrepare(hipStream_t stream = 0);

    /// OptiX Toolkit-style launchPrepare: uploads pending state on the stream and returns the
    /// device context to pass to kernels. Returns true: a loader always has a device context.
    /// Throws as launchPrepare(stream) does. The context is then as it was before the call.
    bool launchPrepare(hipStream_t stream, DeviceContext& context) {
        launchPrepare(stream);
        context = getDeviceContext();
        return context.samplers != nullptr;
    }

    // Get device context to pass to kernel.
    // DeviceContext::maxTextures is the number of textures that are registered at this call, not
    // LoaderOptions::maxTextures. On the device, an id at or above that number is an id that no
    // texture has. Get the context again after a registration.
    DeviceContext getDeviceContext() const;

    /// Prepares the next launch and fills the block. Give the block to the shaders, and after
    /// the launch to processRequests(). The block holds device pointers: it is valid for the
    /// launch that follows, and for no other.
    /// The call does the work of launchPrepare(stream), and then stores the context of
    /// getDeviceContext() in the block.
    /// Throws std::runtime_error for a HIP error. The block is then as it was before the call.
    void launchPrepare(hipStream_t stream, DeviceContextBlock& block);

    /// Processes the texture requests of the launch that used this block.
    /// Returns the number of textures loaded, as processRequests(stream, deviceContext) does, and
    /// throws as that function does.
    /// Throws std::invalid_argument for a block that is empty, that has another layout version or
    /// that the other backend filled. The loader then reads no pointer of the block.
    /// After abort() the call returns 0, and the loader does not examine the block.
    size_t processRequests(hipStream_t stream, const DeviceContextBlock& block);

    /// Processes the texture requests of the launch that used this device context. The pass does
    /// its work in the call. Returns the number of textures that the pass loaded.
    /// Throws std::runtime_error for a HIP error on the thread of the caller. The pass evicts on
    /// that thread, and it loads one texture on that thread: a HIP error of the eviction or of
    /// that load throws too. The texture of that load is then not resident, and the next launch
    /// requests it again.
    /// Two failures do not make the call throw:
    ///  - A read that the image source failed. The texture is not resident, and the loader logs
    ///    the failure one time for the texture.
    ///  - An error on a thread of the loader. The pass loads two or more textures on these
    ///    threads. The error goes to the log of the loader one time for each texture. The texture
    ///    is not resident, and the next launch requests it again.
    size_t processRequests(hipStream_t stream, const DeviceContext& deviceContext);

    /// Processes the texture requests on a background thread, and returns a Ticket for the wait.
    /// Throws std::runtime_error for a HIP error on the thread of the caller. An error on the
    /// background thread goes to the log of the loader.
    Ticket processRequestsAsync(hipStream_t stream, const DeviceContext& deviceContext);

    // Statistics
    size_t getResidentTextureCount() const;
    size_t getTotalTextureMemory() const;
    size_t getRequestCount() const;
    bool hadRequestOverflow() const;

    // Eviction control
    void enableEviction(bool enable);
    void setMaxTextureMemory(size_t bytes);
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
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hip_demand
