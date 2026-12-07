// SPDX-License-Identifier: MIT
// Internal header for texture metadata storage

#pragma once

#include <hip/hip_runtime.h>
#include <DemandLoading/DemandTextureLoader.h>
#include <DemandLoading/DeviceContext.h>  // TextureObject
#include <ImageSource/ImageSource.h>

#include <atomic>
#include <memory>
#include <string>
#include <vector>

 // Verify binary compatibility between TextureObject and hipTextureObject_t
static_assert(sizeof(hip_demand::TextureObject) == sizeof(hipTextureObject_t),
              "TextureObject must be binary-compatible with hipTextureObject_t");

namespace hip_demand {

/// The eviction priority of a texture of the hardware backend. Not a name of the public header:
/// see hardware::DemandTextureLoaderImpl::updateEvictionPriority().
enum class EvictionPriority {
    Normal = 0,    // Default - standard LRU eviction
    Low = 1,       // Evict first (temporary/preview textures)
    High = 2,      // Evict last (important textures)
    KeepResident = 3  // Never evict (UI, hero textures)
};

namespace internal {

/// The pixel memory of one image on the host: what the pixels come from, the HIP array that holds
/// them on the device, and the load state. The loader owns each record in one list, at an address
/// that does not change, until the loader is destroyed.
/// No id owns the pixel memory. Each texture of `ids` has a texture object of its own on the array.
/// The lock of the loader guards each field that has no other note.
struct ImageRecord {
    // What the pixels come from: an image source, a file name, or pixels in memory. Set at the
    // registration, then constant. A file name can get its image source in a load.
    std::string filename;
    std::shared_ptr<ImageSource> imageSource;
    std::unique_ptr<uint8_t[]> cachedData;
    // The image is an image source whose first open gave 8 unsigned bits for each channel. The
    // ids of both sRGB values are then in `ids`: the texture object of each id has the sRGB flag
    // of its descriptor, and the pixel memory is 8-bit, or the texel of zero. Constant.
    bool byteImage = false;
    // Only for a record that is not byteImage: the sRGB value of each id of this record. The
    // load converts pixels that are not 8-bit from sRGB on the host when it is set. Constant.
    bool hostSrgb = false;

    // The size of the image, for the memory estimate of a request pass.
    int width = 0;
    int height = 0;
    int channels = 0;
    unsigned int uploadBytesPerPixel = 4;

    // The pixel memory. The thread that holds the claim `loading` writes the two handles with no
    // lock. Each other thread reads them under the lock of the loader, and only while the claim
    // is free.
    hipArray_t array = nullptr;
    hipMipmappedArray_t mipmapArray = nullptr;
    bool hasMipmaps = false;
    int numMipLevels = 0;
    // The size of the pixel memory in texels, which is the size of each texture object on it: that
    // of the image, or 1 x 1 for the texel of zero of a read that failed.
    unsigned int objectWidth = 0;
    unsigned int objectHeight = 0;
    // The pixel memory has float texels, and not 8-bit texels.
    bool floatPixels = false;
    // The pixel memory is there, and its bytes are in the total of the loader.
    bool loaded = false;
    size_t memoryUsage = 0;
    uint32_t lastUsedFrame = 0;
    uint32_t loadedFrame = 0;  // Frame when the pixels were loaded (for thrashing prevention)
    // Why the read of the load that made the pixel memory of now failed. Empty for texels of the
    // image. Not empty: the pixel memory is the texel of zero.
    std::string readFailure;

    // The claim: one thread works on this image. Atomic, for the double-checked claim of a load.
    std::atomic<bool> loading{false};
    // An unload came while the claim was set. The thread that holds the claim does it at the end
    // of its work.
    bool unloadPending = false;

    hipError_t primaryHipError = hipSuccess;
    hipError_t cleanupHipError = hipSuccess;

    // The ids of the image, in the order of their registration.
    std::vector<uint32_t> ids;
};

/// Per-texture metadata stored on the host: what one id has of its own. The pixels are those of
/// its image record.
struct TextureMetadata {
    // The image of the texture. Set at the registration, then constant.
    ImageRecord* image = nullptr;
    TextureDescriptor desc{};
    // The descriptor has no field for the priority. updateEvictionPriority() sets it.
    EvictionPriority evictionPriority = EvictionPriority::Normal;

    // The texture object of this id on the pixel memory of its image.
    hipTextureObject_t texObj = 0;

    // The id has its texture object and its resident bit. Atomic: a request pass reads it before
    // it takes the claim of the image.
    std::atomic<bool> resident{false};

    // The HIP error of a texture object of this id that HIP did not destroy.
    hipError_t cleanupHipError = hipSuccess;
    // The loader logged a load of this texture that failed. It logs one failure for each texture.
    bool loadFailureReported = false;
    // The loader logged a read of the image of this texture that failed: the line "reads as zero".
    // It logs one such line for each texture, and it never sets the flag back.
    bool readFailureReported = false;

    TextureMetadata() = default;

    // The loader makes each record one time, when it gives its list of records its full size. The
    // move is for that only: an atomic member has no move of its own.
    TextureMetadata(TextureMetadata&& other) noexcept
        : image(other.image)
        , desc(other.desc)
        , evictionPriority(other.evictionPriority)
        , texObj(other.texObj)
        , resident(other.resident.load(std::memory_order_relaxed))
        , cleanupHipError(other.cleanupHipError)
        , loadFailureReported(other.loadFailureReported)
        , readFailureReported(other.readFailureReported)
    {}

    TextureMetadata(const TextureMetadata&) = delete;
    TextureMetadata& operator=(const TextureMetadata&) = delete;
    TextureMetadata& operator=(TextureMetadata&&) = delete;
};
/// Request statistics copied back from device
struct RequestStats {
    uint32_t count;
    uint32_t overflow;
};

} // namespace internal
} // namespace hip_demand
