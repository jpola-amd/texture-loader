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

/// Per-texture metadata stored on the host.
/// Contains GPU resources, loading state, and texture properties.
struct TextureMetadata {
    std::string filename;
    std::shared_ptr<ImageSource> imageSource;  // Optional: user-provided image source
    TextureDescriptor desc{};
    // The descriptor has no field for the priority. updateEvictionPriority() sets it.
    EvictionPriority evictionPriority = EvictionPriority::Normal;
    
    // GPU resources
    hipTextureObject_t texObj = 0;
    hipArray_t array = nullptr;
    hipMipmappedArray_t mipmapArray = nullptr;
    
    // Texture properties
    int width = 0;
    int height = 0;
    int channels = 0;
    unsigned int uploadBytesPerPixel = 4;
    bool hasMipmaps = false;
    int numMipLevels = 0;
    size_t memoryUsage = 0;
    uint32_t lastUsedFrame = 0;
    uint32_t loadedFrame = 0;  // Frame when texture was loaded (for thrashing prevention)
    
    // Loading state - atomic for thread-safe double-checked locking
    std::atomic<bool> resident{false};
    std::atomic<bool> loading{false};
    
    hipError_t primaryHipError = hipSuccess;
    hipError_t cleanupHipError = hipSuccess;
    // The loader logged a load of this texture that failed. It logs one failure for each texture.
    bool loadFailureReported = false;
    // The loader logged a read of the image of this texture that failed: the line "reads as zero".
    // It logs one such line for each texture, and it never sets the flag back.
    bool readFailureReported = false;
    
    // Cached data for memory-based textures
    std::unique_ptr<uint8_t[]> cachedData;
    
    // Default constructor
    TextureMetadata() = default;
    
    // Move constructor - handles atomic members properly
    TextureMetadata(TextureMetadata&& other) noexcept
        : filename(std::move(other.filename))
        , imageSource(std::move(other.imageSource))
        , desc(other.desc)
        , evictionPriority(other.evictionPriority)
        , texObj(other.texObj)
        , array(other.array)
        , mipmapArray(other.mipmapArray)
        , width(other.width)
        , height(other.height)
        , channels(other.channels)
        , uploadBytesPerPixel(other.uploadBytesPerPixel)
        , hasMipmaps(other.hasMipmaps)
        , numMipLevels(other.numMipLevels)
        , memoryUsage(other.memoryUsage)
        , lastUsedFrame(other.lastUsedFrame)
        , loadedFrame(other.loadedFrame)
        , resident(other.resident.load(std::memory_order_relaxed))
        , loading(other.loading.load(std::memory_order_relaxed))
        , primaryHipError(other.primaryHipError)
        , cleanupHipError(other.cleanupHipError)
        , loadFailureReported(other.loadFailureReported)
        , readFailureReported(other.readFailureReported)
        , cachedData(std::move(other.cachedData))
    {}
    
    // Move assignment - handles atomic members properly
    TextureMetadata& operator=(TextureMetadata&& other) noexcept {
        if (this != &other) {
            filename = std::move(other.filename);
            imageSource = std::move(other.imageSource);
            desc = other.desc;
            evictionPriority = other.evictionPriority;
            texObj = other.texObj;
            array = other.array;
            mipmapArray = other.mipmapArray;
            width = other.width;
            height = other.height;
            channels = other.channels;
            uploadBytesPerPixel = other.uploadBytesPerPixel;
            hasMipmaps = other.hasMipmaps;
            numMipLevels = other.numMipLevels;
            memoryUsage = other.memoryUsage;
            lastUsedFrame = other.lastUsedFrame;
            loadedFrame = other.loadedFrame;
            resident.store(other.resident.load(std::memory_order_relaxed), std::memory_order_relaxed);
            loading.store(other.loading.load(std::memory_order_relaxed), std::memory_order_relaxed);
            primaryHipError = other.primaryHipError;
            cleanupHipError = other.cleanupHipError;
            loadFailureReported = other.loadFailureReported;
            readFailureReported = other.readFailureReported;
            cachedData = std::move(other.cachedData);
        }
        return *this;
    }
    
    // Delete copy operations - atomic<bool> is not copyable
    TextureMetadata(const TextureMetadata&) = delete;
    TextureMetadata& operator=(const TextureMetadata&) = delete;
};

/// Request statistics copied back from device
struct RequestStats {
    uint32_t count;
    uint32_t overflow;
};

} // namespace internal
} // namespace hip_demand
