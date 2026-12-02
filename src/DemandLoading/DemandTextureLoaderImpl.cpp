// SPDX-License-Identifier: MIT
// DemandTextureLoader implementation
#include <hip/hip_runtime.h>
#include "DemandTextureLoaderImpl.h"
#include "Internal/HipCheck.h"
#include "Internal/TextureMetadata.h"
#include "Internal/Utils.h"
#include "Internal/ImageData.h"

#include <DemandLoading/Logging.h>
#include <DemandLoading/Ticket.h>
#include <ImageSource/ImageSource.h>
#include <ImageSource/TextureInfo.h>

#ifdef USE_OIIO
#include <ImageSource/OIIOReader.h>
#endif

#include "stb_image.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>

namespace hip_demand {

using internal::TextureMetadata;
using internal::RequestStats;
using internal::HipOperation;

namespace {
// PNM stores 16-bit samples most significant byte first. stb_image 2.30 returns them as they are
// in the file, so on a little-endian host every sample has its bytes swapped.
bool isPnmFile(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    char magic[2] = {};
    return file.read(magic, 2) && magic[0] == 'P' && (magic[1] == '5' || magic[1] == '6');
}

void swapSampleBytes16(void* samples, size_t count) {
    auto* bytes = static_cast<unsigned char*>(samples);
    for (size_t i = 0; i < count; ++i)
        std::swap(bytes[2 * i], bytes[2 * i + 1]);
}

bool validDescriptor(const TextureDescriptor& desc) {
    const auto validAddress = [](hipTextureAddressMode mode) {
        return mode == hipAddressModeWrap || mode == hipAddressModeClamp ||
               mode == hipAddressModeMirror || mode == hipAddressModeBorder;
    };
    const auto validFilter = [](hipTextureFilterMode mode) {
        return mode == hipFilterModePoint || mode == hipFilterModeLinear;
    };
    // The sampler record has 5 bits for maxAnisotropy. A value outside 1 to 16 is refused, not clamped.
    return validAddress(desc.addressMode[0]) && validAddress(desc.addressMode[1]) &&
           validFilter(desc.filterMode) && validFilter(desc.mipmapFilterMode) &&
           desc.maxAnisotropy >= 1 && desc.maxAnisotropy <= 16;
}

void requireValidDescriptor(const TextureDescriptor& desc) {
    if (!validDescriptor(desc))
        throw std::invalid_argument("hip_demand: createTexture: the descriptor has an address mode or a filter "
                                    "mode that is not valid, or a maxAnisotropy outside 1 to 16");
}

// The number of mip levels of a texture: that of its image source. The loader builds no level.
// A source that names more levels than the full chain of the size gives the full chain. Pixels in
// memory, and a file that the loader reads with no image source, have one level.
int textureMipLevels(const ImageSource* source, int width, int height) {
    if (!source || !source->isOpen() || width <= 0 || height <= 0)
        return 1;
    const unsigned int fullChain = calculateMipLevels(static_cast<uint32_t>(width), static_cast<uint32_t>(height));
    return static_cast<int>(std::clamp(source->getInfo().numMipLevels, 1u, fullChain));
}

// The text of an exception for a HIP call that failed.
std::string hipFailureText(const char* where, const char* step, hipError_t error) {
    return std::string("hip_demand: ") + where + ": " + step + " failed: " + hipGetErrorString(error) +
           " (" + std::to_string(static_cast<int>(error)) + ")";
}

// Build the device sampler record for a resident texture. Whole textures are one load unit,
// so the tiling fields stay zero and the mip tail starts at level 0.
TextureSampler makeSampler(const TextureMetadata& info) {
    TextureSampler sampler{};
    sampler.texture = (TextureObject)info.texObj;
    sampler.desc.isInitialized = 1;
    sampler.desc.numMipLevels = static_cast<unsigned int>(std::clamp(info.numMipLevels, 1, 31));
    sampler.desc.wrapMode0 = static_cast<unsigned int>(info.desc.addressMode[0]);
    sampler.desc.wrapMode1 = static_cast<unsigned int>(info.desc.addressMode[1]);
    sampler.desc.mipmapFilterMode = info.desc.mipmapFilterMode == hipFilterModeLinear ? 1u : 0u;
    // The value of the descriptor, 1 to 16. The texture object has no anisotropic filter, and no
    // lookup of TextureSampling.h reads this field: a client reads it, and gives it to
    // tex2DGradLinearMip().
    sampler.desc.maxAnisotropy = info.desc.maxAnisotropy;
    sampler.width = static_cast<unsigned int>(info.width);
    sampler.height = static_cast<unsigned int>(info.height);
    sampler.mipTailFirstLevel = 0;
    sampler.filterMode = static_cast<unsigned int>(info.desc.filterMode);
    return sampler;
}

void validateRegistrationImage(const TextureInfo& info) {
    if (!info.isValid)
        throw std::invalid_argument("Invalid source metadata");
    const size_t sourceBytes = internal::imageByteSize(info.width, info.height, info.numChannels,
                                                       getBytesPerChannel(info.format));
    const size_t uploadBytes = internal::imageByteSize(info.width, info.height, 4,
        info.format == HIP_AD_FORMAT_UNSIGNED_INT8 ? 1 : sizeof(float));
    if (std::max(sourceBytes, uploadBytes) > static_cast<size_t>(PTRDIFF_MAX))
        throw std::overflow_error("Image exceeds addressable buffer representation");
}
}

// -----------------------------------------------------------------------------
// Constructor / Destructor
// -----------------------------------------------------------------------------

DemandTextureLoader::Impl::Impl(const LoaderOptions& options)
    : options_(options), device_(0)
{
    // The destructor does not run for a constructor that throws. So the constructor frees what it
    // made before the exception leaves it: no HIP resource and no thread stays.
    try {
        initialize();
    } catch (...) {
        releaseResources();
        throw;
    }
}

void DemandTextureLoader::Impl::initialize() {
    if (options_.maxTextures == 0 || options_.maxTextures > UINT32_MAX ||
        options_.maxTextures > SIZE_MAX / sizeof(TextureObject) ||
        options_.maxTextures > SIZE_MAX / sizeof(TextureSampler) ||
        options_.maxTextures > textures_.max_size()) {
        throw std::invalid_argument("hip_demand: LoaderOptions::maxTextures must be 1 to UINT32_MAX");
    }
    if (options_.maxRequestsPerLaunch == 0 || options_.maxRequestsPerLaunch > UINT32_MAX ||
        options_.maxRequestsPerLaunch > SIZE_MAX / sizeof(uint32_t)) {
        throw std::invalid_argument("hip_demand: LoaderOptions::maxRequestsPerLaunch must be 1 to UINT32_MAX");
    }

    // A HIP call of the constructor that fails throws. The text has the step and the HIP error.
    const auto check = [](hipError_t err, const char* step) {
        if (err != hipSuccess)
            throw std::runtime_error(hipFailureText("the constructor of the loader", step, err));
    };

    check(hipCalls_.call(HipOperation::GetDevice, [&] { return hipGetDevice(&device_); }), "hipGetDevice");
    deviceKnown_ = true;
    check(hipStreamCreateWithFlags(&requestCopyStream_, hipStreamNonBlocking), "hipStreamCreateWithFlags");

    check(hipCalls_.call(HipOperation::DeviceAllocation, [&] {
        return hipMalloc(&deviceContext_.requests, options_.maxRequestsPerLaunch * sizeof(uint32_t));
    }), "hipMalloc(requests)");
    check(hipCalls_.call(HipOperation::DeviceAllocation, [&] {
        return hipMalloc(&deviceContext_.textures, options_.maxTextures * sizeof(TextureObject));
    }), "hipMalloc(textures)");
    check(hipCalls_.call(HipOperation::DeviceAllocation, [&] {
        return hipMalloc(&deviceContext_.samplers, options_.maxTextures * sizeof(TextureSampler));
    }), "hipMalloc(samplers)");

    const size_t flagWords = options_.maxTextures / 32 + (options_.maxTextures % 32 != 0);
    check(hipCalls_.call(HipOperation::DeviceAllocation, [&] {
        return hipMalloc(&deviceContext_.residentFlags, flagWords * sizeof(uint32_t));
    }), "hipMalloc(residentFlags)");

    check(hipCalls_.call(HipOperation::DeviceAllocation, [&] {
        return hipMalloc(&d_requestStats_, sizeof(RequestStats));
    }), "hipMalloc(requestStats)");
    deviceContext_.requestCount = reinterpret_cast<uint32_t*>(d_requestStats_);
    deviceContext_.requestOverflow = deviceContext_.requestCount + 1;

    check(hipCalls_.call(HipOperation::Initialize, [&] {
        return hipMemset(deviceContext_.residentFlags, 0, flagWords * sizeof(uint32_t));
    }), "hipMemset(residentFlags)");
    check(hipCalls_.call(HipOperation::Initialize, [&] {
        return hipMemset(deviceContext_.textures, 0, options_.maxTextures * sizeof(TextureObject));
    }), "hipMemset(textures)");
    check(hipCalls_.call(HipOperation::Initialize, [&] {
        return hipMemset(deviceContext_.samplers, 0, options_.maxTextures * sizeof(TextureSampler));
    }), "hipMemset(samplers)");
    check(hipCalls_.call(HipOperation::Initialize, [&] {
        return hipMemset(d_requestStats_, 0, sizeof(RequestStats));
    }), "hipMemset(requestStats)");

    // Allocate host pinned buffers for async copies
    flagWordCount_ = flagWords;
    check(hipCalls_.call(HipOperation::HostAllocation, [&] {
        return hipHostMalloc(reinterpret_cast<void**>(&h_residentFlags_), flagWords * sizeof(uint32_t));
    }), "hipHostMalloc(residentFlags)");
    check(hipCalls_.call(HipOperation::HostAllocation, [&] {
        return hipHostMalloc(reinterpret_cast<void**>(&h_textures_), options_.maxTextures * sizeof(TextureObject));
    }), "hipHostMalloc(textures)");
    check(hipCalls_.call(HipOperation::HostAllocation, [&] {
        return hipHostMalloc(reinterpret_cast<void**>(&h_samplers_), options_.maxTextures * sizeof(TextureSampler));
    }), "hipHostMalloc(samplers)");
    check(hipCalls_.call(HipOperation::HostAllocation, [&] {
        return hipHostMalloc(reinterpret_cast<void**>(&h_requests_), options_.maxRequestsPerLaunch * sizeof(uint32_t));
    }), "hipHostMalloc(requests)");
    check(hipCalls_.call(HipOperation::HostAllocation, [&] {
        return hipHostMalloc(reinterpret_cast<void**>(&h_requestStats_), sizeof(RequestStats));
    }), "hipHostMalloc(requestStats)");

    std::fill_n(h_residentFlags_, flagWords, 0u);
    std::fill_n(h_textures_, options_.maxTextures, static_cast<TextureObject>(0));
    std::fill_n(h_samplers_, options_.maxTextures, TextureSampler{});
    std::fill_n(h_requests_, options_.maxRequestsPerLaunch, 0u);
    h_requestStats_->count = 0;
    h_requestStats_->overflow = 0;

    // First launchPrepare must upload the entire state.
    markAllDirty();

    textures_.resize(options_.maxTextures);

    // Create thread pool for parallel texture loading
    unsigned int numThreads = options_.maxThreads;
    if (numThreads == 0) {
        numThreads = std::max(1u, std::thread::hardware_concurrency() / 2);
    }
    threadPool_ = std::make_unique<internal::ThreadPool>(numThreads);
    logMessage(LogLevel::Debug, "Impl: created thread pool with %u threads", threadPool_->size());

    // Create pinned memory pool for async request processing
    pinnedMemoryPool_ = std::make_unique<internal::PinnedMemoryPool>(4);

    // Create HIP event pool for async operations (pre-allocate 4 events)
    hipEventPool_ = std::make_unique<internal::HipEventPool>(4);
    // deviceContext_.maxTextures stays 0 here. getDeviceContext() writes the limit of the ids into its copy.
    deviceContext_.maxRequests = static_cast<uint32_t>(options_.maxRequestsPerLaunch);
}

DemandTextureLoader::Impl::~Impl() {
    // Ensure any async request-processing tasks complete before we start tearing down
    // resources they might touch (e.g., mutex_, textures_, options_, logging).
    // Use seq_cst to establish a total order with the check in processRequestsAsync.
    destroying_.store(true, std::memory_order_seq_cst);
    {
        std::unique_lock<std::mutex> lock(asyncMutex_);
        asyncCv_.wait(lock, [&] { return inFlightAsync_.load(std::memory_order_acquire) == 0; });
    }
    releaseResources();
}

// Frees each resource of the loader: for the destructor, and for a constructor that throws. It
// throws nothing: the first caller is a destructor, and the second one has an exception in work.
// A HIP call that fails goes to the log, and the function frees what is left.
void DemandTextureLoader::Impl::releaseResources() noexcept {
    const auto warn = [](hipError_t err, const char* step) {
        if (err != hipSuccess)
            logMessage(LogLevel::Error, "Loader teardown: %s failed: %s", step, hipGetErrorString(err));
    };
    try {
        if (deviceKnown_)
            warn(hipSetDevice(device_), "hipSetDevice");

        // Destroy thread pool first - ensures all loading tasks complete
        threadPool_.reset();

        // Destroy pinned memory pool
        pinnedMemoryPool_.reset();

        // Destroy HIP event pool
        hipEventPool_.reset();

        if (requestCopyStream_) {
            warn(hipStreamDestroy(requestCopyStream_), "hipStreamDestroy");
            requestCopyStream_ = nullptr;
        }

        unloadAll();
    } catch (const std::exception& e) {
        logMessage(LogLevel::Error, "Loader teardown: %s", e.what());
    } catch (...) {
        logMessage(LogLevel::Error, "Loader teardown: unknown exception");
    }

    const auto freeHost = [&](void* pointer, const char* step) {
        if (pointer) warn(hipHostFree(pointer), step);
    };
    freeHost(h_residentFlags_, "hipHostFree(residentFlags)");
    freeHost(h_textures_, "hipHostFree(textures)");
    freeHost(h_samplers_, "hipHostFree(samplers)");
    freeHost(h_requests_, "hipHostFree(requests)");
    freeHost(h_requestStats_, "hipHostFree(requestStats)");
    h_residentFlags_ = nullptr;
    h_textures_ = nullptr;
    h_samplers_ = nullptr;
    h_requests_ = nullptr;
    h_requestStats_ = nullptr;

    const auto freeDevice = [&](void* pointer, const char* step) {
        if (pointer) warn(hipFree(pointer), step);
    };
    freeDevice(deviceContext_.residentFlags, "hipFree(residentFlags)");
    freeDevice(deviceContext_.textures, "hipFree(textures)");
    freeDevice(deviceContext_.samplers, "hipFree(samplers)");
    freeDevice(deviceContext_.requests, "hipFree(requests)");
    freeDevice(d_requestStats_, "hipFree(requestStats)");
    deviceContext_ = DeviceContext{};
    d_requestStats_ = nullptr;
}

// AsyncGuard destructor
DemandTextureLoader::Impl::AsyncGuard::~AsyncGuard() {
    if (!committed) {
        self->inFlightAsync_.fetch_sub(1, std::memory_order_acq_rel);
        std::lock_guard<std::mutex> lock(self->asyncMutex_);
        self->asyncCv_.notify_all();
    }
}

// -----------------------------------------------------------------------------
// Dirty Tracking Helpers
// -----------------------------------------------------------------------------

void DemandTextureLoader::Impl::markAllDirty() {
    residentFlagsDirty_ = true;
    texturesDirty_ = true;
    dirtyResidentWordBegin_ = 0;
    dirtyResidentWordEnd_ = flagWordCount_ ? (flagWordCount_ - 1) : 0;
    dirtyTextureBegin_ = 0;
    dirtyTextureEnd_ = options_.maxTextures ? (options_.maxTextures - 1) : 0;
}

void DemandTextureLoader::Impl::clearDirtyLocked() {
    residentFlagsDirty_ = false;
    texturesDirty_ = false;
    dirtyResidentWordBegin_ = std::numeric_limits<size_t>::max();
    dirtyResidentWordEnd_ = 0;
    dirtyTextureBegin_ = std::numeric_limits<size_t>::max();
    dirtyTextureEnd_ = 0;
}

void DemandTextureLoader::Impl::markTextureDirtyLocked(uint32_t texId) {
    texturesDirty_ = true;
    dirtyTextureBegin_ = std::min(dirtyTextureBegin_, static_cast<size_t>(texId));
    dirtyTextureEnd_ = std::max(dirtyTextureEnd_, static_cast<size_t>(texId));
}

void DemandTextureLoader::Impl::markResidentWordDirtyLocked(uint32_t wordIdx) {
    residentFlagsDirty_ = true;
    dirtyResidentWordBegin_ = std::min(dirtyResidentWordBegin_, static_cast<size_t>(wordIdx));
    dirtyResidentWordEnd_ = std::max(dirtyResidentWordEnd_, static_cast<size_t>(wordIdx));
}

// -----------------------------------------------------------------------------
// Texture Creation
// -----------------------------------------------------------------------------

uint32_t DemandTextureLoader::Impl::createTexture(const std::string& filename, const TextureDescriptor& desc) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (filename.empty() || filename.find('\0') != std::string::npos)
        throw std::invalid_argument("hip_demand: createTexture: the file name is empty or has a NUL character");
    requireValidDescriptor(desc);

    auto it = filenameToTextureId_.find(filename);
    if (it != filenameToTextureId_.end())
        return it->second;
    requireFreeId();

    TextureMetadata info;
    info.filename = filename;
    info.desc = desc;
    info.uploadBytesPerPixel = stbi_is_hdr(filename.c_str()) || stbi_is_16_bit(filename.c_str()) ? 16 : 4;
#ifdef USE_OIIO
    try {
        auto source = createImageSource(filename);
        if (source) {
            TextureInfo texInfo;
            source->open(&texInfo);
            if (source->isOpen()) {
                validateRegistrationImage(texInfo);
                info.width = static_cast<int>(texInfo.width);
                info.height = static_cast<int>(texInfo.height);
                info.channels = static_cast<int>(texInfo.numChannels);
                info.uploadBytesPerPixel = texInfo.format == HIP_AD_FORMAT_UNSIGNED_INT8 ? 4 : 16;
                info.imageSource = std::move(source);
            }
        }
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception& e) {
        // Filename registration remains lazy even when metadata probing fails.
        logMessage(LogLevel::Warn, "createTexture: metadata probe for '%s' failed: %s", filename.c_str(), e.what());
    }
#endif
    if (!info.imageSource) {
        int w, h, c;
        if (stbi_info(filename.c_str(), &w, &h, &c)) {
            info.width = w;
            info.height = h;
            info.channels = c;
        } else {
            logMessage(LogLevel::Warn, "createTexture: deferred file read for '%s'", filename.c_str());
        }
    }
    return commitRegistration(std::move(info));
}

uint32_t DemandTextureLoader::Impl::createTexture(std::shared_ptr<ImageSource> imageSource, const TextureDescriptor& desc) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!imageSource)
        throw std::invalid_argument("hip_demand: createTexture: no image source");
    requireValidDescriptor(desc);

    // First check: same ImageSource pointer already registered
    ImageSource* rawPtr = imageSource.get();
    auto ptrIt = imageSourceToTextureId_.find(rawPtr);
    if (ptrIt != imageSourceToTextureId_.end()) {
        uint32_t existingId = ptrIt->second;
        logMessage(LogLevel::Debug, "createTexture: reusing existing texture id=%u for ImageSource %p", existingId, rawPtr);
        return existingId;
    }

    // A source that throws std::exception gives std::runtime_error with its text. std::bad_alloc
    // and an exception of another type leave the call as they are.
    unsigned long long contentHash;
    TextureInfo texInfo;
    try {
        contentHash = imageSource->getHash(0);
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("hip_demand: createTexture: getHash() of the image source failed: ") + e.what());
    }
    if (contentHash != 0) {
        auto hashIt = contentHashToTextureId_.find(contentHash);
        if (hashIt != contentHashToTextureId_.end()) {
            uint32_t existingId = hashIt->second;
            // Do not cache an unretained incoming pointer as an identity alias.
            logMessage(LogLevel::Debug, "createTexture: reusing existing texture id=%u via content hash", existingId);
            return existingId;
        }
    }

    requireFreeId();
    try {
        imageSource->open(&texInfo);
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("hip_demand: createTexture: the image did not open: ") + e.what());
    }
    if (!imageSource->isOpen())
        throw std::runtime_error("hip_demand: createTexture: the image did not open");
    try {
        validateRegistrationImage(texInfo);
    } catch (const std::invalid_argument& e) {
        throw std::invalid_argument(std::string("hip_demand: createTexture: ") + e.what());
    } catch (const std::overflow_error& e) {
        throw std::invalid_argument(std::string("hip_demand: createTexture: ") + e.what());
    }
    TextureMetadata info;
    info.imageSource = std::move(imageSource);
    info.desc = desc;
    info.width = static_cast<int>(texInfo.width);
    info.height = static_cast<int>(texInfo.height);
    info.channels = static_cast<int>(texInfo.numChannels);
    info.uploadBytesPerPixel = texInfo.format == HIP_AD_FORMAT_UNSIGNED_INT8 ? 4 : 16;
    return commitRegistration(std::move(info), contentHash);
}

uint32_t DemandTextureLoader::Impl::createTextureFromMemory(const void* data, int width, int height,
                                                             int channels, const TextureDescriptor& desc) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (!data || width <= 0 || height <= 0 || channels <= 0 || channels > 4)
        throw std::invalid_argument("hip_demand: createTextureFromMemory: no data, or a width, a height or a "
                                    "channel count that is not valid");
    requireValidDescriptor(desc);

    size_t dataSize;
    try {
        TextureInfo sourceInfo;
        sourceInfo.width = width;
        sourceInfo.height = height;
        sourceInfo.numChannels = channels;
        sourceInfo.isValid = true;
        validateRegistrationImage(sourceInfo);
        dataSize = internal::imageByteSize(width, height, channels, 1);
    } catch (const std::invalid_argument& e) {
        throw std::invalid_argument(std::string("hip_demand: createTextureFromMemory: ") + e.what());
    } catch (const std::overflow_error& e) {
        throw std::invalid_argument(std::string("hip_demand: createTextureFromMemory: ") + e.what());
    }

    requireFreeId();
    TextureMetadata info;
    info.desc = desc;
    info.width = width;
    info.height = height;
    info.channels = channels;
    info.resident.store(false, std::memory_order_relaxed);
    info.loading.store(false, std::memory_order_relaxed);

    hipCalls_.registrationCheckpoint(HipOperation::CacheData);
    info.cachedData = std::make_unique<uint8_t[]>(dataSize);
    std::memcpy(info.cachedData.get(), data, dataSize);
    return commitRegistration(std::move(info));
}

// Throws when each id of the loader is in use.
void DemandTextureLoader::Impl::requireFreeId() const {
    if (nextTextureId_ >= options_.maxTextures)
        throw std::runtime_error("hip_demand: createTexture: the loader has LoaderOptions::maxTextures textures (" +
                                 std::to_string(options_.maxTextures) + ")");
}

// Stores the texture and returns its id. An allocation that fails leaves the call as
// std::bad_alloc: the maps and the next id are then as before the call.
uint32_t DemandTextureLoader::Impl::commitRegistration(TextureMetadata&& info,
                                                       unsigned long long contentHash) {
    const uint32_t id = nextTextureId_;
    struct Rollback {
        Impl& self;
        const TextureMetadata& info;
        unsigned long long hash;
        bool filename = false, source = false, content = false, committed = false;
        ~Rollback() {
            if (committed) return;
            if (filename) self.filenameToTextureId_.erase(info.filename);
            if (source) self.imageSourceToTextureId_.erase(info.imageSource.get());
            if (content) self.contentHashToTextureId_.erase(hash);
        }
    } rollback{*this, info, contentHash};
    if (!info.filename.empty()) {
        hipCalls_.registrationCheckpoint(HipOperation::FilenameMap);
        rollback.filename = filenameToTextureId_.emplace(info.filename, id).second;
    }
    if (info.imageSource) {
        hipCalls_.registrationCheckpoint(HipOperation::SourceMap);
        rollback.source = imageSourceToTextureId_.emplace(info.imageSource.get(), id).second;
    }
    if (contentHash) {
        hipCalls_.registrationCheckpoint(HipOperation::ContentMap);
        rollback.content = contentHashToTextureId_.emplace(contentHash, id).second;
    }
    rollback.committed = true;
    textures_[id] = std::move(info);
    ++nextTextureId_;
    return id;
}

// -----------------------------------------------------------------------------
// Launch Prepare
// -----------------------------------------------------------------------------

void DemandTextureLoader::Impl::launchPrepare(hipStream_t stream) {
    std::lock_guard<std::mutex> lock(mutex_);

    // Upload only dirty ranges for resident flags and texture objects.
    if (residentFlagsDirty_ || texturesDirty_) {
        size_t residentWords = 0;
        size_t textureCount = 0;
        if (residentFlagsDirty_ && dirtyResidentWordBegin_ != std::numeric_limits<size_t>::max() && dirtyResidentWordBegin_ <= dirtyResidentWordEnd_) {
            residentWords = (dirtyResidentWordEnd_ - dirtyResidentWordBegin_ + 1);
        }
        if (texturesDirty_ && dirtyTextureBegin_ != std::numeric_limits<size_t>::max() && dirtyTextureBegin_ <= dirtyTextureEnd_) {
            textureCount = (dirtyTextureEnd_ - dirtyTextureBegin_ + 1);
        }
        logMessage(LogLevel::Debug,
                   "launchPrepare: dirty residentWords=%zu (%.1f KB) textures=%zu (%.1f KB)",
                   residentWords,
                   static_cast<double>(residentWords * sizeof(uint32_t)) / 1024.0,
                   textureCount,
                   static_cast<double>(textureCount * sizeof(TextureObject)) / 1024.0);
    }

    // A HIP call that fails throws. The dirty ranges stay as they are until each upload of the
    // call is queued, so the next launchPrepare() uploads them again.
    const auto check = [](hipError_t error, const char* step) {
        if (error != hipSuccess)
            throw std::runtime_error(hipFailureText("launchPrepare", step, error));
    };

    if (residentFlagsDirty_) {
        const size_t begin = dirtyResidentWordBegin_;
        const size_t end = dirtyResidentWordEnd_;
        if (begin < flagWordCount_ && begin <= end) {
            const size_t countWords = std::min(flagWordCount_ - begin, end - begin + 1);
            check(hipCalls_.call(HipOperation::PrepareLaunch, [&] {
                return hipMemcpyAsync(deviceContext_.residentFlags + begin,
                                      h_residentFlags_ + begin,
                                      countWords * sizeof(uint32_t),
                                      hipMemcpyHostToDevice,
                                      stream);
            }), "hipMemcpyAsync(residentFlags)");
        }
    }

    if (texturesDirty_) {
        const size_t begin = dirtyTextureBegin_;
        const size_t end = dirtyTextureEnd_;
        if (begin < options_.maxTextures && begin <= end) {
            const size_t count = std::min(options_.maxTextures - begin, end - begin + 1);
            check(hipCalls_.call(HipOperation::PrepareLaunch, [&] {
                return hipMemcpyAsync(deviceContext_.textures + begin,
                                      h_textures_ + begin,
                                      count * sizeof(TextureObject),
                                      hipMemcpyHostToDevice,
                                      stream);
            }), "hipMemcpyAsync(textures)");
            check(hipCalls_.call(HipOperation::PrepareLaunch, [&] {
                return hipMemcpyAsync(deviceContext_.samplers + begin,
                                      h_samplers_ + begin,
                                      count * sizeof(TextureSampler),
                                      hipMemcpyHostToDevice,
                                      stream);
            }), "hipMemcpyAsync(samplers)");
        }
    }

    clearDirtyLocked();

    // Reset request counter and overflow flag
    check(hipCalls_.call(HipOperation::PrepareLaunch, [&] {
        return hipMemsetAsync(d_requestStats_, 0, sizeof(RequestStats), stream);
    }), "hipMemsetAsync(requestStats)");

    currentFrame_++;
    logMessage(LogLevel::Debug, "launchPrepare: frame=%u", currentFrame_);
}

DeviceContext DemandTextureLoader::Impl::getDeviceContext() const {
    DeviceContext context = deviceContext_;
    // The limit of the ids on the device is the number of registered textures, not the capacity
    // of the loader: an id at or above it is an id that no texture has (TextureSampling.h). The
    // arrays keep the size of the capacity. An id that was registered after the last
    // launchPrepare() has a resident flag of zero on the device, so a lookup requests it.
    std::lock_guard<std::mutex> lock(mutex_);
    context.maxTextures = nextTextureId_;
    return context;
}

void DemandTextureLoader::Impl::launchPrepare(hipStream_t stream, DeviceContextBlock& block) {
    launchPrepare(stream);
    // getDeviceContext() writes the number of registered textures of this moment into its copy.
    internal::fillBlock(block, getDeviceContext());
}

// -----------------------------------------------------------------------------
// Request Processing
// -----------------------------------------------------------------------------

size_t DemandTextureLoader::Impl::processRequests(hipStream_t stream, const DeviceContextBlock& block) {
    if (aborted_.load(std::memory_order_acquire)) {
        return 0;
    }
    // Refuse a block that is not of this loader before a pointer of it is read: its context
    // bytes can be those of the other backend, or of no backend.
    const std::string refusal = internal::blockRefusal(block, Backend::HardwareTextures);
    if (!refusal.empty())
        throw std::invalid_argument("hip_demand: processRequests: " + refusal);
    return processRequests(stream, hip_demand::deviceContext(block));
}

size_t DemandTextureLoader::Impl::processRequests(hipStream_t stream, const DeviceContext& deviceContext) {
    // Early exit if aborted
    if (aborted_.load(std::memory_order_acquire)) {
        return 0;
    }

    const uint32_t copyCount = std::min<uint32_t>(static_cast<uint32_t>(options_.maxRequestsPerLaunch), deviceContext.maxRequests);

    // A HIP call that fails throws. Each copy writes into pinned memory of the loader, and not
    // into a variable of this function: a copy that is queued when a later call fails can then
    // still write after the function is gone.
    const auto check = [](hipError_t error, const char* step) {
        if (error != hipSuccess)
            throw std::runtime_error(hipFailureText("processRequests", step, error));
    };
    h_requestStats_->count = 0;
    h_requestStats_->overflow = 0;

    check(hipCalls_.call(HipOperation::ReadRequests, [&] {
        return hipMemcpyAsync(&h_requestStats_->count, deviceContext.requestCount, sizeof(uint32_t),
                              hipMemcpyDeviceToHost, stream);
    }), "hipMemcpyAsync(requestCount)");

    check(hipCalls_.call(HipOperation::ReadRequests, [&] {
        return hipMemcpyAsync(&h_requestStats_->overflow, deviceContext.requestOverflow, sizeof(uint32_t),
                              hipMemcpyDeviceToHost, stream);
    }), "hipMemcpyAsync(requestOverflow)");

    // Copy the full request list up-front so we only need one stream sync.
    check(hipCalls_.call(HipOperation::ReadRequests, [&] {
        return hipMemcpyAsync(h_requests_, deviceContext.requests,
                              copyCount * sizeof(uint32_t),
                              hipMemcpyDeviceToHost, stream);
    }), "hipMemcpyAsync(requests)");

    check(hipCalls_.call(HipOperation::ReadRequests, [&] { return hipStreamSynchronize(stream); }),
          "hipStreamSynchronize");

    uint32_t requestCount = h_requestStats_->count;
    const uint32_t overflow = h_requestStats_->overflow;

    lastRequestOverflow_.store(overflow != 0, std::memory_order_release);
    lastRequestCount_.store(static_cast<size_t>(requestCount), std::memory_order_release);
    if (overflow) {
        logMessage(LogLevel::Warn, "processRequests: overflow flagged (count=%u, cap=%zu)", requestCount, static_cast<size_t>(options_.maxRequestsPerLaunch));
    }
    logMessage(LogLevel::Debug, "processRequests: requestCount=%u", requestCount);

    if (requestCount == 0) {
        return 0;
    }

    requestCount = std::min(requestCount, copyCount);
    return processRequestsHost(requestCount, h_requests_, true);
}

Ticket DemandTextureLoader::Impl::processRequestsAsync(hipStream_t stream, const DeviceContext& deviceContext) {
    // Increment in-flight counter FIRST to prevent race with destructor.
    inFlightAsync_.fetch_add(1, std::memory_order_seq_cst);

    // RAII guard to decrement inFlightAsync_ on any early return
    AsyncGuard asyncGuard{this};

    if (destroying_.load(std::memory_order_seq_cst)) {
        return Ticket{};
    }

    // Early exit if aborted
    if (aborted_.load(std::memory_order_acquire)) {
        return Ticket{};
    }

    // Acquire pinned buffers from pool (reuses existing allocations when possible)
    const size_t requestsBufferSize = options_.maxRequestsPerLaunch * sizeof(uint32_t);
    auto statsBuffer = pinnedMemoryPool_->acquire(sizeof(RequestStats));
    auto requestsBuffer = pinnedMemoryPool_->acquire(requestsBufferSize);
    if (!statsBuffer || !requestsBuffer)
        throw std::runtime_error("hip_demand: processRequestsAsync: hipHostMalloc of the request buffers failed");
    auto* statsPinned = statsBuffer.as<RequestStats>();
    auto* requestsPinned = requestsBuffer.as<uint32_t>();

    statsPinned->count = 0;
    statsPinned->overflow = 0;

    const uint32_t copyCount = std::min<uint32_t>(static_cast<uint32_t>(options_.maxRequestsPerLaunch), deviceContext.maxRequests);

    // A HIP call on the thread of the caller that fails throws. The events go back to their pool first.
    hipEvent_t depsReady = nullptr;
    hipEvent_t copyDone = nullptr;
    const auto check = [&](hipError_t error, const char* step) {
        if (error == hipSuccess)
            return;
        hipEventPool_->release(depsReady);
        hipEventPool_->release(copyDone);
        throw std::runtime_error(hipFailureText("processRequestsAsync", step, error));
    };

    // Acquire HIP events from pool (avoids expensive hipEventCreate calls)
    depsReady = hipEventPool_->acquire();
    if (!depsReady)
        throw std::runtime_error("hip_demand: processRequestsAsync: hipEventCreateWithFlags failed");
    check(hipEventRecord(depsReady, stream), "hipEventRecord");

    hipStream_t copyStream = requestCopyStream_ ? requestCopyStream_ : stream;
    if (copyStream != stream)
        check(hipStreamWaitEvent(copyStream, depsReady, 0), "hipStreamWaitEvent");

    check(hipMemcpyAsync(&statsPinned->count, deviceContext.requestCount, sizeof(uint32_t),
                         hipMemcpyDeviceToHost, copyStream), "hipMemcpyAsync(requestCount)");

    check(hipMemcpyAsync(&statsPinned->overflow, deviceContext.requestOverflow, sizeof(uint32_t),
                         hipMemcpyDeviceToHost, copyStream), "hipMemcpyAsync(requestOverflow)");

    check(hipMemcpyAsync(requestsPinned, deviceContext.requests,
                         copyCount * sizeof(uint32_t),
                         hipMemcpyDeviceToHost, copyStream), "hipMemcpyAsync(requests)");

    copyDone = hipEventPool_->acquire();
    if (!copyDone) {
        hipEventPool_->release(depsReady);
        throw std::runtime_error("hip_demand: processRequestsAsync: hipEventCreateWithFlags failed");
    }
    check(hipEventRecord(copyDone, copyStream), "hipEventRecord");

    // Bundle resources into a single shared allocation to reduce overhead
    struct AsyncResources {
        internal::PinnedMemoryPool::BufferHandle statsBuffer;
        internal::PinnedMemoryPool::BufferHandle requestsBuffer;
        AsyncResources(internal::PinnedMemoryPool::BufferHandle&& s, 
                       internal::PinnedMemoryPool::BufferHandle&& r)
            : statsBuffer(std::move(s)), requestsBuffer(std::move(r)) {}
    };
    auto resources = std::make_shared<AsyncResources>(std::move(statsBuffer), std::move(requestsBuffer));

    // Capture event pool pointer for returning events
    auto* eventPool = hipEventPool_.get();

    auto task = [this, eventPool, depsReady, copyDone, copyCount, resources]() {
        struct InFlightGuard {
            DemandTextureLoader::Impl* self;
            ~InFlightGuard() {
                self->inFlightAsync_.fetch_sub(1, std::memory_order_acq_rel);
                std::lock_guard<std::mutex> lock(self->asyncMutex_);
                self->asyncCv_.notify_all();
            }
        } guard{this};

        // Always clean up HIP events - return to pool
        HIP_CHECK(hipEventSynchronize(copyDone));
        eventPool->release(copyDone);
        eventPool->release(depsReady);

        // Check if we're being destroyed - if so, skip processing
        if (destroying_.load(std::memory_order_acquire)) {
            return;
        }

        auto* statsPinned = resources->statsBuffer.as<RequestStats>();
        auto* requestsPinned = resources->requestsBuffer.as<uint32_t>();

        uint32_t requestCount = statsPinned->count;
        uint32_t overflow = statsPinned->overflow;
        lastRequestOverflow_.store(overflow != 0, std::memory_order_release);
        lastRequestCount_.store(static_cast<size_t>(requestCount), std::memory_order_release);
        if (overflow) {
            logMessage(LogLevel::Warn, "processRequestsAsync: overflow flagged (count=%u, cap=%zu)", requestCount, static_cast<size_t>(options_.maxRequestsPerLaunch));
        }
        if (requestCount == 0) {
            return;
        }

        requestCount = std::min(requestCount, copyCount);
        // This is a thread of the loader: an error here cannot reach the caller of the pass. The
        // load of each texture logs its own failure. What is left goes to the log here.
        try {
            processRequestsHost(requestCount, requestsPinned, false);
        } catch (const std::exception& e) {
            logMessage(LogLevel::Error, "processRequestsAsync: the request pass failed: %s", e.what());
        } catch (...) {
            logMessage(LogLevel::Error, "processRequestsAsync: the request pass failed with an exception that is no std::exception");
        }
    };

    // Mark guard as committed - the task will handle decrementing inFlightAsync_
    asyncGuard.committed = true;

    auto impl = createTicketImpl(std::move(task), stream);
    return Ticket(std::move(impl));
}

// Loads the textures of the requests. callerThread says that the thread is that of the client: an
// error of a load on that thread throws. A load on a thread of the loader cannot reach the client:
// its error goes to the log, one time for each texture, and the pass goes on.
size_t DemandTextureLoader::Impl::processRequestsHost(uint32_t requestCount, const uint32_t* requests,
                                                      bool callerThread) {
    // Deduplicate requests and gather texture info under lock
    std::unordered_set<uint32_t> uniqueRequests;
    std::vector<uint32_t> toLoad;
    size_t estimatedMemoryNeeded = 0;

    {
        std::lock_guard<std::mutex> lock(mutex_);

        for (size_t i = 0; i < requestCount; ++i) {
            uint32_t texId = requests[i];
            if (texId >= nextTextureId_) {
                // The device records no request for an id that no texture has. Such an id in the
                // request list is not a request of a lookup.
                logMessage(LogLevel::Error, "processRequests: invalid texture ID %u", texId);
                continue;
            }
            if (texId < nextTextureId_ && !textures_[texId].resident.load(std::memory_order_relaxed)) {
                if (uniqueRequests.insert(texId).second) {
                    toLoad.push_back(texId);
                    // Calculate actual memory needed
                    const TextureMetadata& info = textures_[texId];
                    int w = info.width;
                    int h = info.height;
                    if (w > 0 && h > 0) {
                        const bool floating = info.imageSource && info.imageSource->isOpen() &&
                            info.imageSource->getInfo().format != HIP_AD_FORMAT_UNSIGNED_INT8;
                        // The levels of the image source. A file with no image source yet counts
                        // with one level: the load knows its levels.
                        const int levels = textureMipLevels(info.imageSource.get(), w, h);
                        try {
                            const size_t mipMemory = internal::mipImageByteSize(w, h,
                                floating ? sizeof(float) : info.uploadBytesPerPixel / 4, levels);
                            if (mipMemory > std::numeric_limits<size_t>::max() - estimatedMemoryNeeded)
                                estimatedMemoryNeeded = std::numeric_limits<size_t>::max();
                            else
                                estimatedMemoryNeeded += mipMemory;
                        } catch (const std::exception&) {
                            // The decoder reports malformed dimensions before reading pixels.
                        }
                    }
                }
            }
        }
        logMessage(LogLevel::Debug, "processRequests: unique-to-load=%zu estMem=%.2f MB", toLoad.size(), static_cast<double>(estimatedMemoryNeeded) / (1024.0 * 1024.0));

        // Check if we need eviction (with actual size estimates)
        if (options_.enableEviction && options_.maxTextureMemory > 0 && estimatedMemoryNeeded > 0) {
            evictIfNeeded(estimatedMemoryNeeded);
        }
    }

    // Load textures in parallel using thread pool
    std::atomic<size_t> loaded{0};

    // The load on a thread of the loader. The thread pool has no handler, and an exception that
    // leaves a task ends the process. So the task catches each type of exception.
    const auto loadOnLoaderThread = [this, &loaded](uint32_t texId) {
        try {
            if (loadTexture(texId)) {
                loaded.fetch_add(1, std::memory_order_relaxed);
            }
        } catch (const std::exception& e) {
            reportLoadFailureOnce(texId, e.what());
        } catch (...) {
            reportLoadFailureOnce(texId, "an exception that is no std::exception");
        }
    };

    if (toLoad.size() == 1 || !threadPool_) {
        // Single texture or no pool - load directly, on the thread of this call
        for (uint32_t texId : toLoad) {
            if (!callerThread) {
                loadOnLoaderThread(texId);
            } else if (loadTexture(texId)) {
                loaded.fetch_add(1, std::memory_order_relaxed);
            }
        }
    } else {
        // Parallel loading via thread pool. The tasks use variables of this function, so the
        // function waits for them also when a submit throws.
        try {
            for (uint32_t texId : toLoad) {
                threadPool_->submit([&loadOnLoaderThread, texId]() { loadOnLoaderThread(texId); });
            }
        } catch (...) {
            threadPool_->waitAll();
            throw;
        }
        threadPool_->waitAll();
    }

    return loaded.load(std::memory_order_relaxed);
}

// Logs a load that failed, the first time for its texture. A texture that fails is requested again
// by each launch, and the log must not grow with each launch.
// The function throws nothing: a thread of the loader calls it from the handler of its task.
void DemandTextureLoader::Impl::reportLoadFailureOnce(uint32_t texId, const char* message) noexcept {
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        reportLoadFailureLocked(texId, message);
    } catch (...) {
        // The lock failed. The texture stays not resident, and the next launch requests it again.
    }
}

void DemandTextureLoader::Impl::reportLoadFailureLocked(uint32_t texId, const char* message) {
    TextureMetadata& info = textures_[texId];
    if (info.loadFailureReported)
        return;
    info.loadFailureReported = true;
    logMessage(LogLevel::Error, "processRequests: texture %u did not load: %s", texId, message);
}

// -----------------------------------------------------------------------------
// Texture Loading
// -----------------------------------------------------------------------------

// Loads one texture and makes it resident. Returns true when the call made the texture resident.
// Returns false when the call had nothing to do: after abort(), for a texture that is resident, and
// for a texture that another thread loads now. It also returns false when the image source failed
// the read: the texture stays not resident, and the loader logs that one time for the texture.
// Throws std::runtime_error for a HIP error. The texture is then not resident and holds no device
// memory that the loader does not know, so a later call can load it.
bool DemandTextureLoader::Impl::loadTexture(uint32_t texId) {
    // Early exit if aborted
    if (aborted_.load(std::memory_order_acquire)) {
        return false;
    }
    const std::string where = "the load of texture " + std::to_string(texId);
    const hipError_t deviceError = hipSetDevice(device_);
    if (deviceError != hipSuccess)
        throw std::runtime_error(hipFailureText(where.c_str(), "hipSetDevice", deviceError));

    // Double-checked locking pattern with atomic loading flag
    TextureMetadata& info = textures_[texId];
    if (info.resident.load(std::memory_order_acquire) ||
        info.loading.load(std::memory_order_acquire)) {
        return false;
    }

    // Try to atomically claim the loading slot
    bool expected = false;
    if (!info.loading.compare_exchange_strong(expected, true,
            std::memory_order_acq_rel, std::memory_order_acquire)) {
        return false;
    }

    // We now own the loading flag. It is free again when the function returns or throws. The claim
    // is declared before the lock: the texture is resident, or the load is at its end, before
    // another thread can take the flag.
    struct LoadingClaim {
        std::atomic<bool>& loading;
        ~LoadingClaim() { loading.store(false, std::memory_order_release); }
    } claim{info.loading};

    // Gather data under lock
    std::unique_lock<std::mutex> lock(mutex_);
    if (info.resident.load(std::memory_order_acquire)) {
        return false;
    }
    if (info.array || info.mipmapArray || info.texObj) {
        // A load or an unload of before did not free its device memory. Free it first.
        destroyTexture(texId, false);
        if (info.array || info.mipmapArray || info.texObj)
            throw std::runtime_error(hipFailureText(where.c_str(), "the cleanup of the load of before",
                                                    info.cleanupHipError));
    }
    info.primaryHipError = hipSuccess;
    info.cleanupHipError = hipSuccess;
    TextureDescriptor desc = info.desc;
    std::string filename = info.filename;
    std::shared_ptr<ImageSource> imageSource = info.imageSource;
    int initWidth = info.width;
    int initHeight = info.height;
    int initChannels = info.channels;
    const unsigned char* cachedPtr = info.cachedData.get();
    bool hasCached = (cachedPtr != nullptr);
    lock.unlock();

    // Read each ImageSource using its native pixel width before expanding to
    // the upload representation. FLOAT RGBA sources require 16 bytes per pixel.
    internal::ImageData image;
    try {
        bool loaded = false;
        if (imageSource) {
            loaded = internal::readImageSource(*imageSource, image);
        } else if (!filename.empty()) {
#ifdef USE_OIIO
            try {
                std::unique_ptr<ImageSource> source = createImageSource(filename);
                if (source) {
                    loaded = internal::readImageSource(*source, image);
                    if (loaded)
                        imageSource = std::move(source);
                }
            } catch (...) {
                loaded = false;
            }
#endif
            if (!loaded) {
                int width = 0, height = 0, channels = 0;
                TextureInfo sourceInfo;
                std::unique_ptr<void, decltype(&stbi_image_free)> pixels(nullptr, stbi_image_free);
                if (stbi_is_hdr(filename.c_str())) {
                    pixels.reset(stbi_loadf(filename.c_str(), &width, &height, &channels, 4));
                    sourceInfo.format = HIP_AD_FORMAT_FLOAT;
                } else if (stbi_is_16_bit(filename.c_str())) {
                    pixels.reset(stbi_load_16(filename.c_str(), &width, &height, &channels, 4));
                    if (pixels && isPnmFile(filename))
                        swapSampleBytes16(pixels.get(), static_cast<size_t>(width) * height * 4);
                    sourceInfo.format = HIP_AD_FORMAT_UNSIGNED_INT16;
                } else {
                    pixels.reset(stbi_load(filename.c_str(), &width, &height, &channels, 4));
                    sourceInfo.format = HIP_AD_FORMAT_UNSIGNED_INT8;
                }
                if (pixels) {
                    sourceInfo.width = width;
                    sourceInfo.height = height;
                    sourceInfo.numChannels = 4;
                    sourceInfo.isValid = true;
                    image = internal::decodeImagePixels(pixels.get(), sourceInfo);
                    loaded = true;
                }
            }
        } else if (hasCached) {
            TextureInfo sourceInfo;
            sourceInfo.width = initWidth;
            sourceInfo.height = initHeight;
            sourceInfo.numChannels = initChannels;
            sourceInfo.format = HIP_AD_FORMAT_UNSIGNED_INT8;
            sourceInfo.isValid = true;
            image = internal::decodeImagePixels(cachedPtr, sourceInfo);
            loaded = true;
        }
        if (!loaded) {
            lock.lock();
            reportLoadFailureLocked(texId, "the read of the image failed");
            return false;
        }
    } catch (const std::exception& e) {
        lock.lock();
        reportLoadFailureLocked(texId, (std::string("the read of the image failed: ") + e.what()).c_str());
        return false;
    } catch (...) {
        lock.lock();
        reportLoadFailureLocked(texId, "the read of the image failed with an exception that is no std::exception");
        return false;
    }

    if (desc.sRGB)
        internal::linearizeFloatSRGB(image);
    const int width = static_cast<int>(image.width);
    const int height = static_cast<int>(image.height);
    const hipChannelFormatDesc channelDesc = image.channelDesc();
    const size_t rowBytes = image.rowBytes();

    hipError_t err = hipSuccess;
    bool success = false;
    // The HIP call that failed, for the text of the exception.
    const char* step = "a HIP call";
    // What failed when the load has no HIP error: a mip level of the image source.
    std::string readFailure = "a mip level of the image failed";
    // The texture gets the levels of the image source. The loader builds no level.
    int numLevels = textureMipLevels(imageSource.get(), width, height);
    bool useMipmaps = numLevels > 1;

    if (useMipmaps) {
        // Check if mipmaps are supported on this GPU (one-time check)
        bool shouldUseMipmaps = true;
        {
            std::lock_guard<std::mutex> capLock(mutex_);
            if (!mipmapsSupportChecked_) {
                // Perform capability test with a minimal allocation
                hipMipmappedArray_t testArray = nullptr;
                hipChannelFormatDesc testChannelDesc = hipCreateChannelDesc<uchar4>();
                hipExtent testExtent = make_hipExtent(1, 1, 0);
                hipError_t testErr = hipMallocMipmappedArray(&testArray, &testChannelDesc, testExtent, 1);
                
                if (testErr != hipSuccess) {
                    mipmapsSupported_ = false;
                    std::cerr << "\n*** WARNING: Mipmapped arrays not supported on this GPU ***\n"
                              << "    HIP Error: " << hipGetErrorString(testErr) << "\n"
                              << "    Falling back to non-mipmapped textures for all loads.\n"
                              << "    This may result in aliasing artifacts at distance.\n" << std::endl;
                } else {
                    HIP_CHECK(hipFreeMipmappedArray(testArray)); // Ignore cleanup errors during capability test
                    mipmapsSupported_ = true;
                }
                mipmapsSupportChecked_ = true;
            }
            shouldUseMipmaps = mipmapsSupported_;
        }
        
        // If mipmaps aren't supported, fall back to non-mipmapped path
        if (!shouldUseMipmaps) {
            useMipmaps = false;
        }
    }

    if (useMipmaps) {
        hipExtent extent = make_hipExtent(width, height, 0);

        step = "hipMallocMipmappedArray";
        err = hipCalls_.call(HipOperation::AllocateMipmapped, [&] {
            return hipMallocMipmappedArray(&info.mipmapArray, &channelDesc, extent, numLevels);
        });

        hipArray_t level0Array = nullptr;
        if (err == hipSuccess) {
            step = "hipGetMipmappedArrayLevel";
            err = hipGetMipmappedArrayLevel(&level0Array, info.mipmapArray, 0);
        }
        if (err == hipSuccess) {
            step = "hipMemcpy2DToArray";
            err = hipCalls_.call(HipOperation::Upload, [&] {
                return hipMemcpy2DToArray(level0Array, 0, 0, image.data(), rowBytes,
                                         rowBytes, height, hipMemcpyHostToDevice);
            });
        }

        if (err == hipSuccess) {
            step = "the upload of a mip level";
            try {
                success = uploadSourceMipLevels(info.mipmapArray, image, numLevels,
                                                *imageSource, desc.sRGB, err);
            } catch (const std::exception& e) {
                readFailure = std::string("a mip level of the image failed: ") + e.what();
                success = false;
            }
        }

        if (success) {
            hipResourceDesc resDesc = {};
            resDesc.resType = hipResourceTypeMipmappedArray;
            resDesc.res.mipmap.mipmap = info.mipmapArray;

            hipTextureDesc texDesc = {};
            texDesc.addressMode[0] = desc.addressMode[0];
            texDesc.addressMode[1] = desc.addressMode[1];
            texDesc.filterMode = desc.filterMode;
            texDesc.readMode = image.readMode();
            texDesc.normalizedCoords = desc.normalizedCoords ? 1 : 0;
            texDesc.sRGB = desc.sRGB && !image.isFloat() ? 1 : 0;
            texDesc.maxMipmapLevelClamp = numLevels - 1;
            texDesc.minMipmapLevelClamp = 0;
            texDesc.mipmapFilterMode = desc.mipmapFilterMode;

            step = "hipCreateTextureObject";
            err = hipCalls_.call(HipOperation::CreateSampler, [&] {
                return hipCreateTextureObject(&info.texObj, &resDesc, &texDesc, nullptr);
            });
            success = (err == hipSuccess);

            if (success) {
                info.hasMipmaps = true;
                info.numMipLevels = numLevels;
                info.memoryUsage = internal::mipImageByteSize(image, numLevels);
            }
        }
    } else {
        step = "hipMallocArray";
        err = hipCalls_.call(HipOperation::AllocateArray, [&] {
            return hipMallocArray(&info.array, &channelDesc, width, height);
        });

        if (err == hipSuccess) {
            step = "hipMemcpy2DToArray";
            err = hipCalls_.call(HipOperation::Upload, [&] {
                return hipMemcpy2DToArray(info.array, 0, 0, image.data(), rowBytes,
                                         rowBytes, height, hipMemcpyHostToDevice);
            });
        }

        if (err == hipSuccess) {
            hipResourceDesc resDesc = {};
            resDesc.resType = hipResourceTypeArray;
            resDesc.res.array.array = info.array;

            hipTextureDesc texDesc = {};
            texDesc.addressMode[0] = desc.addressMode[0];
            texDesc.addressMode[1] = desc.addressMode[1];
            texDesc.filterMode = desc.filterMode;
            texDesc.readMode = image.readMode();
            texDesc.normalizedCoords = desc.normalizedCoords ? 1 : 0;
            texDesc.sRGB = desc.sRGB && !image.isFloat() ? 1 : 0;

            step = "hipCreateTextureObject";
            err = hipCalls_.call(HipOperation::CreateSampler, [&] {
                return hipCreateTextureObject(&info.texObj, &resDesc, &texDesc, nullptr);
            });
            success = (err == hipSuccess);

            if (success) {
                info.hasMipmaps = false;
                info.numMipLevels = 1;
                info.memoryUsage = image.sizeBytes();
            }
        }
    }

    if (!success) {
        // Free what the load allocated. What a cleanup cannot free stays in the record of the
        // texture, and the next load frees it first.
        info.primaryHipError = err;
        const bool cleaned = cleanupTextureResources(info);
        if (err != hipSuccess) {
            std::string text = hipFailureText(where.c_str(), step, err);
            if (!cleaned)
                text += std::string(", and the cleanup failed: ") + hipGetErrorString(info.cleanupHipError) +
                        " (" + std::to_string(static_cast<int>(info.cleanupHipError)) + ")";
            throw std::runtime_error(text);
        }
        // No HIP error: the image source failed a mip level. That is a read that failed.
        lock.lock();
        reportLoadFailureLocked(texId, readFailure.c_str());
        return false;
    }

    // Publish results under lock
    lock.lock();
    info.width = width;
    info.height = height;
    info.uploadBytesPerPixel = static_cast<unsigned int>(image.bytesPerPixel());
    // Keep the source channel count: cachedData still holds that native layout
    // and must be decoded with the same stride after unload or eviction.
    h_textures_[texId] = (TextureObject) info.texObj;
    h_samplers_[texId] = makeSampler(info);
    uint32_t wordIdx = texId / 32;
    uint32_t bitIdx = texId % 32;
    h_residentFlags_[wordIdx] |= (1u << bitIdx);
    markTextureDirtyLocked(texId);
    markResidentWordDirtyLocked(wordIdx);
    info.resident.store(true, std::memory_order_release);
    info.lastUsedFrame = currentFrame_;
    info.loadedFrame = currentFrame_;  // Track when loaded for thrashing prevention
    totalMemoryUsage_ += info.memoryUsage;
    logMessage(LogLevel::Info, "loadTexture: id=%u size=%dx%d mipLevels=%d mem=%.2f MB total=%.2f MB",
               texId, info.width, info.height, info.numMipLevels,
               static_cast<double>(info.memoryUsage) / (1024.0 * 1024.0),
               static_cast<double>(totalMemoryUsage_) / (1024.0 * 1024.0));

    return true;
}

// Reads the levels 1 to numLevels - 1 of the image source and copies them to the device. The
// caller copied level 0. Each level comes from the image source: the loader builds none, so
// numLevels is not more than the number of levels of the source.
bool DemandTextureLoader::Impl::uploadSourceMipLevels(hipMipmappedArray_t mipmapArray,
                                                      const internal::ImageData& baseImage,
                                                      int numLevels, ImageSource& source,
                                                      bool sourceSRGB, hipError_t& error) {
    unsigned int previousWidth = baseImage.width;
    unsigned int previousHeight = baseImage.height;
    for (int level = 1; level < numLevels; ++level) {
        internal::ImageData next;
        if (!internal::readImageSource(source, next, level))
            return false;
        if (sourceSRGB)
            internal::linearizeFloatSRGB(next);
        if (next.width != std::max(1u, previousWidth / 2) ||
            next.height != std::max(1u, previousHeight / 2) ||
            next.isFloat() != baseImage.isFloat())
            return false;
        hipArray_t levelArray;
        error = hipGetMipmappedArrayLevel(&levelArray, mipmapArray, level);
        if (error != hipSuccess)
            return false;
        error = hipCalls_.call(HipOperation::Upload, [&] {
            return hipMemcpy2DToArray(levelArray, 0, 0, next.data(), next.rowBytes(),
                                     next.rowBytes(), next.height, hipMemcpyHostToDevice);
        });
        if (error != hipSuccess)
            return false;
        previousWidth = next.width;
        previousHeight = next.height;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Texture Unloading & Eviction
// -----------------------------------------------------------------------------

bool DemandTextureLoader::Impl::cleanupTextureResources(TextureMetadata& info) {
    if (info.texObj) {
        const hipError_t err = hipCalls_.call(HipOperation::DestroySampler, [&] {
            return hipDestroyTextureObject(info.texObj);
        });
        if (err != hipSuccess) {
            info.cleanupHipError = err;
            return false;
        }
        info.texObj = 0;
    }

    if (info.mipmapArray) {
        const hipError_t err = hipCalls_.call(HipOperation::FreeMipmapped, [&] {
            return hipFreeMipmappedArray(info.mipmapArray);
        });
        if (err != hipSuccess) {
            info.cleanupHipError = err;
            return false;
        }
        info.mipmapArray = nullptr;
    }

    if (info.array) {
        const hipError_t err = hipCalls_.call(HipOperation::FreeArray, [&] {
            return hipFreeArray(info.array);
        });
        if (err != hipSuccess) {
            info.cleanupHipError = err;
            return false;
        }
        info.array = nullptr;
    }
    return true;
}

// Frees the device memory of a texture and makes it not resident. Returns false when a HIP call of
// the cleanup failed: what is left stays in the record of the texture, and the next unload or load
// frees it. The function logs that failure, when report is true. A caller that passes false
// reports the failure with its own error.
bool DemandTextureLoader::Impl::destroyTexture(uint32_t texId, bool report) {
    TextureMetadata& info = textures_[texId];
    if (!info.resident.load(std::memory_order_acquire) && !info.texObj && !info.array && !info.mipmapArray)
        return true;
    info.resident.store(false, std::memory_order_release);
    info.hasMipmaps = false;
    info.numMipLevels = 0;

    h_textures_[texId] = 0;
    h_samplers_[texId] = TextureSampler{};
    uint32_t wordIdx = texId / 32;
    uint32_t bitIdx = texId % 32;
    h_residentFlags_[wordIdx] &= ~(1u << bitIdx);

    markTextureDirtyLocked(texId);
    markResidentWordDirtyLocked(wordIdx);
    if (!cleanupTextureResources(info)) {
        if (report)
            logMessage(LogLevel::Error, "destroyTexture: texture %u keeps device memory, the cleanup failed: %s (%d)",
                       texId, hipGetErrorString(info.cleanupHipError), static_cast<int>(info.cleanupHipError));
        return false;
    }

    logMessage(LogLevel::Debug, "destroyTexture: evicted texId=%u freed=%.2f MB",
               texId, static_cast<double>(info.memoryUsage) / (1024.0 * 1024.0));
    totalMemoryUsage_ -= info.memoryUsage;
    info.memoryUsage = 0;
    return true;
}

void DemandTextureLoader::Impl::evictIfNeeded(size_t requiredMemory) {
    if (options_.maxTextureMemory == 0) {
        return;
    }

    if (requiredMemory <= options_.maxTextureMemory &&
        totalMemoryUsage_ <= options_.maxTextureMemory - requiredMemory) {
        return;
    }

    logMessage(LogLevel::Debug, "evictIfNeeded: current=%.2f MB required=%.2f MB budget=%.2f MB",
               static_cast<double>(totalMemoryUsage_) / (1024.0 * 1024.0),
               static_cast<double>(requiredMemory) / (1024.0 * 1024.0),
               static_cast<double>(options_.maxTextureMemory) / (1024.0 * 1024.0));

    // Build eviction candidate list with priority and age information
    // Tuple: (priority, lastUsedFrame, textureId)
    // Lower priority value = evicted first, then by oldest last-used frame
    std::vector<std::tuple<int, uint32_t, uint32_t>> evictionList;
    for (uint32_t i = 0; i < nextTextureId_; ++i) {
        const auto& tex = textures_[i];
        if (!tex.resident.load(std::memory_order_relaxed)) {
            continue;
        }
        
        // Skip textures marked as KeepResident
        if (tex.evictionPriority == EvictionPriority::KeepResident) {
            continue;
        }
        
        // Thrashing prevention: don't evict textures that were just loaded
        uint32_t framesResident = currentFrame_ - tex.loadedFrame;
        if (framesResident < options_.minResidentFrames) {
            logMessage(LogLevel::Debug, "evictIfNeeded: skipping texture %u (only %u frames resident)",
                       i, framesResident);
            continue;
        }
        
        // Priority scoring: Low=1, Normal=0, High=2 -> invert so Low evicted first
        // Map: Low(1)->0, Normal(0)->1, High(2)->2 (High never evicted before others)
        int priorityScore;
        switch (tex.evictionPriority) {
            case EvictionPriority::Low:    priorityScore = 0; break;  // Evict first
            case EvictionPriority::Normal: priorityScore = 1; break;  // Evict second
            case EvictionPriority::High:   priorityScore = 2; break;  // Evict last
            default:                       priorityScore = 1; break;
        }
        
        evictionList.push_back({priorityScore, tex.lastUsedFrame, i});
    }

    // Sort by priority first, then by age (oldest first within same priority)
    std::sort(evictionList.begin(), evictionList.end());

    size_t targetMemory = requiredMemory < options_.maxTextureMemory ?
                            options_.maxTextureMemory - requiredMemory : 0;
    for (const auto& [priority, frame, texId] : evictionList) {
        if (totalMemoryUsage_ <= targetMemory) {
            break;
        }
        logMessage(LogLevel::Debug, "evictIfNeeded: evicting texture %u (priority=%d, lastUsed=%u)",
                   texId, priority, frame);
        // The eviction is a part of the request pass, on the thread of its caller. A HIP error of
        // it throws, as each HIP error of the pass on that thread. The texture is then not
        // resident, and its record keeps the device memory that the cleanup did not free.
        if (!destroyTexture(texId, false)) {
            const std::string where = "the eviction of texture " + std::to_string(texId);
            throw std::runtime_error(hipFailureText(where.c_str(), "the cleanup", textures_[texId].cleanupHipError));
        }
    }
}

void DemandTextureLoader::Impl::unloadTexture(uint32_t texId) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (texId >= nextTextureId_) {
        // No texture has this id. The call does nothing and makes no HIP call. The loader logs
        // the first such id, as the VMM loader does.
        if (!unknownUnloadIdReported_)
            logMessage(LogLevel::Error, "unloadTexture: no texture has the id %u", texId);
        unknownUnloadIdReported_ = true;
        return;
    }
    destroyTexture(texId);
}

void DemandTextureLoader::Impl::unloadAll() {
    std::lock_guard<std::mutex> lock(mutex_);
    for (uint32_t i = 0; i < nextTextureId_; ++i) {
        destroyTexture(i);
    }
}

// -----------------------------------------------------------------------------
// Statistics & Configuration
// -----------------------------------------------------------------------------

size_t DemandTextureLoader::Impl::getResidentTextureCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t count = 0;
    for (uint32_t i = 0; i < nextTextureId_; ++i) {
        if (textures_[i].resident.load(std::memory_order_relaxed)) count++;
    }
    return count;
}

size_t DemandTextureLoader::Impl::getTotalTextureMemory() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return totalMemoryUsage_;
}

size_t DemandTextureLoader::Impl::getRequestCount() const {
    return lastRequestCount_.load(std::memory_order_acquire);
}

bool DemandTextureLoader::Impl::hadRequestOverflow() const {
    return lastRequestOverflow_.load(std::memory_order_acquire);
}

void DemandTextureLoader::Impl::enableEviction(bool enable) {
    std::lock_guard<std::mutex> lock(mutex_);
    options_.enableEviction = enable;
}

void DemandTextureLoader::Impl::setMaxTextureMemory(size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    options_.maxTextureMemory = bytes;
}

size_t DemandTextureLoader::Impl::getMaxTextureMemory() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return options_.maxTextureMemory;
}

void DemandTextureLoader::Impl::updateEvictionPriority(uint32_t texId, EvictionPriority priority) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (texId < nextTextureId_) {
        textures_[texId].evictionPriority = priority;
    } else {
        // The rule of unloadTexture() for an id that no texture has.
        if (!unknownPriorityIdReported_)
            logMessage(LogLevel::Error, "updateEvictionPriority: no texture has the id %u", texId);
        unknownPriorityIdReported_ = true;
    }
}

// -----------------------------------------------------------------------------
// Abort
// -----------------------------------------------------------------------------

void DemandTextureLoader::Impl::abort() {
    // Set aborted flag first to prevent new operations from starting
    aborted_.store(true, std::memory_order_seq_cst);
    
    logMessage(LogLevel::Info, "abort: halting all operations");
    
    // Wait for all in-flight async operations to complete
    {
        std::unique_lock<std::mutex> lock(asyncMutex_);
        asyncCv_.wait(lock, [&] { return inFlightAsync_.load(std::memory_order_acquire) == 0; });
    }
    
    // Stop thread pool from accepting new work and wait for current tasks
    if (threadPool_) {
        threadPool_.reset();
    }
    
    // Release pinned memory pool (frees all pooled pinned buffers)
    if (pinnedMemoryPool_) {
        pinnedMemoryPool_.reset();
    }
    
    // Release HIP event pool (destroys all pooled events)
    if (hipEventPool_) {
        hipEventPool_.reset();
    }
    
    // Unload all textures to free GPU resources
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (uint32_t i = 0; i < nextTextureId_; ++i) {
            destroyTexture(i);
        }
    }
    
    logMessage(LogLevel::Info, "abort: completed gracefully");
}

bool DemandTextureLoader::Impl::isAborted() const {
    return aborted_.load(std::memory_order_acquire);
}

} // namespace hip_demand
