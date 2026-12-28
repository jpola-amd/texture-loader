// SPDX-License-Identifier: MIT
// DemandTextureLoader implementation
#include <hip/hip_runtime.h>
#include "DemandTextureLoaderImpl.h"
#include "Internal/HipCheck.h"
#include "Internal/TextureDescriptorCheck.h"
#include "Internal/TextureMetadata.h"
#include "Internal/Utils.h"
#include "Internal/ImageData.h"

#include <DemandLoading/Logging.h>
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

using internal::ImageRecord;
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
// The size and the levels are those of the pixel memory of the image. They are the size of the
// image, but for an image whose read failed: its pixel memory has 1 x 1 texels and one level, and
// the image record keeps the size of the image.
TextureSampler makeSampler(const TextureMetadata& info, const ImageRecord& image) {
    TextureSampler sampler{};
    sampler.texture = (TextureObject)info.texObj;
    sampler.desc.isInitialized = 1;
    sampler.desc.numMipLevels = static_cast<unsigned int>(std::clamp(image.numMipLevels, 1, 31));
    sampler.desc.wrapMode0 = static_cast<unsigned int>(info.desc.addressMode[0]);
    sampler.desc.wrapMode1 = static_cast<unsigned int>(info.desc.addressMode[1]);
    sampler.desc.mipmapFilterMode = info.desc.mipmapFilterMode == hipFilterModeLinear ? 1u : 0u;
    // The value of the descriptor, clamped to 1 to 16 by createTexture(). The texture object has
    // the same value. No lookup of TextureSampling.h reads this field: a client can read it, and
    // give it to tex2DGradLinearMip().
    sampler.desc.maxAnisotropy = info.desc.maxAnisotropy;
    sampler.width = image.objectWidth;
    sampler.height = image.objectHeight;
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

namespace hardware {

// -----------------------------------------------------------------------------
// Constructor / Destructor
// -----------------------------------------------------------------------------

DemandTextureLoaderImpl::DemandTextureLoaderImpl(const Options& options)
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

void DemandTextureLoaderImpl::initialize() {
    // The options are examined first, before a HIP call. The tag comes before each other field.
    // This loader takes the options of the hardware backend only: options with the tag of the VMM
    // backend, or with no backend, came to the wrong loader. Options::vmm is not examined.
    if (options_.backend != Backend::HardwareTextures) {
        throw std::invalid_argument(
            "hip_demand: Options::backend must be Backend::HardwareTextures for the hardware loader, got " +
            std::to_string(static_cast<uint32_t>(options_.backend)));
    }
    // The fields have 32 bits, so UINT32_MAX is the largest value. The limits of the byte counts
    // refuse a value only where size_t has 32 bits.
    const size_t maxTextures = options_.maxTextures;
    const size_t maxRequests = options_.maxRequests;
    if (maxTextures == 0 ||
        maxTextures > SIZE_MAX / sizeof(TextureObject) ||
        maxTextures > SIZE_MAX / sizeof(TextureSampler) ||
        maxTextures > textures_.max_size()) {
        throw std::invalid_argument("hip_demand: Options::maxTextures must be 1 to UINT32_MAX");
    }
    if (maxRequests == 0 || maxRequests > SIZE_MAX / sizeof(uint32_t)) {
        throw std::invalid_argument("hip_demand: Options::maxRequests must be 1 to UINT32_MAX");
    }

    // A HIP call of the constructor that fails throws. The text has the step and the HIP error.
    const auto check = [](hipError_t err, const char* step) {
        if (err != hipSuccess)
            throw std::runtime_error(hipFailureText("the constructor of the loader", step, err));
    };

    check(hipCalls_.call(HipOperation::GetDevice, [&] { return hipGetDevice(&device_); }), "hipGetDevice");
    deviceKnown_ = true;

    check(hipCalls_.call(HipOperation::DeviceAllocation, [&] {
        return hipMalloc(&deviceContext_.requests, options_.maxRequests * sizeof(uint32_t));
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
        return hipMalloc(&deviceContext_.requestedFlags, flagWords * sizeof(uint32_t));
    }), "hipMalloc(requestedFlags)");

    check(hipCalls_.call(HipOperation::DeviceAllocation, [&] {
        return hipMalloc(&d_requestStats_, sizeof(RequestStats));
    }), "hipMalloc(requestStats)");
    deviceContext_.requestCount = reinterpret_cast<uint32_t*>(d_requestStats_);
    deviceContext_.requestOverflow = deviceContext_.requestCount + 1;

    check(hipCalls_.call(HipOperation::Initialize, [&] {
        return hipMemset(deviceContext_.residentFlags, 0, flagWords * sizeof(uint32_t));
    }), "hipMemset(residentFlags)");
    check(hipCalls_.call(HipOperation::Initialize, [&] {
        return hipMemset(deviceContext_.requestedFlags, 0, flagWords * sizeof(uint32_t));
    }), "hipMemset(requestedFlags)");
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
        return hipHostMalloc(reinterpret_cast<void**>(&h_requests_), options_.maxRequests * sizeof(uint32_t));
    }), "hipHostMalloc(requests)");
    check(hipCalls_.call(HipOperation::HostAllocation, [&] {
        return hipHostMalloc(reinterpret_cast<void**>(&h_requestStats_), sizeof(RequestStats));
    }), "hipHostMalloc(requestStats)");

    std::fill_n(h_residentFlags_, flagWords, 0u);
    std::fill_n(h_textures_, options_.maxTextures, static_cast<TextureObject>(0));
    std::fill_n(h_samplers_, options_.maxTextures, TextureSampler{});
    std::fill_n(h_requests_, options_.maxRequests, 0u);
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
    // deviceContext_.maxTextures stays 0 here. launchContext() writes the limit of the ids into its copy.
    deviceContext_.maxRequests = options_.maxRequests;
}

DemandTextureLoaderImpl::~DemandTextureLoaderImpl() {
    // The request pass does its work in the call of processRequests(), and its ticket is complete
    // when that call returns. So no pass is in work here: the destructor waits for none.
    // The one loader class does not destroy an aborted implementation: this destructor joins the
    // threads of the pool and makes HIP calls, and after a GPU fault neither can have an end.
    releaseResources();
}

// Frees each resource of the loader: for the destructor, and for a constructor that throws. It
// throws nothing: the first caller is a destructor, and the second one has an exception in work.
// A HIP call that fails goes to the log, and the function frees what is left.
void DemandTextureLoaderImpl::releaseResources() noexcept {
    const auto warn = [](hipError_t err, const char* step) {
        if (err != hipSuccess)
            logMessage(LogLevel::Error, "Loader teardown: %s failed: %s", step, hipGetErrorString(err));
    };
    try {
        if (deviceKnown_)
            warn(hipCalls_.call(HipOperation::Teardown, [&] { return hipSetDevice(device_); }), "hipSetDevice");

        // Destroy thread pool first - ensures all loading tasks complete
        threadPool_.reset();

        // Not unloadAll(): that function does nothing for an aborted loader, and this function
        // frees each image in each state of the loader.
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& image : images_)
            freeImage(*image);
    } catch (const std::exception& e) {
        logMessage(LogLevel::Error, "Loader teardown: %s", e.what());
    } catch (...) {
        logMessage(LogLevel::Error, "Loader teardown: unknown exception");
    }

    const auto freeHost = [&](void* pointer, const char* step) {
        if (pointer) warn(hipCalls_.call(HipOperation::Teardown, [&] { return hipHostFree(pointer); }), step);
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
        if (pointer) warn(hipCalls_.call(HipOperation::Teardown, [&] { return hipFree(pointer); }), step);
    };
    freeDevice(deviceContext_.residentFlags, "hipFree(residentFlags)");
    freeDevice(deviceContext_.textures, "hipFree(textures)");
    freeDevice(deviceContext_.samplers, "hipFree(samplers)");
    freeDevice(deviceContext_.requests, "hipFree(requests)");
    freeDevice(deviceContext_.requestedFlags, "hipFree(requestedFlags)");
    freeDevice(d_requestStats_, "hipFree(requestStats)");
    deviceContext_ = DeviceContext{};
    d_requestStats_ = nullptr;
}

// -----------------------------------------------------------------------------
// Dirty Tracking Helpers
// -----------------------------------------------------------------------------

void DemandTextureLoaderImpl::markAllDirty() {
    residentFlagsDirty_ = true;
    texturesDirty_ = true;
    dirtyResidentWordBegin_ = 0;
    dirtyResidentWordEnd_ = flagWordCount_ ? (flagWordCount_ - 1) : 0;
    dirtyTextureBegin_ = 0;
    dirtyTextureEnd_ = options_.maxTextures ? (options_.maxTextures - 1) : 0;
}

void DemandTextureLoaderImpl::clearDirtyLocked() {
    residentFlagsDirty_ = false;
    texturesDirty_ = false;
    dirtyResidentWordBegin_ = std::numeric_limits<size_t>::max();
    dirtyResidentWordEnd_ = 0;
    dirtyTextureBegin_ = std::numeric_limits<size_t>::max();
    dirtyTextureEnd_ = 0;
}

void DemandTextureLoaderImpl::markTextureDirtyLocked(uint32_t texId) {
    texturesDirty_ = true;
    dirtyTextureBegin_ = std::min(dirtyTextureBegin_, static_cast<size_t>(texId));
    dirtyTextureEnd_ = std::max(dirtyTextureEnd_, static_cast<size_t>(texId));
}

void DemandTextureLoaderImpl::markResidentWordDirtyLocked(uint32_t wordIdx) {
    residentFlagsDirty_ = true;
    dirtyResidentWordBegin_ = std::min(dirtyResidentWordBegin_, static_cast<size_t>(wordIdx));
    dirtyResidentWordEnd_ = std::max(dirtyResidentWordEnd_, static_cast<size_t>(wordIdx));
}

// -----------------------------------------------------------------------------
// Texture Creation
// -----------------------------------------------------------------------------

// Each call returns a new id. The ids of one file name with one sRGB value share one image
// record, for each format: the format of a file is not known at each registration, so an id with
// sRGB and an id without it have pixels of their own, also for an 8-bit file.
uint32_t DemandTextureLoaderImpl::createTexture(const std::string& filename, const TextureDescriptor& requested) {
    const TextureDescriptor desc = internal::checkedDescriptor(requested, "createTexture");
    std::lock_guard<std::mutex> lock(mutex_);
    if (filename.empty() || filename.find('\0') != std::string::npos)
        throw std::invalid_argument("hip_demand: createTexture: the file name is empty or has a NUL character");
    requireFreeId();

    Registration registration(*this);
    const size_t place = desc.sRGB ? 1 : 0;
    const auto found = files_.find(filename);
    ImageRecord* record = found != files_.end() ? found->second.records[place] : nullptr;
    if (!record) {
        record = &listImage(makeFileImage(filename, desc), registration);
        if (found != files_.end()) {
            found->second.records[place] = record;
            registration.place = &found->second.records[place];
        } else {
            ImageEntry entry;
            entry.records[place] = record;
            hipCalls_.registrationCheckpoint(HipOperation::FilenameMap);
            files_.emplace(filename, entry);
            registration.filename = &filename;
        }
    }
    return registerTexture(*record, desc, registration);
}

// A new image record for a file name. The function does not open the file, but in a build with
// OpenImageIO: a file that cannot be read is a read that fails in the load.
std::unique_ptr<ImageRecord> DemandTextureLoaderImpl::makeFileImage(const std::string& filename,
                                                                    const TextureDescriptor& desc) {
    hipCalls_.registrationCheckpoint(HipOperation::HardwareRegistration);
    auto image = std::make_unique<ImageRecord>();
    image->filename = filename;
    image->hostSrgb = desc.sRGB;
    image->uploadBytesPerPixel = stbi_is_hdr(filename.c_str()) || stbi_is_16_bit(filename.c_str()) ? 16 : 4;
#ifdef USE_OIIO
    try {
        auto source = createImageSource(filename);
        if (source) {
            TextureInfo texInfo;
            source->open(&texInfo);
            if (source->isOpen()) {
                validateRegistrationImage(texInfo);
                image->width = static_cast<int>(texInfo.width);
                image->height = static_cast<int>(texInfo.height);
                image->channels = static_cast<int>(texInfo.numChannels);
                image->uploadBytesPerPixel = texInfo.format == HIP_AD_FORMAT_UNSIGNED_INT8 ? 4 : 16;
                image->imageSource = std::move(source);
            }
        }
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::exception& e) {
        // Filename registration remains lazy even when metadata probing fails.
        logMessage(LogLevel::Warn, "createTexture: metadata probe for '%s' failed: %s", filename.c_str(), e.what());
    }
#endif
    if (!image->imageSource) {
        int w, h, c;
        if (stbi_info(filename.c_str(), &w, &h, &c)) {
            image->width = w;
            image->height = h;
            image->channels = c;
        } else {
            logMessage(LogLevel::Warn, "createTexture: deferred file read for '%s'", filename.c_str());
        }
    }
    return image;
}

// Each call returns a new id, also for an image source that the loader has. The same image source
// is the same ImageSource object: the call finds it by its address. The loader keeps each
// registered source until the loader is destroyed, so no other object can get that address.
// getHash() has no part, and the loader does not call it.
uint32_t DemandTextureLoaderImpl::createTexture(std::shared_ptr<ImageSource> imageSource,
                                                    const TextureDescriptor& requested) {
    const TextureDescriptor desc = internal::checkedDescriptor(requested, "createTexture");
    std::lock_guard<std::mutex> lock(mutex_);
    if (!imageSource)
        throw std::invalid_argument("hip_demand: createTexture: no image source");
    requireFreeId();

    Registration registration(*this);
    ImageSource* rawPtr = imageSource.get();
    auto found = sources_.find(rawPtr);
    // The size and the format of the image: those of the first open of the source. A call with a
    // source that the loader has makes no call of the source.
    TextureInfo texInfo;
    if (found != sources_.end()) {
        texInfo = found->second.info;
    } else {
        // A source that throws std::exception gives std::runtime_error with its text.
        // std::bad_alloc and an exception of another type leave the call as they are.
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
    }
    // An image with 8 unsigned bits for each channel has one image record for the ids of both
    // sRGB values: the texture object of each id has the sRGB flag. The loader converts each
    // other format on the host, so the ids with sRGB and the ids without it have a record each.
    const bool byteImage = texInfo.format == HIP_AD_FORMAT_UNSIGNED_INT8;
    const size_t place = !byteImage && desc.sRGB ? 1 : 0;
    ImageRecord* record = found != sources_.end() ? found->second.records[place] : nullptr;
    if (!record) {
        hipCalls_.registrationCheckpoint(HipOperation::HardwareRegistration);
        auto image = std::make_unique<ImageRecord>();
        image->imageSource = std::move(imageSource);
        image->byteImage = byteImage;
        image->hostSrgb = !byteImage && desc.sRGB;
        image->width = static_cast<int>(texInfo.width);
        image->height = static_cast<int>(texInfo.height);
        image->channels = static_cast<int>(texInfo.numChannels);
        image->uploadBytesPerPixel = byteImage ? 4 : 16;
        record = &listImage(std::move(image), registration);
        if (found != sources_.end()) {
            found->second.records[place] = record;
            registration.place = &found->second.records[place];
        } else {
            ImageEntry entry;
            entry.info = texInfo;
            entry.records[place] = record;
            hipCalls_.registrationCheckpoint(HipOperation::SourceMap);
            sources_.emplace(rawPtr, entry);
            registration.source = rawPtr;
        }
    }
    return registerTexture(*record, desc, registration);
}
uint32_t DemandTextureLoaderImpl::createTextureFromMemory(const void* data, int width, int height,
                                                             int channels, const TextureDescriptor& requested) {
    const TextureDescriptor desc = internal::checkedDescriptor(requested, "createTextureFromMemory");
    std::lock_guard<std::mutex> lock(mutex_);

    if (!data || width <= 0 || height <= 0 || channels <= 0 || channels > 4)
        throw std::invalid_argument("hip_demand: createTextureFromMemory: no data, or a width, a height or a "
                                    "channel count that is not valid");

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
    Registration registration(*this);
    hipCalls_.registrationCheckpoint(HipOperation::HardwareRegistration);
    auto image = std::make_unique<ImageRecord>();
    image->hostSrgb = desc.sRGB;
    image->width = width;
    image->height = height;
    image->channels = channels;

    hipCalls_.registrationCheckpoint(HipOperation::CacheData);
    image->cachedData = std::make_unique<uint8_t[]>(dataSize);
    std::memcpy(image->cachedData.get(), data, dataSize);
    ImageRecord& record = listImage(std::move(image), registration);
    const uint32_t id = registerTexture(record, desc, registration);
    ++memoryImages_;
    return id;
}

// Throws when each id of the loader is in use.
void DemandTextureLoaderImpl::requireFreeId() const {
    if (nextTextureId_ >= options_.maxTextures)
        throw std::runtime_error("hip_demand: createTexture: the loader has Options::maxTextures textures (" +
                                 std::to_string(options_.maxTextures) + ")");
}


// The guard of one registration. Until the registration is committed, the end of the guard takes
// back what the call put into the list of the images and into the maps. So a call that throws
// registers nothing, also for std::bad_alloc: the list, the maps, the ids and the references to
// the image source are then as before the call.
DemandTextureLoaderImpl::Registration::~Registration() {
    if (committed)
        return;
    if (source)
        self.sources_.erase(source);
    if (filename)
        self.files_.erase(*filename);
    if (place)
        *place = nullptr;
    // The record goes last. It gives its reference to the image source back.
    if (listed)
        self.images_.pop_back();
}

// Puts a new image record into the list of the loader.
ImageRecord& DemandTextureLoaderImpl::listImage(std::unique_ptr<ImageRecord> image, Registration& registration) {
    hipCalls_.registrationCheckpoint(HipOperation::HardwareRegistration);
    images_.push_back(std::move(image));
    registration.listed = true;
    return *images_.back();
}

// The last steps of a registration: the texture gets the next id, on this image record. The
// function makes room for the id in the list of the image first, which can throw. No step after
// that throws, so a call that comes there returns its id.
uint32_t DemandTextureLoaderImpl::registerTexture(ImageRecord& image, const TextureDescriptor& desc,
                                                    Registration& registration) {
    hipCalls_.registrationCheckpoint(HipOperation::HardwareRegistration);
    image.ids.reserve(image.ids.size() + 1);
    const uint32_t id = nextTextureId_;
    // The record of the texture exists since the creation of the loader.
    TextureMetadata& texture = textures_[id];
    texture.image = &image;
    texture.desc = desc;
    image.ids.push_back(id);
    ++nextTextureId_;
    registration.committed = true;
    return id;
}
// -----------------------------------------------------------------------------
// Launch Prepare
// -----------------------------------------------------------------------------

void DemandTextureLoaderImpl::queueLaunchUploads(hipStream_t stream) {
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
    check(hipCalls_.call(HipOperation::PrepareLaunch, [&] {
        return hipMemsetAsync(deviceContext_.requestedFlags, 0, flagWordCount_ * sizeof(uint32_t), stream);
    }), "hipMemsetAsync(requestedFlags)");

    currentFrame_++;
    logMessage(LogLevel::Debug, "launchPrepare: frame=%u", currentFrame_);
}

DeviceContext DemandTextureLoaderImpl::launchContext() const {
    DeviceContext context = deviceContext_;
    // The limit of the ids on the device is the number of registered textures, not the capacity
    // of the loader: an id at or above it is an id that no texture has (TextureSampling.h). The
    // arrays keep the size of the capacity. An id that was registered after the uploads of this
    // launchPrepare() has a resident flag of zero on the device, so a lookup requests it.
    std::lock_guard<std::mutex> lock(mutex_);
    context.maxTextures = nextTextureId_;
    return context;
}

void DemandTextureLoaderImpl::launchPrepare(hipStream_t stream, DeviceContextBlock& block) {
    // An aborted loader makes no HIP call and leaves the block as it is. The read comes before the
    // lock of the loader: a thread can hold that lock inside a HIP call that has no end.
    if (aborted_.load(std::memory_order_acquire))
        return;
    queueLaunchUploads(stream);
    // The one place that writes the number of registered textures for the device: the context in
    // the block has the number of this moment. A block of before does not follow a registration.
    internal::fillBlock(block, launchContext());
}

// -----------------------------------------------------------------------------
// Request Processing
// -----------------------------------------------------------------------------

// The pass does its work in this call, on the thread of the caller and on the threads of the pool,
// and the call waits for the pool. So the ticket that it returns is complete: the loader starts no
// thread for a ticket, and it keeps no ticket.
Ticket DemandTextureLoaderImpl::processRequests(hipStream_t stream, const DeviceContextBlock& block) {
    if (aborted_.load(std::memory_order_acquire)) {
        // A complete ticket with no request. It records no event.
        return TicketImpl::createCancelled(stream, abortState_);
    }
    // Refuse a block that is not of this loader before a pointer of it is read: its context
    // bytes can be those of the other backend, or of no backend.
    const std::string refusal = internal::blockRefusal(block, Backend::HardwareTextures);
    if (!refusal.empty())
        throw std::invalid_argument("hip_demand: processRequests: " + refusal);
    const DeviceContext& deviceContext = hip_demand::deviceContext(block);

    const uint32_t copyCount = std::min<uint32_t>(options_.maxRequests, deviceContext.maxRequests);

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
        logMessage(LogLevel::Warn, "processRequests: overflow flagged (count=%u, cap=%zu)", requestCount, static_cast<size_t>(options_.maxRequests));
    }
    logMessage(LogLevel::Debug, "processRequests: requestCount=%u", requestCount);

    // The number of requests that the pass takes: the entries of the request list that it read.
    // 0 says that the launch asked for nothing.
    requestCount = std::min(requestCount, copyCount);
    if (requestCount != 0) {
        processRequestsHost(requestCount, h_requests_);
    }
    return TicketImpl::createComplete(stream, abortState_, requestCount);
}

// Loads the textures of the requests, on the thread of the client or on the threads of the pool.
// The thread of this call is that of the client: an error of a load on that thread throws. A load
// on a thread of the loader cannot reach the client: its error goes to the log, one time for each
// texture, and the pass goes on.
// The work of the pass is on images: the ids of the requests that are not resident, each one time,
// grouped by their image record.
void DemandTextureLoaderImpl::processRequestsHost(uint32_t requestCount, const uint32_t* requests) {
    struct ImageWork {
        ImageRecord* image;
        std::vector<uint32_t> ids;
    };
    std::unordered_set<uint32_t> uniqueRequests;
    std::unordered_map<ImageRecord*, size_t> workOfImage;
    std::vector<ImageWork> toLoad;
    size_t idsToLoad = 0;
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
            if (textures_[texId].resident.load(std::memory_order_relaxed) || !uniqueRequests.insert(texId).second)
                continue;
            ++idsToLoad;
            ImageRecord* image = textures_[texId].image;
            const auto found = workOfImage.find(image);
            if (found != workOfImage.end()) {
                toLoad[found->second].ids.push_back(texId);
                continue;
            }
            workOfImage.emplace(image, toLoad.size());
            toLoad.push_back({image, {texId}});
            // The estimate has the bytes of an image one time, and only when its pixel memory is
            // not there.
            const ImageRecord& info = *image;
            if (info.loaded)
                continue;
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
        logMessage(LogLevel::Debug, "processRequests: unique-to-load=%zu estMem=%.2f MB", idsToLoad, static_cast<double>(estimatedMemoryNeeded) / (1024.0 * 1024.0));

        // Check if we need eviction (with actual size estimates)
        if (options_.enableEviction && options_.maxTextureBytes > 0 && estimatedMemoryNeeded > 0) {
            evictIfNeeded(estimatedMemoryNeeded, workOfImage);
        }
    }

    // Load textures in parallel using thread pool
    std::atomic<size_t> loaded{0};

    // The work on an image on a thread of the loader. This task owns the failures of its work: the
    // thread pool has no handler, and an exception that leaves a task ends the process. So the
    // task catches each type of exception. It counts the failure for each texture of the task that
    // the pass requested and that is not resident, and logs it one time for the texture. The pass
    // waits for the pool, and then returns its complete ticket. A read that the image source
    // failed does not come here: loadImage() makes the textures resident with zeros for it.
    const auto failed = [this](const ImageWork& work, const char* message) {
        for (uint32_t texId : work.ids) {
            if (textures_[texId].resident.load(std::memory_order_acquire))
                continue;
            failedRequests_.fetch_add(1, std::memory_order_acq_rel);
            reportLoadFailureOnce(texId, message);
        }
    };
    const auto loadOnLoaderThread = [this, &loaded, &failed](const ImageWork& work) {
        try {
            loaded.fetch_add(loadImage(*work.image, work.ids), std::memory_order_relaxed);
        } catch (const std::exception& e) {
            failed(work, e.what());
        } catch (...) {
            failed(work, "an exception that is no std::exception");
        }
    };

    if (idsToLoad == 1 || !threadPool_) {
        // Single texture or no pool - load directly, on the thread of this call
        for (const ImageWork& work : toLoad)
            loaded.fetch_add(loadImage(*work.image, work.ids), std::memory_order_relaxed);
    } else {
        // Parallel loading via thread pool, one task for each image. The tasks use variables of
        // this function, so the function waits for them also when a submit throws.
        try {
            for (const ImageWork& work : toLoad) {
                threadPool_->submit([&loadOnLoaderThread, &work]() { loadOnLoaderThread(work); });
            }
        } catch (...) {
            threadPool_->waitAll();
            throw;
        }
        threadPool_->waitAll();
    }

    logMessage(LogLevel::Debug, "processRequests: loaded=%zu of %zu", loaded.load(std::memory_order_relaxed), idsToLoad);
}
// Logs a load that failed, the first time for its texture. A texture that fails is requested again
// by each launch, and the log must not grow with each launch.
// The function throws nothing: a thread of the loader calls it from the handler of its task.
void DemandTextureLoaderImpl::reportLoadFailureOnce(uint32_t texId, const char* message) noexcept {
    try {
        std::lock_guard<std::mutex> lock(mutex_);
        reportLoadFailureLocked(texId, message);
    } catch (...) {
        // The lock failed. The texture stays not resident, and the next launch requests it again.
    }
}

void DemandTextureLoaderImpl::reportLoadFailureLocked(uint32_t texId, const char* message) {
    TextureMetadata& info = textures_[texId];
    if (info.loadFailureReported)
        return;
    info.loadFailureReported = true;
    logMessage(LogLevel::Error, "processRequests: texture %u did not load: %s", texId, message);
}

// -----------------------------------------------------------------------------
// Texture Loading
// -----------------------------------------------------------------------------

// Works on one image for the ids that a request pass requested, and returns the number of the ids
// that the call made resident. It returns 0 when the call had nothing to do: after abort(), for
// an image that another thread works on now, and when each id of the image has its object.
// The work has two paths:
//  - The pixel memory of the image is not there. The call reads the image, allocates the array and
//    copies the levels (loadPixels()), and makes a texture object for each id of the image. The
//    bytes come into the total, and the frame of the load is set, in the step that publishes the
//    pixels, and nowhere else.
//  - The pixel memory is there. The call makes the object of each id that has none. It reads
//    nothing, allocates no array, adds no bytes and does not change the frame of the load.
// A read of the image that fails makes the ids resident too, with one texel of zero in place of
// the image: the call counts the failed read and logs it one time for a texture.
// Throws std::runtime_error for a HIP error of the pixel memory: no id is then resident, and the
// image holds no device memory that the loader does not know, so a later call can load it.
// Throws std::runtime_error for a HIP error of the texture object of an id that the pass
// requested, after it published the objects that HIP made. An id that the pass did not request
// and whose object HIP did not make stays not resident, with no exception.
// Throws std::bad_alloc for an allocation of the loader that fails. That is no failed read.
size_t DemandTextureLoaderImpl::loadImage(ImageRecord& info, const std::vector<uint32_t>& requested) {
    // Early exit if aborted
    if (aborted_.load(std::memory_order_acquire) || requested.empty()) {
        return 0;
    }
    const std::string where = "the load of texture " + std::to_string(requested.front());
    const hipError_t deviceError = hipCalls_.call(HipOperation::SetDevice, [&] { return hipSetDevice(device_); });
    if (deviceError != hipSuccess)
        throw std::runtime_error(hipFailureText(where.c_str(), "hipSetDevice", deviceError));

    // Double-checked claim with the atomic flag of the image
    if (info.loading.load(std::memory_order_acquire)) {
        return 0;
    }
    bool expected = false;
    if (!info.loading.compare_exchange_strong(expected, true,
            std::memory_order_acq_rel, std::memory_order_acquire)) {
        return 0;
    }

    // We now own the claim: this thread is the one writer of the pixel memory and of the objects
    // of the image. The guard gives the claim back under the lock of the loader, when the
    // function returns or throws. Before that it does an unload that came while the claim was
    // set: unloadTexture() made no HIP call for it. So no other thread frees a handle that this
    // function uses, and the unload is done at the end of this work.
    // The lock is declared before the guard, so it is released after.
    std::unique_lock<std::mutex> lock(mutex_, std::defer_lock);
    struct LoadingClaim {
        DemandTextureLoaderImpl& self;
        ImageRecord& image;
        std::unique_lock<std::mutex>& lock;
        ~LoadingClaim() {
            try {
                if (!lock.owns_lock())
                    lock.lock();
                if (image.unloadPending) {
                    image.unloadPending = false;
                    self.freeImage(image);
                }
            } catch (...) {
                // The lock failed, or a hook of a test threw. The claim goes back.
            }
            image.loading.store(false, std::memory_order_release);
        }
    } claim{*this, info, lock};

    lock.lock();
    const auto anyId = [&](auto&& condition) {
        return std::any_of(info.ids.begin(), info.ids.end(), [&](uint32_t id) { return condition(textures_[id]); });
    };
    const bool anyResident = anyId([](const TextureMetadata& texture) {
        return texture.resident.load(std::memory_order_acquire);
    });
    const bool anyObject = anyId([](const TextureMetadata& texture) { return texture.texObj != 0; });
    if (info.loaded ? !anyResident : (info.array || info.mipmapArray || anyObject)) {
        // A load or an unload of before did not free its device memory. Free it first.
        if (!freeImage(info, false))
            throw std::runtime_error(hipFailureText(where.c_str(), "the cleanup of the load of before",
                                                    info.cleanupHipError));
    }

    // The ids of the image that have no texture object: those that the pass requested first, and
    // then the others, each group in the order of the ids.
    const std::unordered_set<uint32_t> wanted(requested.begin(), requested.end());
    const auto idsWithNoObject = [&] {
        std::vector<ObjectWork> work;
        for (bool requestedIds : {true, false}) {
            for (uint32_t id : info.ids) {
                if ((wanted.count(id) != 0) != requestedIds || textures_[id].texObj)
                    continue;
                ObjectWork item;
                item.id = id;
                item.desc = textures_[id].desc;
                item.requested = requestedIds;
                work.push_back(item);
            }
        }
        return work;
    };
    std::vector<ObjectWork> work = idsWithNoObject();
    if (work.empty()) {
        return 0;
    }

    // The first publication of the pixels, or the objects of ids on pixels that are there.
    const bool firstPublication = !info.loaded;
    PixelLoad pixels;
    if (firstPublication) {
        info.primaryHipError = hipSuccess;
        info.cleanupHipError = hipSuccess;
        lock.unlock();
        pixels = loadPixels(info, where);
        lock.lock();
        // The ids of this moment: a texture that was registered during the read is in the list.
        work = idsWithNoObject();
    } else {
        pixels.readFailure = info.readFailure;
        pixels.readFailed = !info.readFailure.empty();
    }

    lock.unlock();
    makeObjects(info, work);
    lock.lock();

    // Publish results under lock. For a read that failed, the image record has the reason before
    // the ids are published: an id that gets its object on the texel of zero gets its line then.
    if (firstPublication)
        info.readFailure = pixels.readFailure;
    size_t published = 0;
    for (const ObjectWork& item : work) {
        if (item.error != hipSuccess)
            continue;
        publishTextureLocked(item.id, item.object);
        ++published;
    }
    bool cleaned = true;
    if (firstPublication && published != 0) {
        // The one step that publishes the pixel memory: the bytes and the frame of the load.
        if (!pixels.readFailed) {
            info.width = static_cast<int>(pixels.width);
            info.height = static_cast<int>(pixels.height);
            info.uploadBytesPerPixel = pixels.uploadBytesPerPixel;
        }
        // For a read that failed, the image record keeps the size of the image: the memory
        // estimate of a later load needs it. The sampler record of each id has the size of the
        // pixel memory, 1 x 1 texels and one level, so that no lookup asks the hardware for a
        // level or a texel that the object does not have.
        // Keep the source channel count: cachedData still holds that native layout
        // and must be decoded with the same stride after unload or eviction.
        info.loaded = true;
        info.memoryUsage = pixels.bytes;
        info.loadedFrame = currentFrame_;  // Track when loaded for thrashing prevention
        totalMemoryUsage_ += info.memoryUsage;
        logMessage(LogLevel::Info, "loadTexture: id=%u size=%ux%u mipLevels=%d mem=%.2f MB total=%.2f MB",
                   requested.front(), info.objectWidth, info.objectHeight, info.numMipLevels,
                   static_cast<double>(info.memoryUsage) / (1024.0 * 1024.0),
                   static_cast<double>(totalMemoryUsage_) / (1024.0 * 1024.0));
    } else if (firstPublication) {
        // HIP made no object. The loader holds no pixel memory that no id can sample: free it.
        // What the cleanup cannot free stays in the image record, and the next load frees it
        // first. That holds for the texel of zero too.
        cleaned = freePixelMemory(info);
        info.readFailure.clear();
    }
    if (published != 0)
        info.lastUsedFrame = currentFrame_;

    // The HIP error of the object of an id that the pass requested: the first such id.
    const auto failedItem = std::find_if(work.begin(), work.end(), [](const ObjectWork& item) {
        return item.requested && item.error != hipSuccess;
    });
    if (failedItem != work.end()) {
        if (firstPublication && published == 0)
            info.primaryHipError = failedItem->error;
        const std::string whereObject = "the load of texture " + std::to_string(failedItem->id);
        std::string text = hipFailureText(whereObject.c_str(), "hipCreateTextureObject", failedItem->error);
        if (!cleaned)
            text += std::string(", and the cleanup failed: ") + hipGetErrorString(info.cleanupHipError) +
                    " (" + std::to_string(static_cast<int>(info.cleanupHipError)) + ")";
        if (pixels.readFailed)
            text += ", for the texture of zeros of a read that failed (" + pixels.readFailure + ")";
        throw std::runtime_error(text);
    }
    return published;
}

// Makes the texture object of each id of the list on the pixel memory of the image, with no lock:
// the caller holds the claim of the image. The address modes, the filter, the kind of the
// coordinates, the anisotropy and the mip filter are those of the descriptor of the id. A HIP
// runtime with no texture anisotropy gives hipErrorNotSupported. The sRGB flag is that of
// the descriptor for 8-bit texels, and 0 for float texels. The read mode and the mip level clamp
// come from the pixel memory. Each item gets its object, or the HIP error.
void DemandTextureLoaderImpl::makeObjects(const ImageRecord& info, std::vector<ObjectWork>& work) {
    hipResourceDesc resDesc = {};
    if (info.hasMipmaps) {
        resDesc.resType = hipResourceTypeMipmappedArray;
        resDesc.res.mipmap.mipmap = info.mipmapArray;
    } else {
        resDesc.resType = hipResourceTypeArray;
        resDesc.res.array.array = info.array;
    }
    for (ObjectWork& item : work) {
        hipTextureDesc texDesc = {};
        texDesc.addressMode[0] = item.desc.addressMode[0];
        texDesc.addressMode[1] = item.desc.addressMode[1];
        texDesc.filterMode = item.desc.filterMode;
        texDesc.readMode = info.floatPixels ? hipReadModeElementType : hipReadModeNormalizedFloat;
        texDesc.normalizedCoords = item.desc.normalizedCoords ? 1 : 0;
        texDesc.sRGB = item.desc.sRGB && !info.floatPixels ? 1 : 0;
        texDesc.maxAnisotropy = item.desc.maxAnisotropy;
        if (info.hasMipmaps) {
            texDesc.maxMipmapLevelClamp = info.numMipLevels - 1;
            texDesc.minMipmapLevelClamp = 0;
            texDesc.mipmapFilterMode = item.desc.mipmapFilterMode;
        }
        item.error = hipCalls_.call(HipOperation::CreateSampler, [&] {
            return hipCreateTextureObject(&item.object, &resDesc, &texDesc, nullptr);
        });
        if (item.error != hipSuccess)
            item.object = 0;
    }
}

// Makes one id resident on the host, under the lock of the loader: its object and its sampler
// record in the host tables, its resident bit, and the dirty ranges of the next launchPrepare().
void DemandTextureLoaderImpl::publishTextureLocked(uint32_t texId, hipTextureObject_t object) {
    TextureMetadata& texture = textures_[texId];
    texture.texObj = object;
    h_textures_[texId] = (TextureObject)object;
    h_samplers_[texId] = makeSampler(texture, *texture.image);
    uint32_t wordIdx = texId / 32;
    uint32_t bitIdx = texId % 32;
    h_residentFlags_[wordIdx] |= (1u << bitIdx);
    markTextureDirtyLocked(texId);
    markResidentWordDirtyLocked(wordIdx);
    texture.resident.store(true, std::memory_order_release);
    // The pixel memory is the texel of zero of a read that failed: the id reads as zero.
    if (!texture.image->readFailure.empty())
        reportFailedReadLocked(texId, texture.image->readFailure);
}

// Logs that a texture reads as zero after a read of its image that failed: one line for each
// texture, for the life of the loader. Under the lock of the loader.
void DemandTextureLoaderImpl::reportFailedReadLocked(uint32_t texId, const std::string& readFailure) {
    TextureMetadata& texture = textures_[texId];
    if (texture.readFailureReported)
        return;
    texture.readFailureReported = true;
    logMessage(LogLevel::Warn, "hardware loader: texture %u: the image could not be read and reads as zero: %s",
               texId, readFailure.c_str());
}

// Reads the image and makes its pixel memory on the device: the array, with each level. The
// caller holds the claim of the image and not the lock of the loader. The function writes the
// pixel memory into the image record and returns what the publication needs. It publishes nothing.
// A read of the image that fails gives one texel of zero in place of the image: the function
// counts the failed read and logs it one time for each texture of the image.
// Throws std::runtime_error for a HIP error, also for a HIP error of the texel of zero. The image
// then holds no device memory that the loader does not know.
// Throws std::bad_alloc for an allocation of the loader that fails. That is no failed read.
DemandTextureLoaderImpl::PixelLoad DemandTextureLoaderImpl::loadPixels(ImageRecord& info, const std::string& where) {
    // Gather data under lock
    std::unique_lock<std::mutex> lock(mutex_);
    const bool hostSrgb = info.hostSrgb;
    const bool byteImage = info.byteImage;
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
    //
    // A read that fails does not end the load: the texture gets one texel of zero in place of its
    // image, and it becomes resident (see "The read of the image failed" below). A read that fails
    // is one of these: a call of the image source returns false or throws an exception of each
    // type, also std::bad_alloc; the image has a size or a format that the loader does not take;
    // a file cannot be read. An allocation of the loader that fails is no failed read: its
    // std::bad_alloc leaves the load. readImageSource() catches the exceptions of the image
    // source, so a std::bad_alloc that comes to the handlers of this function is of the loader.
    PixelLoad result;
    internal::ImageData image;
    bool readFailed = false;
    // Why the read failed, for the log line and for the text of an exception.
    std::string readFailure;
    try {
        bool loaded = false;
        // The text of an exception of the image source.
        std::string sourceFailure;
        if (imageSource) {
            hipCalls_.registrationCheckpoint(HipOperation::LoadAllocation);
            loaded = internal::readImageSource(*imageSource, image, 0, &sourceFailure);
        } else if (!filename.empty()) {
#ifdef USE_OIIO
            try {
                std::unique_ptr<ImageSource> source = createImageSource(filename);
                if (source) {
                    hipCalls_.registrationCheckpoint(HipOperation::LoadAllocation);
                    loaded = internal::readImageSource(*source, image, 0, &sourceFailure);
                    if (loaded)
                        imageSource = std::move(source);
                }
            } catch (const std::bad_alloc&) {
                throw;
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
            readFailed = true;
            readFailure = "the read of the image failed";
            if (!sourceFailure.empty())
                readFailure += ": " + sourceFailure;
        } else if (byteImage && image.isFloat()) {
            // The image had 8-bit pixels at its registration, and its ids of both sRGB values are
            // on this one pixel memory. Float pixels cannot serve both: the hardware decodes
            // 8-bit texels only. So a read that gives another format is a read that failed.
            readFailed = true;
            readFailure = "the format of the image is not the 8-bit format of its registration";
        }
    } catch (const std::bad_alloc&) {
        // An allocation of the loader failed. That is no failed read: the exception leaves the
        // load. The load made nothing on the device yet.
        throw;
    } catch (const std::exception& e) {
        readFailed = true;
        readFailure = std::string("the read of the image failed: ") + e.what();
    } catch (...) {
        readFailed = true;
        readFailure = "the read of the image failed with an exception that is no std::exception";
    }

    hipError_t err = hipSuccess;
    bool success = false;
    // The HIP call that failed, for the text of the exception.
    const char* step = "a HIP call";
    // The texture gets the levels of the image source. The loader builds no level.
    int numLevels = 1;
    if (!readFailed) {
        if (hostSrgb)
            internal::linearizeFloatSRGB(image);
        // The number of the levels is a call of the image source too. An exception of it is a
        // read that failed.
        std::string sourceFailure;
        if (!internal::guardedSourceCall(&sourceFailure, [&] {
                numLevels = textureMipLevels(imageSource.get(), static_cast<int>(image.width),
                                             static_cast<int>(image.height));
                return true;
            })) {
            readFailed = true;
            readFailure = "the read of the image failed: " + sourceFailure;
            numLevels = 1;
        }
    }
    bool useMipmaps = !readFailed && numLevels > 1;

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
                hipError_t testErr = hipCalls_.call(HipOperation::MipmapSupport, [&] {
                    return hipMallocMipmappedArray(&testArray, &testChannelDesc, testExtent, 1);
                });
                
                if (testErr != hipSuccess) {
                    mipmapsSupported_ = false;
                    std::cerr << "\n*** WARNING: Mipmapped arrays not supported on this GPU ***\n"
                              << "    HIP Error: " << hipGetErrorString(testErr) << "\n"
                              << "    Falling back to non-mipmapped textures for all loads.\n"
                              << "    This may result in aliasing artifacts at distance.\n" << std::endl;
                } else {
                    // An error of this free throws, as each HIP error of a load.
                    HIP_CHECK(hipCalls_.call(HipOperation::MipmapSupport, [&] { return hipFreeMipmappedArray(testArray); }));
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
        const hipChannelFormatDesc channelDesc = image.channelDesc();
        const size_t rowBytes = image.rowBytes();
        hipExtent extent = make_hipExtent(image.width, image.height, 0);

        step = "hipMallocMipmappedArray";
        err = hipCalls_.call(HipOperation::AllocateMipmapped, [&] {
            return hipMallocMipmappedArray(&info.mipmapArray, &channelDesc, extent, numLevels);
        });

        hipArray_t level0Array = nullptr;
        if (err == hipSuccess) {
            step = "hipGetMipmappedArrayLevel";
            err = hipCalls_.call(HipOperation::MipLevel, [&] {
                return hipGetMipmappedArrayLevel(&level0Array, info.mipmapArray, 0);
            });
        }
        if (err == hipSuccess) {
            step = "hipMemcpy2DToArray";
            err = hipCalls_.call(HipOperation::Upload, [&] {
                return hipMemcpy2DToArray(level0Array, 0, 0, image.data(), rowBytes,
                                         rowBytes, image.height, hipMemcpyHostToDevice);
            });
        }

        if (err == hipSuccess) {
            step = "the upload of a mip level";
            // A level that the image source fails is a read that failed: the whole texture is then
            // zero. uploadSourceMipLevels() returns false with no HIP error for it.
            std::string levelFailure;
            try {
                success = uploadSourceMipLevels(info.mipmapArray, image, numLevels,
                                                *imageSource, hostSrgb, err, levelFailure);
                if (!success && err == hipSuccess) {
                    readFailed = true;
                    readFailure = "a mip level of the image failed";
                    if (!levelFailure.empty())
                        readFailure += ": " + levelFailure;
                }
            } catch (const std::bad_alloc&) {
                // An allocation of the loader failed. That is no failed read: the load frees its
                // levels, and the exception leaves the load. What the cleanup cannot free stays in
                // the record of the texture, and the next load frees it first.
                freePixelMemory(info);
                throw;
            } catch (const std::exception& e) {
                readFailed = true;
                readFailure = std::string("a mip level of the image failed: ") + e.what();
            } catch (...) {
                readFailed = true;
                readFailure = "a mip level of the image failed with an exception that is no std::exception";
            }
        }

        if (success) {
            info.hasMipmaps = true;
            info.numMipLevels = numLevels;
            result.bytes = internal::mipImageByteSize(image, numLevels);
        }
    }

    // The read of the image failed. The texture becomes resident and reads as zero: one texel of
    // zero, with 4 channels of 8 bits, takes the place of the image. The sampler does not know
    // such a texture from another one: each lookup returns (0, 0, 0, 0) and says "resident", so no
    // launch requests the texture again.
    if (readFailed) {
        // Count the failed read and log it now, before each HIP call of this path: a HIP error
        // of such a call then does not hide the read that failed. The count is 1 for each load.
        // The log has one line for each texture, for the life of the loader.
        failedReads_.fetch_add(1, std::memory_order_acq_rel);
        // Each id of the image that is registered at this moment gets its line: each of them
        // reads zero. An id that is registered later gets its line with its object.
        lock.lock();
        for (uint32_t texId : info.ids)
            reportFailedReadLocked(texId, readFailure);
        lock.unlock();
        // The levels that the load copied before a level failed. The whole texture is zero, so
        // the load frees them. A HIP error of that free is a HIP error of the load.
        if (!freePixelMemory(info)) {
            info.primaryHipError = info.cleanupHipError;
            throw std::runtime_error(hipFailureText(where.c_str(), "the free of the mip levels", info.cleanupHipError) +
                                     ", for the texture of zeros of a read that failed (" + readFailure + ")");
        }
        image.reset(1, 1, false);
        numLevels = 1;
        useMipmaps = false;
    }

    if (!useMipmaps) {
        const hipChannelFormatDesc channelDesc = image.channelDesc();
        const size_t rowBytes = image.rowBytes();

        step = "hipMallocArray";
        err = hipCalls_.call(HipOperation::AllocateArray, [&] {
            return hipMallocArray(&info.array, &channelDesc, image.width, image.height);
        });

        if (err == hipSuccess) {
            step = "hipMemcpy2DToArray";
            err = hipCalls_.call(HipOperation::Upload, [&] {
                return hipMemcpy2DToArray(info.array, 0, 0, image.data(), rowBytes,
                                         rowBytes, image.height, hipMemcpyHostToDevice);
            });
        }

        success = (err == hipSuccess);
        if (success) {
            info.hasMipmaps = false;
            info.numMipLevels = 1;
            result.bytes = image.sizeBytes();
        }
    }

    if (!success) {
        // A HIP call of the load failed. Free what the load allocated. What a cleanup cannot free
        // stays in the record of the texture, and the next load frees it first. That holds for
        // the texture of zeros too: it is then not resident, and the next launch requests it.
        info.primaryHipError = err;
        const bool cleaned = freePixelMemory(info);
        std::string text = hipFailureText(where.c_str(), step, err);
        if (!cleaned)
            text += std::string(", and the cleanup failed: ") + hipGetErrorString(info.cleanupHipError) +
                    " (" + std::to_string(static_cast<int>(info.cleanupHipError)) + ")";
        if (readFailed)
            text += ", for the texture of zeros of a read that failed (" + readFailure + ")";
        throw std::runtime_error(text);
    }

    // The pixel memory is complete. The caller makes the objects and publishes.
    info.objectWidth = image.width;
    info.objectHeight = image.height;
    info.floatPixels = image.isFloat();
    result.width = image.width;
    result.height = image.height;
    result.uploadBytesPerPixel = static_cast<unsigned int>(image.bytesPerPixel());
    result.readFailed = readFailed;
    if (readFailed)
        result.readFailure = readFailure;
    return result;
}
// Reads the levels 1 to numLevels - 1 of the image source and copies them to the device. The
// caller copied level 0. Each level comes from the image source: the loader builds none, so
// numLevels is not more than the number of levels of the source.
// Returns false with a HIP error in `error` for a HIP call that failed. Returns false with no HIP
// error for a read that failed: the image source failed the level, or the level has a size or a
// channel type that does not go with level 0. `failure` then has the text of an exception of the
// image source, when one came.
bool DemandTextureLoaderImpl::uploadSourceMipLevels(hipMipmappedArray_t mipmapArray,
                                                      const internal::ImageData& baseImage,
                                                      int numLevels, ImageSource& source,
                                                      bool sourceSRGB, hipError_t& error,
                                                      std::string& failure) {
    unsigned int previousWidth = baseImage.width;
    unsigned int previousHeight = baseImage.height;
    for (int level = 1; level < numLevels; ++level) {
        internal::ImageData next;
        hipCalls_.registrationCheckpoint(HipOperation::LoadAllocation);
        if (!internal::readImageSource(source, next, level, &failure))
            return false;
        if (sourceSRGB)
            internal::linearizeFloatSRGB(next);
        if (next.width != std::max(1u, previousWidth / 2) ||
            next.height != std::max(1u, previousHeight / 2) ||
            next.isFloat() != baseImage.isFloat())
            return false;
        hipArray_t levelArray;
        error = hipCalls_.call(HipOperation::MipLevel, [&] {
            return hipGetMipmappedArrayLevel(&levelArray, mipmapArray, level);
        });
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

// Frees the array of an image. The caller destroyed each texture object of it before. Returns
// false when a HIP call failed: the handle that is left stays in the image record.
bool DemandTextureLoaderImpl::freePixelMemory(ImageRecord& info) {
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

// Frees the device memory of an image and makes each id of it not resident, under the lock of the
// loader. The texture objects go before the array. Returns false when a HIP call of the cleanup
// failed: what is left stays in the records, with the bytes of the image in the total, and the
// next unload or load frees it. The function logs that failure, when report is true. A caller that
// passes false reports the failure with its own error.
bool DemandTextureLoaderImpl::freeImage(ImageRecord& info, bool report) {
    bool anything = info.loaded || info.array || info.mipmapArray;
    for (uint32_t texId : info.ids)
        anything |= textures_[texId].resident.load(std::memory_order_acquire) || textures_[texId].texObj;
    if (!anything)
        return true;

    for (uint32_t texId : info.ids) {
        TextureMetadata& texture = textures_[texId];
        if (!texture.resident.load(std::memory_order_acquire) && !texture.texObj)
            continue;
        texture.resident.store(false, std::memory_order_release);
        h_textures_[texId] = 0;
        h_samplers_[texId] = TextureSampler{};
        uint32_t wordIdx = texId / 32;
        uint32_t bitIdx = texId % 32;
        h_residentFlags_[wordIdx] &= ~(1u << bitIdx);
        markTextureDirtyLocked(texId);
        markResidentWordDirtyLocked(wordIdx);
    }

    bool cleaned = true;
    for (uint32_t texId : info.ids) {
        TextureMetadata& texture = textures_[texId];
        if (!texture.texObj)
            continue;
        const hipError_t err = hipCalls_.call(HipOperation::DestroySampler, [&] {
            return hipDestroyTextureObject(texture.texObj);
        });
        if (err != hipSuccess) {
            texture.cleanupHipError = err;
            if (cleaned)
                info.cleanupHipError = err;
            cleaned = false;
            continue;
        }
        texture.texObj = 0;
    }
    // An object that HIP did not destroy refers to the array: the array stays then.
    cleaned = cleaned && freePixelMemory(info);
    if (!cleaned) {
        if (report)
            logMessage(LogLevel::Error, "destroyTexture: texture %u keeps device memory, the cleanup failed: %s (%d)",
                       info.ids.empty() ? InvalidTextureId : info.ids.front(),
                       hipGetErrorString(info.cleanupHipError), static_cast<int>(info.cleanupHipError));
        return false;
    }

    logMessage(LogLevel::Debug, "destroyTexture: evicted texId=%u freed=%.2f MB",
               info.ids.empty() ? InvalidTextureId : info.ids.front(),
               static_cast<double>(info.memoryUsage) / (1024.0 * 1024.0));
    totalMemoryUsage_ -= info.memoryUsage;
    info.memoryUsage = 0;
    info.loaded = false;
    info.hasMipmaps = false;
    info.numMipLevels = 0;
    info.readFailure.clear();
    return true;
}

// Frees images until the total and the memory that the pass needs fit the budget. A victim is an
// image, and not an id: the eviction takes the pixels of each id of the image.
// An image that a request of this pass names is no victim: the pass uses its pixels. A request for
// a new id of a resident image needs the pixels that are there.
void DemandTextureLoaderImpl::evictIfNeeded(size_t requiredMemory,
                                            const std::unordered_map<ImageRecord*, size_t>& namedByThePass) {
    if (options_.maxTextureBytes == 0) {
        return;
    }

    if (requiredMemory <= options_.maxTextureBytes &&
        totalMemoryUsage_ <= options_.maxTextureBytes - requiredMemory) {
        return;
    }

    logMessage(LogLevel::Debug, "evictIfNeeded: current=%.2f MB required=%.2f MB budget=%.2f MB",
               static_cast<double>(totalMemoryUsage_) / (1024.0 * 1024.0),
               static_cast<double>(requiredMemory) / (1024.0 * 1024.0),
               static_cast<double>(options_.maxTextureBytes) / (1024.0 * 1024.0));

    // Build eviction candidate list with priority and age information
    // Tuple: (priority, lastUsedFrame, the first id of the image, the image)
    // Lower priority value = evicted first, then by oldest last-used frame
    std::vector<std::tuple<int, uint32_t, uint32_t, ImageRecord*>> evictionList;
    for (const auto& image : images_) {
        // An image that a thread works on now is no victim, and an image that this pass names.
        if (!image->loaded || image->ids.empty() || image->loading.load(std::memory_order_acquire) ||
            namedByThePass.count(image.get()) != 0) {
            continue;
        }
        // The priority of an image is the strongest priority of its ids: KeepResident, then High,
        // then Normal, then Low. Score: Low 0, Normal 1, High 2 -> the lowest score is evicted first.
        bool resident = false;
        bool keepResident = false;
        int priorityScore = 0;
        for (uint32_t texId : image->ids) {
            const auto& tex = textures_[texId];
            resident |= tex.resident.load(std::memory_order_relaxed);
            switch (tex.evictionPriority) {
                case EvictionPriority::KeepResident: keepResident = true; break;
                case EvictionPriority::Low:          break;
                case EvictionPriority::High:         priorityScore = std::max(priorityScore, 2); break;
                case EvictionPriority::Normal:
                default:                             priorityScore = std::max(priorityScore, 1); break;
            }
        }
        // An image with no resident id holds what a cleanup did not free. The next unload or
        // load frees it, and not the eviction.
        if (!resident) {
            continue;
        }

        // Skip images with an id that is marked as KeepResident
        if (keepResident) {
            continue;
        }

        // Thrashing prevention: don't evict images that were just loaded
        uint32_t framesResident = currentFrame_ - image->loadedFrame;
        if (framesResident < options_.hardware.minResidentFrames) {
            logMessage(LogLevel::Debug, "evictIfNeeded: skipping texture %u (only %u frames resident)",
                       image->ids.front(), framesResident);
            continue;
        }

        evictionList.push_back({priorityScore, image->lastUsedFrame, image->ids.front(), image.get()});
    }

    // Sort by priority first, then by age (oldest first within same priority)
    std::sort(evictionList.begin(), evictionList.end());

    size_t targetMemory = requiredMemory < options_.maxTextureBytes ?
                            options_.maxTextureBytes - requiredMemory : 0;
    for (const auto& [priority, frame, texId, image] : evictionList) {
        if (totalMemoryUsage_ <= targetMemory) {
            break;
        }
        logMessage(LogLevel::Debug, "evictIfNeeded: evicting texture %u (priority=%d, lastUsed=%u)",
                   texId, priority, frame);
        // The eviction is a part of the request pass, on the thread of its caller. A HIP error of
        // it throws, as each HIP error of the pass on that thread. No id of the image is then
        // resident, and the records keep the device memory that the cleanup did not free.
        if (!freeImage(*image, false)) {
            const std::string where = "the eviction of texture " + std::to_string(texId);
            throw std::runtime_error(hipFailureText(where.c_str(), "the cleanup", image->cleanupHipError));
        }
    }
}

void DemandTextureLoaderImpl::unloadTexture(uint32_t texId) {
    // An aborted loader frees nothing and makes no HIP call. The read comes before the lock, as in
    // launchPrepare().
    if (aborted_.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (texId >= nextTextureId_) {
        // No texture has this id. The call does nothing and makes no HIP call. The loader logs
        // the first such id, as the VMM loader does.
        if (!unknownUnloadIdReported_)
            logMessage(LogLevel::Error, "unloadTexture: no texture has the id %u", texId);
        unknownUnloadIdReported_ = true;
        return;
    }
    unloadImageLocked(*textures_[texId].image);
}

// The unload of an image, under the lock of the loader. While a thread works on the image in a
// request pass, the call frees nothing and makes no HIP call: that thread does the unload at the
// end of its work, under this lock. In each other case the call frees the image now.
// The two orders of an unload and a work on the image: the claim is set before the unload reads
// it, and the unload waits for the end of the work. Or the unload reads a free claim and frees:
// a thread that claims after that waits for this lock at its first step, and then finds no pixel
// memory. In no order two threads use one handle.
void DemandTextureLoaderImpl::unloadImageLocked(ImageRecord& image) {
    if (image.loading.load(std::memory_order_acquire)) {
        image.unloadPending = true;
        return;
    }
    freeImage(image);
}

void DemandTextureLoaderImpl::unloadAll() {
    // An aborted loader frees nothing and makes no HIP call.
    if (aborted_.load(std::memory_order_acquire))
        return;
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& image : images_) {
        unloadImageLocked(*image);
    }
}
// -----------------------------------------------------------------------------
// Statistics & Configuration
// -----------------------------------------------------------------------------

// The counters of the loader. The function reads host state only: it makes no HIP call.
// The fields of the VMM backend stay 0 and false. numFailedOpens stays 0: createTexture() opens the
// image of an image source and throws. numFailedReads is the number of the loads whose read of the
// image failed: 1 for each such load, also when a HIP error of the texture of zeros came after it.
Statistics DemandTextureLoaderImpl::getStatistics() const {
    Statistics stats{};
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stats.numTextures = nextTextureId_;
        // The images that the ids come from: the image source objects, the file names, and the
        // images of pixels in memory. Two ids of one of them count 1.
        stats.numImageSources = sources_.size() + files_.size() + memoryImages_;
        for (uint32_t i = 0; i < nextTextureId_; ++i) {
            if (textures_[i].resident.load(std::memory_order_relaxed)) stats.numResidentTextures++;
        }
        stats.residentTextureBytes = totalMemoryUsage_;
    }
    stats.numFailedReads = failedReads_.load(std::memory_order_acquire);
    stats.numFailedRequests = failedRequests_.load(std::memory_order_acquire);
    stats.numRequests = lastRequestCount_.load(std::memory_order_acquire);
    stats.requestOverflow = lastRequestOverflow_.load(std::memory_order_acquire);
    return stats;
}

void DemandTextureLoaderImpl::enableEviction(bool enable) {
    std::lock_guard<std::mutex> lock(mutex_);
    options_.enableEviction = enable;
}

void DemandTextureLoaderImpl::setMaxTextureMemory(size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex_);
    options_.maxTextureBytes = bytes;
}

size_t DemandTextureLoaderImpl::getMaxTextureMemory() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return options_.maxTextureBytes;
}

void DemandTextureLoaderImpl::updateEvictionPriority(uint32_t texId, EvictionPriority priority) {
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

// abort() is for a GPU that can keep a HIP call for ever. So it sets the abort flag, and it does no
// more:
//  - It makes no HIP call and frees nothing. A free is a HIP call.
//  - It takes no lock of the loader. A thread holds mutex_ during HIP calls: in launchPrepare(), in
//    an eviction of processRequests(), in unloadTexture() and unloadAll(), and in the test of the
//    mip support of a load. abort() must not wait for such a thread.
//  - It does not stop the thread pool. A thread of the pool can be inside a HIP call, and a join
//    waits for it. The threads stay. A load that waits in the queue of the pool finds the flag at
//    its start and does nothing.
//  - It completes no ticket: the loader has none in work. The ticket of a pass is complete when
//    processRequests() returns. Each ticket shares the flag, and it records nothing after abort().
void DemandTextureLoaderImpl::abort() {
    if (aborted_.exchange(true, std::memory_order_seq_cst))
        return;
    logMessage(LogLevel::Warn, "hardware loader: aborted");
}

bool DemandTextureLoaderImpl::isAborted() const {
    return aborted_.load(std::memory_order_acquire);
}

} // namespace hardware
} // namespace hip_demand
