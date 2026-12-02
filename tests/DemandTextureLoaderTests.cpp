// SPDX-License-Identifier: MIT
// Unit tests for DemandTextureLoader

#include "TestUtils.h"
#include <DemandLoading/DemandTextureLoader.h>
#include <DemandLoading/DeviceContext.h>
#include <DemandLoading/DeviceContextBlock.h>
#include <DemandLoading/Internal/HipCalls.h>
#include <DemandLoading/Internal/Utils.h>
#include <ImageSource/ImageSource.h>
#include <ImageSource/TextureInfo.h>

#include <thread>
#include <chrono>
#include <set>
#include <cstring>
#include <string>

namespace hip_demand {
namespace test {

// ============================================================================
// Mock ImageSource for Testing
// ============================================================================

class MockImageSource : public ImageSource {
public:
    MockImageSource(unsigned int width, unsigned int height, unsigned int channels,
                    unsigned long long contentHash = 0)
        : width_(width), height_(height), channels_(channels), contentHash_(contentHash) {
        // Generate test data
        data_.resize(width * height * channels);
        for (size_t i = 0; i < data_.size(); ++i) {
            data_[i] = static_cast<unsigned char>(i % 256);
        }
    }
    
    void open(TextureInfo* info) override {
        isOpen_ = true;
        if (info) {
            info->width = width_;
            info->height = height_;
            info->format = HIP_AD_FORMAT_UNSIGNED_INT8;
            info->numChannels = channels_;
            info->numMipLevels = 1;  // readMipLevel() serves level 0 only
            info->isValid = true;
            info->isTiled = false;
        }
    }
    
    void close() override { isOpen_ = false; }
    bool isOpen() const override { return isOpen_; }
    
    const TextureInfo& getInfo() const override {
        static TextureInfo info;
        info.width = width_;
        info.height = height_;
        info.format = HIP_AD_FORMAT_UNSIGNED_INT8;
        info.numChannels = channels_;
        info.numMipLevels = 1;
        info.isValid = true;
        info.isTiled = false;
        return info;
    }
    
    bool readMipLevel(char* dest, unsigned int mipLevel,
                     unsigned int expectedWidth, unsigned int expectedHeight,
                     hipStream_t stream = 0) override {
        if (mipLevel != 0) return false;
        if (expectedWidth != width_ || expectedHeight != height_) return false;
        std::memcpy(dest, data_.data(), data_.size());
        bytesRead_ += data_.size();
        return true;
    }

    bool readTile(char* dest, unsigned int mipLevel, const Tile& tile, hipStream_t stream) override {
        (void)stream;
        if (dest == nullptr || mipLevel != 0) return false;

        const size_t firstX = static_cast<size_t>(tile.x) * tile.width;
        const size_t firstY = static_cast<size_t>(tile.y) * tile.height;
        if (firstX >= width_ || firstY >= height_) return false;

        const size_t copyWidth = std::min(static_cast<size_t>(tile.width), width_ - firstX);
        const size_t copyHeight = std::min(static_cast<size_t>(tile.height), height_ - firstY);
        const size_t tileRowBytes = static_cast<size_t>(tile.width) * channels_;

        if (copyWidth < tile.width || copyHeight < tile.height) {
            std::memset(dest, 0, static_cast<size_t>(tile.height) * tileRowBytes);
        }

        for (size_t row = 0; row < copyHeight; ++row) {
            const size_t sourceOffset = ((firstY + row) * width_ + firstX) * channels_;
            const size_t destOffset = row * tileRowBytes;
            std::memcpy(dest + destOffset, data_.data() + sourceOffset, copyWidth * channels_);
        }

        bytesRead_ += copyWidth * copyHeight * channels_;
        return true;
    }
    
    bool readBaseColor(float4& dest) override {
        dest = make_float4(0.5f, 0.5f, 0.5f, 1.0f);
        return true;
    }
    
    unsigned long long getNumBytesRead() const override { return bytesRead_; }
    double getTotalReadTime() const override { return 0.001; }
    
    /// Return the content hash for deduplication
    unsigned long long getHash(hipStream_t stream = 0) const override {
        (void)stream;
        return contentHash_;
    }

private:
    unsigned int width_;
    unsigned int height_;
    unsigned int channels_;
    unsigned long long contentHash_;
    std::vector<unsigned char> data_;
    bool isOpen_ = false;
    unsigned long long bytesRead_ = 0;
};

// ============================================================================
// Construction Tests
// ============================================================================

TEST_F(HipTestFixture, DefaultConstruction) {
    std::unique_ptr<DemandTextureLoader> created;
    ASSERT_NO_THROW(created = std::make_unique<DemandTextureLoader>(Options{}));
    DemandTextureLoader& loader = *created;
    const DeviceContext context = preparedContext(loader);
    EXPECT_NE(context.samplers, nullptr);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 0u);
    EXPECT_FALSE(loader.isAborted());
    // The defaults of Options: 8192 requests for one launch, and no memory budget.
    EXPECT_EQ(context.maxRequests, 8192u);
    EXPECT_EQ(hardwareImpl(loader)->getMaxTextureMemory(), 0u);
}

// The defaults of the one options struct. No device: the test reads the struct only.
TEST(OptionsDefaults, TheDefaultsAreThoseOfThePlan) {
    static_assert(std::is_same_v<decltype(Options::backend), Backend>);
    static_assert(std::is_same_v<decltype(Options::maxTextures), uint32_t>);
    static_assert(std::is_same_v<decltype(Options::maxRequests), uint32_t>);
    static_assert(std::is_same_v<decltype(Options::maxTextureBytes), size_t>);
    static_assert(std::is_same_v<decltype(Options::enableEviction), bool>);
    static_assert(std::is_same_v<decltype(Options::maxThreads), uint32_t>);
    static_assert(std::is_same_v<decltype(Options::hardware), HardwareOptions>);
    static_assert(std::is_same_v<decltype(Options::vmm), VmmOptions>);
    const Options options;
    EXPECT_EQ(options.backend, Backend::HardwareTextures);
    EXPECT_EQ(options.maxTextures, 4096u);
    EXPECT_EQ(options.maxRequests, 8192u);
    EXPECT_EQ(options.maxTextureBytes, 0u);
    EXPECT_TRUE(options.enableEviction);
    EXPECT_EQ(options.maxThreads, 0u);
    EXPECT_EQ(options.hardware.minResidentFrames, 3u);
    EXPECT_EQ(options.vmm.maxVirtualPages, 4u * 1024u * 1024u);
    EXPECT_FALSE(options.vmm.strictPhysicalLimit);
    EXPECT_EQ(options.vmm.maxEvictedPages, 8192u);
    EXPECT_FALSE(options.vmm.enableCascades);
    EXPECT_FALSE(options.vmm.coalesceWhiteBlackTiles);
    EXPECT_FALSE(options.vmm.preloadTextures);
}

TEST_F(HipTestFixture, CustomOptions) {
    Options options;
    options.maxTextures = 128;
    options.maxRequests = 512;
    options.maxTextureBytes = 512 * 1024 * 1024;
    options.maxThreads = 4;
    
    std::unique_ptr<DemandTextureLoader> created;
    ASSERT_NO_THROW(created = std::make_unique<DemandTextureLoader>(options));
    DemandTextureLoader& loader = *created;
    EXPECT_EQ(preparedContext(loader).maxRequests, 512u);
    EXPECT_EQ(hardwareImpl(loader)->getMaxTextureMemory(), 512u * 1024u * 1024u);
}

// ============================================================================
// Texture Creation Tests
// ============================================================================

// createTexture() returns the id alone. The size of a texture is in the sampler record that the
// loader publishes on the device when the texture is resident. This helper loads the texture
// and reads that record.
static TextureSampler loadedSampler(DemandTextureLoader& loader, uint32_t id) {
    TextureSampler sampler{};
    DeviceContextBlock block;
    loader.launchPrepare(nullptr, block);
    EXPECT_TRUE(matches(block, Backend::HardwareTextures));
    const DeviceContext& context = hip_demand::deviceContext(block);
    const uint32_t count = 1;
    EXPECT_EQ(hipMemcpy(context.requests, &id, sizeof(id), hipMemcpyHostToDevice), hipSuccess);
    EXPECT_EQ(hipMemcpy(context.requestCount, &count, sizeof(count), hipMemcpyHostToDevice), hipSuccess);
    EXPECT_EQ(loadedByPass(loader, nullptr, block), 1u);
    loader.launchPrepare(nullptr, block);
    EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
    EXPECT_EQ(hipMemcpy(&sampler, context.samplers + id, sizeof(sampler), hipMemcpyDeviceToHost), hipSuccess);
    return sampler;
}

TEST_F(LoaderTestFixture, CreateTextureFromMemory) {
    auto imageData = generateTestImage(64, 64, 4);
    
    uint32_t handle = hardware_->createTextureFromMemory(
        imageData.data(), 64, 64, 4);
    
    EXPECT_EQ(handle, 0u);  // First texture
    const TextureSampler sampler = loadedSampler(*loader_, handle);
    EXPECT_EQ(sampler.width, 64u);
    EXPECT_EQ(sampler.height, 64u);
}

TEST_F(LoaderTestFixture, CreateTextureFromImageSource) {
    auto imgSource = std::make_shared<MockImageSource>(128, 128, 4);
    
    uint32_t handle = loader_->createTexture(imgSource, TextureDescriptor{});
    
    EXPECT_EQ(handle, 0u);
    // The call opened the image.
    EXPECT_TRUE(imgSource->isOpen());
    const TextureSampler sampler = loadedSampler(*loader_, handle);
    EXPECT_EQ(sampler.width, 128u);
    EXPECT_EQ(sampler.height, 128u);
}

TEST_F(LoaderTestFixture, CreateTextureFromImageSourceWithDesc) {
    auto imgSource = std::make_shared<MockImageSource>(64, 64, 3);
    
    TextureDescriptor desc;
    desc.addressMode[0] = hipAddressModeClamp;
    desc.addressMode[1] = hipAddressModeClamp;
    desc.filterMode = hipFilterModePoint;
    
    uint32_t handle = loader_->createTexture(imgSource, desc);
    
    EXPECT_EQ(handle, 0u);
    const TextureSampler sampler = loadedSampler(*loader_, handle);
    EXPECT_EQ(sampler.width, 64u);
    EXPECT_EQ(sampler.height, 64u);
    EXPECT_EQ(sampler.desc.wrapMode0, static_cast<unsigned int>(hipAddressModeClamp));
    EXPECT_EQ(sampler.desc.wrapMode1, static_cast<unsigned int>(hipAddressModeClamp));
    EXPECT_EQ(sampler.filterMode, static_cast<unsigned int>(hipFilterModePoint));
}

TEST_F(LoaderTestFixture, CreateTextureFromNullImageSource) {
    std::shared_ptr<ImageSource> nullSource = nullptr;
    
    EXPECT_THROW(loader_->createTexture(nullSource, TextureDescriptor{}), std::invalid_argument);
    // The call that threw used no id.
    EXPECT_EQ(preparedContext(*loader_).maxTextures, 0u);
}

TEST_F(LoaderTestFixture, CreateMultipleTextures) {
    std::vector<uint32_t> handles;
    
    for (int i = 0; i < 10; ++i) {
        auto imageData = generateTestImage(32, 32, 4, i * 25, 128, 255 - i * 25);
        uint32_t handle = hardware_->createTextureFromMemory(
            imageData.data(), 32, 32, 4);
        
        EXPECT_EQ(handle, static_cast<uint32_t>(i));
        handles.push_back(handle);
    }
    
    EXPECT_EQ(handles.size(), 10u);
}

TEST_F(LoaderTestFixture, CreateTextureInvalidParams) {
    // Null data
    EXPECT_THROW(hardware_->createTextureFromMemory(nullptr, 64, 64, 4), std::invalid_argument);
    
    // Zero width
    auto imageData = generateTestImage(64, 64, 4);
    EXPECT_THROW(hardware_->createTextureFromMemory(imageData.data(), 0, 64, 4), std::invalid_argument);
    
    // Zero height
    EXPECT_THROW(hardware_->createTextureFromMemory(imageData.data(), 64, 0, 4), std::invalid_argument);
    
    // Zero channels
    EXPECT_THROW(hardware_->createTextureFromMemory(imageData.data(), 64, 64, 0), std::invalid_argument);

    // No call above used an id.
    EXPECT_EQ(preparedContext(*loader_).maxTextures, 0u);
}

TEST_F(LoaderTestFixture, CreateTextureWithDescriptor) {
    auto imageData = generateTestImage(64, 64, 4);
    
    TextureDescriptor desc;
    desc.addressMode[0] = hipAddressModeClamp;
    desc.addressMode[1] = hipAddressModeClamp;
    desc.filterMode = hipFilterModePoint;
    desc.sRGB = true;
    
    uint32_t handle = hardware_->createTextureFromMemory(
        imageData.data(), 64, 64, 4, desc);
    
    EXPECT_NE(handle, InvalidTextureId);
}

// ============================================================================
// Device Context Tests
// ============================================================================

TEST_F(LoaderTestFixture, ContextOfTheFirstLaunch) {
    DeviceContextBlock block;
    loader_->launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_TRUE(matches(block, Backend::HardwareTextures));
    const DeviceContext& ctx = hip_demand::deviceContext(block);

    EXPECT_NE(ctx.textures, nullptr);
    EXPECT_NE(ctx.requests, nullptr);
    EXPECT_NE(ctx.residentFlags, nullptr);
    EXPECT_NE(ctx.requestCount, nullptr);
    EXPECT_NE(ctx.requestOverflow, nullptr);
    // The limit of the ids is the number of registered textures: this loader has none. The capacity is 64.
    EXPECT_EQ(ctx.maxTextures, 0u);
    EXPECT_EQ(ctx.maxRequests, 256u);
}

TEST_F(LoaderTestFixture, LaunchPrepare) {
    auto imageData = generateTestImage(64, 64, 4);
    hardware_->createTextureFromMemory(imageData.data(), 64, 64, 4);
    
    hipStream_t stream;
    ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
    
    // Should not throw or fail
    DeviceContextBlock block;
    loader_->launchPrepare(stream, block);

    EXPECT_TRUE(matches(block, Backend::HardwareTextures));
    EXPECT_NE(hip_demand::deviceContext(block).textures, nullptr);
    
    ASSERT_EQ(hipStreamDestroy(stream), hipSuccess) << "Failed to destroy stream";
}

// ============================================================================
// Statistics Tests
// ============================================================================

TEST_F(LoaderTestFixture, InitialStatistics) {
    EXPECT_EQ(loader_->getStatistics().numResidentTextures, 0u);
    EXPECT_EQ(loader_->getStatistics().residentTextureBytes, 0u);
    EXPECT_EQ(loader_->getStatistics().numRequests, 0u);
    EXPECT_FALSE(loader_->getStatistics().requestOverflow);
}

// ============================================================================
// Eviction Control Tests
// ============================================================================

TEST_F(LoaderTestFixture, SetMaxTextureMemory) {
    size_t newLimit = 128 * 1024 * 1024;  // 128 MB
    hardware_->setMaxTextureMemory(newLimit);
    EXPECT_EQ(hardware_->getMaxTextureMemory(), newLimit);
}

TEST_F(LoaderTestFixture, EnableDisableEviction) {
    // These should not throw
    hardware_->enableEviction(true);
    hardware_->enableEviction(false);
    hardware_->enableEviction(true);
}

TEST_F(LoaderTestFixture, UpdateEvictionPriority) {
    auto imageData = generateTestImage(64, 64, 4);
    uint32_t handle = hardware_->createTextureFromMemory(
        imageData.data(), 64, 64, 4);
    
    ASSERT_NE(handle, InvalidTextureId);
    
    // These should not throw
    hardware_->updateEvictionPriority(handle, EvictionPriority::Low);
    hardware_->updateEvictionPriority(handle, EvictionPriority::High);
    hardware_->updateEvictionPriority(handle, EvictionPriority::KeepResident);
    hardware_->updateEvictionPriority(handle, EvictionPriority::Normal);
}

// The descriptor has no field for the priority. Each texture starts with EvictionPriority::Normal,
// and updateEvictionPriority() sets the priority that decides which texture the loader evicts.
TEST_F(HipTestFixture, EvictionPriorityStartsNormalAndUpdateDecidesTheEviction) {
    enum class Change { None, KeepA, HighA, LowB };
    for (Change change : {Change::None, Change::KeepA, Change::HighA, Change::LowB}) {
        SCOPED_TRACE(testing::Message() << "change " << static_cast<int>(change));
        // Three textures of 1024 bytes each, and a budget for two of them. The loader loads A, then
        // B, then C. For C it evicts A or B.
        Options options;
        options.maxTextures = 4;
        options.maxRequests = 8;
        options.maxThreads = 1;
        options.hardware.minResidentFrames = 0;
        options.maxTextureBytes = 2048;
        options.enableEviction = true;
        DemandTextureLoader loader(options);
        const auto pixels = generateTestImage(16, 16, 4);
        const uint32_t a = hardwareImpl(loader)->createTextureFromMemory(pixels.data(), 16, 16, 4);
        const uint32_t b = hardwareImpl(loader)->createTextureFromMemory(pixels.data(), 16, 16, 4);
        const uint32_t c = hardwareImpl(loader)->createTextureFromMemory(pixels.data(), 16, 16, 4);
        const auto request = [&](uint32_t id) {
            DeviceContextBlock block;
            loader.launchPrepare(nullptr, block);
            ASSERT_TRUE(matches(block, Backend::HardwareTextures));
            const DeviceContext& context = hip_demand::deviceContext(block);
            const uint32_t count = 1;
            ASSERT_EQ(hipMemcpy(context.requests, &id, sizeof(id), hipMemcpyHostToDevice), hipSuccess);
            ASSERT_EQ(hipMemcpy(context.requestCount, &count, sizeof(count), hipMemcpyHostToDevice), hipSuccess);
            // The pass for C evicts, so the resident count does not grow there. The test examines
            // below what is resident.
            const Ticket ticket = loader.processRequests(nullptr, block);
            ASSERT_EQ(ticket.numTasksTotal(), 1);
            ASSERT_EQ(ticket.numTasksRemaining(), 0);
        };
        const auto resident = [&](uint32_t id) {
            DeviceContextBlock block;
            loader.launchPrepare(nullptr, block);
            EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
            EXPECT_TRUE(matches(block, Backend::HardwareTextures));
            hipTextureObject_t texture{};
            EXPECT_EQ(hipMemcpy(&texture, hip_demand::deviceContext(block).textures + id, sizeof(texture),
                                hipMemcpyDeviceToHost), hipSuccess);
            return texture != hipTextureObject_t{};
        };
        ASSERT_NO_FATAL_FAILURE(request(a));
        ASSERT_NO_FATAL_FAILURE(request(b));
        ASSERT_EQ(loader.getStatistics().residentTextureBytes, 2048u);
        if (change == Change::KeepA)
            hardwareImpl(loader)->updateEvictionPriority(a, EvictionPriority::KeepResident);
        if (change == Change::HighA)
            hardwareImpl(loader)->updateEvictionPriority(a, EvictionPriority::High);
        if (change == Change::LowB)
            hardwareImpl(loader)->updateEvictionPriority(b, EvictionPriority::Low);
        ASSERT_NO_FATAL_FAILURE(request(c));
        EXPECT_EQ(loader.getStatistics().numResidentTextures, 2u);
        EXPECT_EQ(loader.getStatistics().residentTextureBytes, 2048u);
        EXPECT_TRUE(resident(c));
        // With no change, A and B have the same priority, Normal: the loader evicts A, which it
        // loaded first. Each change makes the loader evict B, which it loaded after A.
        const bool evictsA = change == Change::None;
        EXPECT_EQ(resident(a), !evictsA);
        EXPECT_EQ(resident(b), evictsA);
    }
}

// ============================================================================
// Unload Tests
// ============================================================================

TEST_F(LoaderTestFixture, UnloadTexture) {
    auto imageData = generateTestImage(64, 64, 4);
    uint32_t handle = hardware_->createTextureFromMemory(
        imageData.data(), 64, 64, 4);
    
    ASSERT_NE(handle, InvalidTextureId);
    
    // Should not throw
    loader_->unloadTexture(handle);
}

TEST_F(LoaderTestFixture, UnloadAll) {
    // Create several textures
    for (int i = 0; i < 5; ++i) {
        auto imageData = generateTestImage(32, 32, 4);
        hardware_->createTextureFromMemory(imageData.data(), 32, 32, 4);
    }
    
    // Should not throw
    loader_->unloadAll();
    
    EXPECT_EQ(loader_->getStatistics().numResidentTextures, 0u);
}

// ============================================================================
// Abort Tests
// ============================================================================

// The fixture of the tests above, for the tests that abort the loader: see NoDeviceReset.
class VmmRunLoaderTestFixture : public NoDeviceReset<LoaderTestFixture> {};

TEST_F(VmmRunLoaderTestFixture, AbortLoader) {
    EXPECT_FALSE(loader_->isAborted());
    
    loader_->abort();
    
    EXPECT_TRUE(loader_->isAborted());
}

TEST_F(VmmRunLoaderTestFixture, AbortPreventsNewRequests) {
    auto imageData = generateTestImage(64, 64, 4);
    uint32_t handle = hardware_->createTextureFromMemory(
        imageData.data(), 64, 64, 4);
    
    ASSERT_NE(handle, InvalidTextureId);

    hipStream_t stream;
    ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);

    // The block of the last launch before abort(), with a request for the texture.
    DeviceContextBlock block;
    loader_->launchPrepare(stream, block);
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
    ASSERT_TRUE(matches(block, Backend::HardwareTextures));
    const DeviceContext& ctx = hip_demand::deviceContext(block);
    const uint32_t count = 1;
    ASSERT_EQ(hipMemcpy(ctx.requests, &handle, sizeof(handle), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(ctx.requestCount, &count, sizeof(count), hipMemcpyHostToDevice), hipSuccess);

    loader_->abort();

    // After abort() the pass has a complete ticket with no request, and it loads nothing.
    Ticket ticket = loader_->processRequests(stream, block);
    EXPECT_EQ(ticket.numTasksTotal(), 0);
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
    ticket.wait();
    EXPECT_EQ(loader_->getStatistics().numResidentTextures, 0u);
    
    ASSERT_EQ(hipStreamDestroy(stream), hipSuccess) << "Failed to destroy stream";
}

// ============================================================================
// Device Context Block Tests
// ============================================================================

// launchPrepare( stream, block ) and processRequests( stream, block ) of the hardware loader.
// The tests record requests as a lookup of a kernel does: they write the request list and its count
// on the device, through the pointers of the context in the block.
class HardwareBlockTest : public LoaderTestFixture {
protected:
    static constexpr unsigned char OldByte = 0xA5;

    // A block with content of before: each byte is OldByte.
    static DeviceContextBlock usedBlock() {
        DeviceContextBlock block;
        std::memset(static_cast<void*>(&block), OldByte, sizeof(block));
        return block;
    }

    uint32_t createTexture() {
        const auto imageData = generateTestImage(8, 8, 4);
        const uint32_t handle = hardware_->createTextureFromMemory(imageData.data(), 8, 8, 4);
        EXPECT_NE(handle, InvalidTextureId);
        return handle;
    }

    void prepare(DemandTextureLoader& loader, DeviceContextBlock& block) {
        loader.launchPrepare(nullptr, block);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    }

    void writeRequests(const DeviceContextBlock& block, const std::vector<uint32_t>& ids) {
        const DeviceContext& context = hip_demand::deviceContext(block);
        const uint32_t count = static_cast<uint32_t>(ids.size());
        ASSERT_LE(count, context.maxRequests);
        ASSERT_EQ(hipMemcpy(context.requests, ids.data(), ids.size() * sizeof(uint32_t), hipMemcpyHostToDevice),
                  hipSuccess);
        ASSERT_EQ(hipMemcpy(context.requestCount, &count, sizeof(count), hipMemcpyHostToDevice), hipSuccess);
    }

    uint32_t deviceRequestCount(const DeviceContextBlock& block) {
        uint32_t count = UINT32_MAX;
        EXPECT_EQ(hipMemcpy(&count, hip_demand::deviceContext(block).requestCount, sizeof(count),
                            hipMemcpyDeviceToHost), hipSuccess);
        return count;
    }

    // One texture is registered, and the device has one request for it. The loader gets a block that
    // it must refuse. Each such block here has pointers that are valid or null, so a loader that reads
    // them does no harm: it loads the texture, and the test fails.
    void expectRefused(const char* name, const DeviceContextBlock& refused, const DeviceContextBlock& own) {
        SCOPED_TRACE(name);
        ASSERT_FALSE(matches(refused, Backend::HardwareTextures));
        const uint32_t handle = createTexture();
        ASSERT_NE(handle, InvalidTextureId);
        ASSERT_NO_FATAL_FAILURE(writeRequests(own, {handle}));

        // The loader refuses the block with std::invalid_argument. The text says what the block has.
        const std::string text =
            thrownText<std::invalid_argument>([&] { loader_->processRequests(nullptr, refused); });
        EXPECT_NE(text.find("the device context block"), std::string::npos) << text;
        // The loader did not read the request count: its statistics have the count of before.
        EXPECT_EQ(loader_->getStatistics().numRequests, 0u);
        EXPECT_EQ(loader_->getStatistics().numResidentTextures, 0u);
        EXPECT_EQ(deviceRequestCount(own), 1u);
    }
};

TEST_F(HardwareBlockTest, LaunchPrepareFillsTheBlock) {
    DeviceContextBlock block = usedBlock();
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, block));

    EXPECT_EQ(block.layoutVersion, DeviceContextBlockLayoutVersion);
    EXPECT_EQ(block.backend, Backend::HardwareTextures);
    EXPECT_EQ(block.contextBytes, sizeof(DeviceContext));
    EXPECT_EQ(block.reserved, 0u);
    EXPECT_TRUE(matches(block, Backend::HardwareTextures));
    EXPECT_FALSE(matches(block, Backend::Vmm));

    // The bytes are the typed context of the loader: each pointer is set, and the two sizes are those of this
    // loader. No byte of the block of before is left: the bytes after the context are zeros.
    const DeviceContext& context = hip_demand::deviceContext(block);
    EXPECT_NE(context.residentFlags, nullptr);
    EXPECT_NE(context.textures, nullptr);
    EXPECT_NE(context.requests, nullptr);
    EXPECT_NE(context.requestCount, nullptr);
    EXPECT_NE(context.requestOverflow, nullptr);
    EXPECT_NE(context.samplers, nullptr);
    EXPECT_EQ(context.maxTextures, 0u);
    EXPECT_EQ(context.maxRequests, 256u);
    for (size_t i = sizeof(DeviceContext); i < sizeof(block.context); ++i)
        ASSERT_EQ(block.context[i], 0) << "byte " << i << " after the context";
    // The request count is that of the loader: launchPrepare() set it to zero on the device.
    EXPECT_EQ(deviceRequestCount(block), 0u);

    // The limit of the ids in the block is the number of textures that are registered at the call.
    createTexture();
    createTexture();
    block = usedBlock();
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, block));
    EXPECT_TRUE(matches(block, Backend::HardwareTextures));
    EXPECT_EQ(context.maxTextures, 2u);
    EXPECT_EQ(context.maxRequests, 256u);
    for (size_t i = sizeof(DeviceContext); i < sizeof(block.context); ++i)
        ASSERT_EQ(block.context[i], 0) << "byte " << i << " after the context";
}

// launchPrepare( stream, block ) prepares the launch: it sets the request count on the device to zero
// for the next launch.
TEST_F(HardwareBlockTest, LaunchPrepareWithABlockPreparesTheLaunch) {
    const uint32_t handle = createTexture();
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, block));
    ASSERT_NO_FATAL_FAILURE(writeRequests(block, {handle}));
    ASSERT_EQ(deviceRequestCount(block), 1u);

    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, block));
    EXPECT_EQ(deviceRequestCount(block), 0u);
}

TEST_F(HardwareBlockTest, ProcessRequestsLoadsTheRequestsOfTheBlock) {
    const uint32_t first = createTexture();
    const uint32_t second = createTexture();
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, block));
    ASSERT_NO_FATAL_FAILURE(writeRequests(block, {first, second}));

    EXPECT_EQ(loadedByPass(*loader_, nullptr, block), 2u);
    EXPECT_EQ(loader_->getStatistics().numRequests, 2u);
    EXPECT_EQ(loader_->getStatistics().numResidentTextures, 2u);

    // The next launch finds both textures resident: the device has their texture objects.
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, block));
    TextureObject objects[2]{};
    ASSERT_EQ(hipMemcpy(objects, hip_demand::deviceContext(block).textures, sizeof(objects), hipMemcpyDeviceToHost),
              hipSuccess);
    EXPECT_NE(objects[0], 0u);
    EXPECT_NE(objects[1], 0u);
}

TEST_F(HardwareBlockTest, ProcessRequestsRefusesAnEmptyBlock) {
    DeviceContextBlock own;
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, own));

    // A block of zeros, and the block of this loader with no layout version.
    DeviceContextBlock noVersion = own;
    noVersion.layoutVersion = 0;
    ASSERT_NO_FATAL_FAILURE(expectRefused("zeros", DeviceContextBlock{}, own));
    ASSERT_NO_FATAL_FAILURE(expectRefused("no layout version", noVersion, own));

    // The loader works after it refused a block: the block of the loader loads both textures.
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, own));
    ASSERT_NO_FATAL_FAILURE(writeRequests(own, {0, 1}));
    EXPECT_EQ(loadedByPass(*loader_, nullptr, own), 2u);
    EXPECT_EQ(loader_->getStatistics().numResidentTextures, 2u);
}

TEST_F(HardwareBlockTest, ProcessRequestsRefusesTheBlockOfTheOtherBackend) {
    DeviceContextBlock own;
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, own));

    // What the VMM loader fills, with an empty context.
    DeviceContextBlock vmmBlock = usedBlock();
    internal::fillBlock(vmmBlock, vmm::DeviceContext{});
    ASSERT_TRUE(matches(vmmBlock, Backend::Vmm));
    // The header of a VMM block before the context of this loader.
    DeviceContextBlock vmmHeader = own;
    vmmHeader.backend = Backend::Vmm;
    vmmHeader.contextBytes = contextBytesOf(Backend::Vmm);
    // The tag alone, and tags that name no backend.
    DeviceContextBlock vmmTag = own;
    vmmTag.backend = Backend::Vmm;
    DeviceContextBlock noTag = own;
    noTag.backend = Backend::None;
    DeviceContextBlock unknownTag = own;
    unknownTag.backend = static_cast<Backend>(3);

    ASSERT_NO_FATAL_FAILURE(expectRefused("the block of a VMM loader", vmmBlock, own));
    ASSERT_NO_FATAL_FAILURE(expectRefused("the header of a VMM block", vmmHeader, own));
    ASSERT_NO_FATAL_FAILURE(expectRefused("the tag of the VMM backend", vmmTag, own));
    ASSERT_NO_FATAL_FAILURE(expectRefused("the tag of no backend", noTag, own));
    ASSERT_NO_FATAL_FAILURE(expectRefused("a tag that names no backend", unknownTag, own));
}

TEST_F(HardwareBlockTest, ProcessRequestsRefusesAnotherLayoutVersion) {
    DeviceContextBlock own;
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, own));

    for (uint32_t version : {2u, 256u, UINT32_MAX}) {
        DeviceContextBlock other = own;
        other.layoutVersion = version;
        ASSERT_NO_FATAL_FAILURE(expectRefused(("layout version " + std::to_string(version)).c_str(), other, own));
    }
    // A client that was compiled with another size of the context.
    DeviceContextBlock otherSize = own;
    otherSize.contextBytes = sizeof(DeviceContext) + 8;
    ASSERT_NO_FATAL_FAILURE(expectRefused("another context size", otherSize, own));
}

// The field reserved is free for a later flag: the loader does not refuse a block for it.
TEST_F(HardwareBlockTest, ProcessRequestsDoesNotReadTheReservedField) {
    const uint32_t handle = createTexture();
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, block));
    ASSERT_NO_FATAL_FAILURE(writeRequests(block, {handle}));
    block.reserved = 0xFFFFFFFFu;
    EXPECT_EQ(loadedByPass(*loader_, nullptr, block), 1u);
}

// A launchPrepare( stream, block ) that throws leaves the block as the caller gave it. The next call
// fills it.
TEST_F(HardwareBlockTest, LaunchPrepareThatThrowsLeavesTheBlock) {
    const auto faults = std::make_shared<internal::HipFaultState>();
    internal::setHipFaultState(faults);
    DemandTextureLoader loader(Options{});
    internal::setHipFaultState(nullptr);

    DeviceContextBlock block = usedBlock();
    const DeviceContextBlock before = block;
    faults->fail(internal::HipOperation::PrepareLaunch, hipErrorInvalidValue);
    const std::string text = thrownText<std::runtime_error>([&] { loader.launchPrepare(nullptr, block); });
    EXPECT_TRUE(namesHipError(text, hipErrorInvalidValue)) << text;
    EXPECT_EQ(std::memcmp(&block, &before, sizeof(block)), 0);
    EXPECT_FALSE(matches(block, Backend::HardwareTextures));

    ASSERT_NO_FATAL_FAILURE(prepare(loader, block));
    EXPECT_TRUE(matches(block, Backend::HardwareTextures));
    // The context of this loader, with the defaults of Options: no byte of the block of before is left.
    const DeviceContext& context = hip_demand::deviceContext(block);
    EXPECT_NE(context.textures, nullptr);
    EXPECT_NE(context.samplers, nullptr);
    EXPECT_EQ(context.maxTextures, 0u);
    EXPECT_EQ(context.maxRequests, 8192u);
    for (size_t i = sizeof(DeviceContext); i < sizeof(block.context); ++i)
        ASSERT_EQ(block.context[i], 0) << "byte " << i << " after the context";
}

// The fixture of the block tests, for the test that aborts the loader: see NoDeviceReset.
class VmmRunHardwareBlockTest : public NoDeviceReset<HardwareBlockTest> {};

// After abort() the loader returns 0 and does not examine the block: an empty block is no error.
TEST_F(VmmRunHardwareBlockTest, AfterAbortProcessRequestsDoesNotExamineTheBlock) {
    const uint32_t handle = createTexture();
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(prepare(*loader_, block));
    ASSERT_NO_FATAL_FAILURE(writeRequests(block, {handle}));

    loader_->abort();
    Ticket ticket;
    EXPECT_NO_THROW(ticket = loader_->processRequests(nullptr, block));
    EXPECT_EQ(ticket.numTasksTotal(), 0);
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
    Ticket ofEmptyBlock;
    EXPECT_NO_THROW(ofEmptyBlock = loader_->processRequests(nullptr, DeviceContextBlock{}));
    EXPECT_EQ(ofEmptyBlock.numTasksTotal(), 0);
    EXPECT_EQ(ofEmptyBlock.numTasksRemaining(), 0);
    EXPECT_EQ(loader_->getStatistics().numRequests, 0u);
    EXPECT_EQ(loader_->getStatistics().numResidentTextures, 0u);
}

// ============================================================================
// Texture Deduplication Tests
// ============================================================================

TEST_F(LoaderTestFixture, DeduplicateSameImageSourcePointer) {
    // Same ImageSource pointer should return the same texture ID
    auto imgSource = std::make_shared<MockImageSource>(64, 64, 4);
    
    uint32_t handle1 = loader_->createTexture(imgSource, TextureDescriptor{});
    uint32_t handle2 = loader_->createTexture(imgSource, TextureDescriptor{});
    
    EXPECT_NE(handle1, InvalidTextureId);
    EXPECT_NE(handle2, InvalidTextureId);
    EXPECT_EQ(handle1, handle2);  // Same texture ID
}

TEST_F(LoaderTestFixture, DeduplicateSameContentHash) {
    // Different ImageSource objects with same content hash should return same texture ID
    const unsigned long long sharedHash = 0xDEADBEEF12345678ULL;
    
    auto imgSource1 = std::make_shared<MockImageSource>(64, 64, 4, sharedHash);
    auto imgSource2 = std::make_shared<MockImageSource>(64, 64, 4, sharedHash);
    
    // Verify they are different objects
    EXPECT_NE(imgSource1.get(), imgSource2.get());
    
    // But same hash
    EXPECT_EQ(imgSource1->getHash(), imgSource2->getHash());
    
    uint32_t handle1 = loader_->createTexture(imgSource1, TextureDescriptor{});
    uint32_t handle2 = loader_->createTexture(imgSource2, TextureDescriptor{});
    
    EXPECT_NE(handle1, InvalidTextureId);
    EXPECT_NE(handle2, InvalidTextureId);
    EXPECT_EQ(handle1, handle2);  // Same texture ID due to content hash match
}

TEST_F(LoaderTestFixture, NoDuplicateForDifferentContentHash) {
    // Different content hashes should create different textures
    auto imgSource1 = std::make_shared<MockImageSource>(64, 64, 4, 0x1111111111111111ULL);
    auto imgSource2 = std::make_shared<MockImageSource>(64, 64, 4, 0x2222222222222222ULL);
    
    uint32_t handle1 = loader_->createTexture(imgSource1, TextureDescriptor{});
    uint32_t handle2 = loader_->createTexture(imgSource2, TextureDescriptor{});
    
    EXPECT_NE(handle1, InvalidTextureId);
    EXPECT_NE(handle2, InvalidTextureId);
    EXPECT_NE(handle1, handle2);  // Different texture IDs
}

TEST_F(LoaderTestFixture, NoDuplicateForZeroHash) {
    // Zero hash (default) should not trigger content-based deduplication
    auto imgSource1 = std::make_shared<MockImageSource>(64, 64, 4, 0);  // Zero hash
    auto imgSource2 = std::make_shared<MockImageSource>(64, 64, 4, 0);  // Zero hash
    
    uint32_t handle1 = loader_->createTexture(imgSource1, TextureDescriptor{});
    uint32_t handle2 = loader_->createTexture(imgSource2, TextureDescriptor{});
    
    EXPECT_NE(handle1, InvalidTextureId);
    EXPECT_NE(handle2, InvalidTextureId);
    EXPECT_NE(handle1, handle2);  // Different texture IDs (no dedup for zero hash)
}

TEST_F(LoaderTestFixture, DeduplicateAfterPointerCheckFails) {
    // Test that content hash check works even after pointer check fails
    const unsigned long long sharedHash = 0xCAFEBABE00000001ULL;
    
    auto imgSource1 = std::make_shared<MockImageSource>(128, 128, 4, sharedHash);
    uint32_t handle1 = loader_->createTexture(imgSource1, TextureDescriptor{});
    EXPECT_NE(handle1, InvalidTextureId);
    EXPECT_EQ(handle1, 0u);
    
    // Create a different ImageSource with the same hash
    auto imgSource2 = std::make_shared<MockImageSource>(128, 128, 4, sharedHash);
    uint32_t handle2 = loader_->createTexture(imgSource2, TextureDescriptor{});
    
    // Should reuse the first texture via content hash
    EXPECT_NE(handle2, InvalidTextureId);
    EXPECT_EQ(handle2, handle1);
    
    // Now use the same pointer again - should also work (via pointer check)
    uint32_t handle3 = loader_->createTexture(imgSource2, TextureDescriptor{});
    EXPECT_NE(handle3, InvalidTextureId);
    EXPECT_EQ(handle3, handle1);
}

TEST_F(LoaderTestFixture, DeduplicateMixedImageSources) {
    // Mix of ImageSource objects with different deduplication scenarios
    const unsigned long long hash1 = 0xAAAAAAAAAAAAAAAAULL;
    const unsigned long long hash2 = 0xBBBBBBBBBBBBBBBBULL;
    
    auto srcA1 = std::make_shared<MockImageSource>(32, 32, 4, hash1);
    auto srcA2 = std::make_shared<MockImageSource>(32, 32, 4, hash1);  // Same hash as A1
    auto srcB1 = std::make_shared<MockImageSource>(32, 32, 4, hash2);
    auto srcB2 = std::make_shared<MockImageSource>(32, 32, 4, hash2);  // Same hash as B1
    auto srcC = std::make_shared<MockImageSource>(32, 32, 4, 0);       // Zero hash
    auto srcD = std::make_shared<MockImageSource>(32, 32, 4, 0);       // Zero hash (different)
    
    uint32_t hA1 = loader_->createTexture(srcA1, TextureDescriptor{});
    uint32_t hB1 = loader_->createTexture(srcB1, TextureDescriptor{});
    uint32_t hC = loader_->createTexture(srcC, TextureDescriptor{});
    uint32_t hD = loader_->createTexture(srcD, TextureDescriptor{});
    uint32_t hA2 = loader_->createTexture(srcA2, TextureDescriptor{});  // Should match A1
    uint32_t hB2 = loader_->createTexture(srcB2, TextureDescriptor{});  // Should match B1
    
    // All valid
    EXPECT_NE(hA1, InvalidTextureId);
    EXPECT_NE(hA2, InvalidTextureId);
    EXPECT_NE(hB1, InvalidTextureId);
    EXPECT_NE(hB2, InvalidTextureId);
    EXPECT_NE(hC, InvalidTextureId);
    EXPECT_NE(hD, InvalidTextureId);
    
    // A1 and A2 should match (same hash)
    EXPECT_EQ(hA1, hA2);
    
    // B1 and B2 should match (same hash)
    EXPECT_EQ(hB1, hB2);
    
    // A and B should be different
    EXPECT_NE(hA1, hB1);
    
    // C and D should be different (zero hash = no content dedup)
    EXPECT_NE(hC, hD);
    
    // We should have 4 unique texture IDs: A, B, C, D
    std::set<uint32_t> uniqueIds = {hA1, hB1, hC, hD};
    EXPECT_EQ(uniqueIds.size(), 4u);
}

}  // namespace test
}  // namespace hip_demand
