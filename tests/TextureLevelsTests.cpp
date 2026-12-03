// SPDX-License-Identifier: MIT
// The mip levels of a texture of the hardware loader. The texture has the levels of its image
// source, and the loader builds no level. Each test compares the texels on the device and the
// lookups of the device with a chain that the test makes on the host.
#include "TestUtils.h"
#include "ImageDataTestUtils.h"
#include "TextureSamplingHarness.h"
#include <DemandLoading/DeviceContext.h>
#include <DemandLoading/TextureSampler.h>
#include <ImageSource/MipMapImageSource.h>
#include <cmath>
#include <cstring>

namespace hip_demand {
namespace test {
namespace {

// The texels of the levels of one image on the host: four floats for each texel.
struct HostChain {
    unsigned int width = 0;
    unsigned int height = 0;
    std::vector<std::vector<float>> levels;

    unsigned int levelWidth(size_t level) const { return std::max(1u, width >> level); }
    unsigned int levelHeight(size_t level) const { return std::max(1u, height >> level); }
    std::array<float, 4> texel(size_t level, unsigned int x, unsigned int y) const {
        const float* data = levels.at(level).data() + (static_cast<size_t>(y) * levelWidth(level) + x) * 4;
        return {data[0], data[1], data[2], data[3]};
    }
};

// A float RGBA image source with the given number of levels. Each texel of each level has its own
// value, and no level is the average of the level before it. A float holds each value exactly.
std::shared_ptr<TypedImageSource> makeLevelsSource(unsigned int width, unsigned int height, unsigned int levels) {
    auto source = std::make_shared<TypedImageSource>();
    source->info.width = width;
    source->info.height = height;
    source->info.numChannels = 4;
    source->info.numMipLevels = levels;
    source->info.format = HIP_AD_FORMAT_FLOAT;
    source->info.isValid = true;
    for (unsigned int level = 0; level < levels; ++level) {
        const unsigned int w = std::max(1u, width >> level), h = std::max(1u, height >> level);
        std::vector<float> texels;
        for (unsigned int y = 0; y < h; ++y)
            for (unsigned int x = 0; x < w; ++x)
                texels.insert(texels.end(), {4.f * level + .125f * x, .125f * y - level,
                                             static_cast<float>(y * w + x), 1.f / (1u << level)});
        auto& pixels = source->mipPixels.emplace_back(texels.size() * sizeof(float));
        std::memcpy(pixels.data(), texels.data(), pixels.size());
    }
    source->pixels = source->mipPixels.front();
    return source;
}

// The levels that the source of the test holds.
HostChain chainOfSource(const TypedImageSource& source) {
    HostChain chain;
    chain.width = source.info.width;
    chain.height = source.info.height;
    for (const auto& pixels : source.mipPixels) {
        auto& level = chain.levels.emplace_back(pixels.size() / sizeof(float));
        std::memcpy(level.data(), pixels.data(), pixels.size());
    }
    return chain;
}

// The full chain of level 0 with a box filter: each texel is the average of the block of 2 x 2
// texels of the level before it. An odd last column or row has no texel in the next level. This is
// what a MipMapImageSource gives. The test computes it with its own code.
HostChain boxFilterChain(const HostChain& base) {
    HostChain chain = base;
    chain.levels.resize(1);
    while (chain.levelWidth(chain.levels.size() - 1) > 1 || chain.levelHeight(chain.levels.size() - 1) > 1) {
        const size_t previous = chain.levels.size() - 1;
        const unsigned int pw = chain.levelWidth(previous), ph = chain.levelHeight(previous);
        const unsigned int w = chain.levelWidth(previous + 1), h = chain.levelHeight(previous + 1);
        std::vector<float> next(static_cast<size_t>(w) * h * 4);
        for (unsigned int y = 0; y < h; ++y) {
            for (unsigned int x = 0; x < w; ++x) {
                for (unsigned int c = 0; c < 4; ++c) {
                    double sum = 0;
                    unsigned int count = 0;
                    for (unsigned int dy = 0; dy < 2 && 2 * y + dy < ph; ++dy) {
                        for (unsigned int dx = 0; dx < 2 && 2 * x + dx < pw; ++dx) {
                            sum += chain.levels[previous][(static_cast<size_t>(2 * y + dy) * pw + 2 * x + dx) * 4 + c];
                            ++count;
                        }
                    }
                    next[(static_cast<size_t>(y) * w + x) * 4 + c] = static_cast<float>(sum / count);
                }
            }
        }
        chain.levels.push_back(std::move(next));
    }
    return chain;
}

class TextureLevelsTest : public LoaderTestFixture {
protected:
    void SetUp() override {
        LoaderTestFixture::SetUp();
        if (HasFatalFailure())
            return;
        ASSERT_EQ(harness_.open(samplingModulePath()), hipSuccess);
    }
    void TearDown() override {
        EXPECT_EQ(harness_.close(), hipSuccess);
        LoaderTestFixture::TearDown();
    }

    // The point filter in the level and between the levels: a lookup at the center of a texel gives
    // that texel, with no rounding.
    static TextureDescriptor pointDescriptor() {
        TextureDescriptor desc;
        desc.filterMode = hipFilterModePoint;
        desc.mipmapFilterMode = hipFilterModePoint;
        desc.addressMode[0] = desc.addressMode[1] = hipAddressModeClamp;
        return desc;
    }

    // Registers the image, requests its texture as a launch does, and loads it.
    void load(const std::shared_ptr<ImageSource>& image, uint32_t& handle, hipTextureObject_t& texture) {
        handle = loader_->createTexture(image, pointDescriptor());
        ASSERT_NE(handle, InvalidTextureId);
        ASSERT_NO_FATAL_FAILURE(loadRegistered(handle, texture));
    }

    // Requests a texture that is registered and not resident, as a launch does, and loads it.
    void loadRegistered(uint32_t handle, hipTextureObject_t& texture) {
        loader_->launchPrepare(nullptr, block_);
        ASSERT_TRUE(matches(block_, Backend::HardwareTextures));
        const DeviceContext& context = deviceContext(block_);
        const uint32_t count = 1;
        ASSERT_EQ(hipMemcpy(context.requests, &handle, sizeof(handle), hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(context.requestCount, &count, sizeof(count), hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(loadedByPass(*loader_, nullptr, block_), 1u);
        loader_->launchPrepare(nullptr, block_);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_EQ(hipMemcpy(&texture, context.textures + handle, sizeof(texture), hipMemcpyDeviceToHost), hipSuccess);
        ASSERT_NE(texture, hipTextureObject_t{});
    }

    // The texture has the levels of the chain, with their texels, and no level after them.
    void expectLevelsOnDevice(uint32_t handle, hipTextureObject_t texture, const HostChain& chain) {
        const size_t levels = chain.levels.size();
        hipResourceDesc resource{};
        hipTextureDesc sampler{};
        ASSERT_EQ(hipGetTextureObjectResourceDesc(&resource, texture), hipSuccess);
        ASSERT_EQ(hipGetTextureObjectTextureDesc(&sampler, texture), hipSuccess);
        ASSERT_EQ(resource.resType, levels > 1 ? hipResourceTypeMipmappedArray : hipResourceTypeArray);
        size_t bytes = 0;
        for (size_t level = 0; level < levels; ++level) {
            SCOPED_TRACE(testing::Message() << "level " << level);
            hipArray_t array = resource.res.array.array;
            if (levels > 1)
                ASSERT_EQ(hipGetMipmappedArrayLevel(&array, resource.res.mipmap.mipmap,
                                                    static_cast<unsigned int>(level)), hipSuccess);
            hipChannelFormatDesc channel{};
            hipExtent extent{};
            unsigned int flags = 0;
            ASSERT_EQ(hipArrayGetInfo(&channel, &extent, &flags, array), hipSuccess);
            ASSERT_EQ(extent.width, chain.levelWidth(level));
            ASSERT_EQ(extent.height, chain.levelHeight(level));
            const size_t rowBytes = static_cast<size_t>(chain.levelWidth(level)) * 4 * sizeof(float);
            std::vector<float> texels(chain.levels[level].size());
            ASSERT_EQ(hipMemcpy2DFromArray(texels.data(), rowBytes, array, 0, 0, rowBytes, chain.levelHeight(level),
                                           hipMemcpyDeviceToHost), hipSuccess);
            EXPECT_EQ(texels, chain.levels[level]);
            bytes += texels.size() * sizeof(float);
        }
        if (levels > 1) {
            EXPECT_FLOAT_EQ(sampler.minMipmapLevelClamp, 0);
            EXPECT_FLOAT_EQ(sampler.maxMipmapLevelClamp, static_cast<float>(levels - 1));
            hipArray_t extra{};
            EXPECT_NE(hipGetMipmappedArrayLevel(&extra, resource.res.mipmap.mipmap, static_cast<unsigned int>(levels)),
                      hipSuccess) << "The texture has a level that the image source does not have";
        }
        EXPECT_EQ(loader_->getStatistics().residentTextureBytes, bytes);
        // The sampler record: the lookups tex2DCubic() and tex2DGradLinearMip() take the number of
        // levels from it.
        TextureSampler record{};
        ASSERT_EQ(hipMemcpy(&record, deviceContext(block_).samplers + handle, sizeof(record),
                            hipMemcpyDeviceToHost), hipSuccess);
        EXPECT_EQ(record.desc.isInitialized, 1u);
        EXPECT_EQ(record.desc.numMipLevels, levels);
        EXPECT_EQ(record.width, chain.width);
        EXPECT_EQ(record.height, chain.height);
    }

    // Lookups at the center of each texel of each level, with tex2DLod(), tex2DGrad() and
    // tex2DGradLinearMip(). Each one gives the texel of the chain. A lookup beyond the last level
    // gives the texel of the last level.
    void expectLookups(uint32_t handle, const HostChain& chain) {
        const size_t levels = chain.levels.size();
        std::vector<SamplingInput> inputs;
        std::vector<std::array<float, 4>> expected;
        // The levels of the chain, and three LODs after the last level.
        for (size_t lod = 0; lod < levels + 3; ++lod) {
            const size_t level = std::min(lod, levels - 1);
            const unsigned int w = chain.levelWidth(level), h = chain.levelHeight(level);
            for (unsigned int y = 0; y < h; ++y) {
                for (unsigned int x = 0; x < w; ++x) {
                    for (SamplingPath path : {SamplingPath::Lod, SamplingPath::Gradient, SamplingPath::LinearMip}) {
                        SamplingInput input;
                        input.textureId = handle;
                        input.path = path;
                        input.u = (x + .5f) / w;
                        input.v = (y + .5f) / h;
                        // For LinearMip, lod is the anisotropy of the footprint: 1 is isotropic.
                        input.lod = path == SamplingPath::LinearMip ? 1.f : static_cast<float>(lod);
                        // A footprint of 2^lod texels of level 0 in each direction.
                        input.ddx = make_float2(std::ldexp(1.f, static_cast<int>(lod)) / chain.width, 0);
                        input.ddy = make_float2(0, std::ldexp(1.f, static_cast<int>(lod)) / chain.height);
                        inputs.push_back(input);
                        expected.push_back(chain.texel(level, x, y));
                    }
                }
            }
        }
        for (size_t first = 0; first < inputs.size(); first += TextureSamplingHarness::MaxSamples) {
            const size_t count = std::min<size_t>(TextureSamplingHarness::MaxSamples, inputs.size() - first);
            const std::vector<SamplingInput> batch(inputs.begin() + first, inputs.begin() + first + count);
            std::vector<SamplingResult> results;
            ASSERT_EQ(harness_.sample(block_, batch, results), hipSuccess);
            ASSERT_EQ(results.size(), count);
            for (size_t i = 0; i < count; ++i) {
                const SamplingInput& input = batch[i];
                SCOPED_TRACE(testing::Message() << "path=" << static_cast<int>(input.path) << " u=" << input.u
                                                << " v=" << input.v << " footprint=" << input.ddx.x * chain.width);
                EXPECT_EQ(results[i].resident, 1u);
                const float4 value = results[i].value;
                EXPECT_EQ((std::array<float, 4>{value.x, value.y, value.z, value.w}), expected[first + i]);
            }
        }
    }

    TextureSamplingHarness harness_;
    // The block of the last launchPrepare() of load(): the block of the launch that follows.
    DeviceContextBlock block_;
};

// An image with one level: a texture with one level. Each LOD reads level 0.
TEST_F(TextureLevelsTest, ImageWithOneLevelGivesOneLevel) {
    for (const auto& size : {std::pair{8u, 8u}, {5u, 3u}, {1u, 1u}}) {
        SCOPED_TRACE(testing::Message() << size.first << " x " << size.second);
        const auto source = makeLevelsSource(size.first, size.second, 1);
        const HostChain chain = chainOfSource(*source);
        ASSERT_EQ(chain.levels.size(), 1u);
        uint32_t handle = InvalidTextureId;
        hipTextureObject_t texture{};
        ASSERT_NO_FATAL_FAILURE(load(source, handle, texture));
        ASSERT_NO_FATAL_FAILURE(expectLevelsOnDevice(handle, texture, chain));
        ASSERT_NO_FATAL_FAILURE(expectLookups(handle, chain));
        EXPECT_EQ(source->readLevels, (std::vector<unsigned int>{0}));
        loader_->unloadTexture(handle);
        EXPECT_EQ(loader_->getStatistics().residentTextureBytes, 0u);
    }
}

// An image with the full chain: the texture has each level of the image. No level of this image is
// the average of the level before it, so a level that the loader built would differ.
TEST_F(TextureLevelsTest, ImageWithLevelsGivesEachLevel) {
    for (const auto& size : {std::pair{8u, 8u}, {5u, 3u}}) {
        SCOPED_TRACE(testing::Message() << size.first << " x " << size.second);
        const unsigned int levels = calculateNumMipLevels(size.first, size.second);
        const auto source = makeLevelsSource(size.first, size.second, levels);
        const HostChain chain = chainOfSource(*source);
        ASSERT_EQ(chain.levels.size(), levels);
        uint32_t handle = InvalidTextureId;
        hipTextureObject_t texture{};
        ASSERT_NO_FATAL_FAILURE(load(source, handle, texture));
        ASSERT_NO_FATAL_FAILURE(expectLevelsOnDevice(handle, texture, chain));
        ASSERT_NO_FATAL_FAILURE(expectLookups(handle, chain));
        std::vector<unsigned int> reads;
        for (unsigned int level = 0; level < levels; ++level)
            reads.push_back(level);
        EXPECT_EQ(source->readLevels, reads);
        loader_->unloadTexture(handle);
        EXPECT_EQ(loader_->getStatistics().residentTextureBytes, 0u);
    }
}

// An image with one level in a MipMapImageSource: the texture has the chain of the wrapper, which
// is the box filter of the image. The loader reads level 0 of the image one time, through the
// wrapper.
TEST_F(TextureLevelsTest, ImageInAMipMapImageSourceGivesTheChainOfTheWrapper) {
    for (const auto& size : {std::pair{8u, 8u}, {5u, 3u}}) {
        SCOPED_TRACE(testing::Message() << size.first << " x " << size.second);
        const auto source = makeLevelsSource(size.first, size.second, 1);
        const HostChain chain = boxFilterChain(chainOfSource(*source));
        ASSERT_EQ(chain.levels.size(), calculateNumMipLevels(size.first, size.second));
        const std::shared_ptr<ImageSource> wrapped = createMipMapImageSource(source);
        ASSERT_NE(wrapped, source);
        uint32_t handle = InvalidTextureId;
        hipTextureObject_t texture{};
        ASSERT_NO_FATAL_FAILURE(load(wrapped, handle, texture));
        ASSERT_NO_FATAL_FAILURE(expectLevelsOnDevice(handle, texture, chain));
        ASSERT_NO_FATAL_FAILURE(expectLookups(handle, chain));
        EXPECT_EQ(source->readLevels, (std::vector<unsigned int>{0}));
        loader_->unloadTexture(handle);
        EXPECT_EQ(loader_->getStatistics().residentTextureBytes, 0u);
    }
}

// An image with a part of the chain: two or more levels, and not down to 1 x 1. The texture has
// exactly the levels of the image. The loader builds no level after them, and it reads no level
// that the image does not have. A lookup beyond the last level reads the last level.
TEST_F(TextureLevelsTest, ImageWithAPartOfTheChainGivesExactlyItsLevels) {
    struct Case { unsigned int width, height, levels; };
    // 8 x 8 has 4 levels in full, 16 x 4 has 5, and 5 x 3 has 3.
    for (const Case& c : {Case{8, 8, 2}, Case{8, 8, 3}, Case{16, 4, 2}, Case{16, 4, 4}, Case{5, 3, 2}}) {
        SCOPED_TRACE(testing::Message() << c.width << " x " << c.height << ", " << c.levels << " levels");
        ASSERT_LT(c.levels, calculateNumMipLevels(c.width, c.height));
        const auto source = makeLevelsSource(c.width, c.height, c.levels);
        const HostChain chain = chainOfSource(*source);
        ASSERT_EQ(chain.levels.size(), c.levels);
        uint32_t handle = InvalidTextureId;
        hipTextureObject_t texture{};
        ASSERT_NO_FATAL_FAILURE(load(source, handle, texture));
        ASSERT_NO_FATAL_FAILURE(expectLevelsOnDevice(handle, texture, chain));
        ASSERT_NO_FATAL_FAILURE(expectLookups(handle, chain));
        std::vector<unsigned int> reads;
        for (unsigned int level = 0; level < c.levels; ++level)
            reads.push_back(level);
        EXPECT_EQ(source->readLevels, reads);

        // The same levels after an unload and a new load of the same id.
        loader_->unloadTexture(handle);
        EXPECT_EQ(loader_->getStatistics().residentTextureBytes, 0u);
        ASSERT_NO_FATAL_FAILURE(loadRegistered(handle, texture));
        ASSERT_NO_FATAL_FAILURE(expectLevelsOnDevice(handle, texture, chain));
        loader_->unloadTexture(handle);
    }
}

// An image source that names more levels than the full chain of its size: the texture has the full
// chain. The loader reads no level after it.
TEST_F(TextureLevelsTest, ImageThatNamesMoreLevelsThanTheFullChainGivesTheFullChain) {
    const auto source = makeLevelsSource(4, 4, 3);
    const HostChain chain = chainOfSource(*source);
    source->info.numMipLevels = 7;
    uint32_t handle = InvalidTextureId;
    hipTextureObject_t texture{};
    ASSERT_NO_FATAL_FAILURE(load(source, handle, texture));
    ASSERT_NO_FATAL_FAILURE(expectLevelsOnDevice(handle, texture, chain));
    ASSERT_NO_FATAL_FAILURE(expectLookups(handle, chain));
    EXPECT_EQ(source->readLevels, (std::vector<unsigned int>{0, 1, 2}));
}

// Pixels in memory have one level: the texture has one level, for each size.
TEST_F(TextureLevelsTest, PixelsInMemoryGiveOneLevel) {
    const std::vector<uint8_t> pixels = generateGradientImage(8, 4, 4);
    const uint32_t handle = hardware_->createTextureFromMemory(pixels.data(), 8, 4, 4, pointDescriptor());
    DeviceContextBlock block;
    loader_->launchPrepare(nullptr, block);
    ASSERT_TRUE(matches(block, Backend::HardwareTextures));
    const DeviceContext& context = deviceContext(block);
    const uint32_t count = 1;
    ASSERT_EQ(hipMemcpy(context.requests, &handle, sizeof(handle), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(context.requestCount, &count, sizeof(count), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(loadedByPass(*loader_, nullptr, block), 1u);
    loader_->launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    hipTextureObject_t texture{};
    ASSERT_EQ(hipMemcpy(&texture, context.textures + handle, sizeof(texture), hipMemcpyDeviceToHost), hipSuccess);
    hipResourceDesc resource{};
    ASSERT_EQ(hipGetTextureObjectResourceDesc(&resource, texture), hipSuccess);
    EXPECT_EQ(resource.resType, hipResourceTypeArray);
    EXPECT_EQ(loader_->getStatistics().residentTextureBytes, pixels.size());
    TextureSampler record{};
    ASSERT_EQ(hipMemcpy(&record, context.samplers + handle, sizeof(record), hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(record.desc.numMipLevels, 1u);
}

} // namespace
} // namespace test
} // namespace hip_demand
