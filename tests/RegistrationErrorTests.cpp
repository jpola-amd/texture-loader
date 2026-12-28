// SPDX-License-Identifier: MIT
#include "TestUtils.h"
#include "ImageDataTestUtils.h"
#include "TextureSamplingHarness.h"
#include "TicketTestUtils.h"
#include <DemandLoading/Internal/HipCalls.h>
#include <ImageSource/ImageSource.h>
#include <ImageSource/MipMapImageSource.h>
#include <ImageSource/TextureInfo.h>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

namespace hip_demand {
namespace test {
namespace {
using internal::HipOperation;
using internal::HipFaultState;

class RegistrationSource : public ImageSource {
public:
    RegistrationSource() {
        info.width = info.height = 2;
        info.numChannels = 4;
        info.numMipLevels = 1;
        info.isValid = true;
        pixels.fill(63);
    }
    void open(TextureInfo* output) override {
        ++opens;
        if (throwOpen) throw std::runtime_error("Injected source open failure");
        if (throwAllocation) throw std::bad_alloc();
        if (throwNonstandard) throw 7;
        opened = !failOpen;
        if (output) *output = info;
    }
    void close() override { opened = false; }
    bool isOpen() const override { return opened; }
    const TextureInfo& getInfo() const override {
        ++infoCalls;
        if (throwInfoAfterRead && reads > 0) throw std::runtime_error("Injected source info failure");
        return info;
    }
    bool readMipLevel(char* dest, unsigned int mip, unsigned int width,
                      unsigned int height, hipStream_t = nullptr) override {
        ++reads;
        // 2 x 2 texels. With info.numMipLevels = 2 the image has the level 1 x 1 too.
        const unsigned int side = mip == 0 ? 2 : 1;
        if (failRead || static_cast<int>(mip) == failLevel) {
            switch (failure) {
            case Failure::ThrowsRuntimeError: throw std::runtime_error("Injected source read failure");
            case Failure::ThrowsBadAlloc: throw std::bad_alloc();
            case Failure::ThrowsInt: throw 7;
            case Failure::ReturnsFalse: break;
            }
            return false;
        }
        if (mip >= info.numMipLevels || mip > 1 || width != side || height != side) return false;
        std::memcpy(dest, pixels.data(), side * side * 4);
        return true;
    }
    bool readTile(char*, unsigned int, const Tile&, hipStream_t) override { return false; }
    bool readBaseColor(float4&) override { return false; }
    unsigned long long getNumBytesRead() const override { return reads * pixels.size(); }
    double getTotalReadTime() const override { return 0; }
    unsigned long long getHash(hipStream_t = nullptr) const override {
        ++hashCalls;
        if (throwHash) throw std::runtime_error("Injected source hash failure");
        return hash;
    }
    TextureInfo info;
    std::array<unsigned char, 16> pixels;
    unsigned long long hash = 0;
    bool opened = false, failOpen = false, failRead = false;
    bool throwOpen = false, throwHash = false, throwAllocation = false, throwNonstandard = false;
    // What a read that fails does. failRead makes each read fail, and failLevel the read of one level.
    enum class Failure { ReturnsFalse, ThrowsRuntimeError, ThrowsBadAlloc, ThrowsInt };
    Failure failure = Failure::ReturnsFalse;
    int failLevel = -1;
    // getInfo() throws after the first read: the load asks for the number of the levels then.
    bool throwInfoAfterRead = false;
    unsigned int reads = 0;
    // The calls of open(), of getInfo() and of getHash().
    unsigned int opens = 0;
    mutable unsigned int infoCalls = 0;
    mutable unsigned int hashCalls = 0;
};

struct ScopedFaults {
    std::shared_ptr<HipFaultState> state = std::make_shared<HipFaultState>();
    ScopedFaults() { internal::setHipFaultState(state); }
    ~ScopedFaults() { internal::setHipFaultState(nullptr); }
};

Options smallOptions(size_t capacity = 4) {
    Options options;
    options.maxTextures = static_cast<uint32_t>(capacity);
    options.maxRequests = 8;
    options.maxThreads = 2;
    options.enableEviction = false;
    return options;
}

// The descriptor of the tests: the point filter. The image of RegistrationSource has one level, so its
// texture has one level.
TextureDescriptor singleLevel() {
    TextureDescriptor desc;
    desc.filterMode = hipFilterModePoint;
    return desc;
}

// An image source with the two levels of 2 x 2 texels (mipmapped), or with one level.
std::shared_ptr<RegistrationSource> sourceWithLevels(bool mipmapped) {
    auto source = std::make_shared<RegistrationSource>();
    source->info.numMipLevels = mipmapped ? 2 : 1;
    return source;
}

// Prepares a launch, and writes the requests on the device as the lookups of that launch record them. The block
// is that of the launch.
void recordRequests(DemandTextureLoader& loader, const std::vector<uint32_t>& ids, DeviceContextBlock& block) {
    loader.launchPrepare(nullptr, block);
    ASSERT_TRUE(matches(block, Backend::HardwareTextures));
    const DeviceContext& context = deviceContext(block);
    const uint32_t count = static_cast<uint32_t>(ids.size());
    ASSERT_LE(count, context.maxRequests);
    ASSERT_EQ(hipMemcpy(context.requests, ids.data(), ids.size() * sizeof(uint32_t), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(context.requestCount, &count, sizeof(count), hipMemcpyHostToDevice), hipSuccess);
}

// One launch with these requests, its request pass, and the launchPrepare() of the next launch. The block is
// then that of the next launch.
void request(DemandTextureLoader& loader, const std::vector<uint32_t>& ids, size_t expected, DeviceContextBlock& block) {
    ASSERT_NO_FATAL_FAILURE(recordRequests(loader, ids, block));
    ASSERT_EQ(loadedByPass(loader, nullptr, block), expected);
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
}

void request(DemandTextureLoader& loader, const std::vector<uint32_t>& ids, size_t expected) {
    DeviceContextBlock block;
    request(loader, ids, expected, block);
}

hipTextureObject_t textureObject(const DeviceContextBlock& block, uint32_t id);

// request() for a pass that can evict. The resident count does not grow by the number of the loads then. So
// the function examines each texture of the requests: the pass loaded it when the device has its texture
// object after the next launchPrepare(). The block is then that of the next launch.
void requestWithEviction(DemandTextureLoader& loader, const std::vector<uint32_t>& ids, DeviceContextBlock& block) {
    ASSERT_NO_FATAL_FAILURE(recordRequests(loader, ids, block));
    const Ticket ticket = loader.processRequests(nullptr, block);
    ASSERT_EQ(ticket.numTasksTotal(), static_cast<int>(ids.size()));
    ASSERT_EQ(ticket.numTasksRemaining(), 0);
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    for (const uint32_t id : ids)
        ASSERT_NE(textureObject(block, id), hipTextureObject_t{}) << "the pass did not load the texture " << id;
}

// A request pass that must throw std::runtime_error. Gives the text of the exception, and the block of the
// next launch.
void requestThrows(DemandTextureLoader& loader, const std::vector<uint32_t>& ids, std::string& text,
                   DeviceContextBlock& block) {
    ASSERT_NO_FATAL_FAILURE(recordRequests(loader, ids, block));
    text = thrownText<std::runtime_error>([&] { loader.processRequests(nullptr, block); });
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
}

// The texture object of an id in the table of the device, read through a block of the loader. The call makes
// no launchPrepare(): the table has what the last launchPrepare() of the loader uploaded.
hipTextureObject_t textureObject(const DeviceContextBlock& block, uint32_t id) {
    hipTextureObject_t object = 0;
    EXPECT_TRUE(matches(block, Backend::HardwareTextures));
    EXPECT_EQ(hipMemcpy(&object, deviceContext(block).textures + id, sizeof(object), hipMemcpyDeviceToHost), hipSuccess);
    return object;
}

// createTexture() returns the id alone. No struct with a "valid" field and an error code exists.
TEST(RegistrationResult, CreateTextureReturnsTheId) {
    static_assert(std::is_same_v<
        decltype(std::declval<DemandTextureLoader&>().createTexture(std::shared_ptr<ImageSource>{}, TextureDescriptor{})),
        uint32_t>);
    // The two functions that only the hardware implementation has.
    static_assert(std::is_same_v<
        decltype(std::declval<hardware::DemandTextureLoaderImpl&>().createTexture(std::string{})), uint32_t>);
    static_assert(std::is_same_v<
        decltype(std::declval<hardware::DemandTextureLoaderImpl&>().createTextureFromMemory(nullptr, 0, 0, 0)), uint32_t>);
    EXPECT_EQ(InvalidTextureId, UINT32_MAX);
}

TEST(RegistrationResult, FaultRulesValidateAndCountEveryInvocation) {
    HipFaultState state;
    EXPECT_THROW(state.fail(HipOperation::Upload, hipSuccess), std::invalid_argument);
    EXPECT_THROW(state.fail(HipOperation::Upload, hipErrorUnknown, 0), std::invalid_argument);
    state.fail(HipOperation::Upload, hipErrorOutOfMemory, 2);
    state.fail(HipOperation::Upload, hipErrorInvalidValue, 3);
    EXPECT_EQ(state.before(HipOperation::Upload), hipSuccess);
    EXPECT_EQ(state.before(HipOperation::Upload), hipErrorOutOfMemory);
    EXPECT_EQ(state.before(HipOperation::Upload), hipErrorInvalidValue);
    EXPECT_EQ(state.before(HipOperation::Upload), hipSuccess);
}

class RegistrationCapacity : public HipTestFixture,
                             public testing::WithParamInterface<std::tuple<int, size_t>> {};

TEST_P(RegistrationCapacity, AFullLoaderThrowsAndHasNoIdForAKnownImage) {
    const auto [kind, capacity] = GetParam();
    DemandTextureLoader loader(smallOptions(capacity));
    std::vector<std::shared_ptr<RegistrationSource>> sources;
    std::array<unsigned char, 4> pixel{63, 127, 191, 255};
    for (size_t i = 0; i < capacity; ++i) {
        SCOPED_TRACE(i + 1);
        uint32_t id = InvalidTextureId;
        if (kind == 0) {
            id = hardwareImpl(loader)->createTexture("registration-missing-" + std::to_string(i), singleLevel());
        } else if (kind == 1) {
            sources.push_back(std::make_shared<RegistrationSource>());
            id = loader.createTexture(sources.back(), singleLevel());
        } else {
            id = hardwareImpl(loader)->createTextureFromMemory(pixel.data(), 1, 1, 4, singleLevel());
        }
        ASSERT_EQ(id, i);
    }
    // The limit is std::runtime_error, and a call that throws uses no id: each next call throws too.
    for (int repeat = 0; repeat < 3; ++repeat) {
        if (kind == 0)
            EXPECT_THROW(hardwareImpl(loader)->createTexture("one-too-many"), std::runtime_error);
        else if (kind == 1)
            EXPECT_THROW(loader.createTexture(std::make_shared<RegistrationSource>(), TextureDescriptor{}), std::runtime_error);
        else
            EXPECT_THROW(hardwareImpl(loader)->createTextureFromMemory(pixel.data(), 1, 1, 4), std::runtime_error);
    }
    // A full loader throws for a file name and for a source that it has too: each call needs a new id.
    if (kind == 0)
        EXPECT_THROW(hardwareImpl(loader)->createTexture("registration-missing-0", singleLevel()), std::runtime_error);
    else if (kind == 1)
        EXPECT_THROW(loader.createTexture(sources.front(), singleLevel()), std::runtime_error);
    EXPECT_EQ(preparedContext(loader).maxTextures, capacity);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 0u);
}

INSTANTIATE_TEST_SUITE_P(AllOverloads, RegistrationCapacity,
    testing::Combine(testing::Values(0, 1, 2), testing::Values(size_t{1}, size_t{7}, size_t{4096})));

class RegistrationErrors : public HipTestFixture {};

TEST_F(RegistrationErrors, InvalidOptionsThrowBeforeHip) {
    ScopedFaults faults;
    // The two fields have 32 bits. A value above UINT32_MAX cannot be given, so 0 is the one
    // value that the constructor refuses.
    static_assert(std::is_same_v<decltype(Options::maxTextures), uint32_t>);
    static_assert(std::is_same_v<decltype(Options::maxRequests), uint32_t>);
    for (bool textures : {false, true}) {
        SCOPED_TRACE(textures ? "maxTextures=0" : "maxRequests=0");
        auto options = smallOptions();
        (textures ? options.maxTextures : options.maxRequests) = 0;
        const std::string text = thrownText<std::invalid_argument>([&] { DemandTextureLoader loader(options); });
        EXPECT_NE(text.find(textures ? "Options::maxTextures" : "Options::maxRequests"), std::string::npos) << text;
    }
    // The constructor refused each of them before its first HIP call.
    EXPECT_TRUE(faults.state->records().empty());
}

// The hardware implementation takes options with the tag of the hardware backend only. It refuses
// the tag of the VMM backend, no backend, and a value that names no backend, before its first HIP
// call. The one class selects the implementation by the tag, so it gives this implementation no
// other tag: the test makes the implementation alone. LoaderClassTest has the tags of the class.
TEST_F(RegistrationErrors, OptionsOfAnotherBackendThrowBeforeHip) {
    ScopedFaults faults;
    for (Backend backend : {Backend::Vmm, Backend::None, static_cast<Backend>(7)}) {
        SCOPED_TRACE(testing::Message() << "backend " << static_cast<uint32_t>(backend));
        auto options = smallOptions();
        options.backend = backend;
        const std::string text =
            thrownText<std::invalid_argument>([&] { hardware::DemandTextureLoaderImpl loader(options); });
        EXPECT_NE(text.find("Options::backend"), std::string::npos) << text;
        EXPECT_NE(text.find("Backend::HardwareTextures"), std::string::npos) << text;

        // The tag comes first: the text names the tag also when another field is wrong.
        options.maxTextures = 0;
        const std::string first =
            thrownText<std::invalid_argument>([&] { hardware::DemandTextureLoaderImpl loader(options); });
        EXPECT_NE(first.find("Options::backend"), std::string::npos) << first;
    }
    EXPECT_TRUE(faults.state->records().empty());

    // The control: the same options with the tag of the hardware backend make the implementation.
    auto options = smallOptions();
    ASSERT_EQ(options.backend, Backend::HardwareTextures);
    EXPECT_NO_THROW(hardware::DemandTextureLoaderImpl loader(options));
    EXPECT_FALSE(faults.state->records().empty());
}

// Three textures of 16 bytes each, loaded one after the other. With a budget the loader evicts for
// each load. With the budget 0 it evicts nothing: 0 is "no limit", and it is the default.
TEST_F(RegistrationErrors, ABudgetOfZeroBytesIsNoLimit) {
    EXPECT_EQ(Options{}.maxTextureBytes, 0u);
    struct Case { size_t budget; size_t resident; };
    for (const Case& expected : {Case{0, 3}, Case{16, 1}, Case{32, 2}, Case{SIZE_MAX, 3}}) {
        SCOPED_TRACE(testing::Message() << "maxTextureBytes " << expected.budget);
        auto options = smallOptions();
        options.enableEviction = true;
        options.hardware.minResidentFrames = 0;
        options.maxTextureBytes = expected.budget;
        DemandTextureLoader loader(options);
        EXPECT_EQ(hardwareImpl(loader)->getMaxTextureMemory(), expected.budget);
        for (int i = 0; i < 3; ++i) {
            const uint32_t id = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
            DeviceContextBlock block;
            ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {id}, block));
        }
        EXPECT_EQ(loader.getStatistics().numResidentTextures, expected.resident);
        EXPECT_EQ(loader.getStatistics().residentTextureBytes, 16u * expected.resident);
    }
}

// The hardware loader ignores Options::vmm. It does not examine the group: a value that the VMM
// loader refuses is no error. And no field of the group changes what the loader does: the eviction
// is the same with each field set to another value.
TEST_F(RegistrationErrors, TheHardwareLoaderIgnoresTheVmmOptions) {
    for (bool changed : {false, true}) {
        SCOPED_TRACE(changed ? "Options::vmm with other values" : "Options::vmm with its defaults");
        auto options = smallOptions();
        options.enableEviction = true;
        options.hardware.minResidentFrames = 0;
        options.maxTextureBytes = 16;  // One texture.
        if (changed) {
            options.vmm.maxVirtualPages = 0;         // The VMM loader refuses 0.
            options.vmm.strictPhysicalLimit = true;  // The VMM loader then maps nothing beyond the budget.
            options.vmm.maxEvictedPages = 0;         // In the VMM loader, 0 turns the eviction off.
            options.vmm.enableCascades = true;
            options.vmm.coalesceWhiteBlackTiles = true;
            options.vmm.preloadTextures = true;
        }
        std::unique_ptr<DemandTextureLoader> created;
        ASSERT_NO_THROW(created = std::make_unique<DemandTextureLoader>(options));
        DemandTextureLoader& loader = *created;
        const uint32_t a = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
        const uint32_t b = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
        // No lookup before the first launch finds a resident texture: nothing was preloaded.
        EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
        DeviceContextBlock block;
        ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {a}, block));
        ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {b}, block));
        // The load of b evicted a.
        EXPECT_EQ(loader.getStatistics().numResidentTextures, 1u);
        EXPECT_EQ(loader.getStatistics().residentTextureBytes, 16u);
        EXPECT_EQ(textureObject(block, a), hipTextureObject_t{});
        EXPECT_NE(textureObject(block, b), hipTextureObject_t{});
    }
}

TEST_F(RegistrationErrors, InitializationHipErrorThrowsRuntimeErrorWithTheHipError) {
    ScopedFaults faults;
    faults.state->fail(HipOperation::GetDevice, hipErrorInvalidDevice);
    const std::string text = thrownText<std::runtime_error>([] { DemandTextureLoader loader(smallOptions()); });
    EXPECT_TRUE(namesHipError(text, hipErrorInvalidDevice)) << text;
    ASSERT_EQ(faults.state->records().size(), 1u);
    EXPECT_EQ(faults.state->records().front().error, hipErrorInvalidDevice);
}

TEST_F(RegistrationErrors, InvalidDataMetadataAndDescriptorsDoNotConsumeCapacity) {
    DemandTextureLoader loader(smallOptions(1));
    unsigned char pixel[4]{};
    EXPECT_THROW(loader.createTexture(std::shared_ptr<ImageSource>{}, TextureDescriptor{}), std::invalid_argument);
    EXPECT_THROW(hardwareImpl(loader)->createTexture(""), std::invalid_argument);
    EXPECT_THROW(hardwareImpl(loader)->createTexture(std::string("bad\0name", 8)), std::invalid_argument);
    EXPECT_THROW(hardwareImpl(loader)->createTextureFromMemory(nullptr, 1, 1, 4), std::invalid_argument);
    for (const auto& dimensions : {std::array<int, 3>{0, 1, 1}, {-1, 1, 1}, {1, 0, 1},
                                  {1, -1, 1}, {1, 1, 0}, {1, 1, 5}, {INT32_MAX, INT32_MAX, 4}}) {
        SCOPED_TRACE(testing::Message() << dimensions[0] << "x" << dimensions[1] << "x" << dimensions[2]);
        EXPECT_THROW(hardwareImpl(loader)->createTextureFromMemory(pixel, dimensions[0], dimensions[1], dimensions[2]),
                     std::invalid_argument);
    }
    for (int invalid = 0; invalid < 7; ++invalid) {
        SCOPED_TRACE(testing::Message() << "metadata " << invalid);
        auto source = std::make_shared<RegistrationSource>();
        switch (invalid) {
        case 0: source->info.width = 0; break;
        case 1: source->info.height = UINT32_MAX; break;
        case 2: source->info.numChannels = 5; break;
        case 3: source->info.isValid = false; break;
        case 4: source->info.format = static_cast<hipArray_Format>(-1); break;
        case 5: source->info.width = source->info.height = INT32_MAX; break;
        case 6:
            source->info.width = source->info.height = INT32_MAX;
            source->info.format = HIP_AD_FORMAT_FLOAT;
            break;
        }
        EXPECT_THROW(loader.createTexture(source, TextureDescriptor{}), std::invalid_argument);
    }
    for (int invalid = 0; invalid < 3; ++invalid) {
        SCOPED_TRACE(testing::Message() << "descriptor " << invalid);
        TextureDescriptor desc;
        if (invalid == 0) desc.filterMode = static_cast<hipTextureFilterMode>(-1);
        if (invalid == 1) desc.mipmapFilterMode = static_cast<hipTextureFilterMode>(-1);
        if (invalid == 2) desc.addressMode[1] = static_cast<hipTextureAddressMode>(-1);
        EXPECT_THROW(hardwareImpl(loader)->createTexture("lazy", desc), std::invalid_argument);
        EXPECT_THROW(loader.createTexture(std::make_shared<RegistrationSource>(), desc), std::invalid_argument);
        EXPECT_THROW(hardwareImpl(loader)->createTextureFromMemory(pixel, 1, 1, 4, desc), std::invalid_argument);
    }
    // No call above used the one id of this loader.
    EXPECT_EQ(preparedContext(loader).maxTextures, 0u);
    EXPECT_EQ(hardwareImpl(loader)->createTextureFromMemory(pixel, 1, 1, 4), 0u);
}

// A wrong descriptor: an address mode or a filter mode that HIP does not name. Each function that
// takes a descriptor examines it first, and throws std::invalid_argument with the name of the field. The call registers nothing, uses no id, does
// not open the image, and makes no HIP call.
TEST_F(RegistrationErrors, WrongDescriptorIsRefusedFirstAndUsesNoId) {
    struct Wrong {
        const char* field;
        TextureDescriptor desc;
    };
    std::vector<Wrong> cases;
    const auto add = [&cases](const char* field, void (*change)(TextureDescriptor&)) {
        TextureDescriptor desc;
        change(desc);
        cases.push_back({field, desc});
    };
    // HIP names the address modes 0 to 3, and the filter modes 0 and 1.
    add("addressMode[0]", [](TextureDescriptor& d) { d.addressMode[0] = static_cast<hipTextureAddressMode>(4); });
    add("addressMode[0]", [](TextureDescriptor& d) { d.addressMode[0] = static_cast<hipTextureAddressMode>(-1); });
    add("addressMode[1]", [](TextureDescriptor& d) { d.addressMode[1] = static_cast<hipTextureAddressMode>(4); });
    add("filterMode", [](TextureDescriptor& d) { d.filterMode = static_cast<hipTextureFilterMode>(2); });
    add("filterMode", [](TextureDescriptor& d) { d.filterMode = static_cast<hipTextureFilterMode>(-1); });
    add("mipmapFilterMode", [](TextureDescriptor& d) { d.mipmapFilterMode = static_cast<hipTextureFilterMode>(2); });

    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions(2));
    const size_t hipCalls = faults.state->records().size();
    unsigned char pixel[4]{};
    for (const Wrong& wrong : cases) {
        SCOPED_TRACE(wrong.field);
        const std::string field = std::string("TextureDescriptor::") + wrong.field;
        auto source = std::make_shared<RegistrationSource>();
        std::string text = thrownText<std::invalid_argument>([&] { loader.createTexture(source, wrong.desc); });
        EXPECT_NE(text.find(field), std::string::npos) << text;
        // The loader did not open the image and kept no reference to it.
        EXPECT_FALSE(source->opened);
        EXPECT_EQ(source->reads, 0u);
        EXPECT_EQ(source.use_count(), 1);
        text = thrownText<std::invalid_argument>([&] { hardwareImpl(loader)->createTexture("lazy", wrong.desc); });
        EXPECT_NE(text.find(field), std::string::npos) << text;
        text = thrownText<std::invalid_argument>([&] { hardwareImpl(loader)->createTextureFromMemory(pixel, 1, 1, 4, wrong.desc); });
        EXPECT_NE(text.find(field), std::string::npos) << text;

        // The descriptor comes first: with a wrong first argument too, the exception names the descriptor.
        text = thrownText<std::invalid_argument>(
            [&] { loader.createTexture(std::shared_ptr<ImageSource>{}, wrong.desc); });
        EXPECT_NE(text.find(field), std::string::npos) << text;
        text = thrownText<std::invalid_argument>([&] { hardwareImpl(loader)->createTexture("", wrong.desc); });
        EXPECT_NE(text.find(field), std::string::npos) << text;
        text = thrownText<std::invalid_argument>([&] { hardwareImpl(loader)->createTextureFromMemory(nullptr, 0, 0, 0, wrong.desc); });
        EXPECT_NE(text.find(field), std::string::npos) << text;
    }
    // No refused call made a HIP call or came to a step of the registration.
    EXPECT_EQ(faults.state->records().size(), hipCalls);
    // No refused call used an id or a place of maxTextures: the loader has its two ids, 0 and 1.
    EXPECT_EQ(preparedContext(loader).maxTextures, 0u);
    EXPECT_EQ(loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel()), 0u);
    EXPECT_EQ(hardwareImpl(loader)->createTextureFromMemory(pixel, 1, 1, 4), 1u);
    EXPECT_THROW(hardwareImpl(loader)->createTextureFromMemory(pixel, 1, 1, 4), std::runtime_error);
    EXPECT_EQ(preparedContext(loader).maxTextures, 2u);
}

// Each value that HIP names, and the two ends of maxAnisotropy, are accepted.
TEST_F(RegistrationErrors, EachValidDescriptorValueIsAccepted) {
    DemandTextureLoader loader(smallOptions(16));
    uint32_t next = 0;
    const auto accepted = [&](const TextureDescriptor& desc) {
        EXPECT_EQ(loader.createTexture(std::make_shared<RegistrationSource>(), desc), next);
        ++next;
    };
    for (auto mode : {hipAddressModeWrap, hipAddressModeClamp, hipAddressModeMirror, hipAddressModeBorder}) {
        TextureDescriptor desc;
        desc.addressMode[0] = mode;
        accepted(desc);
        desc = TextureDescriptor{};
        desc.addressMode[1] = mode;
        accepted(desc);
    }
    for (auto mode : {hipFilterModePoint, hipFilterModeLinear}) {
        TextureDescriptor desc;
        desc.filterMode = mode;
        accepted(desc);
        desc = TextureDescriptor{};
        desc.mipmapFilterMode = mode;
        accepted(desc);
    }
    for (unsigned int anisotropy : {1u, 2u, 15u, 16u}) {
        TextureDescriptor desc;
        desc.maxAnisotropy = anisotropy;
        accepted(desc);
    }
    EXPECT_EQ(next, 16u);
}

TEST_F(RegistrationErrors, SourceExceptionsAndClosedSourcesRollBack) {
    DemandTextureLoader loader(smallOptions(1));
    auto source = std::make_shared<RegistrationSource>();
    source->throwOpen = true;
    std::string text = thrownText<std::runtime_error>([&] { loader.createTexture(source, TextureDescriptor{}); });
    EXPECT_NE(text.find("Injected source open failure"), std::string::npos) << text;
    source->throwOpen = false;
    source->throwAllocation = true;
    EXPECT_THROW(loader.createTexture(source, TextureDescriptor{}), std::bad_alloc);
    source->throwAllocation = false;
    source->throwNonstandard = true;
    EXPECT_THROW(loader.createTexture(source, TextureDescriptor{}), int);
    source->throwNonstandard = false;
    source->failOpen = true;
    EXPECT_THROW(loader.createTexture(source, TextureDescriptor{}), std::runtime_error);
    source->failOpen = false;
    // No call above used the one id of this loader, and none left the source in a map.
    EXPECT_EQ(preparedContext(loader).maxTextures, 0u);
    EXPECT_EQ(loader.createTexture(source, TextureDescriptor{}), 0u);
    EXPECT_EQ(source->reads, 0u);
}

void expectTextureOfZeros(const DeviceContextBlock& block, uint32_t id);

TEST_F(RegistrationErrors, LazyFilenameFailureIsNotRegistrationFailure) {
    DemandTextureLoader loader(smallOptions(2));
    uint32_t id = InvalidTextureId;
    ASSERT_NO_THROW(id = hardwareImpl(loader)->createTexture("registration-deliberately-missing-file.exr"));
    EXPECT_EQ(id, 0u);
    // The file cannot be read. That is a read that failed, and no exception of the pass: the first
    // pass makes the texture resident with one texel of zero, and the loader logs the read one
    // time. The next launch does not request the texture: a second pass for it loads nothing.
    LoaderLogCapture log(LogLevel::Warn);
    request(loader, {id}, 1);
    request(loader, {id}, 0);
    const std::string text = log.stop();
    EXPECT_EQ(countLines(text, "texture 0: the image could not be read and reads as zero"), 1u) << text;
    EXPECT_EQ(countLines(text, "did not load"), 0u) << text;
    const Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 1u);
    EXPECT_EQ(stats.residentTextureBytes, 4u);
    EXPECT_EQ(stats.numFailedReads, 1u);
    EXPECT_EQ(stats.numFailedRequests, 0u);
    // The same file name again is one more id of the image. Its request makes it resident on the
    // same texel of zero: the loader reads nothing, and the failed read does not count again.
    const uint32_t second = hardwareImpl(loader)->createTexture("registration-deliberately-missing-file.exr");
    EXPECT_EQ(second, 1u);
    DeviceContextBlock block;
    LoaderLogCapture logOfTheSecond(LogLevel::Warn);
    request(loader, {second}, 1, block);
    const std::string textOfTheSecond = logOfTheSecond.stop();
    // The log gets the line of the new id, when it gets its object on the texel of zero.
    EXPECT_EQ(countLines(textOfTheSecond, "texture 1: the image could not be read and reads as zero"), 1u) << textOfTheSecond;
    EXPECT_EQ(countLines(textOfTheSecond, "reads as zero"), 1u) << textOfTheSecond;
    ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, id));
    ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, second));
    const Statistics after = loader.getStatistics();
    EXPECT_EQ(after.numTextures, 2u);
    EXPECT_EQ(after.numImageSources, 1u);
    EXPECT_EQ(after.numResidentTextures, 2u);
    EXPECT_EQ(after.residentTextureBytes, 4u);
    EXPECT_EQ(after.numFailedReads, 1u);
}

TEST_F(RegistrationErrors, LaterSourceReadFailurePreservesRegistrationAndRetry) {
    DemandTextureLoader loader(smallOptions(1));
    auto source = std::make_shared<RegistrationSource>();
    source->failRead = true;
    const uint32_t id = loader.createTexture(source, singleLevel());
    ASSERT_EQ(id, 0u);
    EXPECT_EQ(source->reads, 0u);
    // The first pass reads the image one time and makes the texture resident with one texel of
    // zero. The second pass has nothing to load: it reads nothing.
    LoaderLogCapture log(LogLevel::Warn);
    request(loader, {id}, 1);
    request(loader, {id}, 0);
    const std::string text = log.stop();
    EXPECT_EQ(countLines(text, "texture 0: the image could not be read and reads as zero"), 1u) << text;
    EXPECT_EQ(countLines(text, "did not load"), 0u) << text;
    EXPECT_EQ(source->reads, 1u);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 1u);
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 4u);
    EXPECT_EQ(loader.getStatistics().numFailedReads, 1u);
    // The registration stays: the texture keeps its id. After an unload, with a read that passes,
    // the next pass loads the texture with its 2 x 2 texels.
    source->failRead = false;
    loader.unloadTexture(id);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
    request(loader, {id}, 1);
    EXPECT_EQ(source->reads, 2u);
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 16u);
    EXPECT_EQ(loader.getStatistics().numFailedReads, 1u) << "a read that passes adds no count";
}

// A file name and an image source object are two keys of the loader: a source is another image than a
// file name, also with the hash of that name. Two objects with one hash are two images. The loader keeps an
// object that it registered. It keeps no object of a call that threw: a new object at the address of that one
// is a new image source.
TEST_F(RegistrationErrors, ObjectsAndFileNamesAreTwoKeysAndACallThatThrowsKeepsNoObject) {
    alignas(RegistrationSource) unsigned char storage[sizeof(RegistrationSource)];
    DemandTextureLoader loader(smallOptions(8));
    const std::string filename = "registration-hash-namespace";
    const uint32_t file = hardwareImpl(loader)->createTexture(filename);
    auto source = std::make_shared<RegistrationSource>();
    source->hash = std::hash<std::string>{}(filename);
    const uint32_t image = loader.createTexture(source, TextureDescriptor{});
    EXPECT_EQ(file, 0u);
    EXPECT_EQ(image, 1u);
    EXPECT_EQ(loader.getStatistics().numImageSources, 2u);
    auto alias = std::make_shared<RegistrationSource>();
    alias->hash = source->hash;
    EXPECT_EQ(loader.createTexture(alias, TextureDescriptor{}), 2u);
    EXPECT_EQ(loader.getStatistics().numImageSources, 3u) << "two objects with one hash are two image sources";
    std::weak_ptr<RegistrationSource> weak = alias;
    alias.reset();
    EXPECT_FALSE(weak.expired()) << "the loader keeps an image source that it registered";
    // The same name and the same object again: one more id of their image.
    EXPECT_EQ(hardwareImpl(loader)->createTexture(filename), 3u);
    EXPECT_EQ(loader.createTexture(source, TextureDescriptor{}), 4u);
    EXPECT_EQ(loader.getStatistics().numTextures, 5u);
    EXPECT_EQ(loader.getStatistics().numImageSources, 3u);

    const auto recycleSource = [&] {
        return std::shared_ptr<RegistrationSource>(new (storage) RegistrationSource,
            [](RegistrationSource* p) { p->~RegistrationSource(); });
    };
    auto reusedAddress = recycleSource();
    reusedAddress->throwOpen = true;
    EXPECT_THROW(loader.createTexture(reusedAddress, TextureDescriptor{}), std::runtime_error);
    EXPECT_EQ(reusedAddress.use_count(), 1) << "the loader kept the object of a call that threw";
    reusedAddress.reset();
    reusedAddress = recycleSource();
    EXPECT_EQ(loader.createTexture(reusedAddress, TextureDescriptor{}), 5u);
    EXPECT_EQ(reusedAddress.use_count(), 2);
    EXPECT_EQ(loader.getStatistics().numTextures, 6u);
    EXPECT_EQ(loader.getStatistics().numImageSources, 4u);
}
// unloadTexture() and updateEvictionPriority() with an id that no texture has: the call does nothing
// and makes no HIP call, and the loader logs the first such id of each function.
TEST_F(RegistrationErrors, InvalidIdOperationsPreserveResidentAndColdZero) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions(1));
    auto source = std::make_shared<RegistrationSource>();
    const uint32_t zero = loader.createTexture(source, singleLevel());
    ASSERT_EQ(zero, 0u);
    EXPECT_THROW(loader.createTexture(std::make_shared<RegistrationSource>(), TextureDescriptor{}), std::runtime_error);
    // The block of a launch. The test reads the texture table of the device through it.
    DeviceContextBlock block;
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    LoaderLogCapture log;
    for (bool resident : {false, true}) {
        if (resident) request(loader, {zero}, 1, block);
        const auto object = textureObject(block, 0);
        const auto memory = loader.getStatistics().residentTextureBytes;
        // The hook records each HIP call of an unload.
        const size_t hipCalls = faults.state->records().size();
        for (uint32_t id : {InvalidTextureId, 1u, 32u, UINT32_MAX - 1}) {
            EXPECT_NO_THROW(loader.unloadTexture(id));
            EXPECT_NO_THROW(hardwareImpl(loader)->updateEvictionPriority(id, EvictionPriority::KeepResident));
        }
        EXPECT_EQ(faults.state->records().size(), hipCalls);
        request(loader, {InvalidTextureId, 1u, UINT32_MAX - 1}, 0, block);
        EXPECT_EQ(textureObject(block, 0), object);
        EXPECT_EQ(loader.getStatistics().numResidentTextures, resident ? 1u : 0u);
        EXPECT_EQ(loader.getStatistics().residentTextureBytes, memory);
        EXPECT_EQ(source->reads, resident ? 1u : 0u);
    }
    const std::string text = log.stop();
    // Eight calls of each function. The log has the first id of each function, and no other.
    EXPECT_EQ(countLines(text, "unloadTexture: no texture has the id"), 1u) << text;
    EXPECT_EQ(countLines(text, "unloadTexture: no texture has the id 4294967295"), 1u) << text;
    EXPECT_EQ(countLines(text, "updateEvictionPriority: no texture has the id"), 1u) << text;
    EXPECT_EQ(countLines(text, "updateEvictionPriority: no texture has the id 4294967295"), 1u) << text;

    // The control: the unload of the one texture makes HIP calls, and the hook has them.
    const size_t hipCalls = faults.state->records().size();
    loader.unloadTexture(zero);
    EXPECT_GT(faults.state->records().size(), hipCalls);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 0u);
}

// A registration that throws gives no id. A lookup with InvalidTextureId, or with another id that
// no texture has, does not sample and does not request texture zero.
TEST_F(RegistrationErrors, FailedRegistrationsNeverSampleOrRequestTextureZeroOnDevice) {
    DemandTextureLoader loader(smallOptions(1));
    const std::array<unsigned char, 4> pixel{63, 127, 191, 255};
    const uint32_t zero = hardwareImpl(loader)->createTextureFromMemory(pixel.data(), 1, 1, 4, singleLevel());
    ASSERT_EQ(zero, 0u);
    EXPECT_THROW(hardwareImpl(loader)->createTexture("capacity-failed-file"), std::runtime_error);
    EXPECT_THROW(loader.createTexture(std::make_shared<RegistrationSource>(), TextureDescriptor{}), std::runtime_error);
    EXPECT_THROW(hardwareImpl(loader)->createTextureFromMemory(pixel.data(), 1, 1, 4), std::runtime_error);
    // What a client has after a registration that threw, and the two ids beside the one texture.
    const std::array<uint32_t, 3> noTexture{InvalidTextureId, 1u, InvalidTextureId - 1};
    TextureSamplingHarness harness;
    ASSERT_EQ(harness.open(samplingModulePath()), hipSuccess);
    for (bool resident : {false, true}) {
        if (resident) request(loader, {zero}, 1);
        DeviceContextBlock block;
        loader.launchPrepare(nullptr, block);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_TRUE(matches(block, Backend::HardwareTextures));
        const DeviceContext& context = deviceContext(block);
        const std::array<uint32_t, 8> canary{17, 18, 19, 20, 21, 22, 23, 24};
        ASSERT_EQ(hipMemcpy(context.requests, canary.data(), sizeof(canary), hipMemcpyHostToDevice), hipSuccess);
        std::vector<SamplingInput> inputs;
        for (uint32_t id : noTexture) {
            // Each lookup of the sampler, and recordTextureRequest(). For the cubic lookups lod is the filter
            // mode, and for LinearMip it is the anisotropy.
            for (SamplingPath path : {SamplingPath::Implicit, SamplingPath::Lod,
                                      SamplingPath::Gradient, SamplingPath::Cubic, SamplingPath::LinearMip,
                                      SamplingPath::OtkImplicit, SamplingPath::OtkLod, SamplingPath::OtkGradient,
                                      SamplingPath::OtkCubic, SamplingPath::RecordRequest}) {
                SamplingInput input;
                input.textureId = id;
                input.path = path;
                input.lod = 2;
                input.ddx = {.5f, 0};
                input.ddy = {0, .5f};
                input.defaultColor = {-2, .125f, 9, .5f};
                inputs.push_back(input);
            }
        }
        std::vector<SamplingResult> results;
        ASSERT_EQ(harness.sample(block, inputs, results), hipSuccess);
        ASSERT_EQ(results.size(), inputs.size());
        for (size_t i = 0; i < results.size(); ++i) {
            SCOPED_TRACE(testing::Message() << "path=" << static_cast<int>(inputs[i].path));
            const auto& result = results[i];
            if (inputs[i].path == SamplingPath::RecordRequest) {
                // No lookup: the kernel returns its start values.
                EXPECT_EQ(result.resident, 0u);
                EXPECT_FLOAT_EQ(result.value.x, -2);
                EXPECT_FLOAT_EQ(result.value.y, .125f);
                EXPECT_FLOAT_EQ(result.value.z, 9);
                EXPECT_FLOAT_EQ(result.value.w, .5f);
                continue;
            }
            // An id that no texture has gives zero and resident, not the default color.
            EXPECT_EQ(result.resident, 1u);
            EXPECT_EQ(result.value.x, 0);
            EXPECT_EQ(result.value.y, 0);
            EXPECT_EQ(result.value.z, 0);
            EXPECT_EQ(result.value.w, 0);
        }
        uint32_t count = UINT32_MAX, overflow = UINT32_MAX;
        std::array<uint32_t, 8> requests{};
        ASSERT_EQ(hipMemcpy(&count, context.requestCount, sizeof(count), hipMemcpyDeviceToHost), hipSuccess);
        ASSERT_EQ(hipMemcpy(&overflow, context.requestOverflow, sizeof(overflow), hipMemcpyDeviceToHost), hipSuccess);
        ASSERT_EQ(hipMemcpy(requests.data(), context.requests, sizeof(requests), hipMemcpyDeviceToHost), hipSuccess);
        EXPECT_EQ(count, 0u);
        EXPECT_EQ(overflow, 0u);
        EXPECT_EQ(requests, canary);
        EXPECT_EQ(loader.getStatistics().numResidentTextures, resident ? 1u : 0u);
        if (resident) {
            inputs.clear();
            for (SamplingPath path : {SamplingPath::Implicit, SamplingPath::Lod, SamplingPath::Gradient}) {
                SamplingInput input;
                input.textureId = zero;
                input.path = path;
                inputs.push_back(input);
            }
            ASSERT_EQ(harness.sample(block, inputs, results), hipSuccess);
            for (const auto& result : results) {
                EXPECT_EQ(result.resident, 1u);
                EXPECT_NEAR(result.value.x, 63.f / 255, 1e-6f);
                EXPECT_NEAR(result.value.y, 127.f / 255, 1e-6f);
                EXPECT_NEAR(result.value.z, 191.f / 255, 1e-6f);
                EXPECT_NEAR(result.value.w, 1, 1e-6f);
            }
        }
    }
}

// The limit of the ids in the context of a block is the number of registered textures at the launchPrepare()
// that filled the block.
TEST_F(RegistrationErrors, DeviceContextLimitIsTheNumberOfRegisteredTextures) {
    DemandTextureLoader loader(smallOptions(4));
    DeviceContextBlock first;
    loader.launchPrepare(nullptr, first);
    ASSERT_TRUE(matches(first, Backend::HardwareTextures));
    EXPECT_EQ(deviceContext(first).maxTextures, 0u);

    // The block of the next launchPrepare() has each registration of before. The loader does not change a block
    // that it filled before: the first block keeps its limit.
    const std::array<unsigned char, 4> pixel{63, 127, 191, 255};
    const auto source = std::make_shared<RegistrationSource>();
    ASSERT_EQ(hardwareImpl(loader)->createTextureFromMemory(pixel.data(), 1, 1, 4, singleLevel()), 0u);
    EXPECT_EQ(preparedContext(loader).maxTextures, 1u);
    ASSERT_EQ(loader.createTexture(source, singleLevel()), 1u);
    EXPECT_EQ(preparedContext(loader).maxTextures, 2u);
    EXPECT_EQ(deviceContext(first).maxTextures, 0u);

    // A registration that failed adds no id. A second call with the source is a new id: it adds 1 to the limit.
    EXPECT_THROW(hardwareImpl(loader)->createTextureFromMemory(pixel.data(), 0, 1, 4), std::invalid_argument);
    EXPECT_EQ(preparedContext(loader).maxTextures, 2u);
    EXPECT_EQ(loader.createTexture(source, singleLevel()), 2u);
    EXPECT_EQ(preparedContext(loader).maxTextures, 3u);

    // The loader does not use an id again, so an unload does not move the limit.
    request(loader, {0u}, 1);
    loader.unloadTexture(0);
    EXPECT_EQ(preparedContext(loader).maxTextures, 3u);
    loader.unloadAll();
    EXPECT_EQ(preparedContext(loader).maxTextures, 3u);

    // With each id of the capacity registered, the limit is the capacity.
    ASSERT_EQ(hardwareImpl(loader)->createTextureFromMemory(pixel.data(), 1, 1, 4, singleLevel()), 3u);
    EXPECT_THROW(hardwareImpl(loader)->createTextureFromMemory(pixel.data(), 1, 1, 4), std::runtime_error);
    const DeviceContext full = preparedContext(loader);
    EXPECT_EQ(full.maxTextures, 4u);
    EXPECT_EQ(full.maxRequests, 8u);
}

// 16 threads register one image source at one time. Each call gets an id of its own: the ids 0 to 15, each
// one time. The source is one image with one open, and the loader holds one reference to it. Then 16 threads
// register pixels in memory with 6 ids left: 6 calls get the 6 ids, and each other call throws.
TEST_F(RegistrationErrors, ConcurrentRegistrationOfOneSourceGivesEachCallItsId) {
    DemandTextureLoader loader(smallOptions(22));
    auto source = std::make_shared<RegistrationSource>();
    // The id of each call, or InvalidTextureId for a call that threw std::runtime_error.
    std::array<uint32_t, 16> results;
    results.fill(InvalidTextureId);
    std::vector<std::thread> workers;
    for (size_t i = 0; i < results.size(); ++i)
        workers.emplace_back([&, i] { results[i] = loader.createTexture(source, singleLevel()); });
    for (auto& worker : workers) worker.join();
    {
        const std::set<uint32_t> ofTheSource(results.begin(), results.end());
        EXPECT_EQ(ofTheSource.size(), results.size()) << "two calls got one id";
        EXPECT_EQ(*ofTheSource.begin(), 0u);
        EXPECT_EQ(*ofTheSource.rbegin(), 15u);
        const Statistics stats = loader.getStatistics();
        EXPECT_EQ(stats.numTextures, 16u);
        EXPECT_EQ(stats.numImageSources, 1u);
        EXPECT_EQ(source->opens, 1u);
        EXPECT_EQ(source.use_count(), 2) << "the loader holds one reference for the 16 ids";
    }    workers.clear();
    results.fill(InvalidTextureId);
    const unsigned char pixel = 7;
    std::atomic<size_t> otherExceptions{0};
    for (size_t i = 0; i < results.size(); ++i)
        workers.emplace_back([&, i] {
            try {
                results[i] = hardwareImpl(loader)->createTextureFromMemory(&pixel, 1, 1, 1);
            } catch (const std::runtime_error&) {
                // The limit: this call got no id.
            } catch (...) {
                ++otherExceptions;
            }
        });
    for (auto& worker : workers) worker.join();
    EXPECT_EQ(otherExceptions.load(), 0u);
    size_t successes = 0;
    std::set<uint32_t> ids;
    for (uint32_t id : results) {
        if (id != InvalidTextureId) { ++successes; ids.insert(id); }
    }
    EXPECT_EQ(successes, 6u);
    EXPECT_EQ(ids.size(), 6u);
    // The six ids are the six that were free: 16 to 21.
    ASSERT_FALSE(ids.empty());
    EXPECT_EQ(*ids.begin(), 16u);
    EXPECT_EQ(*ids.rbegin(), 21u);
    EXPECT_EQ(loader.getStatistics().numImageSources, 7u);
}

class RegistrationInitialization : public HipTestFixture,
    public testing::WithParamInterface<std::tuple<HipOperation, size_t>> {};

TEST_P(RegistrationInitialization, PartialFailureThrowsAndTheNextLoaderWorks) {
    const auto [operation, invocation] = GetParam();
    {
        ScopedFaults faults;
        faults.state->fail(operation, hipErrorOutOfMemory, invocation);
        const std::string text = thrownText<std::runtime_error>([] { DemandTextureLoader loader(smallOptions()); });
        EXPECT_TRUE(namesHipError(text, hipErrorOutOfMemory)) << text;
        // The constructor stopped at the call that failed: that call is the last one of the hook
        // before the calls of the cleanup. A constructor that throws frees what it made, and the
        // hook has each of these calls too.
        auto records = faults.state->records();
        while (!records.empty() && records.back().operation == HipOperation::Teardown)
            records.pop_back();
        ASSERT_FALSE(records.empty());
        EXPECT_EQ(records.back().operation, operation);
        EXPECT_EQ(records.back().error, hipErrorOutOfMemory);
        EXPECT_TRUE(records.back().injected);
        // The cleanup made no call before the fault.
        for (const auto& record : records)
            EXPECT_NE(record.operation, HipOperation::Teardown);
    }
    // The constructor that threw left the device in a state that works: the next loader loads a texture.
    DemandTextureLoader loader(smallOptions());
    const unsigned char pixel[4]{63, 127, 191, 255};
    hardwareImpl(loader)->createTextureFromMemory(pixel, 1, 1, 4, singleLevel());
    DeviceContextBlock block;
    request(loader, {0u}, 1, block);
    EXPECT_NE(textureObject(block, 0), hipTextureObject_t{});
}

INSTANTIATE_TEST_SUITE_P(Faults, RegistrationInitialization, testing::Values(
    std::make_tuple(HipOperation::GetDevice, 1u),
    std::make_tuple(HipOperation::DeviceAllocation, 1u),
    std::make_tuple(HipOperation::DeviceAllocation, 2u),
    std::make_tuple(HipOperation::DeviceAllocation, 3u),
    std::make_tuple(HipOperation::DeviceAllocation, 4u),
    std::make_tuple(HipOperation::DeviceAllocation, 5u),
    std::make_tuple(HipOperation::HostAllocation, 1u),
    std::make_tuple(HipOperation::HostAllocation, 2u),
    std::make_tuple(HipOperation::HostAllocation, 3u),
    std::make_tuple(HipOperation::HostAllocation, 4u),
    std::make_tuple(HipOperation::HostAllocation, 5u),
    std::make_tuple(HipOperation::Initialize, 1u),
    std::make_tuple(HipOperation::Initialize, 2u),
    std::make_tuple(HipOperation::Initialize, 3u),
    std::make_tuple(HipOperation::Initialize, 4u)));

// A constructor that throws frees the device memory that it allocated. Each try here allocates a
// request list of 64 MiB on the device before its fault. Without the cleanup, the 16 tries keep
// 1 GiB of device memory.
TEST_F(RegistrationErrors, AConstructorThatThrowsLeavesNoDeviceMemory) {
    auto options = smallOptions();
    options.maxRequests = 16u << 20;
    const size_t listBytes = options.maxRequests * sizeof(uint32_t);
    const auto freeDeviceMemory = [] {
        size_t free = 0, total = 0;
        EXPECT_EQ(hipMemGetInfo(&free, &total), hipSuccess);
        return free;
    };
    const size_t freeAtStart = freeDeviceMemory();
    ASSERT_GT(freeAtStart, 32 * listBytes) << "the device has too little free memory for this test";

    // The control: the free memory of the device shows the request list of a loader that lives.
    {
        DemandTextureLoader loader(options);
        const size_t freeWithLoader = freeDeviceMemory();
        ASSERT_LT(freeWithLoader + listBytes / 2, freeAtStart)
            << "hipMemGetInfo() does not show the request list, so this test can show no leak";
    }
    const size_t freeBefore = freeDeviceMemory();

    // The last device call of the constructor, and its last pinned allocation: each device buffer
    // exists at the fault, and for the second one each pinned buffer but one.
    for (const auto& fault : {std::pair<HipOperation, size_t>{HipOperation::Initialize, 4},
                              {HipOperation::HostAllocation, 5}}) {
        for (int i = 0; i < 8; ++i) {
            ScopedFaults faults;
            faults.state->fail(fault.first, hipErrorOutOfMemory, fault.second);
            EXPECT_THROW(DemandTextureLoader loader(options), std::runtime_error);
        }
    }
    const size_t freeAfter = freeDeviceMemory();
    EXPECT_GT(freeAfter + listBytes, freeBefore)
        << "the constructors that threw keep " << (freeBefore - freeAfter) / (1024 * 1024) << " MiB of device memory";
}

TEST_F(RegistrationErrors, RegistrationAllocationFailuresLeaveMapsAndIdsUnchanged) {
    // The loader has no map of the hashes any more, so no step has the place ContentMap.
    for (auto operation : {HipOperation::CacheData, HipOperation::FilenameMap, HipOperation::SourceMap}) {
        ScopedFaults faults;
        DemandTextureLoader loader(smallOptions(1));
        faults.state->fail(operation, hipErrorOutOfMemory);
        auto source = std::make_shared<RegistrationSource>();
        source->hash = 9876;
        const unsigned char pixel = 7;
        const auto create = [&] {
            if (operation == HipOperation::CacheData)
                return hardwareImpl(loader)->createTextureFromMemory(&pixel, 1, 1, 1);
            if (operation == HipOperation::FilenameMap)
                return hardwareImpl(loader)->createTexture("transaction-lazy-file");
            return loader.createTexture(source, TextureDescriptor{});
        };
        // The hook fails the allocation of the step. It leaves the call as std::bad_alloc.
        EXPECT_THROW(create(), std::bad_alloc);
        EXPECT_EQ(preparedContext(loader).maxTextures, 0u);
        EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
        // The call that threw left no name and no source in a map: the same call registers id 0.
        EXPECT_EQ(create(), 0u);
        EXPECT_EQ(preparedContext(loader).maxTextures, 1u);
    }
}

#ifdef USE_OIIO
// A file whose registration opens an image source of the loader (a build with OpenImageIO). The last step
// that allocates fails: the room for the id, after the entry of the file name is in its map. The guard takes
// the entry back, with the image record and its source. The same path then registers, and the same path
// again is one more id of that image.
TEST_F(RegistrationErrors, TheEntryOfAFileNameGoesWhenALaterStepOfItsRegistrationFails) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions(2));
    faults.state->fail(HipOperation::HardwareRegistration, hipErrorOutOfMemory, 3);
    const auto path = (std::filesystem::path(getTestImagesPath()) / "checker.exr").string();
    ASSERT_TRUE(std::filesystem::exists(path));
    EXPECT_THROW(hardwareImpl(loader)->createTexture(path), std::bad_alloc);
    EXPECT_EQ(loader.getStatistics().numImageSources, 0u);
    const uint32_t success = hardwareImpl(loader)->createTexture(path);
    EXPECT_EQ(success, 0u);
    EXPECT_EQ(hardwareImpl(loader)->createTexture(path), 1u);
    EXPECT_EQ(loader.getStatistics().numImageSources, 1u);
}
#endif

TEST_F(RegistrationErrors, FaultStateIsIsolatedResetAndRetainsRawErrors) {
    std::unique_ptr<DemandTextureLoader> first;
    std::shared_ptr<HipFaultState> state;
    {
        ScopedFaults faults;
        state = faults.state;
        first = std::make_unique<DemandTextureLoader>(smallOptions());
    }
    DemandTextureLoader second(smallOptions());
    state->fail(HipOperation::AllocateArray, hipErrorInvalidValue);
    auto a = first->createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    auto b = second.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    request(second, {b}, 1);
    // The pass has one texture. It loads on the thread of the caller, so its HIP error throws.
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(recordRequests(*first, {a}, block));
    const std::string text = thrownText<std::runtime_error>([&] { first->processRequests(nullptr, block); });
    EXPECT_TRUE(namesHipError(text, hipErrorInvalidValue)) << text;
    EXPECT_EQ(first->getStatistics().numResidentTextures, 0u);
    // The load stopped at the call that failed: that call is the last one of the fault state.
    const auto records = state->records();
    ASSERT_FALSE(records.empty());
    EXPECT_EQ(records.back().operation, HipOperation::AllocateArray);
    EXPECT_EQ(records.back().error, hipErrorInvalidValue);
    EXPECT_TRUE(records.back().injected);
    request(*first, {a}, 1);
    EXPECT_EQ(first->getStatistics().numResidentTextures, 1u);
}

TEST_F(RegistrationErrors, FaultStateFollowsParallelWorkerLoads) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions());
    const auto a = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const auto b = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    faults.state->fail(HipOperation::Upload, hipErrorOutOfMemory);
    // Two textures load on the threads of the loader. The error of one load does not throw.
    request(loader, {a, b}, 1);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 1u);
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 1u);
    size_t injected = 0;
    for (const auto& record : faults.state->records())
        if (record.operation == HipOperation::Upload && record.injected) ++injected;
    EXPECT_EQ(injected, 1u);
    request(loader, {a, b}, 1);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 2u);
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 1u);
}

// The error rule of a request pass, case 1: the pass has one texture. It loads on the thread of the
// caller, so a HIP error of the load throws std::runtime_error.
TEST_F(RegistrationErrors, APassWithOneTextureThrowsTheHipErrorOfItsLoad) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions());
    const uint32_t id = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    faults.state->fail(HipOperation::AllocateArray, hipErrorOutOfMemory);

    LoaderLogCapture log;
    std::string text;
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(requestThrows(loader, {id}, text, block));
    const std::string logged = log.stop();
    EXPECT_TRUE(namesHipError(text, hipErrorOutOfMemory)) << text;
    EXPECT_NE(text.find("texture 0"), std::string::npos) << text;
    // The caller has the exception. The log of the loader has no line for it.
    EXPECT_EQ(countLines(logged, "did not load"), 0u) << logged;
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 0u);
    EXPECT_EQ(textureObject(block, id), hipTextureObject_t{});
    // A failure on the thread of the caller does not count: the caller has the exception.
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 0u);

    // The texture is not resident, so the next launch requests it again. With no fault it loads.
    request(loader, {id}, 1, block);
    EXPECT_NE(textureObject(block, id), hipTextureObject_t{});
}

// The error rule of a request pass, case 2: the pass has two textures or more. They load on the
// threads of the loader. A HIP error there cannot reach the caller: the pass returns, the process
// lives, and the log of the loader has the error one time for each texture.
TEST_F(RegistrationErrors, APassWithTwoTexturesLogsTheHipErrorOfAPoolThreadOneTime) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions());
    const uint32_t a = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const uint32_t b = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const uint32_t c = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const auto line = [](uint32_t id) { return "texture " + std::to_string(id) + " did not load"; };

    // Pass 1: the first allocation fails. One of the two loads fails, and the other one loads.
    faults.state->fail(HipOperation::AllocateArray, hipErrorOutOfMemory);
    LoaderLogCapture log;
    DeviceContextBlock block;
    request(loader, {a, b}, 1, block);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 1u);
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 1u);
    const uint32_t failed = textureObject(block, a) == hipTextureObject_t{} ? a : b;
    const uint32_t loaded = failed == a ? b : a;
    EXPECT_NE(textureObject(block, loaded), hipTextureObject_t{});
    EXPECT_EQ(textureObject(block, failed), hipTextureObject_t{});

    // Pass 2: the texture that failed and a new one. Both allocations fail.
    faults.state->fail(HipOperation::AllocateArray, hipErrorOutOfMemory, 1);
    faults.state->fail(HipOperation::AllocateArray, hipErrorOutOfMemory, 2);
    request(loader, {failed, c}, 0);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 1u);
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 3u);

    // Pass 3: the same two textures, and both allocations fail again.
    faults.state->fail(HipOperation::AllocateArray, hipErrorOutOfMemory, 1);
    faults.state->fail(HipOperation::AllocateArray, hipErrorOutOfMemory, 2);
    request(loader, {failed, c}, 0);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 1u);
    const std::string logged = log.stop();

    // Five loads failed, and each one counts: 1 for each texture and pass. The log has one line for
    // each of the two textures, with the HIP error.
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 5u);
    size_t injected = 0;
    for (const auto& record : faults.state->records())
        if (record.operation == HipOperation::AllocateArray && record.injected) ++injected;
    EXPECT_EQ(injected, 5u);
    EXPECT_EQ(countLines(logged, line(failed)), 1u) << logged;
    EXPECT_EQ(countLines(logged, line(c)), 1u) << logged;
    EXPECT_EQ(countLines(logged, line(loaded)), 0u) << logged;
    EXPECT_EQ(countLines(logged, "did not load"), 2u) << logged;
    EXPECT_EQ(countLines(logged, hipGetErrorString(hipErrorOutOfMemory)), 2u) << logged;

    // The textures are not resident, so the next launch requests them again. With no fault they load.
    request(loader, {failed, c}, 2);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 3u);
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 5u) << "a pass with no failure adds no count";
}

// The resident flag of a texture on the device, read through a block of the loader. A lookup of a launch
// records a request for a texture whose flag is not set.
bool residentFlag(const DeviceContextBlock& block, uint32_t id) {
    uint32_t word = 0;
    EXPECT_EQ(hipMemcpy(&word, deviceContext(block).residentFlags + id / 32, sizeof(word), hipMemcpyDeviceToHost),
              hipSuccess);
    return (word >> (id % 32)) & 1u;
}

// The ends of a pass, the load on a pool thread. The task of the pass owns the failure of its load: the
// pass waits for the pool, and the call returns the complete ticket. A request that fails there, and is
// not a failed read, is not resident after the pass, and the next launch requests it again. The log has
// it one time.
TEST_F(RegistrationErrors, ALoadThatFailsOnAPoolThreadLeavesACompleteTicket) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions());
    const uint32_t a = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const uint32_t b = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const auto line = [](uint32_t id) { return "texture " + std::to_string(id) + " did not load"; };

    LoaderLogCapture log;
    DeviceContextBlock block;
    for (int pass = 1; pass <= 2; ++pass) {
        SCOPED_TRACE(testing::Message() << "pass " << pass);
        // Both loads fail, each one on a thread of the pool.
        faults.state->fail(HipOperation::AllocateArray, hipErrorOutOfMemory, 1);
        faults.state->fail(HipOperation::AllocateArray, hipErrorOutOfMemory, 2);
        ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {a, b}, block));
        Ticket ticket;
        EXPECT_NO_THROW(ticket = loader.processRequests(nullptr, block));
        EXPECT_EQ(ticket.numTasksTotal(), 2);
        EXPECT_EQ(ticket.numTasksRemaining(), 0);
        ticket.wait();
        // 1 for each texture of a load that failed on a pool thread. A request that fails with each
        // launch counts with each launch.
        EXPECT_EQ(loader.getStatistics().numFailedRequests, 2u * pass);

        // Neither texture is resident. The device of the next launch has no flag and no texture object
        // for them, so that launch requests them again.
        loader.launchPrepare(nullptr, block);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        for (const uint32_t id : {a, b}) {
            EXPECT_FALSE(residentFlag(block, id)) << "texture " << id;
            EXPECT_EQ(textureObject(block, id), hipTextureObject_t{}) << "texture " << id;
        }
    }
    const std::string logged = log.stop();
    EXPECT_EQ(countLines(logged, line(a)), 1u) << logged;
    EXPECT_EQ(countLines(logged, line(b)), 1u) << logged;

    // The next pass completes. With no fault it loads both textures.
    ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {a, b}, block));
    Ticket ticket = loader.processRequests(nullptr, block);
    EXPECT_EQ(ticket.numTasksTotal(), 2);
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    for (const uint32_t id : {a, b}) {
        EXPECT_TRUE(residentFlag(block, id)) << "texture " << id;
        EXPECT_NE(textureObject(block, id), hipTextureObject_t{}) << "texture " << id;
    }
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 4u) << "a pass with no failure adds no count";
}

// The ends of a pass, the thread of the caller. The call throws and returns no ticket. The next pass
// completes.
TEST_F(RegistrationErrors, APassThatThrowsOnTheThreadOfTheCallerReturnsNoTicket) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions());
    const uint32_t id = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    DeviceContextBlock block;

    // The pass has one texture, so its load runs on the thread of the caller.
    faults.state->fail(HipOperation::AllocateArray, hipErrorOutOfMemory);
    ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {id}, block));
    Ticket ticket;
    const std::string text =
        thrownText<std::runtime_error>([&] { ticket = loader.processRequests(nullptr, block); });
    EXPECT_TRUE(namesHipError(text, hipErrorOutOfMemory)) << text;
    EXPECT_EQ(ticket.numTasksTotal(), 0) << "the call returned no ticket";
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
    // A failure on the thread of the caller throws and does not count.
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 0u);
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    EXPECT_FALSE(residentFlag(block, id));

    ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {id}, block));
    ticket = loader.processRequests(nullptr, block);
    EXPECT_EQ(ticket.numTasksTotal(), 1);
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    EXPECT_TRUE(residentFlag(block, id));
    EXPECT_NE(textureObject(block, id), hipTextureObject_t{});
}

// The eviction of a request pass runs on the thread of the caller. A HIP error of its cleanup throws
// std::runtime_error, as each HIP error of the pass on that thread.
TEST_F(RegistrationErrors, AnEvictionThatFailsThrowsOnTheThreadOfTheCaller) {
    ScopedFaults faults;
    auto options = smallOptions();
    options.enableEviction = true;
    options.hardware.minResidentFrames = 0;
    options.maxTextureBytes = 16;  // One texture of 2 x 2 texels with four bytes each.
    DemandTextureLoader loader(options);
    const uint32_t a = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const uint32_t b = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    request(loader, {a}, 1);
    ASSERT_EQ(loader.getStatistics().residentTextureBytes, 16u);

    // The pass for b must evict a. The first HIP call of that cleanup fails.
    faults.state->fail(HipOperation::DestroySampler, hipErrorUnknown);
    LoaderLogCapture log;
    std::string text;
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(requestThrows(loader, {b}, text, block));
    const std::string logged = log.stop();
    EXPECT_TRUE(namesHipError(text, hipErrorUnknown)) << text;
    EXPECT_NE(text.find("the eviction of texture 0"), std::string::npos) << text;
    // The caller has the exception, and the log has no line for it.
    EXPECT_EQ(countLines(logged, "keeps device memory"), 0u) << logged;
    // The pass loaded nothing. Texture a is not resident on the host and on the device, and the
    // loader still counts its device memory.
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
    EXPECT_EQ(textureObject(block, a), hipTextureObject_t{});
    EXPECT_EQ(textureObject(block, b), hipTextureObject_t{});
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 16u);
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 0u) << "a failure on the thread of the caller does not count";

    // With no fault the next pass loads b. An unload of a then frees what the eviction did not.
    request(loader, {b}, 1, block);
    EXPECT_NE(textureObject(block, b), hipTextureObject_t{});
    loader.unloadTexture(a);
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 16u);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 1u);
}

// A HIP call of launchPrepare() that fails throws std::runtime_error. The next call uploads what
// the call that threw did not.
TEST_F(RegistrationErrors, LaunchPrepareThrowsTheHipErrorOfItsUploads) {
    // The four HIP calls of a launchPrepare() that has state to upload: the resident flags, the
    // texture objects, the sampler records, and the reset of the request count.
    for (size_t invocation = 1; invocation <= 4; ++invocation) {
        SCOPED_TRACE(testing::Message() << "HIP call " << invocation);
        ScopedFaults faults;
        DemandTextureLoader loader(smallOptions());
        const uint32_t id = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
        DeviceContextBlock block;
        ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {id}, block));
        const DeviceContext& context = deviceContext(block);
        ASSERT_EQ(loadedByPass(loader, nullptr, block), 1u);
        // The texture is resident on the host. The device does not have it yet.
        ASSERT_EQ(textureObject(block, id), hipTextureObject_t{});

        const size_t callsBefore = faults.state->records().size();
        faults.state->fail(HipOperation::PrepareLaunch, hipErrorInvalidValue, invocation);
        const DeviceContextBlock blockBefore = block;
        const std::string text = thrownText<std::runtime_error>([&] { loader.launchPrepare(nullptr, block); });
        EXPECT_TRUE(namesHipError(text, hipErrorInvalidValue)) << text;
        // The call stopped at the HIP call that failed.
        const auto records = faults.state->records();
        ASSERT_EQ(records.size(), callsBefore + invocation);
        EXPECT_EQ(records.back().operation, HipOperation::PrepareLaunch);
        EXPECT_TRUE(records.back().injected);
        // The call that threw left the block of the caller as it was.
        EXPECT_EQ(std::memcmp(&block, &blockBefore, sizeof(block)), 0);

        // A second call that throws, with a block that no loader filled: that block stays as the caller gave it.
        faults.state->fail(HipOperation::PrepareLaunch, hipErrorInvalidValue, 1);
        DeviceContextBlock marked;
        marked.reserved = 77;
        EXPECT_THROW(loader.launchPrepare(nullptr, marked), std::runtime_error);
        EXPECT_EQ(marked.reserved, 77u);
        EXPECT_EQ(marked.layoutVersion, 0u);
        EXPECT_EQ(deviceContext(marked).textures, nullptr);

        // With no fault the next call uploads the state: the device has the texture and no request.
        ASSERT_NO_THROW(loader.launchPrepare(nullptr, block));
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_NE(textureObject(block, id), hipTextureObject_t{});
        uint32_t resident = 0, count = UINT32_MAX;
        ASSERT_EQ(hipMemcpy(&resident, context.residentFlags, sizeof(resident), hipMemcpyDeviceToHost), hipSuccess);
        ASSERT_EQ(hipMemcpy(&count, context.requestCount, sizeof(count), hipMemcpyDeviceToHost), hipSuccess);
        EXPECT_EQ(resident, 1u);
        EXPECT_EQ(count, 0u);
    }
}

// A HIP call of processRequests() that reads the requests of the launch and fails throws
// std::runtime_error. The pass loads nothing, and the next pass reads the same requests.
TEST_F(RegistrationErrors, ProcessRequestsThrowsTheHipErrorOfItsReadback) {
    // The four HIP calls: three copies from the device, and the wait for the stream.
    for (size_t invocation = 1; invocation <= 4; ++invocation) {
        SCOPED_TRACE(testing::Message() << "HIP call " << invocation);
        ScopedFaults faults;
        DemandTextureLoader loader(smallOptions());
        auto source = std::make_shared<RegistrationSource>();
        const uint32_t id = loader.createTexture(source, singleLevel());
        DeviceContextBlock block;
        ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {id}, block));

        faults.state->fail(HipOperation::ReadRequests, hipErrorInvalidValue, invocation);
        const std::string text = thrownText<std::runtime_error>([&] { loader.processRequests(nullptr, block); });
        EXPECT_TRUE(namesHipError(text, hipErrorInvalidValue)) << text;
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_EQ(source->reads, 0u);
        EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
        EXPECT_EQ(loader.getStatistics().numRequests, 0u);

        // The requests are still on the device. With no fault the pass loads the texture.
        EXPECT_EQ(loadedByPass(loader, nullptr, block), 1u);
        EXPECT_EQ(loader.getStatistics().numRequests, 1u);
        EXPECT_EQ(loader.getStatistics().numResidentTextures, 1u);
    }
}

class RegistrationUploadFailure : public HipTestFixture,
    public testing::WithParamInterface<std::tuple<bool, HipOperation>> {};

TEST_P(RegistrationUploadFailure, FailureRollbackCleanupAndRetry) {
    const auto [mipmapped, operation] = GetParam();
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions());
    // mipmapped: the image has two levels, so the load allocates a mipmapped array.
    const TextureDescriptor desc = singleLevel();
    const auto texture = loader.createTexture(sourceWithLevels(mipmapped), desc);
    ASSERT_NE(texture, InvalidTextureId);
    const auto allocation = mipmapped ? HipOperation::AllocateMipmapped : HipOperation::AllocateArray;
    const auto cleanup = mipmapped ? HipOperation::FreeMipmapped : HipOperation::FreeArray;
    const auto failureOperation = operation == HipOperation::AllocateArray ? allocation : operation;
    faults.state->fail(failureOperation, hipErrorInvalidValue);
    if (failureOperation != allocation)
        faults.state->fail(cleanup, hipErrorUnknown);
    // One texture: the load is on the thread of the caller, and its HIP error throws. The text has
    // the HIP error of the load, and that of the cleanup when the cleanup failed too.
    std::string text;
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(requestThrows(loader, {texture}, text, block));
    EXPECT_TRUE(namesHipError(text, hipErrorInvalidValue)) << text;
    EXPECT_EQ(namesHipError(text, hipErrorUnknown), failureOperation != allocation) << text;
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 0u);
    EXPECT_EQ(textureObject(block, texture), hipTextureObject_t{});
    bool primary = false, secondary = false;
    for (const auto& record : faults.state->records()) {
        if (record.operation == failureOperation && record.injected)
            primary = record.error == hipErrorInvalidValue;
        if (record.operation == cleanup && record.injected)
            secondary = record.error == hipErrorUnknown;
    }
    EXPECT_TRUE(primary) << "Required multilevel allocation must execute, not silently fall back";
    EXPECT_EQ(secondary, failureOperation != allocation);
    request(loader, {texture}, 1);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 1u);
    loader.unloadTexture(texture);
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 0u);
}

INSTANTIATE_TEST_SUITE_P(Faults, RegistrationUploadFailure,
    testing::Combine(testing::Bool(),
                     testing::Values(HipOperation::AllocateArray, HipOperation::Upload, HipOperation::CreateSampler)));

TEST_F(RegistrationErrors, CleanupFailureRetainsBackingUntilRetry) {
    for (auto operation : {HipOperation::DestroySampler, HipOperation::FreeArray, HipOperation::FreeMipmapped}) {
        ScopedFaults faults;
        DemandTextureLoader loader(smallOptions());
        // The image of the FreeMipmapped case has two levels: its texture is a mipmapped array.
        const auto desc = singleLevel();
        auto handle = loader.createTexture(sourceWithLevels(operation == HipOperation::FreeMipmapped), desc);
        request(loader, {handle}, 1);
        const auto memory = loader.getStatistics().residentTextureBytes;
        faults.state->fail(operation, hipErrorUnknown);
        // unloadTexture() does not throw. The cleanup that failed goes to the log of the loader, with
        // the HIP error.
        LoaderLogCapture log;
        EXPECT_NO_THROW(loader.unloadTexture(handle));
        const std::string text = log.stop();
        EXPECT_EQ(countLines(text, "texture 0 keeps device memory"), 1u) << text;
        EXPECT_TRUE(namesHipError(text, hipErrorUnknown)) << text;
        EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
        EXPECT_EQ(loader.getStatistics().residentTextureBytes, memory);
        loader.unloadTexture(handle);
        EXPECT_EQ(loader.getStatistics().residentTextureBytes, 0u);
    }
}

// The statistics of the hardware loader: Statistics of DemandTextureLoader.h. Each test shows what
// the loader gives for a group of fields. The failure tests above show numFailedRequests.
class HardwareStatisticsTest : public HipTestFixture {};

// The 12 fields that only the VMM backend fills.
void expectNoVmmCount(const Statistics& stats) {
    EXPECT_EQ(stats.numTilesRead, 0u);
    EXPECT_EQ(stats.numBytesRead, 0u);
    EXPECT_EQ(stats.readTime, 0.0);
    EXPECT_EQ(stats.virtualTextureBytes, 0u);
    EXPECT_EQ(stats.deviceMemoryUsed, 0u);
    EXPECT_EQ(stats.bytesTransferredToDevice, 0u);
    EXPECT_EQ(stats.numEvictions, 0u);
    EXPECT_EQ(stats.residentTileBytes, 0u);
    EXPECT_EQ(stats.peakResidentTileBytes, 0u);
    EXPECT_EQ(stats.numDeniedRequests, 0u);
    EXPECT_FALSE(stats.budgetExhausted);
    EXPECT_EQ(stats.numUnloadedPages, 0u);
}

TEST_F(HardwareStatisticsTest, AFreshLoaderHasEachFieldAtZero) {
    DemandTextureLoader loader(smallOptions());
    const Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numTextures, 0u);
    EXPECT_EQ(stats.numImageSources, 0u);
    EXPECT_EQ(stats.numFailedOpens, 0u);
    EXPECT_EQ(stats.numFailedReads, 0u);
    EXPECT_EQ(stats.numFailedRequests, 0u);
    EXPECT_EQ(stats.numResidentTextures, 0u);
    EXPECT_EQ(stats.residentTextureBytes, 0u);
    EXPECT_EQ(stats.numRequests, 0u);
    EXPECT_FALSE(stats.requestOverflow);
    expectNoVmmCount(stats);
}

// numTextures is the number of ids: each call of createTexture() gives one. numImageSources is the number
// of the images that the ids come from: two ids of one image source count 1.
TEST_F(HardwareStatisticsTest, TexturesAreTheIdsAndImageSourcesAreTheSources) {
    DemandTextureLoader loader(smallOptions());
    const auto source = std::make_shared<RegistrationSource>();
    const uint32_t first = loader.createTexture(source, singleLevel());
    EXPECT_EQ(loader.createTexture(source, singleLevel()), first + 1);
    Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numTextures, 2u);
    EXPECT_EQ(stats.numImageSources, 1u);

    loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const std::array<unsigned char, 16> pixels{};
    hardwareImpl(loader)->createTextureFromMemory(pixels.data(), 2, 2, 4, singleLevel());
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numTextures, 4u);
    EXPECT_EQ(stats.numImageSources, 3u);
    // A texture is registered before it is resident.
    EXPECT_EQ(stats.numResidentTextures, 0u);
    EXPECT_EQ(stats.residentTextureBytes, 0u);
}

// numResidentTextures and residentTextureBytes follow the loads and the unloads. A texture of the
// tests has 2 x 2 texels of four bytes.
TEST_F(HardwareStatisticsTest, ResidentTexturesAndTheirBytesFollowLoadsAndUnloads) {
    DemandTextureLoader loader(smallOptions());
    const uint32_t a = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const uint32_t b = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const uint32_t c = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());

    request(loader, {a, b}, 2);
    Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numTextures, 3u);
    EXPECT_EQ(stats.numResidentTextures, 2u);
    EXPECT_EQ(stats.residentTextureBytes, 32u);

    loader.unloadTexture(a);
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numTextures, 3u) << "an unload does not remove the texture";
    EXPECT_EQ(stats.numResidentTextures, 1u);
    EXPECT_EQ(stats.residentTextureBytes, 16u);

    request(loader, {c}, 1);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 2u);
    loader.unloadAll();
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 0u);
    EXPECT_EQ(stats.residentTextureBytes, 0u);
    expectNoVmmCount(stats);
}

// numRequests is the number of requests that the device counted for the last launch, and
// requestOverflow says that the launch had more than Options::maxRequests. Both are of the last
// pass: the next pass writes them again.
TEST_F(HardwareStatisticsTest, RequestsAndOverflowAreOfTheLastPass) {
    DemandTextureLoader loader(smallOptions());
    const uint32_t a = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const uint32_t b = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());

    // Two requests for one texture are two requests.
    request(loader, {a, a}, 1);
    Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numRequests, 2u);
    EXPECT_FALSE(stats.requestOverflow);

    // A launch with three requests more than the list has room for. The device counts each request,
    // keeps the first Options::maxRequests of them and sets its overflow flag.
    DeviceContextBlock block;
    loader.launchPrepare(nullptr, block);
    const DeviceContext& context = deviceContext(block);
    ASSERT_EQ(context.maxRequests, smallOptions().maxRequests);
    const std::vector<uint32_t> ids(context.maxRequests, b);
    const uint32_t counted = context.maxRequests + 3;
    const uint32_t overflow = 1;
    ASSERT_EQ(hipMemcpy(context.requests, ids.data(), ids.size() * sizeof(uint32_t), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(context.requestCount, &counted, sizeof(counted), hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(context.requestOverflow, &overflow, sizeof(overflow), hipMemcpyHostToDevice), hipSuccess);
    Ticket ticket = loader.processRequests(nullptr, block);
    EXPECT_EQ(ticket.numTasksTotal(), static_cast<int>(smallOptions().maxRequests));
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numRequests, smallOptions().maxRequests + 3u) << "more than Options::maxRequests";
    EXPECT_TRUE(stats.requestOverflow);
    EXPECT_EQ(stats.numResidentTextures, 2u);

    // The next launch requests nothing.
    loader.launchPrepare(nullptr, block);
    ticket = loader.processRequests(nullptr, block);
    EXPECT_EQ(ticket.numTasksTotal(), 0);
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numRequests, 0u);
    EXPECT_FALSE(stats.requestOverflow);
}

// numFailedOpens stays 0 for the hardware loader: an image source that does not open makes
// createTexture() throw. numFailedReads counts a read that the image source failed: 1 for the load.
// The texture is then resident with one texel of zero, so the next launch does not request it, and
// the image is not read again. It is no failed request.
TEST_F(HardwareStatisticsTest, AFailedOpenThrowsAndAFailedReadCounts) {
    DemandTextureLoader loader(smallOptions());
    auto closed = std::make_shared<RegistrationSource>();
    closed->throwOpen = true;
    EXPECT_THROW(loader.createTexture(closed, singleLevel()), std::runtime_error);
    Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numTextures, 0u);
    EXPECT_EQ(stats.numFailedOpens, 0u);

    auto source = std::make_shared<RegistrationSource>();
    source->failRead = true;
    const uint32_t id = loader.createTexture(source, singleLevel());
    request(loader, {id}, 1);
    request(loader, {id}, 0);
    EXPECT_EQ(source->reads, 1u);
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numTextures, 1u);
    EXPECT_EQ(stats.numResidentTextures, 1u);
    EXPECT_EQ(stats.residentTextureBytes, 4u) << "one texel of zero with 4 channels of 8 bits";
    EXPECT_EQ(stats.numFailedOpens, 0u);
    EXPECT_EQ(stats.numFailedReads, 1u);
    EXPECT_EQ(stats.numFailedRequests, 0u);
    expectNoVmmCount(stats);
}

// The fields of the VMM backend stay 0 and false, also after reads, an eviction and an unload.
// The image sources count the bytes that they read, and the hardware loader does not collect them.
TEST_F(HardwareStatisticsTest, TheFieldsOfTheVmmBackendStayZero) {
    auto options = smallOptions();
    options.enableEviction = true;
    options.hardware.minResidentFrames = 0;
    options.maxTextureBytes = 16;  // One texture of 2 x 2 texels with four bytes each.
    DemandTextureLoader loader(options);
    const auto first = std::make_shared<RegistrationSource>();
    const uint32_t a = loader.createTexture(first, singleLevel());
    const uint32_t b = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {a}, block));
    // The pass for b evicts a.
    ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {b}, block));
    EXPECT_EQ(textureObject(block, a), hipTextureObject_t{});
    EXPECT_GT(first->getNumBytesRead(), 0u);

    Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 1u);
    EXPECT_EQ(stats.residentTextureBytes, 16u);
    expectNoVmmCount(stats);

    loader.unloadTexture(b);
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 0u);
    expectNoVmmCount(stats);
}

// getStatistics() makes no HIP call. The loader makes each of its HIP calls that can fail through
// its hook, and the hook records each one. The count of the records does not change with the call.
TEST_F(HardwareStatisticsTest, GetStatisticsMakesNoHipCall) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions());
    const uint32_t a = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const uint32_t b = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    request(loader, {a}, 1);

    const size_t before = faults.state->records().size();
    ASSERT_GT(before, 0u) << "the hook records the HIP calls of the loader";
    Statistics stats;
    for (int i = 0; i < 3; ++i)
        stats = loader.getStatistics();
    EXPECT_EQ(faults.state->records().size(), before) << "getStatistics() made a HIP call";
    EXPECT_EQ(stats.numTextures, 2u);
    EXPECT_EQ(stats.numResidentTextures, 1u);
    EXPECT_EQ(stats.numRequests, 1u);

    // The hook still records: the next pass adds its calls.
    request(loader, {b}, 1);
    EXPECT_GT(faults.state->records().size(), before);
}

// Each HIP call of the hardware loader goes through the hook, also the calls that no test makes
// fail: hipSetDevice() of a load, the test of the mip support, hipGetMipmappedArrayLevel(), and
// the calls of the destructor. A test that says "no HIP call" counts the records, so it depends on
// that. A place that makes no HIP call leaves a record that hipCallCount() does not count.
TEST_F(RegistrationErrors, TheHookHasEachHipCallOfALoadAndOfTheDestructor) {
    ScopedFaults faults;
    const auto countOf = [&](HipOperation operation) {
        size_t count = 0;
        for (const auto& record : faults.state->records())
            count += record.operation == operation ? 1 : 0;
        return count;
    };
    {
        DemandTextureLoader loader(smallOptions());
        // A registration makes no HIP call. Its checkpoints leave records that are no HIP call.
        const size_t hipCalls = faults.state->hipCallCount();
        const size_t records = faults.state->records().size();
        ASSERT_EQ(hipCalls, records) << "each record of the constructor is a HIP call";
        const uint32_t id = loader.createTexture(sourceWithLevels(true), TextureDescriptor{});
        EXPECT_EQ(faults.state->hipCallCount(), hipCalls);
        EXPECT_GT(faults.state->records().size(), records);

        // The load of a texture with two levels, on the thread of the caller.
        request(loader, {id}, 1);
        EXPECT_GT(faults.state->hipCallCount(), hipCalls);
        EXPECT_EQ(countOf(HipOperation::SetDevice), 1u);
        // The test of the mip support: an allocation and its free. A device with no mip support
        // fails the allocation, and the load then asks for no level.
        const size_t supportCalls = countOf(HipOperation::MipmapSupport);
        EXPECT_TRUE(supportCalls == 1 || supportCalls == 2) << supportCalls;
        EXPECT_EQ(countOf(HipOperation::MipLevel), supportCalls == 2 ? 2u : 0u) << "one for each level";
        EXPECT_EQ(countOf(HipOperation::Teardown), 0u);
    }
    // The destructor: hipSetDevice(), and the free of five pinned buffers and of six device buffers.
    EXPECT_EQ(countOf(HipOperation::Teardown), 12u);
}

// ---------------------------------------------------------------------------------------------------------
// A read of the image that fails. The texture becomes resident with one texel of zero in place of its image.
// ---------------------------------------------------------------------------------------------------------

// What the device has for a texture, read through the block of the last launchPrepare(): the kind of its
// array, and the size and the bytes of level 0. The textures of these tests have 4 channels of 8 bits.
struct StoredTexture {
    hipResourceType type{};
    size_t width = 0, height = 0;
    int channelBits = 0;
    std::vector<unsigned char> texels;
};

void readStoredTexture(const DeviceContextBlock& block, uint32_t id, StoredTexture& stored) {
    const hipTextureObject_t object = textureObject(block, id);
    ASSERT_NE(object, hipTextureObject_t{}) << "the device has no texture object for the texture " << id;
    hipResourceDesc resource{};
    ASSERT_EQ(hipGetTextureObjectResourceDesc(&resource, object), hipSuccess);
    stored.type = resource.resType;
    hipArray_t array = nullptr;
    if (resource.resType == hipResourceTypeMipmappedArray)
        ASSERT_EQ(hipGetMipmappedArrayLevel(&array, resource.res.mipmap.mipmap, 0), hipSuccess);
    else
        array = resource.res.array.array;
    hipChannelFormatDesc channel{};
    hipExtent extent{};
    unsigned int flags = 0;
    ASSERT_EQ(hipArrayGetInfo(&channel, &extent, &flags, array), hipSuccess);
    stored.width = extent.width;
    stored.height = extent.height;
    stored.channelBits = channel.x;
    stored.texels.assign(extent.width * extent.height * 4, 0xEE);
    ASSERT_EQ(hipMemcpy2DFromArray(stored.texels.data(), extent.width * 4, array, 0, 0, extent.width * 4,
                                   extent.height, hipMemcpyDeviceToHost), hipSuccess);
}

TextureSampler samplerRecord(const DeviceContextBlock& block, uint32_t id) {
    TextureSampler record{};
    EXPECT_EQ(hipMemcpy(&record, deviceContext(block).samplers + id, sizeof(record), hipMemcpyDeviceToHost),
              hipSuccess);
    return record;
}

// The texture of zeros of a read that failed, on the device: the resident flag, a texture object of 1 x 1
// texels with 4 channels of 8 bits whose texel is zero, and a sampler record that says what the object is:
// 1 x 1 texels and one mip level.
void expectTextureOfZeros(const DeviceContextBlock& block, uint32_t id) {
    SCOPED_TRACE(testing::Message() << "texture " << id);
    EXPECT_TRUE(residentFlag(block, id));
    StoredTexture stored;
    ASSERT_NO_FATAL_FAILURE(readStoredTexture(block, id, stored));
    EXPECT_EQ(stored.type, hipResourceTypeArray);
    EXPECT_EQ(stored.width, 1u);
    EXPECT_EQ(stored.height, 1u);
    EXPECT_EQ(stored.channelBits, 8);
    EXPECT_EQ(stored.texels, (std::vector<unsigned char>{0, 0, 0, 0}));
    const TextureSampler record = samplerRecord(block, id);
    EXPECT_EQ(record.texture, (TextureObject)textureObject(block, id));
    EXPECT_EQ(record.desc.isInitialized, 1u);
    EXPECT_EQ(record.desc.numMipLevels, 1u);
    EXPECT_EQ(record.width, 1u);
    EXPECT_EQ(record.height, 1u);
    EXPECT_EQ(record.mipTailFirstLevel, 0u);
}

// The texture of a RegistrationSource whose read passed: 2 x 2 texels with the bytes of the source.
void expectTexelsOfTheSource(const DeviceContextBlock& block, uint32_t id, bool mipmapped = false) {
    SCOPED_TRACE(testing::Message() << "texture " << id);
    EXPECT_TRUE(residentFlag(block, id));
    StoredTexture stored;
    ASSERT_NO_FATAL_FAILURE(readStoredTexture(block, id, stored));
    EXPECT_EQ(stored.type, mipmapped ? hipResourceTypeMipmappedArray : hipResourceTypeArray);
    EXPECT_EQ(stored.width, 2u);
    EXPECT_EQ(stored.height, 2u);
    EXPECT_EQ(stored.texels, std::vector<unsigned char>(16, 63));
    const TextureSampler record = samplerRecord(block, id);
    EXPECT_EQ(record.width, 2u);
    EXPECT_EQ(record.height, 2u);
    EXPECT_EQ(record.desc.numMipLevels, mipmapped ? 2u : 1u);
}

// The number of the records of the hook for one operation.
size_t recordsOf(const HipFaultState& state, HipOperation operation) {
    size_t count = 0;
    for (const auto& record : state.records())
        count += record.operation == operation ? 1 : 0;
    return count;
}

// The line that the loader writes one time for a texture whose read failed.
std::string zeroLine(uint32_t id) {
    return "texture " + std::to_string(id) + ": the image could not be read and reads as zero";
}

// Each kind of a read that fails, at level 0 and at level 1 of the image: the read returns false, or a call of
// the image source in the load throws an exception of each type, also std::bad_alloc. processRequests() does
// not throw. The texture is resident with one texel of zero, the failure counts one time in numFailedReads, and
// the log has one line with the reason. The next launch does not request the texture: a second pass for it
// loads nothing and reads nothing.
TEST_F(RegistrationErrors, AReadThatFailsMakesTheTextureResidentAndZero) {
    using Failure = RegistrationSource::Failure;
    struct Case {
        const char* name;
        Failure failure;
        int level;        // The level whose read fails. -1: no read fails.
        bool infoThrows;  // getInfo() throws after the read of level 0.
        const char* reason;
    };
    const Case cases[] = {
        {"level 0 returns false", Failure::ReturnsFalse, 0, false, "reads as zero: the read of the image failed"},
        {"level 0 throws std::runtime_error", Failure::ThrowsRuntimeError, 0, false,
         "reads as zero: the read of the image failed: Injected source read failure"},
        {"level 0 throws std::bad_alloc", Failure::ThrowsBadAlloc, 0, false,
         "reads as zero: the read of the image failed: "},
        {"level 0 throws a type that is no std::exception", Failure::ThrowsInt, 0, false,
         "reads as zero: the read of the image failed: an exception that is no std::exception"},
        {"level 1 returns false", Failure::ReturnsFalse, 1, false, "reads as zero: a mip level of the image failed"},
        {"level 1 throws std::runtime_error", Failure::ThrowsRuntimeError, 1, false,
         "reads as zero: a mip level of the image failed: Injected source read failure"},
        {"level 1 throws std::bad_alloc", Failure::ThrowsBadAlloc, 1, false,
         "reads as zero: a mip level of the image failed: "},
        {"level 1 throws a type that is no std::exception", Failure::ThrowsInt, 1, false,
         "reads as zero: a mip level of the image failed: an exception that is no std::exception"},
        {"getInfo() throws after the read of level 0", Failure::ReturnsFalse, -1, true,
         "reads as zero: the read of the image failed: Injected source info failure"},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(c.name);
        ScopedFaults faults;
        DemandTextureLoader loader(smallOptions());
        // The image has two levels when its level 1 fails.
        auto source = sourceWithLevels(c.level == 1);
        source->failure = c.failure;
        source->failLevel = c.level;
        source->throwInfoAfterRead = c.infoThrows;
        const uint32_t id = loader.createTexture(source, singleLevel());
        ASSERT_EQ(id, 0u);

        LoaderLogCapture log(LogLevel::Warn);
        DeviceContextBlock block;
        ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {id}, block));
        Ticket ticket;
        EXPECT_NO_THROW(ticket = loader.processRequests(nullptr, block));
        EXPECT_EQ(ticket.numTasksTotal(), 1);
        EXPECT_EQ(ticket.numTasksRemaining(), 0);
        Statistics stats = loader.getStatistics();
        EXPECT_EQ(stats.numResidentTextures, 1u);
        EXPECT_EQ(stats.residentTextureBytes, 4u);
        EXPECT_EQ(stats.numFailedReads, 1u);
        EXPECT_EQ(stats.numFailedRequests, 0u);
        EXPECT_EQ(stats.numFailedOpens, 0u);
        const unsigned int reads = source->reads;
        EXPECT_EQ(reads, c.level == 1 ? 2u : 1u);

        loader.launchPrepare(nullptr, block);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, id));

        // A second pass with the same request: the texture is resident, so the pass has nothing to load.
        const size_t hipCalls = faults.state->hipCallCount();
        ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {id}, block));
        EXPECT_EQ(loadedByPass(loader, nullptr, block), 0u);
        EXPECT_EQ(source->reads, reads) << "the second pass read the image again";
        EXPECT_EQ(recordsOf(*faults.state, HipOperation::AllocateArray), 1u);
        // The HIP calls of the second launchPrepare() and of the readback of the pass, and no call of a load.
        EXPECT_EQ(recordsOf(*faults.state, HipOperation::SetDevice), 1u);
        EXPECT_GT(faults.state->hipCallCount(), hipCalls);
        const std::string text = log.stop();
        stats = loader.getStatistics();
        EXPECT_EQ(stats.numResidentTextures, 1u);
        EXPECT_EQ(stats.numFailedReads, 1u);
        EXPECT_EQ(stats.numFailedRequests, 0u);
        EXPECT_EQ(countLines(text, zeroLine(id)), 1u) << text;
        EXPECT_EQ(countLines(text, c.reason), 1u) << text;
        EXPECT_EQ(countLines(text, "did not load"), 0u) << text;
    }
}

// A pass with three textures loads them on the threads of the pool. The read of one fails: that texture is
// resident with one texel of zero, and the two others have their texels.
TEST_F(RegistrationErrors, APassOnPoolThreadsMakesATextureOfZerosBesideItsOtherTextures) {
    DemandTextureLoader loader(smallOptions());
    auto failing = std::make_shared<RegistrationSource>();
    failing->failRead = true;
    const uint32_t a = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    const uint32_t z = loader.createTexture(failing, singleLevel());
    const uint32_t b = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());

    LoaderLogCapture log(LogLevel::Warn);
    DeviceContextBlock block;
    Ticket ticket;
    ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {a, z, b}, block));
    EXPECT_NO_THROW(ticket = loader.processRequests(nullptr, block));
    EXPECT_EQ(ticket.numTasksTotal(), 3);
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    const std::string text = log.stop();

    const Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 3u);
    EXPECT_EQ(stats.residentTextureBytes, 16u + 4u + 16u);
    EXPECT_EQ(stats.numFailedReads, 1u);
    EXPECT_EQ(stats.numFailedRequests, 0u);
    ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, z));
    ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, a));
    ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, b));
    EXPECT_EQ(failing->reads, 1u);
    EXPECT_EQ(countLines(text, zeroLine(z)), 1u) << text;
    EXPECT_EQ(countLines(text, "reads as zero"), 1u) << text;
    EXPECT_EQ(countLines(text, "did not load"), 0u) << text;
}

// numFailedReads counts 1 for each load whose read fails. The log has one line for the texture, for the life
// of the loader.
TEST_F(RegistrationErrors, EachLoadThatFailsCountsAndTheLogHasOneLine) {
    DemandTextureLoader loader(smallOptions());
    auto source = std::make_shared<RegistrationSource>();
    source->failRead = true;
    const uint32_t id = loader.createTexture(source, singleLevel());

    LoaderLogCapture log(LogLevel::Warn);
    for (unsigned int load = 1; load <= 3; ++load) {
        SCOPED_TRACE(testing::Message() << "load " << load);
        request(loader, {id}, 1);
        EXPECT_EQ(loader.getStatistics().numFailedReads, load);
        EXPECT_EQ(loader.getStatistics().numResidentTextures, 1u);
        EXPECT_EQ(source->reads, load);
        if (load < 3) {
            loader.unloadTexture(id);
            EXPECT_EQ(loader.getStatistics().numResidentTextures, 0u);
        }
    }
    const std::string text = log.stop();
    EXPECT_EQ(countLines(text, zeroLine(id)), 1u) << text;
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 0u);
}

// unloadTexture() and unloadAll() free the texture of zeros as each texture: 2 HIP calls, and the device has
// no flag and no texture object for it. A launch that samples it requests it again, and the load reads the
// image again. With a read that passes, the texture has its texels.
TEST_F(RegistrationErrors, AnUnloadFreesTheTextureOfZerosAndTheLoaderReadsAgain) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions());
    auto source = std::make_shared<RegistrationSource>();
    source->failRead = true;
    const uint32_t id = loader.createTexture(source, singleLevel());
    DeviceContextBlock block;
    request(loader, {id}, 1, block);
    ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, id));
    EXPECT_EQ(source->reads, 1u);

    size_t hipCalls = faults.state->hipCallCount();
    loader.unloadTexture(id);
    EXPECT_EQ(faults.state->hipCallCount() - hipCalls, 2u) << "the texture object and the array";
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::DestroySampler), 1u);
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::FreeArray), 1u);
    Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 0u);
    EXPECT_EQ(stats.residentTextureBytes, 0u);
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    EXPECT_FALSE(residentFlag(block, id));
    EXPECT_EQ(textureObject(block, id), hipTextureObject_t{});

    // The read passes now: the next pass reads the image again, and the texture has its texels.
    source->failRead = false;
    request(loader, {id}, 1, block);
    ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, id));
    EXPECT_EQ(source->reads, 2u);
    stats = loader.getStatistics();
    EXPECT_EQ(stats.residentTextureBytes, 16u);
    EXPECT_EQ(stats.numFailedReads, 1u);

    // unloadAll(), and a read that fails again: the texture is zero again, and the count grows.
    loader.unloadAll();
    source->failRead = true;
    request(loader, {id}, 1, block);
    ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, id));
    EXPECT_EQ(source->reads, 3u);
    EXPECT_EQ(loader.getStatistics().numFailedReads, 2u);
    hipCalls = faults.state->hipCallCount();
    loader.unloadAll();
    EXPECT_EQ(faults.state->hipCallCount() - hipCalls, 2u);
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 0u);
    EXPECT_EQ(stats.residentTextureBytes, 0u);
}

// The eviction takes a texture of zeros as each other texture: no rule of its own. A pass that needs room
// frees its 4 bytes. A later request for it reads the image again, and the pass of that request evicts for the
// size of the image, which the host record keeps.
TEST_F(RegistrationErrors, TheEvictionTakesATextureOfZerosAsEachTexture) {
    ScopedFaults faults;
    auto options = smallOptions();
    options.enableEviction = true;
    options.hardware.minResidentFrames = 0;
    options.maxTextureBytes = 16;  // One texture of 2 x 2 texels with four bytes each.
    DemandTextureLoader loader(options);
    auto failing = std::make_shared<RegistrationSource>();
    failing->failRead = true;
    const uint32_t z = loader.createTexture(failing, singleLevel());
    const uint32_t r = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());

    LoaderLogCapture log(LogLevel::Warn);
    DeviceContextBlock block;
    // Pass 1, for z: the read fails, and the texture of zeros takes 4 bytes of the 16.
    ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {z}, block));
    ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, z));
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 4u);
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::DestroySampler), 0u);

    // Pass 2, for r: it needs the 16 bytes of the budget, so it evicts z, with the 2 HIP calls of a free.
    ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {r}, block));
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::DestroySampler), 1u);
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::FreeArray), 1u);
    EXPECT_EQ(textureObject(block, z), hipTextureObject_t{});
    EXPECT_FALSE(residentFlag(block, z));
    ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, r));
    Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 1u);
    EXPECT_EQ(stats.residentTextureBytes, 16u);
    EXPECT_EQ(failing->reads, 1u);

    // Pass 3, for z again: the pass estimates the 16 bytes of the image of z and evicts r for them. The load
    // reads the image again, the read fails again, and z is zero again.
    ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {z}, block));
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::DestroySampler), 2u);
    EXPECT_EQ(textureObject(block, r), hipTextureObject_t{});
    ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, z));
    const std::string text = log.stop();
    EXPECT_EQ(failing->reads, 2u);
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numFailedReads, 2u);
    EXPECT_EQ(stats.numFailedRequests, 0u);
    EXPECT_EQ(stats.numResidentTextures, 1u);
    EXPECT_EQ(stats.residentTextureBytes, 4u);
    EXPECT_EQ(countLines(text, zeroLine(z)), 1u) << text;
    expectNoVmmCount(stats);
}

// The budget of the hardware backend is a best effort, for textures of zeros as for each texture. Three
// textures whose read fails, with a budget of 8 bytes: the pass evicts nothing, because nothing is resident,
// and it makes three textures of zeros of 4 bytes each. residentTextureBytes is then above the budget, and no
// field of Statistics says so. The loop of a client ends: the next launch requests nothing. A later pass that
// needs room evicts the textures of zeros.
TEST_F(RegistrationErrors, TexturesOfZerosAboveTheBudgetEndTheLoop) {
    ScopedFaults faults;
    auto options = smallOptions();
    options.enableEviction = true;
    options.hardware.minResidentFrames = 0;
    options.maxTextureBytes = 8;
    DemandTextureLoader loader(options);
    std::vector<std::shared_ptr<RegistrationSource>> sources;
    std::vector<uint32_t> ids;
    for (int i = 0; i < 3; ++i) {
        sources.push_back(std::make_shared<RegistrationSource>());
        sources.back()->failRead = true;
        ids.push_back(loader.createTexture(sources.back(), singleLevel()));
    }

    // The loop of a client: launches until a launch requests nothing, with a limit on their number. A launch
    // requests each texture whose resident flag is not set on the device, as the lookups do.
    constexpr int MaxLaunches = 8;
    std::vector<size_t> requestsOfEachLaunch;
    DeviceContextBlock block;
    for (int launch = 0; launch < MaxLaunches; ++launch) {
        loader.launchPrepare(nullptr, block);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_TRUE(matches(block, Backend::HardwareTextures));
        std::vector<uint32_t> requested;
        for (const uint32_t id : ids)
            if (!residentFlag(block, id))
                requested.push_back(id);
        requestsOfEachLaunch.push_back(requested.size());
        if (requested.empty())
            break;
        const DeviceContext& context = deviceContext(block);
        const uint32_t count = static_cast<uint32_t>(requested.size());
        ASSERT_EQ(hipMemcpy(context.requests, requested.data(), requested.size() * sizeof(uint32_t),
                            hipMemcpyHostToDevice), hipSuccess);
        ASSERT_EQ(hipMemcpy(context.requestCount, &count, sizeof(count), hipMemcpyHostToDevice), hipSuccess);
        Ticket ticket;
        ASSERT_NO_THROW(ticket = loader.processRequests(nullptr, block));
        ASSERT_EQ(ticket.numTasksRemaining(), 0);
    }
    EXPECT_EQ(requestsOfEachLaunch, (std::vector<size_t>{3, 0})) << "the loop ends at the second launch";

    Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 3u);
    EXPECT_EQ(stats.residentTextureBytes, 12u) << "4 bytes above the budget";
    EXPECT_EQ(hardwareImpl(loader)->getMaxTextureMemory(), 8u);
    EXPECT_EQ(stats.numFailedReads, 3u);
    EXPECT_EQ(stats.numFailedRequests, 0u);
    // No flag says that the bytes are above the budget: the fields are those of the VMM backend.
    expectNoVmmCount(stats);
    for (size_t i = 0; i < ids.size(); ++i) {
        EXPECT_EQ(sources[i]->reads, 1u) << "texture " << ids[i];
        ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, ids[i]));
    }
    // The passes freed nothing.
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::DestroySampler), 0u);
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::FreeArray), 0u);
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::FreeMipmapped), 0u);

    // A pass for a fourth texture, with texels of 16 bytes: it evicts the three textures of zeros.
    const uint32_t r = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {r}, block));
    for (const uint32_t id : ids) {
        EXPECT_EQ(textureObject(block, id), hipTextureObject_t{}) << "texture " << id;
        EXPECT_FALSE(residentFlag(block, id)) << "texture " << id;
    }
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::DestroySampler), 3u);
    ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, r));
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 1u);
    EXPECT_EQ(stats.residentTextureBytes, 16u);
    EXPECT_EQ(stats.numFailedReads, 3u);
}

// A read that fails for level 1 makes the whole texture zero. The load allocated the mipmapped array and copied
// level 0 before: it frees the array, and then it makes the array of one texel.
TEST_F(RegistrationErrors, ALevelThatFailsFreesTheLevelsOfBefore) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions());
    auto source = sourceWithLevels(true);
    source->failLevel = 1;
    const uint32_t id = loader.createTexture(source, singleLevel());
    DeviceContextBlock block;
    request(loader, {id}, 1, block);

    std::vector<HipOperation> order;
    for (const auto& record : faults.state->records())
        if (record.operation == HipOperation::AllocateMipmapped || record.operation == HipOperation::FreeMipmapped ||
            record.operation == HipOperation::AllocateArray || record.operation == HipOperation::CreateSampler)
            order.push_back(record.operation);
    EXPECT_EQ(order, (std::vector<HipOperation>{HipOperation::AllocateMipmapped, HipOperation::FreeMipmapped,
                                                HipOperation::AllocateArray, HipOperation::CreateSampler}));
    // Two uploads: level 0 of the image, and the texel of zero.
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::Upload), 2u);
    EXPECT_EQ(source->reads, 2u);
    ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, id));
    const Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 1u);
    EXPECT_EQ(stats.residentTextureBytes, 4u);
    EXPECT_EQ(stats.numFailedReads, 1u) << "1 for the texture, and not 1 for each level";
}

// A HIP call that makes the texture of zeros can fail: the allocation, the copy, the texture object, or the
// free of the levels of before. That is the HIP error of each load. On the thread of the caller,
// processRequests() throws std::runtime_error, with the HIP error and the reason of the read. The texture is
// not resident. The failed read has its count and its log line from before the HIP call. The next launch
// requests the texture again, and the load reads the image again.
TEST_F(RegistrationErrors, AHipErrorOfTheTextureOfZerosThrowsOnTheThreadOfTheCaller) {
    struct Case {
        const char* name;
        HipOperation operation;
        bool levelFails;  // The read of level 1 fails, and not that of level 0.
    };
    const Case cases[] = {{"the allocation", HipOperation::AllocateArray, false},
                          {"the copy", HipOperation::Upload, false},
                          {"the texture object", HipOperation::CreateSampler, false},
                          {"the free of the levels", HipOperation::FreeMipmapped, true}};
    for (const Case& c : cases) {
        SCOPED_TRACE(c.name);
        ScopedFaults faults;
        DemandTextureLoader loader(smallOptions());
        auto source = sourceWithLevels(c.levelFails);
        if (c.levelFails)
            source->failLevel = 1;
        else
            source->failRead = true;
        const uint32_t id = loader.createTexture(source, singleLevel());
        // With a read of level 0 that fails, the load makes no HIP call of these operations but for the
        // texture of zeros. The free of the levels is the first free of a mipmapped array of the load.
        faults.state->fail(c.operation, hipErrorInvalidValue);

        std::string text;
        DeviceContextBlock block;
        {
            LoaderLogCapture log(LogLevel::Warn);
            ASSERT_NO_FATAL_FAILURE(requestThrows(loader, {id}, text, block));
            const std::string logged = log.stop();
            // The loader wrote the line of the failed read before the HIP call. The HIP error has no line: the
            // caller has the exception.
            EXPECT_EQ(countLines(logged, zeroLine(id)), 1u) << logged;
            EXPECT_EQ(countLines(logged, "did not load"), 0u) << logged;
        }
        EXPECT_TRUE(namesHipError(text, hipErrorInvalidValue)) << text;
        EXPECT_NE(text.find("texture 0"), std::string::npos) << text;
        EXPECT_NE(text.find(c.levelFails ? "a mip level of the image failed" : "the read of the image failed"),
                  std::string::npos) << text;
        Statistics stats = loader.getStatistics();
        EXPECT_EQ(stats.numResidentTextures, 0u);
        EXPECT_EQ(stats.residentTextureBytes, 0u);
        EXPECT_EQ(stats.numFailedReads, 1u) << "the loader found the failed read before the HIP call";
        EXPECT_EQ(stats.numFailedRequests, 0u) << "a failure on the thread of the caller does not count";
        EXPECT_FALSE(residentFlag(block, id));
        EXPECT_EQ(textureObject(block, id), hipTextureObject_t{});
        const unsigned int reads = source->reads;
        EXPECT_EQ(reads, c.levelFails ? 2u : 1u);

        // The next pass, with no fault: the load reads the image again and makes the texture of zeros. The
        // log gets no second line for the texture.
        LoaderLogCapture log(LogLevel::Warn);
        request(loader, {id}, 1, block);
        ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, id));
        EXPECT_EQ(source->reads, 2 * reads);
        const std::string logged = log.stop();
        stats = loader.getStatistics();
        EXPECT_EQ(stats.numFailedReads, 2u);
        EXPECT_EQ(stats.numFailedRequests, 0u);
        EXPECT_EQ(stats.residentTextureBytes, 4u);
        EXPECT_EQ(countLines(logged, "reads as zero"), 0u) << logged;
        EXPECT_EQ(countLines(logged, "did not load"), 0u) << logged;
    }
}

// The same on a thread of the pool: a pass with two textures. The HIP error is a failed request there: 1 in
// numFailedRequests, and one line "did not load" for the texture. The failed read has its count and its line
// "reads as zero" too. The other texture of the pass loads.
TEST_F(RegistrationErrors, AHipErrorOfTheTextureOfZerosIsAFailedRequestOnAPoolThread) {
    struct Case {
        const char* name;
        HipOperation operation;
        bool levelFails;
    };
    // The other texture of the pass makes no HIP call of the operation that fails. For the allocation of an
    // array it has two levels: its load allocates a mipmapped array. For the free of the levels it has one.
    const Case cases[] = {{"the allocation", HipOperation::AllocateArray, false},
                          {"the free of the levels", HipOperation::FreeMipmapped, true}};
    for (const Case& c : cases) {
        SCOPED_TRACE(c.name);
        ScopedFaults faults;
        DemandTextureLoader loader(smallOptions());
        auto failing = sourceWithLevels(c.levelFails);
        if (c.levelFails)
            failing->failLevel = 1;
        else
            failing->failRead = true;
        const uint32_t z = loader.createTexture(failing, singleLevel());
        const uint32_t other = loader.createTexture(sourceWithLevels(!c.levelFails), singleLevel());
        faults.state->fail(c.operation, hipErrorInvalidValue);

        DeviceContextBlock block;
        Ticket ticket;
        const std::string failedRequest = "texture " + std::to_string(z) + " did not load";
        {
            LoaderLogCapture log(LogLevel::Warn);
            ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {z, other}, block));
            EXPECT_NO_THROW(ticket = loader.processRequests(nullptr, block));
            const std::string logged = log.stop();
            // One line of each kind for the texture: the failed read, from before the HIP call, and the
            // failed request, with the HIP error and the reason of the read.
            EXPECT_EQ(countLines(logged, zeroLine(z)), 1u) << logged;
            EXPECT_EQ(countLines(logged, "reads as zero"), 1u) << logged;
            EXPECT_EQ(countLines(logged, failedRequest), 1u) << logged;
            EXPECT_EQ(countLines(logged, "did not load"), 1u) << logged;
            EXPECT_EQ(countLines(logged, hipGetErrorString(hipErrorInvalidValue)), 1u) << logged;
        }
        EXPECT_EQ(ticket.numTasksTotal(), 2);
        EXPECT_EQ(ticket.numTasksRemaining(), 0);
        loader.launchPrepare(nullptr, block);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        Statistics stats = loader.getStatistics();
        EXPECT_EQ(stats.numResidentTextures, 1u);
        EXPECT_EQ(stats.numFailedRequests, 1u);
        EXPECT_EQ(stats.numFailedReads, 1u);
        EXPECT_FALSE(residentFlag(block, z));
        EXPECT_EQ(textureObject(block, z), hipTextureObject_t{});
        ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, other, !c.levelFails));

        // The next pass, with no fault: the texture is resident and zero. The log gets no second line of
        // either kind.
        LoaderLogCapture log(LogLevel::Warn);
        request(loader, {z}, 1, block);
        ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, z));
        const std::string logged = log.stop();
        stats = loader.getStatistics();
        EXPECT_EQ(stats.numResidentTextures, 2u);
        EXPECT_EQ(stats.numFailedReads, 2u);
        EXPECT_EQ(stats.numFailedRequests, 1u);
        EXPECT_EQ(countLines(logged, "did not load"), 0u) << logged;
        EXPECT_EQ(countLines(logged, "reads as zero"), 0u) << logged;
    }
}

// The host record of a texture of zeros keeps the size of the image, and not the size of the one texel. The
// memory estimate of a later load of the texture needs it: the pass makes room for the image. A budget of 20
// bytes has room for the texture of zeros (4 bytes) beside a texture of 16 bytes. After an unload of the
// texture of zeros, the pass for it estimates the 16 bytes of its image, and evicts the other texture.
TEST_F(RegistrationErrors, TheHostRecordOfATextureOfZerosKeepsTheSizeOfTheImage) {
    auto options = smallOptions();
    options.enableEviction = true;
    options.hardware.minResidentFrames = 0;
    options.maxTextureBytes = 20;
    DemandTextureLoader loader(options);
    auto failing = std::make_shared<RegistrationSource>();
    failing->failRead = true;
    const uint32_t z = loader.createTexture(failing, singleLevel());
    const uint32_t r = loader.createTexture(std::make_shared<RegistrationSource>(), singleLevel());
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {z}, block));
    // 4 bytes and 16 bytes are the 20 bytes of the budget: the pass for r evicts nothing.
    ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {r}, block));
    ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, z));
    ASSERT_EQ(loader.getStatistics().residentTextureBytes, 20u);

    loader.unloadTexture(z);
    ASSERT_EQ(loader.getStatistics().residentTextureBytes, 16u);
    // The pass for z needs 16 bytes for the image of z, and 16 of the 20 bytes are in use: it evicts r.
    ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {z}, block));
    EXPECT_EQ(textureObject(block, r), hipTextureObject_t{}) << "the pass made room for one texel, and not for the image";
    ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, z));
    const Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 1u);
    EXPECT_EQ(stats.residentTextureBytes, 4u);
    EXPECT_EQ(stats.numFailedReads, 2u);
}

// An allocation of the loader that fails in a load is no failed read. The test makes the point before a read
// of the image throw std::bad_alloc, as an allocation of the buffer of the texels does: before the read of
// level 0, and before the read of level 1. A pass with one texture throws std::bad_alloc. In a pass with two
// textures the failure is a failed request. In each case the texture is not zero and not resident, and
// numFailedReads does not count. The next pass loads the texture with its texels.
TEST_F(RegistrationErrors, AnAllocationOfTheLoaderThatFailsInALoadIsNoFailedRead) {
    for (int level : {0, 1}) {
        for (bool onPoolThread : {false, true}) {
            SCOPED_TRACE(testing::Message() << "before the read of level " << level
                                            << (onPoolThread ? ", on a pool thread" : ", on the thread of the caller"));
            ScopedFaults faults;
            DemandTextureLoader loader(smallOptions());
            auto source = sourceWithLevels(true);
            const uint32_t id = loader.createTexture(source, singleLevel());
            // Pixels in memory: the load of this texture reads no image source, so it does not come to the
            // point. The point of level 0 is then the first one of the pass, and that of level 1 the second.
            const std::array<unsigned char, 16> pixels{};
            const uint32_t other = hardwareImpl(loader)->createTextureFromMemory(pixels.data(), 2, 2, 4, singleLevel());
            faults.state->fail(HipOperation::LoadAllocation, hipErrorOutOfMemory, static_cast<size_t>(level) + 1);

            LoaderLogCapture log(LogLevel::Warn);
            DeviceContextBlock block;
            if (onPoolThread) {
                request(loader, {id, other}, 1, block);
            } else {
                ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {id}, block));
                EXPECT_THROW(loader.processRequests(nullptr, block), std::bad_alloc);
                loader.launchPrepare(nullptr, block);
                ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            }
            Statistics stats = loader.getStatistics();
            EXPECT_EQ(stats.numFailedReads, 0u);
            EXPECT_EQ(stats.numFailedRequests, onPoolThread ? 1u : 0u);
            EXPECT_EQ(stats.numResidentTextures, onPoolThread ? 1u : 0u);
            EXPECT_EQ(stats.residentTextureBytes, onPoolThread ? 16u : 0u);
            EXPECT_FALSE(residentFlag(block, id));
            EXPECT_EQ(textureObject(block, id), hipTextureObject_t{});
            // The point is before the read: the image has the reads of the levels of before.
            EXPECT_EQ(source->reads, static_cast<unsigned int>(level));
            // Before the read of level 1 the load had its mipmapped array: it frees the array.
            EXPECT_EQ(recordsOf(*faults.state, HipOperation::AllocateMipmapped), level == 1 ? 1u : 0u);
            EXPECT_EQ(recordsOf(*faults.state, HipOperation::FreeMipmapped), level == 1 ? 1u : 0u);
            EXPECT_EQ(recordsOf(*faults.state, HipOperation::AllocateArray), onPoolThread ? 1u : 0u)
                << "the load made no texture of zeros";

            // The next pass, with no fault: the texture has its two levels.
            request(loader, {id}, 1, block);
            ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, id, true));
            const std::string logged = log.stop();
            stats = loader.getStatistics();
            EXPECT_EQ(stats.numFailedReads, 0u);
            EXPECT_EQ(stats.residentTextureBytes, (onPoolThread ? 16u : 0u) + 16u + 4u);
            EXPECT_EQ(countLines(logged, "reads as zero"), 0u) << logged;
            EXPECT_EQ(countLines(logged, "did not load"), onPoolThread ? 1u : 0u) << logged;
        }
    }
}

#ifdef USE_OIIO
// A build with OpenImageIO. A texture that was registered by the name of a file that cannot be opened has no
// image source: its load makes an image source of the file, in a block of its own. The point before the read
// of that block throws std::bad_alloc. The handler of the block lets it through: it is no failed read, and
// processRequests() throws it. With no fault, the file cannot be read, and that is a read that failed.
TEST_F(RegistrationErrors, AnAllocationOfTheLoaderThatFailsInTheLoadOfAFileIsNoFailedRead) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions(1));
    uint32_t id = InvalidTextureId;
    ASSERT_NO_THROW(id = hardwareImpl(loader)->createTexture("registration-deliberately-missing-file.exr"));
    faults.state->fail(HipOperation::LoadAllocation, hipErrorOutOfMemory);

    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {id}, block));
    EXPECT_THROW(loader.processRequests(nullptr, block), std::bad_alloc);
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::LoadAllocation), 1u) << "the load came to the point";
    Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numFailedReads, 0u);
    EXPECT_EQ(stats.numFailedRequests, 0u);
    EXPECT_EQ(stats.numResidentTextures, 0u);
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::AllocateArray), 0u) << "the load made no texture of zeros";

    request(loader, {id}, 1, block);
    ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, id));
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numFailedReads, 1u);
    EXPECT_EQ(stats.residentTextureBytes, 4u);
}
#endif

// ---------------------------------------------------------------------------------------------------------
// The registration of more than one id for one image. One image has one image record in the loader, and each
// call of createTexture() is a registration with its own steps.
// ---------------------------------------------------------------------------------------------------------

// The path of a small 8-bit file of the test images: 256 x 256 texels.
std::string smallImageFile() {
    return (std::filesystem::path(getTestImagesPath()) / "png" / "gradient-256x56.png").string();
}

// What a registration that throws must leave as it was.
struct RegisteredState {
    size_t numTextures = 0;
    size_t numImageSources = 0;
    uint32_t idLimit = 0;
    long sourceReferences = 0;
};

RegisteredState registeredState(DemandTextureLoader& loader, const std::shared_ptr<RegistrationSource>& source) {
    RegisteredState state;
    const Statistics stats = loader.getStatistics();
    state.numTextures = stats.numTextures;
    state.numImageSources = stats.numImageSources;
    state.idLimit = preparedContext(loader).maxTextures;
    state.sourceReferences = source.use_count();
    return state;
}

void expectSameState(const RegisteredState& now, const RegisteredState& before) {
    EXPECT_EQ(now.numTextures, before.numTextures);
    EXPECT_EQ(now.numImageSources, before.numImageSources);
    EXPECT_EQ(now.idLimit, before.idLimit) << "the limit of the ids in a block";
    EXPECT_EQ(now.sourceReferences, before.sourceReferences) << "the references to the image source";
}

// The kinds of a registration for the tests of its steps.
enum class RegistrationKind { NewObject, KnownObject, FileName };

const char* nameOf(RegistrationKind kind) {
    return kind == RegistrationKind::NewObject ? "a new image source"
         : kind == RegistrationKind::KnownObject ? "an image source that has an id" : "a file name";
}

// Each step of a registration that allocates throws std::bad_alloc in turn: the hook makes the call number n
// of the place throw, for n = 1, 2, and so on, until the call returns. A call that throws registers nothing:
// the counts, the limit of the ids in a block and the references to the image source are those of before. The
// call that returns gives the next id, and that id loads with the texels of its image.
// Returns the number of the calls that threw.
size_t registrationThrowsAtEachStep(RegistrationKind kind, HipOperation place) {
    size_t thrown = 0;
    for (size_t step = 1; step <= 16; ++step) {
        SCOPED_TRACE(testing::Message() << nameOf(kind) << ", the place " << static_cast<int>(place) << ", its call " << step);
        ScopedFaults faults;
        DemandTextureLoader loader(smallOptions(4));
        // A texture that is registered before the call that throws. It must stay as it is.
        auto other = std::make_shared<RegistrationSource>();
        EXPECT_EQ(loader.createTexture(other, singleLevel()), 0u);
        auto source = std::make_shared<RegistrationSource>();
        uint32_t next = 1;
        if (kind == RegistrationKind::KnownObject) {
            EXPECT_EQ(loader.createTexture(source, singleLevel()), 1u);
            next = 2;
        }
        TextureDescriptor desc = singleLevel();
        desc.addressMode[0] = desc.addressMode[1] = hipAddressModeClamp;
        const auto create = [&] {
            return kind == RegistrationKind::FileName ? hardwareImpl(loader)->createTexture(smallImageFile(), desc)
                                                      : loader.createTexture(source, desc);
        };
        const RegisteredState before = registeredState(loader, source);
        faults.state->fail(place, hipErrorOutOfMemory, step);
        uint32_t id = InvalidTextureId;
        bool threw = false;
        try {
            id = create();
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        if (threw) {
            ++thrown;
            expectSameState(registeredState(loader, source), before);
            EXPECT_EQ(source->reads, 0u);
            // The same call registers now: the call that threw left nothing behind.
            EXPECT_NO_THROW(id = create());
        }
        EXPECT_EQ(id, next) << "the call that returns gives the next id";
        const RegisteredState after = registeredState(loader, source);
        EXPECT_EQ(after.numTextures, before.numTextures + 1);
        EXPECT_EQ(after.idLimit, before.idLimit + 1);
        // The texture loads with the texels of its image. The pass makes each id of the image resident: the
        // new id, and for a source that has an id that id too.
        DeviceContextBlock block;
        request(loader, {id}, kind == RegistrationKind::KnownObject ? 2 : 1, block);
        if (testing::Test::HasFatalFailure())
            return thrown;
        EXPECT_EQ(loader.getStatistics().numFailedReads, 0u);
        if (kind == RegistrationKind::FileName) {
            EXPECT_TRUE(residentFlag(block, id));
            const TextureSampler record = samplerRecord(block, id);
            EXPECT_EQ(record.width, 256u);
            EXPECT_EQ(record.height, 256u);
            EXPECT_EQ(record.desc.wrapMode0, static_cast<unsigned int>(hipAddressModeClamp));
        } else {
            expectTexelsOfTheSource(block, id);
        }
        if (!threw)
            break;
    }
    return thrown;
}

TEST_F(RegistrationErrors, ACreateTextureWhoseAllocationFailsRegistersNothing) {
    ASSERT_TRUE(std::filesystem::exists(smallImageFile())) << smallImageFile();
    // A new image source: the image record, its place in the list of the loader, the entry of the map of the
    // sources, and the room for the id in the list of the image.
    EXPECT_EQ(registrationThrowsAtEachStep(RegistrationKind::NewObject, HipOperation::HardwareRegistration), 3u);
    EXPECT_EQ(registrationThrowsAtEachStep(RegistrationKind::NewObject, HipOperation::SourceMap), 1u);
    // A new file name: the same steps, with the entry of the map of the file names.
    EXPECT_EQ(registrationThrowsAtEachStep(RegistrationKind::FileName, HipOperation::HardwareRegistration), 3u);
    EXPECT_EQ(registrationThrowsAtEachStep(RegistrationKind::FileName, HipOperation::FilenameMap), 1u);
}

// The index of the first record of the hook for an operation, at or after `from`. SIZE_MAX for none.
size_t firstRecordOf(const HipFaultState& state, HipOperation operation, size_t from = 0) {
    const auto records = state.records();
    for (size_t i = from; i < records.size(); ++i) {
        if (records[i].operation == operation)
            return i;
    }
    return SIZE_MAX;
}

// A request pass on a thread of its own that the hook of the library holds before a HIP call: the call number
// `invocation` of the kind `operation`, counted from the start of the pass. No lock of the loader is held at
// the calls that these tests name. The thread owns what it uses: the loader and the hold point are shared.
// The destructor lets the thread go, so a test that ends early leaves no thread at the hold.
class HeldPass {
public:
    HeldPass(const std::shared_ptr<DemandTextureLoader>& loader, const std::shared_ptr<HipFaultState>& state,
             const DeviceContextBlock& block, HipOperation operation, size_t invocation = 1)
        : state_(state) {
        const auto hold = hold_;
        const auto count = std::make_shared<std::atomic<size_t>>(0);
        state_->setBeforeCall([hold, count, operation, invocation](HipOperation called) {
            if (called == operation && count->fetch_add(1) + 1 == invocation)
                hold->hold();
        });
        pass_ = std::make_unique<DetachedCall>([loader, block] { loader->processRequests(nullptr, block); });
    }
    ~HeldPass() {
        hold_->release();
        // A pass that does not return is still inside the loader. The thread holds the loader alive.
        pass_->finished();
        state_->setBeforeCall(nullptr);
    }
    // True when the pass came to the hold.
    bool reached() { return hold_->reached(); }
    bool isDone() const { return pass_->isDone(); }
    // Lets the pass go and waits for its end. False when it did not return or threw.
    bool finish() {
        hold_->release();
        const bool finished = pass_->finished();
        state_->setBeforeCall(nullptr);
        return finished;
    }

private:
    std::shared_ptr<HipFaultState> state_;
    std::shared_ptr<HoldPoint> hold_ = std::make_shared<HoldPoint>();
    std::unique_ptr<DetachedCall> pass_;
};

// An unload of a texture while another thread loads its image. The pass is held before the copy of the
// pixels. unloadTexture() returns with no HIP call: it frees no handle that the load uses. The load does the
// unload at its end: after the pass the texture is not resident, the loader holds no bytes, and the free of
// the array is after the copy. The next request loads the image again.
TEST_F(RegistrationErrors, AnUnloadDuringALoadIsDoneAtTheEndOfTheLoad) {
    ScopedFaults faults;
    const auto loader = std::make_shared<DemandTextureLoader>(smallOptions(4));
    auto source = std::make_shared<RegistrationSource>();
    const uint32_t id = loader->createTexture(source, singleLevel());
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(recordRequests(*loader, {id}, block));
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    HeldPass pass(loader, faults.state, block, HipOperation::Upload);
    ASSERT_TRUE(pass.reached()) << "the pass did not come to the copy of the pixels";
    const size_t hipCalls = faults.state->hipCallCount();
    DetachedCall unload([loader, id] { loader->unloadTexture(id); });
    ASSERT_TRUE(unload.finished()) << "unloadTexture() waits for the load of the image";
    EXPECT_EQ(faults.state->hipCallCount(), hipCalls) << "unloadTexture() made a HIP call while a thread loads the image";
    EXPECT_FALSE(pass.isDone());
    EXPECT_EQ(firstRecordOf(*faults.state, HipOperation::FreeArray), SIZE_MAX);

    ASSERT_TRUE(pass.finish()) << "the pass did not end";
    Statistics stats = loader->getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 0u) << "the unload was lost";
    EXPECT_EQ(stats.residentTextureBytes, 0u);
    // The load ended its work, and then freed what it made: the object first, and then the array.
    const size_t copy = firstRecordOf(*faults.state, HipOperation::Upload);
    const size_t object = firstRecordOf(*faults.state, HipOperation::CreateSampler);
    const size_t destroyed = firstRecordOf(*faults.state, HipOperation::DestroySampler);
    const size_t freed = firstRecordOf(*faults.state, HipOperation::FreeArray);
    ASSERT_NE(freed, SIZE_MAX) << "the pass did not free the array";
    EXPECT_LT(copy, object);
    EXPECT_LT(object, destroyed);
    EXPECT_LT(destroyed, freed);
    loader->launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    EXPECT_FALSE(residentFlag(block, id));
    EXPECT_EQ(textureObject(block, id), hipTextureObject_t{});

    // The next request loads the image again.
    request(*loader, {id}, 1, block);
    ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, id));
    EXPECT_EQ(source->reads, 2u);
    EXPECT_EQ(loader->getStatistics().residentTextureBytes, 16u);
}

// The array, or the mipmapped array, that the texture object of an id is on. Null for an id with no object on
// the device.
const void* arrayOf(const DeviceContextBlock& block, uint32_t id) {
    const hipTextureObject_t object = textureObject(block, id);
    if (!object)
        return nullptr;
    hipResourceDesc resource{};
    EXPECT_EQ(hipGetTextureObjectResourceDesc(&resource, object), hipSuccess);
    return resource.resType == hipResourceTypeMipmappedArray ? static_cast<const void*>(resource.res.mipmap.mipmap)
                                                              : static_cast<const void*>(resource.res.array.array);
}

// The HIP descriptor of the texture object of an id.
hipTextureDesc objectDescOf(const DeviceContextBlock& block, uint32_t id) {
    hipTextureDesc desc{};
    EXPECT_EQ(hipGetTextureObjectTextureDesc(&desc, textureObject(block, id)), hipSuccess);
    return desc;
}

// Options with the eviction on and a budget in bytes. An image of RegistrationSource has 16 bytes.
Options budgetOptions(size_t capacity, size_t bytes, uint32_t minResidentFrames = 0) {
    Options options = smallOptions(capacity);
    options.enableEviction = true;
    options.maxTextureBytes = bytes;
    options.hardware.minResidentFrames = minResidentFrames;
    return options;
}

// One request pass for these ids with no launchPrepare() after it: the block is that of the launch.
void pass(DemandTextureLoader& loader, const std::vector<uint32_t>& ids, DeviceContextBlock& block) {
    ASSERT_NO_FATAL_FAILURE(recordRequests(loader, ids, block));
    const Ticket ticket = loader.processRequests(nullptr, block);
    EXPECT_EQ(ticket.numTasksTotal(), static_cast<int>(ids.size()));
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
}

// Each call of createTexture() returns a new id, also for the same image source. The same image source is the
// same object: the loader opens it one time, and a later call with it makes no call of the source. getHash()
// has no part: the loader does not call it. A wrapper around a source is another image source. The same holds
// for a file name. Pixels in memory are an image of their own for each call.
TEST_F(RegistrationErrors, EachCallReturnsANewIdAndSharesByTheObject) {
    DemandTextureLoader loader(smallOptions(16));
    auto source = std::make_shared<RegistrationSource>();
    // A getHash() that throws: a call of it makes createTexture() fail.
    source->hash = 4711;
    source->throwHash = true;
    const auto counts = [&](size_t textures, size_t sources) {
        const Statistics stats = loader.getStatistics();
        EXPECT_EQ(stats.numTextures, textures);
        EXPECT_EQ(stats.numImageSources, sources);
    };
    TextureDescriptor other = singleLevel();
    other.addressMode[0] = hipAddressModeMirror;
    EXPECT_EQ(loader.createTexture(source, singleLevel()), 0u);
    counts(1, 1);
    const unsigned int infoCalls = source->infoCalls;
    EXPECT_EQ(loader.createTexture(source, other), 1u);
    counts(2, 1);
    EXPECT_EQ(loader.createTexture(source, singleLevel()), 2u) << "equal descriptors give two ids too";
    counts(3, 1);
    EXPECT_EQ(source->opens, 1u);
    EXPECT_EQ(source->infoCalls, infoCalls) << "a later call with the source made a call of the source";
    EXPECT_EQ(source->hashCalls, 0u) << "the loader called getHash()";
    EXPECT_EQ(source.use_count(), 2) << "the loader holds one reference for the three ids";

    // A wrapper around the source is another object: another image source.
    EXPECT_EQ(loader.createTexture(std::make_shared<MipMapImageSource>(source), singleLevel()), 3u);
    counts(4, 2);

    // A file name two times.
    EXPECT_EQ(hardwareImpl(loader)->createTexture(smallImageFile(), singleLevel()), 4u);
    counts(5, 3);
    EXPECT_EQ(hardwareImpl(loader)->createTexture(smallImageFile(), other), 5u);
    counts(6, 3);

    // Pixels in memory two times: two images.
    const std::array<unsigned char, 4> pixel{63, 127, 191, 255};
    EXPECT_EQ(hardwareImpl(loader)->createTextureFromMemory(pixel.data(), 1, 1, 4, singleLevel()), 6u);
    EXPECT_EQ(hardwareImpl(loader)->createTextureFromMemory(pixel.data(), 1, 1, 4, singleLevel()), 7u);
    counts(8, 5);
    EXPECT_EQ(preparedContext(loader).maxTextures, 8u);
}

// A registration with a source that has an id: the one step that allocates is the room for the new id.
TEST_F(RegistrationErrors, ACreateTextureOfAKnownSourceWhoseAllocationFailsRegistersNothing) {
    EXPECT_EQ(registrationThrowsAtEachStep(RegistrationKind::KnownObject, HipOperation::HardwareRegistration), 1u);
    EXPECT_EQ(registrationThrowsAtEachStep(RegistrationKind::KnownObject, HipOperation::SourceMap), 0u);
}

// A source of a format that the loader converts on the host, with an id without sRGB. A call with sRGB needs a
// second image record of the source: the record, its place in the list, and the room for the id. Each step
// throws in turn. A call that throws leaves the entry of the source with its one record: the next call
// registers, and the id without sRGB loads as before.
TEST_F(RegistrationErrors, ASecondImageRecordOfASourceWhoseAllocationFailsRegistersNothing) {
    size_t thrown = 0;
    for (size_t step = 1; step <= 8; ++step) {
        SCOPED_TRACE(step);
        ScopedFaults faults;
        DemandTextureLoader loader(smallOptions(4));
        auto source = std::make_shared<TypedImageSource>(makeBoundaryPatternSource(true));
        const uint32_t linear = loader.createTexture(source, singleLevel());
        TextureDescriptor srgb = singleLevel();
        srgb.sRGB = true;
        const long references = source.use_count();
        faults.state->fail(HipOperation::HardwareRegistration, hipErrorOutOfMemory, step);
        uint32_t id = InvalidTextureId;
        bool threw = false;
        try {
            id = loader.createTexture(source, srgb);
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        if (threw) {
            ++thrown;
            EXPECT_EQ(loader.getStatistics().numTextures, 1u);
            EXPECT_EQ(loader.getStatistics().numImageSources, 1u);
            EXPECT_EQ(source.use_count(), references);
            EXPECT_NO_THROW(id = loader.createTexture(source, srgb));
        }
        EXPECT_EQ(id, linear + 1);
        EXPECT_EQ(source.use_count(), references + 1) << "the second image record holds a reference of its own";
        EXPECT_EQ(loader.getStatistics().numImageSources, 1u);
        // Each id is on an image record of its own: a request for one leaves the other not resident.
        DeviceContextBlock block;
        request(loader, {linear}, 1, block);
        EXPECT_TRUE(residentFlag(block, linear));
        EXPECT_FALSE(residentFlag(block, id));
        request(loader, {id}, 1, block);
        EXPECT_TRUE(residentFlag(block, id));
        EXPECT_NE(arrayOf(block, id), arrayOf(block, linear));
        if (!threw)
            break;
    }
    EXPECT_EQ(thrown, 3u);
}

// An image that does not open: createTexture() throws and registers nothing. The next call with the same
// object is a first call again: it opens the image again. A call with an object that the loader has does not
// open it.
TEST_F(RegistrationErrors, AnImageThatDidNotOpenIsOpenedAgainByTheNextCall) {
    DemandTextureLoader loader(smallOptions(4));
    auto source = std::make_shared<RegistrationSource>();
    source->throwOpen = true;
    EXPECT_THROW(loader.createTexture(source, singleLevel()), std::runtime_error);
    EXPECT_EQ(source.use_count(), 1) << "the loader kept the source of a call that threw";
    EXPECT_EQ(loader.getStatistics().numTextures, 0u);
    EXPECT_EQ(loader.getStatistics().numImageSources, 0u);
    EXPECT_EQ(loader.getStatistics().numFailedOpens, 0u);
    source->throwOpen = false;
    EXPECT_EQ(loader.createTexture(source, singleLevel()), 0u);
    EXPECT_EQ(source->opens, 2u);
    EXPECT_EQ(loader.createTexture(source, singleLevel()), 1u);
    EXPECT_EQ(source->opens, 2u) << "a call with a source that the loader has opened the image";
    EXPECT_EQ(source.use_count(), 2);
}

// Two ids of one image, with one level and with two levels. A request for the first id only: both ids are
// resident after the pass, each with a texture object of its own on the one array of the image. The object and
// the sampler record of each id have the descriptor of that id. The image was read one time.
TEST_F(RegistrationErrors, OneRequestMakesEachIdOfTheImageResident) {
    for (bool mipmapped : {false, true}) {
        SCOPED_TRACE(mipmapped ? "two levels" : "one level");
        ScopedFaults faults;
        DemandTextureLoader loader(smallOptions(4));
        auto source = sourceWithLevels(mipmapped);
        TextureDescriptor first;
        first.addressMode[0] = first.addressMode[1] = hipAddressModeWrap;
        first.filterMode = first.mipmapFilterMode = hipFilterModeLinear;
        first.maxAnisotropy = 1;
        TextureDescriptor second;
        second.addressMode[0] = hipAddressModeClamp;
        second.addressMode[1] = hipAddressModeMirror;
        second.filterMode = second.mipmapFilterMode = hipFilterModePoint;
        second.maxAnisotropy = 8;
        const uint32_t a = loader.createTexture(source, first);
        const uint32_t b = loader.createTexture(source, second);
        DeviceContextBlock block;
        ASSERT_NO_FATAL_FAILURE(pass(loader, {a}, block));
        loader.launchPrepare(nullptr, block);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_EQ(source->reads, mipmapped ? 2u : 1u) << "one read of each level";
        EXPECT_EQ(recordsOf(*faults.state, HipOperation::CreateSampler), 2u);
        EXPECT_EQ(recordsOf(*faults.state, HipOperation::AllocateArray) + recordsOf(*faults.state, HipOperation::AllocateMipmapped), 1u);
        ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, a, mipmapped));
        ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, b, mipmapped));
        EXPECT_NE(textureObject(block, a), textureObject(block, b));
        EXPECT_EQ(arrayOf(block, a), arrayOf(block, b)) << "the two objects are not on one array";
        const Statistics stats = loader.getStatistics();
        EXPECT_EQ(stats.numResidentTextures, 2u);
        EXPECT_EQ(stats.residentTextureBytes, mipmapped ? 20u : 16u) << "the pixels count one time";

        // The object of each id has the modes of its descriptor.
        const hipTextureDesc ofA = objectDescOf(block, a), ofB = objectDescOf(block, b);
        EXPECT_EQ(ofA.maxAnisotropy, 1u);
        EXPECT_EQ(ofB.maxAnisotropy, 8u);
        EXPECT_EQ(ofA.addressMode[0], hipAddressModeWrap);
        EXPECT_EQ(ofA.addressMode[1], hipAddressModeWrap);
        EXPECT_EQ(ofA.filterMode, hipFilterModeLinear);
        EXPECT_EQ(ofB.addressMode[0], hipAddressModeClamp);
        EXPECT_EQ(ofB.addressMode[1], hipAddressModeMirror);
        EXPECT_EQ(ofB.filterMode, hipFilterModePoint);
        if (mipmapped) {
            EXPECT_EQ(ofA.mipmapFilterMode, hipFilterModeLinear);
            EXPECT_EQ(ofB.mipmapFilterMode, hipFilterModePoint);
        }
        // The sampler record of each id has its descriptor, and the size and the levels of the image.
        const TextureSampler recordA = samplerRecord(block, a), recordB = samplerRecord(block, b);
        EXPECT_EQ(recordA.texture, (TextureObject)textureObject(block, a));
        EXPECT_EQ(recordB.texture, (TextureObject)textureObject(block, b));
        EXPECT_EQ(recordA.desc.wrapMode0, static_cast<unsigned int>(hipAddressModeWrap));
        EXPECT_EQ(recordA.desc.wrapMode1, static_cast<unsigned int>(hipAddressModeWrap));
        EXPECT_EQ(recordB.desc.wrapMode0, static_cast<unsigned int>(hipAddressModeClamp));
        EXPECT_EQ(recordB.desc.wrapMode1, static_cast<unsigned int>(hipAddressModeMirror));
        EXPECT_EQ(recordA.desc.mipmapFilterMode, 1u);
        EXPECT_EQ(recordB.desc.mipmapFilterMode, 0u);
        EXPECT_EQ(recordA.desc.maxAnisotropy, 1u);
        EXPECT_EQ(recordB.desc.maxAnisotropy, 8u);
        EXPECT_EQ(recordA.filterMode, static_cast<unsigned int>(hipFilterModeLinear));
        EXPECT_EQ(recordB.filterMode, static_cast<unsigned int>(hipFilterModePoint));
        EXPECT_EQ(recordA.width, recordB.width);
        EXPECT_EQ(recordA.height, recordB.height);
        EXPECT_EQ(recordA.desc.numMipLevels, recordB.desc.numMipLevels);
    }
}

// A maxAnisotropy outside 1 to 16 is not refused. createTexture() with an image source and with a file name,
// and createTextureFromMemory(), make 0 into 1 and a value above 16 into 16. The sampler record and the
// texture object of the id have that value. The record has 5 bits for it: 32 and 33 must not arrive as 0
// and 1.
TEST_F(RegistrationErrors, MaxAnisotropyOutside1To16IsClampedInEachCall) {
    DemandTextureLoader loader(smallOptions(32));
    const std::array<unsigned char, 4> pixel{63, 127, 191, 255};
    const std::array<std::pair<unsigned int, unsigned int>, 8> values{
        {{0u, 1u}, {1u, 1u}, {16u, 16u}, {17u, 16u}, {32u, 16u}, {33u, 16u}, {40u, 16u}, {UINT_MAX, 16u}}};
    uint32_t next = 0;
    for (const auto& [value, stored] : values) {
        SCOPED_TRACE(testing::Message() << "maxAnisotropy=" << value);
        TextureDescriptor desc = singleLevel();
        desc.maxAnisotropy = value;
        std::vector<uint32_t> ids;
        ASSERT_NO_THROW(ids.push_back(loader.createTexture(std::make_shared<RegistrationSource>(), desc)));
        ASSERT_NO_THROW(ids.push_back(hardwareImpl(loader)->createTexture(smallImageFile(), desc)));
        ASSERT_NO_THROW(ids.push_back(hardwareImpl(loader)->createTextureFromMemory(pixel.data(), 1, 1, 4, desc)));
        ASSERT_EQ(ids, (std::vector<uint32_t>{next, next + 1, next + 2}));
        next += 3;
        DeviceContextBlock block;
        ASSERT_NO_FATAL_FAILURE(request(loader, ids, ids.size(), block));
        for (const uint32_t id : ids) {
            SCOPED_TRACE(testing::Message() << "texture " << id);
            EXPECT_EQ(samplerRecord(block, id).desc.maxAnisotropy, stored);
            EXPECT_EQ(objectDescOf(block, id).maxAnisotropy, stored);
        }
    }
}

// A loader with two ids of an image and a loader with one id of the same image: the pixels count one time.
TEST_F(HardwareStatisticsTest, TwoIdsOfOneImageCountThePixelsOneTime) {
    DemandTextureLoader two(smallOptions()), one(smallOptions());
    const auto sourceOfTwo = sourceWithLevels(true), sourceOfOne = sourceWithLevels(true);
    const uint32_t a = two.createTexture(sourceOfTwo, singleLevel());
    const uint32_t b = two.createTexture(sourceOfTwo, TextureDescriptor{});
    const uint32_t c = one.createTexture(sourceOfOne, singleLevel());
    request(two, {a, b}, 2);
    request(one, {c}, 1);
    const Statistics ofTwo = two.getStatistics(), ofOne = one.getStatistics();
    EXPECT_EQ(ofTwo.residentTextureBytes, ofOne.residentTextureBytes);
    EXPECT_EQ(ofTwo.residentTextureBytes, 20u);
    EXPECT_EQ(ofTwo.numResidentTextures, 2u);
    EXPECT_EQ(ofOne.numResidentTextures, 1u);
    EXPECT_EQ(ofTwo.numTextures, 2u);
    EXPECT_EQ(ofOne.numTextures, 1u);
    EXPECT_EQ(ofTwo.numImageSources, 1u);
    EXPECT_EQ(sourceOfTwo->reads, sourceOfOne->reads);
}

// The budget counts the pixels of an image with two ids one time: in the estimate of a pass, and in the total.
// The budget is that of two images. An image with two ids and a second image are all resident, and no eviction
// ran. With the bytes of the first image counted two times, the pass for the second image evicts the first.
TEST_F(RegistrationErrors, TheBudgetCountsASharedImageOneTime) {
    for (bool onePass : {true, false}) {
        SCOPED_TRACE(onePass ? "the three ids in one pass" : "the second image in a pass of its own");
        ScopedFaults faults;
        DemandTextureLoader loader(budgetOptions(4, 32));
        auto x = std::make_shared<RegistrationSource>(), y = std::make_shared<RegistrationSource>();
        const uint32_t a = loader.createTexture(x, singleLevel());
        const uint32_t b = loader.createTexture(x, singleLevel());
        const uint32_t c = loader.createTexture(y, singleLevel());
        DeviceContextBlock block;
        if (onePass) {
            request(loader, {a, b, c}, 3, block);
        } else {
            request(loader, {a, b}, 2, block);
            request(loader, {c}, 1, block);
        }
        EXPECT_EQ(recordsOf(*faults.state, HipOperation::FreeArray), 0u) << "the pass evicted";
        EXPECT_TRUE(residentFlag(block, a));
        EXPECT_TRUE(residentFlag(block, b));
        EXPECT_TRUE(residentFlag(block, c));
        EXPECT_EQ(loader.getStatistics().residentTextureBytes, 32u);
    }
}

// The estimate of a pass has the bytes of an image one time, and an image whose pixel memory is there adds
// nothing to it. The budget is that of two images, and the image Z is resident.
//  - A pass with both ids of the image X, which is not loaded: the estimate is the bytes of X one time, so the
//    pass evicts nothing. With the bytes of X one time for each id, the pass evicts Z.
//  - The image X is resident too, through one id. A pass with a new id of X: the estimate is zero, so the pass
//    evicts nothing. With the bytes of X in the estimate, the pass evicts Z: X is no victim, because a request of
//    the pass names it.
TEST_F(RegistrationErrors, TheEstimateOfAPassCountsASharedImageOneTime) {
    for (bool newId : {false, true}) {
        SCOPED_TRACE(newId ? "a pass with a new id of an image whose pixels are there"
                           : "a pass with both ids of an image that is not loaded");
        ScopedFaults faults;
        DemandTextureLoader loader(budgetOptions(4, 32));
        auto x = std::make_shared<RegistrationSource>(), z = std::make_shared<RegistrationSource>();
        const uint32_t ofZ = loader.createTexture(z, singleLevel());
        const uint32_t a = loader.createTexture(x, singleLevel());
        uint32_t b = InvalidTextureId;
        DeviceContextBlock block;
        if (newId) {
            request(loader, {ofZ, a}, 2, block);
            b = loader.createTexture(x, singleLevel());
            ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {b}, block));
        } else {
            b = loader.createTexture(x, singleLevel());
            request(loader, {ofZ}, 1, block);
            ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {a, b}, block));
        }
        EXPECT_EQ(recordsOf(*faults.state, HipOperation::FreeArray), 0u) << "the pass evicted";
        EXPECT_TRUE(residentFlag(block, ofZ)) << "the pass made room that the image X does not need";
        EXPECT_TRUE(residentFlag(block, a));
        EXPECT_TRUE(residentFlag(block, b));
        EXPECT_EQ(x->reads, 1u);
        EXPECT_EQ(z->reads, 1u);
        const Statistics stats = loader.getStatistics();
        EXPECT_EQ(stats.numResidentTextures, 3u);
        EXPECT_EQ(stats.residentTextureBytes, 32u);
    }
}

// An id that is registered after the pixels of its image loaded is not resident. Its request makes one texture
// object and reads nothing: no allocation, no copy, no bytes more. The same for three late ids in one pass, and
// for a late id of an image whose read failed: its texel of zero has 4 bytes before and after.
TEST_F(RegistrationErrors, AnIdThatIsRegisteredAfterTheLoadNeedsOneRequestAndNoRead) {
    for (bool readFails : {false, true}) {
        SCOPED_TRACE(readFails ? "an image whose read fails" : "an image whose read passes");
        ScopedFaults faults;
        DemandTextureLoader loader(smallOptions(8));
        auto source = std::make_shared<RegistrationSource>();
        source->failRead = readFails;
        const size_t bytes = readFails ? 4u : 16u;
        const uint32_t a = loader.createTexture(source, singleLevel());
        DeviceContextBlock block;
        request(loader, {a}, 1, block);
        ASSERT_EQ(loader.getStatistics().residentTextureBytes, bytes);

        const auto hipWork = [&] {
            return std::array<size_t, 4>{recordsOf(*faults.state, HipOperation::CreateSampler),
                                         recordsOf(*faults.state, HipOperation::AllocateArray),
                                         recordsOf(*faults.state, HipOperation::AllocateMipmapped),
                                         recordsOf(*faults.state, HipOperation::Upload)};
        };
        TextureDescriptor clamp = singleLevel();
        clamp.addressMode[0] = clamp.addressMode[1] = hipAddressModeClamp;
        const uint32_t late = loader.createTexture(source, clamp);
        loader.launchPrepare(nullptr, block);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_FALSE(residentFlag(block, late)) << "an id that is registered after the load is resident with no request";
        EXPECT_EQ(textureObject(block, late), hipTextureObject_t{});
        EXPECT_EQ(loader.getStatistics().numResidentTextures, 1u);

        auto before = hipWork();
        const unsigned int reads = source->reads;
        request(loader, {late}, 1, block);
        auto after = hipWork();
        EXPECT_EQ(after[0], before[0] + 1) << "one texture object";
        EXPECT_EQ(after[1], before[1]) << "an allocation of an array";
        EXPECT_EQ(after[2], before[2]);
        EXPECT_EQ(after[3], before[3]) << "a copy of pixels";
        EXPECT_EQ(source->reads, reads) << "a read of the image";
        EXPECT_TRUE(residentFlag(block, late));
        EXPECT_EQ(arrayOf(block, late), arrayOf(block, a));
        EXPECT_EQ(objectDescOf(block, late).addressMode[0], hipAddressModeClamp);
        Statistics stats = loader.getStatistics();
        EXPECT_EQ(stats.numResidentTextures, 2u);
        EXPECT_EQ(stats.residentTextureBytes, bytes) << "the object of a late id counted the pixels again";
        EXPECT_EQ(stats.numFailedReads, readFails ? 1u : 0u);

        // Three late ids in one pass, on the threads of the pool.
        std::vector<uint32_t> ids;
        for (int i = 0; i < 3; ++i)
            ids.push_back(loader.createTexture(source, singleLevel()));
        before = hipWork();
        request(loader, ids, 3, block);
        after = hipWork();
        EXPECT_EQ(after[0], before[0] + 3);
        EXPECT_EQ(after[1] + after[2] + after[3], before[1] + before[2] + before[3]);
        EXPECT_EQ(source->reads, reads);
        stats = loader.getStatistics();
        EXPECT_EQ(stats.numResidentTextures, 5u);
        EXPECT_EQ(stats.residentTextureBytes, bytes);
        EXPECT_EQ(stats.numFailedRequests, 0u);
    }
}

// The object of a late id does not make its image young again. The budget is that of one image, and an image is
// no victim before it is loaded for 3 launches. The image X loads at the launch 1. At the launch 4 a new id of X
// gets its object. At the launch 5 a request for the image Y needs the room of X: X is a victim, because its
// pixels are 4 launches old. A control with no new id gives the same eviction.
TEST_F(RegistrationErrors, AnObjectForALateIdDoesNotChangeTheLoadAgeOfTheImage) {
    for (bool lateId : {true, false}) {
        SCOPED_TRACE(lateId ? "with a late id at the launch 4" : "the control with no late id");
        DemandTextureLoader loader(budgetOptions(4, 16, 3));
        auto x = std::make_shared<RegistrationSource>(), y = std::make_shared<RegistrationSource>();
        const uint32_t a = loader.createTexture(x, singleLevel());
        const uint32_t c = loader.createTexture(y, singleLevel());
        DeviceContextBlock block;
        ASSERT_NO_FATAL_FAILURE(pass(loader, {a}, block));  // the launch 1
        loader.launchPrepare(nullptr, block);               // the launch 2
        loader.launchPrepare(nullptr, block);               // the launch 3
        uint32_t b = InvalidTextureId;
        if (lateId) {
            b = loader.createTexture(x, singleLevel());
            ASSERT_NO_FATAL_FAILURE(pass(loader, {b}, block));  // the launch 4
            EXPECT_EQ(loader.getStatistics().numResidentTextures, 2u);
        } else {
            loader.launchPrepare(nullptr, block);  // the launch 4
        }
        ASSERT_NO_FATAL_FAILURE(pass(loader, {c}, block));  // the launch 5
        loader.launchPrepare(nullptr, block);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_FALSE(residentFlag(block, a)) << "the image X is no victim: the object of the late id set its load age again";
        if (lateId)
            EXPECT_FALSE(residentFlag(block, b));
        EXPECT_TRUE(residentFlag(block, c));
        EXPECT_EQ(loader.getStatistics().residentTextureBytes, 16u);
        EXPECT_EQ(x->reads, 1u);
    }
}

// A pass with both ids of the image X and the one id of the image Y, on the threads of the pool: the pass has
// one work for each image. One read of X and one of Y, two arrays, and three resident ids.
TEST_F(RegistrationErrors, TwoIdsOfOneImageInOnePassGiveOneRead) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions(4));
    auto x = std::make_shared<RegistrationSource>(), y = std::make_shared<RegistrationSource>();
    const uint32_t a = loader.createTexture(x, singleLevel());
    const uint32_t c = loader.createTexture(y, singleLevel());
    const uint32_t b = loader.createTexture(x, singleLevel());
    DeviceContextBlock block;
    request(loader, {a, c, b}, 3, block);
    EXPECT_EQ(x->reads, 1u);
    EXPECT_EQ(y->reads, 1u);
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::AllocateArray), 2u);
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::CreateSampler), 3u);
    EXPECT_EQ(arrayOf(block, a), arrayOf(block, b));
    EXPECT_NE(arrayOf(block, a), arrayOf(block, c));
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 32u);
}

// unloadTexture() of one id frees the pixels of each id of the image, in the call: the object of each id first,
// and then the array. No id of the image is resident after it. A launch that samples both requests both, and
// the pass reads the image one time. The same for an unload through the other id.
TEST_F(RegistrationErrors, AnUnloadOfOneIdFreesThePixelsOfEachIdAndEachLoadsAgain) {
    for (int which : {0, 1}) {
        SCOPED_TRACE(which == 0 ? "unloadTexture() of the first id" : "unloadTexture() of the second id");
        ScopedFaults faults;
        DemandTextureLoader loader(smallOptions(4));
        auto source = std::make_shared<RegistrationSource>();
        TextureDescriptor clamp = singleLevel();
        clamp.addressMode[0] = clamp.addressMode[1] = hipAddressModeClamp;
        const uint32_t ids[2] = {loader.createTexture(source, singleLevel()), loader.createTexture(source, clamp)};
        DeviceContextBlock block;
        request(loader, {ids[0], ids[1]}, 2, block);
        const size_t recordsBefore = faults.state->records().size();

        loader.unloadTexture(ids[which]);
        const auto records = faults.state->records();
        ASSERT_EQ(records.size(), recordsBefore + 3) << "two objects and one array";
        EXPECT_EQ(records[recordsBefore].operation, HipOperation::DestroySampler);
        EXPECT_EQ(records[recordsBefore + 1].operation, HipOperation::DestroySampler);
        EXPECT_EQ(records[recordsBefore + 2].operation, HipOperation::FreeArray);
        Statistics stats = loader.getStatistics();
        EXPECT_EQ(stats.numResidentTextures, 0u);
        EXPECT_EQ(stats.residentTextureBytes, 0u);
        EXPECT_EQ(stats.numTextures, 2u);
        loader.launchPrepare(nullptr, block);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        for (uint32_t id : ids) {
            EXPECT_FALSE(residentFlag(block, id)) << "the id " << id;
            EXPECT_EQ(textureObject(block, id), hipTextureObject_t{}) << "the id " << id;
        }
        // An unload of the other id finds nothing to free.
        loader.unloadTexture(ids[1 - which]);
        EXPECT_EQ(recordsOf(*faults.state, HipOperation::DestroySampler), 2u);
        EXPECT_EQ(recordsOf(*faults.state, HipOperation::FreeArray), 1u);

        request(loader, {ids[0], ids[1]}, 2, block);
        EXPECT_EQ(source->reads, 2u) << "one read for the two ids";
        ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, ids[0]));
        ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, ids[1]));
        EXPECT_EQ(arrayOf(block, ids[0]), arrayOf(block, ids[1]));
        EXPECT_EQ(objectDescOf(block, ids[1]).addressMode[0], hipAddressModeClamp);
        EXPECT_EQ(loader.getStatistics().residentTextureBytes, 16u);
    }
}

// An eviction takes the pixels of each id of its image. The budget is that of one image. The image X with two
// ids is resident. A request for the image Y evicts X: no id of X is resident, and the bytes are those of Y.
// A launch that samples both ids of X loads X again with one read, and evicts Y.
TEST_F(RegistrationErrors, AnEvictionTakesThePixelsOfEachIdAndEachLoadsAgain) {
    ScopedFaults faults;
    DemandTextureLoader loader(budgetOptions(4, 16));
    auto x = std::make_shared<RegistrationSource>(), y = std::make_shared<RegistrationSource>();
    const uint32_t a = loader.createTexture(x, singleLevel());
    const uint32_t b = loader.createTexture(x, singleLevel());
    const uint32_t c = loader.createTexture(y, singleLevel());
    DeviceContextBlock block;
    request(loader, {a, b}, 2, block);
    ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {c}, block));
    EXPECT_FALSE(residentFlag(block, a));
    EXPECT_FALSE(residentFlag(block, b));
    EXPECT_EQ(textureObject(block, a), hipTextureObject_t{});
    EXPECT_EQ(textureObject(block, b), hipTextureObject_t{});
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::DestroySampler), 2u);
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::FreeArray), 1u);
    Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 1u);
    EXPECT_EQ(stats.residentTextureBytes, 16u);

    ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {a, b}, block));
    EXPECT_EQ(x->reads, 2u) << "one read for the two ids";
    ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, a));
    ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, b));
    EXPECT_FALSE(residentFlag(block, c));
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 2u);
    EXPECT_EQ(stats.residentTextureBytes, 16u);
}

// The eviction priority of an image is the strongest priority of its ids. The budget is that of two images.
// The images X, with two ids, and Y are resident, and a request for the image Z needs the room of one image.
//  - X has an id with Low and an id with KeepResident, in each order: Y goes, and not X.
//  - X has Low and Normal and was loaded after Y, which has Normal: both images have Normal, so the older one
//    goes. That is Y. With the weakest priority of its ids, X goes.
TEST_F(RegistrationErrors, TheStrongestPriorityOfTheIdsOfAnImageDecidesItsEviction) {
    struct Case {
        const char* name;
        EvictionPriority first, second;
        bool xIsLoadedFirst;
    };
    for (const Case& c : {Case{"Low and KeepResident", EvictionPriority::Low, EvictionPriority::KeepResident, true},
                          Case{"KeepResident and Low", EvictionPriority::KeepResident, EvictionPriority::Low, true},
                          Case{"Low and Normal, loaded after Y", EvictionPriority::Low, EvictionPriority::Normal, false}}) {
        SCOPED_TRACE(c.name);
        DemandTextureLoader loader(budgetOptions(8, 32));
        auto x = std::make_shared<RegistrationSource>(), y = std::make_shared<RegistrationSource>();
        auto z = std::make_shared<RegistrationSource>();
        const uint32_t a = loader.createTexture(x, singleLevel());
        const uint32_t b = loader.createTexture(x, singleLevel());
        const uint32_t ofY = loader.createTexture(y, singleLevel());
        const uint32_t ofZ = loader.createTexture(z, singleLevel());
        hardwareImpl(loader)->updateEvictionPriority(a, c.first);
        hardwareImpl(loader)->updateEvictionPriority(b, c.second);
        DeviceContextBlock block;
        if (c.xIsLoadedFirst) {
            request(loader, {a, b}, 2, block);
            request(loader, {ofY}, 1, block);
        } else {
            request(loader, {ofY}, 1, block);
            request(loader, {a, b}, 2, block);
        }
        ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {ofZ}, block));
        EXPECT_TRUE(residentFlag(block, a)) << "the image X went";
        EXPECT_TRUE(residentFlag(block, b));
        EXPECT_FALSE(residentFlag(block, ofY)) << "the image Y stays";
        EXPECT_EQ(loader.getStatistics().residentTextureBytes, 32u);
    }
}

// A HIP error of the texture object of one id of an image. The other ids of the image get their objects.
//  - Both ids in one pass, on the pool: the id whose object failed is not resident, it counts 1 in
//    numFailedRequests and has one line in the log. The pixels count one time.
//  - The next request for that id makes its object on the pixels that are there: no allocation, no copy, no
//    read, and no bytes more.
//  - A pass that requested the first id only does not throw for the object of the second: no launch asked for
//    it. No count grows.
TEST_F(RegistrationErrors, AHipErrorOfAnObjectLeavesTheOtherIdsResident) {
    for (bool bothRequested : {true, false}) {
        SCOPED_TRACE(bothRequested ? "a request for both ids" : "a request for the first id only");
        ScopedFaults faults;
        DemandTextureLoader loader(smallOptions(4));
        auto source = std::make_shared<RegistrationSource>();
        const uint32_t a = loader.createTexture(source, singleLevel());
        const uint32_t b = loader.createTexture(source, singleLevel());
        faults.state->fail(HipOperation::CreateSampler, hipErrorNotSupported, 2);
        DeviceContextBlock block;
        LoaderLogCapture log;
        if (bothRequested)
            request(loader, {a, b}, 1, block);
        else
            request(loader, {a}, 1, block);
        const std::string text = log.stop();
        EXPECT_TRUE(residentFlag(block, a));
        EXPECT_FALSE(residentFlag(block, b));
        EXPECT_EQ(textureObject(block, b), hipTextureObject_t{});
        Statistics stats = loader.getStatistics();
        EXPECT_EQ(stats.numFailedRequests, bothRequested ? 1u : 0u);
        EXPECT_EQ(countLines(text, "texture " + std::to_string(b) + " did not load"), bothRequested ? 1u : 0u) << text;
        EXPECT_EQ(countLines(text, "did not load"), bothRequested ? 1u : 0u) << text;
        EXPECT_EQ(stats.numResidentTextures, 1u);
        EXPECT_EQ(stats.residentTextureBytes, 16u) << "the pixels count one time";
        EXPECT_EQ(stats.numFailedReads, 0u);

        // The second try for the id: its object, on the pixels that are there.
        const size_t allocations = recordsOf(*faults.state, HipOperation::AllocateArray);
        const size_t copies = recordsOf(*faults.state, HipOperation::Upload);
        const size_t objects = recordsOf(*faults.state, HipOperation::CreateSampler);
        request(loader, {b}, 1, block);
        EXPECT_EQ(recordsOf(*faults.state, HipOperation::CreateSampler), objects + 1);
        EXPECT_EQ(recordsOf(*faults.state, HipOperation::AllocateArray), allocations);
        EXPECT_EQ(recordsOf(*faults.state, HipOperation::Upload), copies);
        EXPECT_EQ(source->reads, 1u);
        ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, b));
        EXPECT_EQ(arrayOf(block, a), arrayOf(block, b));
        stats = loader.getStatistics();
        EXPECT_EQ(stats.numResidentTextures, 2u);
        EXPECT_EQ(stats.residentTextureBytes, 16u) << "the second try counted the pixels again";
    }
}

// The second try for an object that failed does not make the image young again: the case of
// AnObjectForALateIdDoesNotChangeTheLoadAgeOfTheImage, with an id whose object failed at the launch 1 and is
// made at the launch 4.
TEST_F(RegistrationErrors, ASecondTryForAnObjectDoesNotChangeTheLoadAgeOfTheImage) {
    ScopedFaults faults;
    DemandTextureLoader loader(budgetOptions(4, 16, 3));
    auto x = std::make_shared<RegistrationSource>(), y = std::make_shared<RegistrationSource>();
    const uint32_t a = loader.createTexture(x, singleLevel());
    const uint32_t b = loader.createTexture(x, singleLevel());
    const uint32_t c = loader.createTexture(y, singleLevel());
    faults.state->fail(HipOperation::CreateSampler, hipErrorNotSupported, 2);
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(pass(loader, {a}, block));  // the launch 1: the object of b fails
    loader.launchPrepare(nullptr, block);               // the launch 2
    loader.launchPrepare(nullptr, block);               // the launch 3
    ASSERT_NO_FATAL_FAILURE(pass(loader, {b}, block));  // the launch 4: the second try
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 2u);
    ASSERT_NO_FATAL_FAILURE(pass(loader, {c}, block));  // the launch 5
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    EXPECT_FALSE(residentFlag(block, a)) << "the image X is no victim: the second try set its load age again";
    EXPECT_FALSE(residentFlag(block, b));
    EXPECT_TRUE(residentFlag(block, c));
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 16u);
}

// A HIP error of the object of the one id of an image, on the thread of the caller: the pass throws, and the
// loader frees the pixels: it holds no pixel memory that no id can sample. The second try reads the image
// again and counts the pixels one time.
TEST_F(RegistrationErrors, AHipErrorOfTheOnlyObjectFreesThePixels) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions(2));
    auto source = std::make_shared<RegistrationSource>();
    const uint32_t id = loader.createTexture(source, singleLevel());
    faults.state->fail(HipOperation::CreateSampler, hipErrorNotSupported);
    DeviceContextBlock block;
    std::string text;
    ASSERT_NO_FATAL_FAILURE(requestThrows(loader, {id}, text, block));
    EXPECT_TRUE(namesHipError(text, hipErrorNotSupported)) << text;
    EXPECT_NE(text.find("the load of texture 0: hipCreateTextureObject failed"), std::string::npos) << text;
    EXPECT_FALSE(residentFlag(block, id));
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::FreeArray), 1u);
    Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 0u);
    EXPECT_EQ(stats.residentTextureBytes, 0u);

    request(loader, {id}, 1, block);
    EXPECT_EQ(source->reads, 2u);
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::AllocateArray), 2u);
    ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, id));
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 1u);
    EXPECT_EQ(stats.residentTextureBytes, 16u) << "the failed try left bytes in the total";
}

// A HIP error of the pixel memory of an image with three ids, on a thread of the pool. The pass has a request for
// two ids of the image X and for the image Y, and the allocation of the array of X fails. Each id of X that the
// pass requested counts 1 in numFailedRequests and has its one line "did not load". The third id of X, which no
// request names, counts nothing and has no line. No id of X is resident, and Y loads. The next pass loads X for
// its three ids, with no new line and no new count.
TEST_F(RegistrationErrors, AHipErrorOfThePixelsOfASharedImageCountsEachRequestedId) {
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions(4));
    // X has one level and Y has two: the load of Y allocates a mipmapped array, and makes no call of the
    // operation that fails.
    auto x = sourceWithLevels(false), y = sourceWithLevels(true);
    const uint32_t a = loader.createTexture(x, singleLevel());
    const uint32_t b = loader.createTexture(x, singleLevel());
    const uint32_t c = loader.createTexture(x, singleLevel());
    const uint32_t ofY = loader.createTexture(y, singleLevel());
    faults.state->fail(HipOperation::AllocateArray, hipErrorInvalidValue);

    const auto didNotLoad = [](uint32_t id) { return "texture " + std::to_string(id) + " did not load"; };
    DeviceContextBlock block;
    Ticket ticket;
    {
        LoaderLogCapture log(LogLevel::Warn);
        ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {a, b, ofY}, block));
        EXPECT_NO_THROW(ticket = loader.processRequests(nullptr, block));
        const std::string logged = log.stop();
        EXPECT_EQ(countLines(logged, didNotLoad(a)), 1u) << logged;
        EXPECT_EQ(countLines(logged, didNotLoad(b)), 1u) << logged;
        EXPECT_EQ(countLines(logged, didNotLoad(c)), 0u) << "no request names this id: " << logged;
        EXPECT_EQ(countLines(logged, "did not load"), 2u) << logged;
        EXPECT_EQ(countLines(logged, hipGetErrorString(hipErrorInvalidValue)), 2u) << logged;
    }
    EXPECT_EQ(ticket.numTasksTotal(), 3);
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numFailedRequests, 2u) << "1 for each id of the image that the pass requested";
    EXPECT_EQ(stats.numFailedReads, 0u);
    EXPECT_EQ(stats.numResidentTextures, 1u);
    EXPECT_EQ(stats.residentTextureBytes, 20u);
    for (uint32_t id : {a, b, c}) {
        EXPECT_FALSE(residentFlag(block, id)) << "the id " << id;
        EXPECT_EQ(textureObject(block, id), hipTextureObject_t{}) << "the id " << id;
    }
    ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, ofY, true));
    EXPECT_EQ(x->reads, 1u);

    // The next pass, with no fault: the image X loads for its three ids.
    LoaderLogCapture log(LogLevel::Warn);
    request(loader, {a, b}, 3, block);
    for (uint32_t id : {a, b, c})
        ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, id));
    const std::string logged = log.stop();
    EXPECT_EQ(countLines(logged, "did not load"), 0u) << logged;
    EXPECT_EQ(x->reads, 2u);
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numFailedRequests, 2u);
    EXPECT_EQ(stats.numResidentTextures, 4u);
    EXPECT_EQ(stats.residentTextureBytes, 36u);
}

// HIP refuses a texture object with coordinates that are not normalized on a mipmapped array (measured on
// gfx1201: the error 911). An id with such a descriptor on an image with mip levels gets no object. The other
// ids of the image are resident. A request for that id throws the HIP error on the thread of the caller, as
// the load of such a texture did before the ids of an image shared their pixels. On a runtime that makes the
// object, the id is resident.
TEST_F(RegistrationErrors, AnIdWhoseObjectHipRefusesLeavesTheOtherIdsOfItsImageResident) {
    DemandTextureLoader loader(smallOptions(4));
    auto source = sourceWithLevels(true);
    TextureDescriptor notNormalized = singleLevel();
    notNormalized.normalizedCoords = false;
    notNormalized.addressMode[0] = notNormalized.addressMode[1] = hipAddressModeClamp;
    const uint32_t a = loader.createTexture(source, singleLevel());
    const uint32_t b = loader.createTexture(source, notNormalized);
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {a}, block));
    EXPECT_NO_THROW(loader.processRequests(nullptr, block)) << "the pass threw for an id that no launch asked for";
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, a, true));
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 20u);
    if (residentFlag(block, b)) {
        std::cout << "this runtime makes a texture object with coordinates that are not normalized on a mipmapped array\n";
        EXPECT_EQ(objectDescOf(block, b).normalizedCoords, 0);
        return;
    }
    EXPECT_EQ(loader.getStatistics().numFailedRequests, 0u);
    std::string text;
    ASSERT_NO_FATAL_FAILURE(requestThrows(loader, {b}, text, block));
    EXPECT_NE(text.find("the load of texture 1: hipCreateTextureObject failed"), std::string::npos) << text;
    EXPECT_TRUE(residentFlag(block, a));
    EXPECT_FALSE(residentFlag(block, b));
    EXPECT_EQ(source->reads, 2u) << "the request for the id whose object fails read the image again";
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 20u);
}

// The texels of the pixel memory of an id, as float values of 4 channels, and its handle.
struct StoredFloats {
    const void* array = nullptr;
    std::vector<float> texels;
};

void readStoredFloats(const DeviceContextBlock& block, uint32_t id, unsigned int width, unsigned int height,
                      StoredFloats& stored) {
    const hipTextureObject_t object = textureObject(block, id);
    ASSERT_NE(object, hipTextureObject_t{});
    hipResourceDesc resource{};
    ASSERT_EQ(hipGetTextureObjectResourceDesc(&resource, object), hipSuccess);
    ASSERT_EQ(resource.resType, hipResourceTypeArray);
    stored.array = resource.res.array.array;
    stored.texels.assign(size_t(width) * height * 4, -1234.5f);
    const size_t rowBytes = size_t(width) * 4 * sizeof(float);
    ASSERT_EQ(hipMemcpy2DFromArray(stored.texels.data(), rowBytes, resource.res.array.array, 0, 0, rowBytes, height,
                                   hipMemcpyDeviceToHost), hipSuccess);
}

// An image with 8 unsigned bits for each channel has one pixel memory for its ids with sRGB and its ids without
// it, in each order of the calls. The object of each id has the sRGB flag of its descriptor. One read, the
// pixels count one time, and an unload through an id with sRGB takes the pixels of the ids without it too.
TEST_F(RegistrationErrors, AnSrgbIdAndALinearIdOfAByteImageShareThePixels) {
    for (bool mipmapped : {false, true}) {
        for (bool srgbFirst : {false, true}) {
            SCOPED_TRACE(testing::Message() << (mipmapped ? "two levels" : "one level") << ", the id "
                                            << (srgbFirst ? "with" : "without") << " sRGB first");
            DemandTextureLoader loader(smallOptions(4));
            auto source = sourceWithLevels(mipmapped);
            TextureDescriptor srgb = singleLevel();
            srgb.sRGB = true;
            const uint32_t first = loader.createTexture(source, srgbFirst ? srgb : singleLevel());
            const uint32_t second = loader.createTexture(source, srgbFirst ? singleLevel() : srgb);
            const uint32_t s = srgbFirst ? first : second, l = srgbFirst ? second : first;
            TextureDescriptor srgbMirror = srgb;
            srgbMirror.addressMode[0] = srgbMirror.addressMode[1] = hipAddressModeMirror;
            const uint32_t third = loader.createTexture(source, srgbMirror);
            EXPECT_EQ(second, first + 1);
            DeviceContextBlock block;
            request(loader, {first}, 3, block);
            EXPECT_EQ(source->reads, mipmapped ? 2u : 1u) << "one read of each level";
            for (uint32_t id : {l, s, third})
                ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, id, mipmapped));
            EXPECT_EQ(arrayOf(block, l), arrayOf(block, s)) << "the sRGB id and the linear id have pixels of their own";
            EXPECT_EQ(arrayOf(block, l), arrayOf(block, third));
            EXPECT_EQ(objectDescOf(block, l).sRGB, 0);
            EXPECT_EQ(objectDescOf(block, s).sRGB, 1);
            EXPECT_EQ(objectDescOf(block, third).sRGB, 1);
            EXPECT_EQ(objectDescOf(block, third).addressMode[0], hipAddressModeMirror);
            Statistics stats = loader.getStatistics();
            EXPECT_EQ(stats.numTextures, 3u);
            EXPECT_EQ(stats.numImageSources, 1u);
            EXPECT_EQ(stats.numResidentTextures, 3u);
            EXPECT_EQ(stats.residentTextureBytes, mipmapped ? 20u : 16u);

            loader.unloadTexture(s);
            loader.launchPrepare(nullptr, block);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            EXPECT_FALSE(residentFlag(block, l)) << "the unload of the sRGB id left the pixels of the linear id";
            EXPECT_FALSE(residentFlag(block, s));
            EXPECT_EQ(loader.getStatistics().residentTextureBytes, 0u);
            request(loader, {l, s}, 3, block);
            EXPECT_EQ(source->reads, mipmapped ? 4u : 2u);
            EXPECT_EQ(objectDescOf(block, l).sRGB, 0);
            EXPECT_EQ(objectDescOf(block, s).sRGB, 1);
            EXPECT_EQ(loader.getStatistics().residentTextureBytes, mipmapped ? 20u : 16u);
        }
    }
}

// An image of a format that the loader converts on the host: 16 unsigned bits, half and float. Its id with sRGB
// and its id without it have pixels of their own: two arrays, two reads, and the bytes two times. The texels of
// the first are the converted values, and those of the second are the plain values. A request for one id
// leaves the other not resident, and an unload of one leaves the other resident. A second id with sRGB is on
// the array of the first one.
TEST_F(RegistrationErrors, IdsWithAnotherSrgbValueOfAHostConvertedImageHaveTheirOwnPixels) {
    for (unsigned int formatIndex : {2u, 6u, 7u}) {
        SCOPED_TRACE(testing::Message() << "format " << formats[formatIndex].format);
        DemandTextureLoader loader(smallOptions(4));
        auto source = std::make_shared<TypedImageSource>(makeSource(formatIndex, 4));
        // The host reference: the pixels of the load, plain and converted.
        internal::ImageData plain = internal::decodeImagePixels(source->pixels.data(), source->info);
        internal::ImageData converted = internal::decodeImagePixels(source->pixels.data(), source->info);
        internal::linearizeFloatSRGB(converted);
        ASSERT_TRUE(plain.isFloat());
        ASSERT_NE(plain.floats, converted.floats);
        const size_t bytes = plain.sizeBytes();

        TextureDescriptor srgb = singleLevel();
        srgb.sRGB = true;
        const uint32_t s = loader.createTexture(source, srgb);
        const uint32_t l = loader.createTexture(source, singleLevel());
        EXPECT_EQ(loader.getStatistics().numImageSources, 1u);
        DeviceContextBlock block;
        request(loader, {s}, 1, block);
        EXPECT_TRUE(residentFlag(block, s));
        EXPECT_FALSE(residentFlag(block, l)) << "the request for the sRGB id made the linear id resident";
        EXPECT_EQ(source->reads, 1u);
        EXPECT_EQ(loader.getStatistics().residentTextureBytes, bytes);
        request(loader, {l}, 1, block);
        EXPECT_EQ(source->reads, 2u) << "each pixel memory has its read";
        Statistics stats = loader.getStatistics();
        EXPECT_EQ(stats.numResidentTextures, 2u);
        EXPECT_EQ(stats.residentTextureBytes, 2 * bytes);
        StoredFloats ofS, ofL;
        ASSERT_NO_FATAL_FAILURE(readStoredFloats(block, s, plain.width, plain.height, ofS));
        ASSERT_NO_FATAL_FAILURE(readStoredFloats(block, l, plain.width, plain.height, ofL));
        EXPECT_NE(ofS.array, ofL.array);
        EXPECT_EQ(ofS.texels, converted.floats);
        EXPECT_EQ(ofL.texels, plain.floats);
        EXPECT_EQ(objectDescOf(block, s).sRGB, 0) << "the loader converted these pixels on the host";

        // A second id with sRGB is on the pixels of the first one.
        const uint32_t s2 = loader.createTexture(source, srgb);
        request(loader, {s2}, 1, block);
        EXPECT_EQ(arrayOf(block, s2), ofS.array);
        EXPECT_EQ(source->reads, 2u);
        EXPECT_EQ(loader.getStatistics().residentTextureBytes, 2 * bytes);

        // An unload of the linear id leaves the ids with sRGB.
        loader.unloadTexture(l);
        loader.launchPrepare(nullptr, block);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_FALSE(residentFlag(block, l));
        EXPECT_TRUE(residentFlag(block, s));
        EXPECT_TRUE(residentFlag(block, s2));
        EXPECT_EQ(loader.getStatistics().residentTextureBytes, bytes);
    }
}

// The kind of an image source is the format of its first open. A read of an image source that was 8-bit then
// and that gives float pixels is a read that failed: one pixel memory cannot serve an sRGB id and a linear id
// with float pixels. Both ids read zero, with 1 in numFailedReads and one line for each id. After an unload,
// with the 8-bit format again, both ids have the texels of the image, each with its sRGB flag.
// A float image source that gives 8-bit pixels at the read loads.
TEST_F(RegistrationErrors, AByteImageThatReadsWithAnotherFormatIsAFailedRead) {
    DemandTextureLoader loader(smallOptions(4));
    auto source = std::make_shared<TypedImageSource>(makeBoundaryPatternSource(false));
    const TypedImageSource asFloat = makeBoundaryPatternSource(true);
    const std::vector<unsigned char> bytePixels = source->pixels;
    TextureDescriptor srgb = singleLevel();
    srgb.sRGB = true;
    const uint32_t l = loader.createTexture(source, singleLevel());
    const uint32_t s = loader.createTexture(source, srgb);
    // The source changes its format after its registration.
    source->info.format = HIP_AD_FORMAT_FLOAT;
    source->pixels = asFloat.pixels;
    DeviceContextBlock block;
    LoaderLogCapture log(LogLevel::Warn);
    request(loader, {l, s}, 2, block);
    const std::string text = log.stop();
    ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, l));
    ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, s));
    EXPECT_EQ(arrayOf(block, l), arrayOf(block, s));
    Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numFailedReads, 1u);
    EXPECT_EQ(stats.residentTextureBytes, 4u);
    const std::string reason = "the format of the image is not the 8-bit format of its registration";
    EXPECT_EQ(countLines(text, zeroLine(l) + ": " + reason), 1u) << text;
    EXPECT_EQ(countLines(text, zeroLine(s) + ": " + reason), 1u) << text;

    // The 8-bit format again: an unload, and the next request reads the image.
    source->info.format = HIP_AD_FORMAT_UNSIGNED_INT8;
    source->pixels = bytePixels;
    loader.unloadTexture(l);
    request(loader, {l, s}, 2, block);
    for (uint32_t id : {l, s}) {
        StoredTexture stored;
        ASSERT_NO_FATAL_FAILURE(readStoredTexture(block, id, stored));
        EXPECT_EQ(stored.width, 4u);
        EXPECT_EQ(stored.channelBits, 8);
        EXPECT_EQ(stored.texels, bytePixels);
    }
    EXPECT_EQ(objectDescOf(block, l).sRGB, 0);
    EXPECT_EQ(objectDescOf(block, s).sRGB, 1);
    EXPECT_EQ(loader.getStatistics().numFailedReads, 1u);

    // A float image source that gives 8-bit pixels at the read loads, with the sRGB flag of its id.
    auto floatSource = std::make_shared<TypedImageSource>(makeBoundaryPatternSource(true));
    const uint32_t f = loader.createTexture(floatSource, srgb);
    floatSource->info.format = HIP_AD_FORMAT_UNSIGNED_INT8;
    floatSource->pixels = bytePixels;
    request(loader, {f}, 1, block);
    StoredTexture stored;
    ASSERT_NO_FATAL_FAILURE(readStoredTexture(block, f, stored));
    EXPECT_EQ(stored.channelBits, 8);
    EXPECT_EQ(stored.texels, bytePixels);
    EXPECT_EQ(objectDescOf(block, f).sRGB, 1);
    EXPECT_EQ(loader.getStatistics().numFailedReads, 1u);
}

// A file name two times, with wrap and with clamp: two ids on one array, and the bytes one time. The same
// name with the other sRGB value has an array of its own, also for an 8-bit file: the format of a file is not
// known at each registration.
TEST_F(RegistrationErrors, TwoIdsOfOneFileNameShareThePixels) {
    ASSERT_TRUE(std::filesystem::exists(smallImageFile())) << smallImageFile();
    DemandTextureLoader loader(smallOptions(4));
    TextureDescriptor clamp = singleLevel();
    clamp.addressMode[0] = clamp.addressMode[1] = hipAddressModeClamp;
    const uint32_t a = hardwareImpl(loader)->createTexture(smallImageFile(), singleLevel());
    const uint32_t b = hardwareImpl(loader)->createTexture(smallImageFile(), clamp);
    EXPECT_EQ(a, 0u);
    EXPECT_EQ(b, 1u);
    DeviceContextBlock block;
    request(loader, {b}, 2, block);
    EXPECT_NE(textureObject(block, a), textureObject(block, b));
    EXPECT_EQ(arrayOf(block, a), arrayOf(block, b));
    EXPECT_EQ(objectDescOf(block, a).addressMode[0], hipAddressModeWrap);
    EXPECT_EQ(objectDescOf(block, b).addressMode[0], hipAddressModeClamp);
    const size_t bytes = 256u * 256u * 4u;
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, bytes);
    EXPECT_EQ(loader.getStatistics().numImageSources, 1u);

    TextureDescriptor srgb = singleLevel();
    srgb.sRGB = true;
    const uint32_t s = hardwareImpl(loader)->createTexture(smallImageFile(), srgb);
    EXPECT_EQ(s, 2u);
    request(loader, {s}, 1, block);
    EXPECT_NE(arrayOf(block, s), arrayOf(block, a));
    EXPECT_EQ(objectDescOf(block, s).sRGB, 1);
    EXPECT_EQ(objectDescOf(block, a).sRGB, 0);
    EXPECT_EQ(loader.getStatistics().residentTextureBytes, 2 * bytes);
    EXPECT_EQ(loader.getStatistics().numImageSources, 1u);
}

// An image that a request of the pass names is no victim of that pass. The budget is that of one image. The
// image X is resident through one id, and a second id of X is new. A pass has a request for the new id and for
// the image Y, which needs room. X stays: the new id gets its object on the pixels that are there, with no
// read. Before, the pass evicted X and read it again.
TEST_F(RegistrationErrors, AnImageThatThePassNamesIsNoVictim) {
    ScopedFaults faults;
    DemandTextureLoader loader(budgetOptions(4, 16));
    auto x = std::make_shared<RegistrationSource>(), y = std::make_shared<RegistrationSource>();
    const uint32_t a = loader.createTexture(x, singleLevel());
    const uint32_t c = loader.createTexture(y, singleLevel());
    DeviceContextBlock block;
    request(loader, {a}, 1, block);
    const uint32_t b = loader.createTexture(x, singleLevel());
    ASSERT_NO_FATAL_FAILURE(requestWithEviction(loader, {b, c}, block));
    EXPECT_TRUE(residentFlag(block, a)) << "the pass evicted an image that one of its requests names";
    EXPECT_EQ(x->reads, 1u) << "the pass read the image X again";
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::FreeArray), 0u);
    EXPECT_EQ(arrayOf(block, a), arrayOf(block, b));
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 3u);
}

// A read that fails for an image with two ids, for each kind of a failed read. A request for one id: one read,
// one texel of zero for the image, and both ids are resident and read zero. numFailedReads counts 1 for the
// load, and the log has one line for each id, with the reason. A second pass loads nothing.
TEST_F(RegistrationErrors, AReadThatFailsForASharedImageMakesEachIdZero) {
    using Failure = RegistrationSource::Failure;
    for (Failure failure : {Failure::ReturnsFalse, Failure::ThrowsRuntimeError, Failure::ThrowsBadAlloc, Failure::ThrowsInt}) {
        SCOPED_TRACE(static_cast<int>(failure));
        DemandTextureLoader loader(smallOptions(4));
        auto source = std::make_shared<RegistrationSource>();
        source->failRead = true;
        source->failure = failure;
        TextureDescriptor clamp = singleLevel();
        clamp.addressMode[0] = clamp.addressMode[1] = hipAddressModeClamp;
        const uint32_t a = loader.createTexture(source, singleLevel());
        const uint32_t b = loader.createTexture(source, clamp);
        DeviceContextBlock block;
        LoaderLogCapture log(LogLevel::Warn);
        request(loader, {a}, 2, block);
        request(loader, {a, b}, 0, block);
        const std::string text = log.stop();
        ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, a));
        ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, b));
        EXPECT_EQ(arrayOf(block, a), arrayOf(block, b));
        EXPECT_EQ(samplerRecord(block, b).desc.wrapMode0, static_cast<unsigned int>(hipAddressModeClamp));
        EXPECT_EQ(source->reads, 1u);
        const Statistics stats = loader.getStatistics();
        EXPECT_EQ(stats.numFailedReads, 1u) << "one load, one read";
        EXPECT_EQ(stats.numResidentTextures, 2u);
        EXPECT_EQ(stats.residentTextureBytes, 4u);
        EXPECT_EQ(stats.numFailedRequests, 0u);
        EXPECT_EQ(countLines(text, zeroLine(a)), 1u) << text;
        EXPECT_EQ(countLines(text, zeroLine(b)), 1u) << "the id that the pass did not request has no line: " << text;
        EXPECT_EQ(countLines(text, "reads as zero"), 2u) << text;
    }
}

// A HIP error of the texel of zero of an image with two ids, for a request of one id: the allocation, and the
// copy. The pass throws on the thread of the caller, and no id of the image is resident. The failed read has its
// count, 1 for the load, and each id of the image has its log line from before the HIP call: also the id that
// the pass did not request. That id gets no object in this pass, so no line comes with an object. The next pass
// reads the image again, makes both ids resident on one texel of zero, and writes no second line.
TEST_F(RegistrationErrors, AHipErrorOfTheTexelOfZeroOfASharedImageLeavesTheLineOfEachId) {
    for (HipOperation operation : {HipOperation::AllocateArray, HipOperation::Upload}) {
        SCOPED_TRACE(operation == HipOperation::AllocateArray ? "the allocation" : "the copy");
        ScopedFaults faults;
        DemandTextureLoader loader(smallOptions(4));
        auto source = std::make_shared<RegistrationSource>();
        source->failRead = true;
        const uint32_t a = loader.createTexture(source, singleLevel());
        const uint32_t b = loader.createTexture(source, singleLevel());
        // The read of level 0 fails, so the first HIP call of each of these operations is for the texel of zero.
        faults.state->fail(operation, hipErrorInvalidValue);

        std::string text;
        DeviceContextBlock block;
        {
            LoaderLogCapture log(LogLevel::Warn);
            ASSERT_NO_FATAL_FAILURE(requestThrows(loader, {a}, text, block));
            const std::string logged = log.stop();
            EXPECT_EQ(countLines(logged, zeroLine(a)), 1u) << logged;
            EXPECT_EQ(countLines(logged, zeroLine(b)), 1u) << "the id that the pass did not request has no line: " << logged;
            EXPECT_EQ(countLines(logged, "reads as zero"), 2u) << logged;
            EXPECT_EQ(countLines(logged, "did not load"), 0u) << logged;
        }
        EXPECT_TRUE(namesHipError(text, hipErrorInvalidValue)) << text;
        EXPECT_NE(text.find("the read of the image failed"), std::string::npos) << text;
        Statistics stats = loader.getStatistics();
        EXPECT_EQ(stats.numResidentTextures, 0u);
        EXPECT_EQ(stats.residentTextureBytes, 0u);
        EXPECT_EQ(stats.numFailedReads, 1u) << "one load, one read";
        EXPECT_EQ(stats.numFailedRequests, 0u);
        for (uint32_t id : {a, b}) {
            EXPECT_FALSE(residentFlag(block, id)) << "the id " << id;
            EXPECT_EQ(textureObject(block, id), hipTextureObject_t{}) << "the id " << id;
        }
        EXPECT_EQ(source->reads, 1u);

        // The next pass, with no fault: one read, and both ids on one texel of zero. No id gets a second line.
        LoaderLogCapture log(LogLevel::Warn);
        request(loader, {a}, 2, block);
        ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, a));
        ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, b));
        const std::string logged = log.stop();
        EXPECT_EQ(arrayOf(block, a), arrayOf(block, b));
        EXPECT_EQ(source->reads, 2u);
        stats = loader.getStatistics();
        EXPECT_EQ(stats.numFailedReads, 2u);
        EXPECT_EQ(stats.numResidentTextures, 2u);
        EXPECT_EQ(stats.residentTextureBytes, 4u);
        EXPECT_EQ(countLines(logged, "reads as zero"), 0u) << logged;
    }
}

// The log line of a failed read comes one time for each id. An id that is registered after the failure gets its
// line when it gets its object on the texel of zero. A second failed load counts again and writes no line. An
// id that is registered after a load that passed gets no line.
TEST_F(RegistrationErrors, AnIdAfterAFailedReadGetsItsLineWithItsObject) {
    DemandTextureLoader loader(smallOptions(8));
    auto source = std::make_shared<RegistrationSource>();
    source->failRead = true;
    const uint32_t a = loader.createTexture(source, singleLevel());
    const uint32_t b = loader.createTexture(source, singleLevel());
    DeviceContextBlock block;
    const auto lines = [&](const std::vector<uint32_t>& ids, size_t loaded) {
        LoaderLogCapture log(LogLevel::Warn);
        request(loader, ids, loaded, block);
        return log.stop();
    };
    // The first load of the image, and its read fails.
    std::string text = lines({a}, 2);
    EXPECT_EQ(countLines(text, zeroLine(a)), 1u) << text;
    EXPECT_EQ(countLines(text, zeroLine(b)), 1u) << text;
    EXPECT_EQ(loader.getStatistics().numFailedReads, 1u);
    // An id C is registered, and a launch samples it.
    const uint32_t c = loader.createTexture(source, singleLevel());
    text = lines({c}, 1);
    EXPECT_EQ(countLines(text, zeroLine(c)), 1u) << text;
    EXPECT_EQ(countLines(text, "reads as zero"), 1u) << text;
    EXPECT_EQ(loader.getStatistics().numFailedReads, 1u);
    ASSERT_NO_FATAL_FAILURE(expectTextureOfZeros(block, c));
    // unloadTexture( A ), then a load whose read fails again.
    loader.unloadTexture(a);
    text = lines({b}, 3);
    EXPECT_EQ(countLines(text, "reads as zero"), 0u) << text;
    EXPECT_EQ(loader.getStatistics().numFailedReads, 2u);
    // unloadTexture( A ), then a load whose read passes.
    source->failRead = false;
    loader.unloadTexture(a);
    text = lines({a}, 3);
    EXPECT_EQ(countLines(text, "reads as zero"), 0u) << text;
    EXPECT_EQ(loader.getStatistics().numFailedReads, 2u);
    for (uint32_t id : {a, b, c})
        ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, id));
    // An id D is registered after that load, and a launch samples it.
    const uint32_t d = loader.createTexture(source, singleLevel());
    text = lines({d}, 1);
    EXPECT_EQ(countLines(text, "reads as zero"), 0u) << text;
    ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, d));
    EXPECT_EQ(loader.getStatistics().numFailedReads, 2u);
}

// An unload through another id of the image while a thread loads the image for a request of the first id. The
// pass is held before the copy of the pixels. unloadTexture() of the second id returns with no HIP call, and
// the load does the unload at its end: after the pass no id of the image is resident. The next request loads
// the image again, for both ids.
TEST_F(RegistrationErrors, AnUnloadThroughAnotherIdDuringALoadIsDoneAtTheEndOfTheLoad) {
    ScopedFaults faults;
    const auto loader = std::make_shared<DemandTextureLoader>(smallOptions(4));
    auto source = std::make_shared<RegistrationSource>();
    const uint32_t a = loader->createTexture(source, singleLevel());
    const uint32_t b = loader->createTexture(source, singleLevel());
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(recordRequests(*loader, {a}, block));
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    HeldPass pass(loader, faults.state, block, HipOperation::Upload);
    ASSERT_TRUE(pass.reached()) << "the pass did not come to the copy of the pixels";
    const size_t hipCalls = faults.state->hipCallCount();
    DetachedCall unload([loader, b] { loader->unloadTexture(b); });
    ASSERT_TRUE(unload.finished()) << "unloadTexture() waits for the load of the image";
    EXPECT_EQ(faults.state->hipCallCount(), hipCalls) << "unloadTexture() made a HIP call while a thread loads the image";
    ASSERT_TRUE(pass.finish()) << "the pass did not end";

    Statistics stats = loader->getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 0u) << "the unload was lost";
    EXPECT_EQ(stats.residentTextureBytes, 0u);
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::CreateSampler), 2u);
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::DestroySampler), 2u);
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::FreeArray), 1u);
    loader->launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    EXPECT_FALSE(residentFlag(block, a));
    EXPECT_FALSE(residentFlag(block, b));
    request(*loader, {a}, 2, block);
    ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, a));
    ASSERT_NO_FATAL_FAILURE(expectTexelsOfTheSource(block, b));
    EXPECT_EQ(source->reads, 2u);
}

// createTexture() with the source of an image that a thread loads now returns the next id: it waits for no
// load.
//  - The pass is held in the copy of the pixels. The new id is registered before the pass takes its list of
//    the ids of the image: it is resident after the pass.
//  - The pass is held before its first texture object. The pass has its list then: the new id is not resident
//    after the pass, and one request makes it resident with no read.
TEST_F(RegistrationErrors, CreateTextureReturnsWhileAThreadLoadsTheImage) {
    for (bool heldInTheCopy : {true, false}) {
        SCOPED_TRACE(heldInTheCopy ? "held in the copy of the pixels" : "held before the first texture object");
        ScopedFaults faults;
        const auto loader = std::make_shared<DemandTextureLoader>(smallOptions(4));
        auto source = std::make_shared<RegistrationSource>();
        const uint32_t a = loader->createTexture(source, singleLevel());
        DeviceContextBlock block;
        ASSERT_NO_FATAL_FAILURE(recordRequests(*loader, {a}, block));
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        HeldPass pass(loader, faults.state, block, heldInTheCopy ? HipOperation::Upload : HipOperation::CreateSampler);
        ASSERT_TRUE(pass.reached()) << "the pass did not come to the hold";
        const auto late = std::make_shared<std::atomic<uint32_t>>(InvalidTextureId);
        DetachedCall create([loader, source, late] { late->store(loader->createTexture(source, singleLevel())); });
        ASSERT_TRUE(create.finished()) << "createTexture() waits for the load of the image";
        EXPECT_EQ(late->load(), a + 1);
        EXPECT_FALSE(pass.isDone());
        EXPECT_EQ(source->opens, 1u);
        ASSERT_TRUE(pass.finish()) << "the pass did not end";

        loader->launchPrepare(nullptr, block);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_TRUE(residentFlag(block, a));
        EXPECT_EQ(residentFlag(block, late->load()), heldInTheCopy);
        if (!heldInTheCopy) {
            request(*loader, {late->load()}, 1, block);
            EXPECT_TRUE(residentFlag(block, late->load()));
        }
        EXPECT_EQ(arrayOf(block, a), arrayOf(block, late->load()));
        EXPECT_EQ(source->reads, 1u);
        EXPECT_EQ(loader->getStatistics().residentTextureBytes, 16u);
    }
}

// 4096 ids of one image, the number that Arnold permits, with the 4 address modes and the 2 filters in turn. A
// request for one id: one read of each level, 4096 texture objects on one array, 4096 resident ids, and the
// bytes of the image one time. The call 4097 of createTexture() throws. An unload of one id destroys the 4096
// objects and frees the array one time.
TEST_F(RegistrationErrors, FourThousandIdsOfOneImageBecomeResidentInOnePass) {
    constexpr uint32_t Count = 4096;
    const hipTextureAddressMode modes[] = {hipAddressModeWrap, hipAddressModeClamp, hipAddressModeMirror, hipAddressModeBorder};
    ScopedFaults faults;
    DemandTextureLoader loader(smallOptions(Count));
    auto source = sourceWithLevels(true);
    const auto descriptorOf = [&](uint32_t id) {
        TextureDescriptor desc;
        desc.addressMode[0] = desc.addressMode[1] = modes[id % 4];
        desc.filterMode = (id / 4) % 2 ? hipFilterModeLinear : hipFilterModePoint;
        return desc;
    };
    for (uint32_t id = 0; id < Count; ++id)
        ASSERT_EQ(loader.createTexture(source, descriptorOf(id)), id);
    EXPECT_THROW(loader.createTexture(source, TextureDescriptor{}), std::runtime_error) << "the call 4097";
    EXPECT_EQ(source->opens, 1u);

    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(recordRequests(loader, {Count - 1}, block));
    const auto start = std::chrono::steady_clock::now();
    const Ticket ticket = loader.processRequests(nullptr, block);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    EXPECT_EQ(ticket.numTasksTotal(), 1);
    loader.launchPrepare(nullptr, block);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    std::cout << "4096 ids of one image: the pass took " << seconds << " s\n";
    EXPECT_EQ(source->reads, 2u) << "one read of each of the two levels";
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::CreateSampler), size_t(Count));
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::AllocateMipmapped), 1u) << "one array for the 4096 ids";
    Statistics stats = loader.getStatistics();
    EXPECT_EQ(stats.numTextures, size_t(Count));
    EXPECT_EQ(stats.numImageSources, 1u);
    EXPECT_EQ(stats.numResidentTextures, size_t(Count));
    EXPECT_EQ(stats.residentTextureBytes, 20u);
    // 64 of the ids, with the first and the last: each has its object on the one array, with its modes.
    const void* array = arrayOf(block, 0);
    for (uint32_t k = 0; k < 64; ++k) {
        const uint32_t id = k == 63 ? Count - 1 : k * 65;
        SCOPED_TRACE(id);
        EXPECT_TRUE(residentFlag(block, id));
        EXPECT_EQ(arrayOf(block, id), array);
        const hipTextureDesc desc = objectDescOf(block, id);
        EXPECT_EQ(desc.addressMode[0], modes[id % 4]);
        EXPECT_EQ(desc.filterMode, descriptorOf(id).filterMode);
        EXPECT_EQ(samplerRecord(block, id).texture, (TextureObject)textureObject(block, id));
    }

    loader.unloadTexture(17);
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::DestroySampler), size_t(Count));
    EXPECT_EQ(recordsOf(*faults.state, HipOperation::FreeMipmapped), 1u) << "one free of the array";
    stats = loader.getStatistics();
    EXPECT_EQ(stats.numResidentTextures, 0u);
    EXPECT_EQ(stats.residentTextureBytes, 0u);
}

// The device memory of a loader with two ids of one image is that of a loader with one id of that image, with a
// tolerance of 1 MiB. The image has 2048 x 2048 texels of 4 bytes: a second pixel memory takes 16 MiB.
TEST_F(RegistrationErrors, TwoIdsOfOneImageTakeTheDeviceMemoryOfOne) {
    const auto taken = [&](int ids) {
        size_t before = 0, after = 0, total = 0;
        EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_EQ(hipMemGetInfo(&before, &total), hipSuccess);
        DemandTextureLoader loader(smallOptions(4));
        auto source = std::make_shared<TypedImageSource>();
        source->info.width = source->info.height = 2048;
        source->info.numChannels = 4;
        source->info.numMipLevels = 1;
        source->info.format = HIP_AD_FORMAT_UNSIGNED_INT8;
        source->info.isValid = true;
        source->pixels.assign(size_t(2048) * 2048 * 4, 99);
        std::vector<uint32_t> requested;
        for (int i = 0; i < ids; ++i)
            requested.push_back(loader.createTexture(source, singleLevel()));
        request(loader, requested, requested.size());
        EXPECT_EQ(loader.getStatistics().residentTextureBytes, size_t(2048) * 2048 * 4);
        EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_EQ(hipMemGetInfo(&after, &total), hipSuccess);
        return before > after ? before - after : size_t(0);
    };
    // The first loader of a process takes device memory that stays taken: about 13 MiB with HIP 10.3 on gfx1201.
    taken(1);
    const size_t one = taken(1), two = taken(2);
    std::cout << "the device memory of a loader with one id: " << one << " bytes, with two ids of the image: " << two << " bytes\n";
    EXPECT_GE(one, size_t(2048) * 2048 * 4) << "hipMemGetInfo() does not show the pixel memory";
    EXPECT_LT(two > one ? two - one : one - two, size_t(1024) * 1024);
}
} // namespace
} // namespace test
} // namespace hip_demand
