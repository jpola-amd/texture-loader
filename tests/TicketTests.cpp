// SPDX-License-Identifier: MIT
// Tests of hip_demand::Ticket: a ticket with no pass, and the ticket of the request pass of the
// hardware loader. The tests of the ticket of the VMM loader are in VmmTicketTests.cpp.

#include "TestUtils.h"
#include "TicketTestUtils.h"

#include <DemandLoading/TicketImpl.h>
#include <ImageSource/ImageSource.h>

#include <array>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace hip_demand {
namespace test {

// ============================================================================
// A ticket with no pass
// ============================================================================

TEST(TicketTest, DefaultConstruction) {
    Ticket ticket;
    // A ticket with no pass has both counts at 0.
    EXPECT_EQ(ticket.numTasksTotal(), 0);
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
}

TEST(TicketTest, MoveConstruction) {
    Ticket ticket1;
    Ticket ticket2(std::move(ticket1));
    EXPECT_EQ(ticket2.numTasksTotal(), 0);
}

TEST(TicketTest, MoveAssignment) {
    Ticket ticket1;
    Ticket ticket2;
    ticket2 = std::move(ticket1);
    EXPECT_EQ(ticket2.numTasksTotal(), 0);
}

TEST(TicketTest, WaitOnDefaultTicket) {
    Ticket ticket;
    // Should not hang or throw on default ticket
    ticket.wait();
    EXPECT_EQ(ticket.numTasksTotal(), 0);
}

TEST(TicketTest, WaitWithEventOnDefaultTicket) {
    Ticket ticket;
    hipEvent_t event = nullptr;
    // Should not hang or throw
    ticket.wait(&event);
    // Event should remain null for invalid ticket
    EXPECT_EQ(event, nullptr);
}

// A copy of a ticket with no pass is a ticket with no pass.
TEST(TicketTest, ACopyOfATicketWithNoPassHasNoPass) {
    Ticket ticket;
    Ticket copy = ticket;
    EXPECT_EQ(copy.numTasksTotal(), 0);
    EXPECT_EQ(copy.numTasksRemaining(), 0);
    copy.wait();
}

// ============================================================================
// The ticket of the hardware pass
// ============================================================================

namespace {

// An image of 2 x 2 texels with one level, for a hardware loader. It records the thread of each read.
class ThreadRecordingSource : public ImageSource {
public:
    ThreadRecordingSource() {
        info_.width = info_.height = 2;
        info_.numChannels = 4;
        info_.numMipLevels = 1;
        info_.format = HIP_AD_FORMAT_UNSIGNED_INT8;
        info_.isValid = true;
    }
    void open(TextureInfo* output) override {
        opened_ = true;
        if (output)
            *output = info_;
    }
    void close() override { opened_ = false; }
    bool isOpen() const override { return opened_; }
    const TextureInfo& getInfo() const override { return info_; }
    bool readMipLevel(char* dest, unsigned int mip, unsigned int width, unsigned int height,
                      hipStream_t = nullptr) override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            readThreads_.push_back(std::this_thread::get_id());
        }
        if (mip != 0 || width != 2 || height != 2)
            return false;
        std::memset(dest, 0x40, 16);
        return true;
    }
    bool readTile(char*, unsigned int, const Tile&, hipStream_t) override { return false; }
    bool readBaseColor(float4&) override { return false; }
    unsigned long long getNumBytesRead() const override { return 0; }
    double getTotalReadTime() const override { return 0; }

    std::vector<std::thread::id> readThreads() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return readThreads_;
    }

private:
    TextureInfo info_{};
    bool opened_ = false;
    mutable std::mutex mutex_;
    std::vector<std::thread::id> readThreads_;
};

}  // namespace

// The tests record requests as a lookup of a kernel does: they write the request list and its count
// on the device, through the pointers of the context in the block.
class HardwareTicketTest : public LoaderTestFixture {
protected:
    uint32_t createTexture() {
        const auto imageData = generateTestImage(8, 8, 4);
        return hardware_->createTextureFromMemory(imageData.data(), 8, 8, 4);
    }

    // The launchPrepare() of a launch, and the requests that the launch records.
    void launchWithRequests(DemandTextureLoader& loader, DeviceContextBlock& block, const std::vector<uint32_t>& ids,
                            hipStream_t stream = nullptr) {
        loader.launchPrepare(stream, block);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_TRUE(matches(block, Backend::HardwareTextures));
        const DeviceContext& context = deviceContext(block);
        const uint32_t count = static_cast<uint32_t>(ids.size());
        ASSERT_LE(count, context.maxRequests);
        if (count)
            ASSERT_EQ(hipMemcpy(context.requests, ids.data(), ids.size() * sizeof(uint32_t), hipMemcpyHostToDevice),
                      hipSuccess);
        ASSERT_EQ(hipMemcpy(context.requestCount, &count, sizeof(count), hipMemcpyHostToDevice), hipSuccess);
    }

    // One pass that loads one new texture. Its ticket is complete.
    Ticket completePass(hipStream_t stream = nullptr) {
        const uint32_t id = createTexture();
        DeviceContextBlock block;
        launchWithRequests(*loader_, block, {id}, stream);
        Ticket ticket = loader_->processRequests(stream, block);
        EXPECT_EQ(ticket.numTasksTotal(), 1);
        EXPECT_EQ(ticket.numTasksRemaining(), 0);
        return ticket;
    }
};

// The pass does its work in the call. So its ticket is complete when the call returns, and the
// textures are resident then. numTasksTotal() is the number of requests that the pass took.
TEST_F(HardwareTicketTest, TheTicketIsCompleteAndHasTheNumberOfRequests) {
    const uint32_t first = createTexture();
    const uint32_t second = createTexture();
    const uint32_t third = createTexture();
    DeviceContextBlock block;

    // A launch that asked for nothing.
    ASSERT_NO_FATAL_FAILURE(launchWithRequests(*loader_, block, {}));
    Ticket ticket = loader_->processRequests(nullptr, block);
    EXPECT_EQ(ticket.numTasksTotal(), 0);
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
    ticket.wait();
    EXPECT_EQ(loader_->getStatistics().numResidentTextures, 0u);

    // One request: the pass loads the texture on the thread of the caller.
    ASSERT_NO_FATAL_FAILURE(launchWithRequests(*loader_, block, {first}));
    ticket = loader_->processRequests(nullptr, block);
    EXPECT_EQ(ticket.numTasksTotal(), 1);
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
    EXPECT_EQ(loader_->getStatistics().numResidentTextures, 1u) << "the texture is resident when the call returns";
    ticket.wait();

    // Two requests: the pass loads the textures on the threads of the pool, and the call waits for them.
    ASSERT_NO_FATAL_FAILURE(launchWithRequests(*loader_, block, {second, third}));
    ticket = loader_->processRequests(nullptr, block);
    EXPECT_EQ(ticket.numTasksTotal(), 2);
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
    EXPECT_EQ(loader_->getStatistics().numResidentTextures, 3u);

    // A copy shares the state.
    const Ticket copy = ticket;
    EXPECT_EQ(copy.numTasksTotal(), 2);
    EXPECT_EQ(copy.numTasksRemaining(), 0);
}

// The total is the number of the requests of the launch, and not the number of the textures that
// the pass loaded: two requests can name one texture, and a request can name a resident texture.
TEST_F(HardwareTicketTest, TheTotalCountsTheRequestsAndNotTheLoads) {
    const uint32_t first = createTexture();
    DeviceContextBlock block;

    ASSERT_NO_FATAL_FAILURE(launchWithRequests(*loader_, block, {first, first}));
    Ticket ticket = loader_->processRequests(nullptr, block);
    EXPECT_EQ(ticket.numTasksTotal(), 2);
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
    EXPECT_EQ(loader_->getStatistics().numResidentTextures, 1u);

    ASSERT_NO_FATAL_FAILURE(launchWithRequests(*loader_, block, {first}));
    ticket = loader_->processRequests(nullptr, block);
    EXPECT_EQ(ticket.numTasksTotal(), 1);
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
    EXPECT_EQ(loader_->getStatistics().numResidentTextures, 1u);
}

// The pass takes Options::maxRequests requests at the most. The total is the number that it took.
TEST_F(HardwareTicketTest, TheTotalIsNotMoreThanMaxRequests) {
    Options options;
    options.maxTextures = 8;
    options.maxRequests = 2;
    options.maxThreads = 2;
    DemandTextureLoader loader(options);
    const auto imageData = generateTestImage(8, 8, 4);
    std::vector<uint32_t> ids;
    for (int i = 0; i < 3; ++i)
        ids.push_back(hardwareImpl(loader)->createTextureFromMemory(imageData.data(), 8, 8, 4));

    // The launch had three requests. Its list has room for two, and the device counted three.
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(launchWithRequests(loader, block, {ids[0], ids[1]}));
    const uint32_t counted = 3;
    ASSERT_EQ(hipMemcpy(deviceContext(block).requestCount, &counted, sizeof(counted), hipMemcpyHostToDevice), hipSuccess);

    Ticket ticket = loader.processRequests(nullptr, block);
    EXPECT_EQ(ticket.numTasksTotal(), 2);
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
    EXPECT_EQ(loader.getStatistics().numRequests, 3u);
    EXPECT_EQ(loader.getStatistics().numResidentTextures, 2u);
}

// The loader starts no thread for a pass or for a ticket. It has the threads of its pool from its
// creation, and a pass uses those and the thread of the caller.
TEST_F(HardwareTicketTest, APassStartsNoThread) {
    if (processThreadCount() < 0)
        GTEST_SKIP() << "the test cannot count the threads of the process on this platform";

    const auto source = std::make_shared<ThreadRecordingSource>();
    const uint32_t first = loader_->createTexture(source, TextureDescriptor{});
    const uint32_t second = createTexture();
    const uint32_t third = createTexture();
    DeviceContextBlock block;
    ASSERT_NO_FATAL_FAILURE(launchWithRequests(*loader_, block, {first}));
    const int before = processThreadCount();

    // A pass with one texture: the load runs on the thread of the caller.
    Ticket one = loader_->processRequests(nullptr, block);
    const int afterOne = processThreadCount();
    EXPECT_EQ(one.numTasksRemaining(), 0);
    ASSERT_EQ(source->readThreads().size(), 1u);
    EXPECT_EQ(source->readThreads()[0], std::this_thread::get_id());

    // A pass with two textures: the loads run on the threads of the pool.
    ASSERT_NO_FATAL_FAILURE(launchWithRequests(*loader_, block, {second, third}));
    const int beforeTwo = processThreadCount();
    Ticket two = loader_->processRequests(nullptr, block);
    const int afterTwo = processThreadCount();
    EXPECT_EQ(two.numTasksRemaining(), 0);
    EXPECT_EQ(loader_->getStatistics().numResidentTextures, 3u);

    // wait(), with an event and with none, and a copy of the ticket start no thread either.
    RecordDetector detector;
    one.wait();
    Ticket copy = two;
    copy.wait(detector.event());
    const int afterWaits = processThreadCount();

    std::cout << "threads: before=" << before << " afterOne=" << afterOne << " beforeTwo=" << beforeTwo
              << " afterTwo=" << afterTwo << " afterWaits=" << afterWaits << '\n';
    EXPECT_EQ(afterOne, before) << "the pass with one texture";
    EXPECT_EQ(afterTwo, beforeTwo) << "the pass with two textures";
    EXPECT_EQ(afterWaits, afterTwo) << "the waits";
}

// ============================================================================
// The ticket and abort()
// ============================================================================
//
// Each ticket shares the abort state of its loader. After abort(), wait( &event ) records nothing
// and makes no HIP call, also for a ticket that was complete before abort(), and for each copy.
// Each ticket of the hardware loader is complete when processRequests() returns.
// RecordDetector says whether a record came to an event.
// The tests that abort the loader are in the suite VmmRunHardwareTicketTest: see NoDeviceReset.

// A ticket with no pass records nothing: wait( &event ) makes no HIP call.
TEST_F(HardwareTicketTest, ATicketWithNoPassRecordsNothing) {
    Ticket ticket;
    RecordDetector detector;
    ticket.wait(detector.event());
    EXPECT_FALSE(detector.recorded());
    EXPECT_EQ(ticket.numTasksTotal(), 0);
    EXPECT_EQ(ticket.numTasksRemaining(), 0);
}

TEST_F(HardwareTicketTest, TheRecordDetectorSeesARecord) {
    hipStream_t stream = nullptr;
    ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
    {
        RecordDetector detector;
        EXPECT_FALSE(detector.recorded());
        EXPECT_FALSE(detector.ran());

        // The record waits behind a host function on its stream.
        StreamBlocker blocker;
        ASSERT_NO_FATAL_FAILURE(blocker.block(stream));
        ASSERT_EQ(hipEventRecord(*detector.event(), stream), hipSuccess);
        EXPECT_TRUE(detector.recorded());
        EXPECT_FALSE(detector.ran());

        blocker.release();
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
        EXPECT_TRUE(detector.recorded());
        EXPECT_TRUE(detector.ran());
    }
    EXPECT_EQ(hipStreamDestroy(stream), hipSuccess);
}

// The control of the tests below: with no abort(), a wait with an event on a complete ticket
// records the event, on the stream of the pass.
TEST_F(HardwareTicketTest, AWaitWithAnEventRecordsOnTheStreamOfThePass) {
    hipStream_t stream = nullptr;
    ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
    {
        Ticket ticket = completePass(stream);
        Ticket copy = ticket;

        StreamBlocker blocker;
        ASSERT_NO_FATAL_FAILURE(blocker.block(stream));
        RecordDetector ofTicket, ofCopy;
        ticket.wait(ofTicket.event());
        copy.wait(ofCopy.event());
        EXPECT_TRUE(ofTicket.recorded());
        EXPECT_TRUE(ofCopy.recorded());
        EXPECT_FALSE(ofTicket.ran()) << "the record is behind the host function, so it is on the stream of the pass";
        EXPECT_FALSE(ofCopy.ran());

        blocker.release();
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
        EXPECT_TRUE(ofTicket.ran());
        EXPECT_TRUE(ofCopy.ran());
    }
    loader_.reset();
    EXPECT_EQ(hipStreamDestroy(stream), hipSuccess);
}

// A ticket can live longer than its loader. Its counts stay valid, wait() returns, and
// wait( &event ) records on the stream of the pass, which is still valid.
TEST_F(HardwareTicketTest, ATicketAndItsCopyLiveLongerThanTheirLoader) {
    hipStream_t stream = nullptr;
    ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
    {
        Ticket ticket = completePass(stream);
        Ticket copy = ticket;
        // The end of a loader: each ticket is complete, and the stream ran the work of the loader.
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
        loader_.reset();

        EXPECT_EQ(ticket.numTasksTotal(), 1);
        EXPECT_EQ(ticket.numTasksRemaining(), 0);
        EXPECT_EQ(copy.numTasksTotal(), 1);
        EXPECT_EQ(copy.numTasksRemaining(), 0);
        ticket.wait();
        copy.wait();

        StreamBlocker blocker;
        ASSERT_NO_FATAL_FAILURE(blocker.block(stream));
        RecordDetector ofTicket, ofCopy;
        ticket.wait(ofTicket.event());
        copy.wait(ofCopy.event());
        EXPECT_TRUE(ofTicket.recorded());
        EXPECT_TRUE(ofCopy.recorded());
        EXPECT_FALSE(ofTicket.ran()) << "the record is behind the host function, so it is on the stream of the pass";
        EXPECT_FALSE(ofCopy.ran());
        blocker.release();
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
        EXPECT_TRUE(ofTicket.ran());
        EXPECT_TRUE(ofCopy.ran());
    }
    EXPECT_EQ(hipStreamDestroy(stream), hipSuccess);
}

// The fixture of the ticket tests, for the tests that abort the loader: see NoDeviceReset.
class VmmRunHardwareTicketTest : public NoDeviceReset<HardwareTicketTest> {};

TEST_F(VmmRunHardwareTicketTest, AfterAbortACompleteTicketAndItsCopyRecordNothing) {
    Ticket ticket = completePass();
    ticket.wait();
    Ticket copy = ticket;

    loader_->abort();
    ASSERT_TRUE(loader_->isAborted());

    RecordDetector ofTicket, ofCopy, ofLaterCopy, ofTicketAfterAbort;
    ticket.wait(ofTicket.event());
    copy.wait(ofCopy.event());
    Ticket laterCopy = ticket;
    laterCopy.wait(ofLaterCopy.event());
    EXPECT_FALSE(ofTicket.recorded()) << "the ticket was complete before abort()";
    EXPECT_FALSE(ofCopy.recorded()) << "a copy of before abort()";
    EXPECT_FALSE(ofLaterCopy.recorded()) << "a copy of after abort()";
    EXPECT_EQ(ticket.numTasksTotal(), 1) << "abort() does not change the counts of a complete ticket";
    EXPECT_EQ(ticket.numTasksRemaining(), 0);

    // The ticket that processRequests() returns after abort() records nothing either.
    Ticket afterAbort = loader_->processRequests(nullptr, DeviceContextBlock{});
    EXPECT_EQ(afterAbort.numTasksTotal(), 0);
    EXPECT_EQ(afterAbort.numTasksRemaining(), 0);
    afterAbort.wait(ofTicketAfterAbort.event());
    EXPECT_FALSE(ofTicketAfterAbort.recorded());
}

// Thread A calls abort(). Then thread B waits with an event, on a complete ticket and on its copy.
TEST_F(VmmRunHardwareTicketTest, AfterAbortAWaitOnAnotherThreadRecordsNothing) {
    Ticket ticket = completePass();
    Ticket copy = ticket;

    DetachedCall aborter([loader = loader_.get()] { loader->abort(); });
    ASSERT_TRUE(aborter.finished());
    ASSERT_TRUE(loader_->isAborted());

    const auto ofTicket = std::make_shared<RecordDetector>();
    const auto ofCopy = std::make_shared<RecordDetector>();
    DetachedCall waiter([ticket, copy, ofTicket, ofCopy]() mutable {
        ticket.wait(ofTicket->event());
        copy.wait(ofCopy->event());
    });
    ASSERT_TRUE(waiter.finished());
    EXPECT_FALSE(ofTicket->recorded());
    EXPECT_FALSE(ofCopy->recorded());
}

// The one exception (the answer A to Q3 of the design): a wait( event ) that another thread has in
// work when abort() comes can record its event. abort() does not wait for that thread. A hook holds
// thread A between its read of the abort state and its record. abort() returns while thread A is
// held: wait() holds no lock there that abort() takes.
TEST_F(VmmRunHardwareTicketTest, AbortReturnsWhileAWaiterIsHeldBeforeItsRecord) {
    Ticket ticket = completePass();

    const auto hold = std::make_shared<HoldPoint>();
    const auto hooks = std::make_shared<TicketTestHooks>();
    hooks->beforeRecord = [hold] { hold->hold(); };
    TicketImpl::getImpl(ticket)->setTestHooks(hooks);

    const auto detector = std::make_shared<RecordDetector>();
    DetachedCall waiter([ticket, detector]() mutable { ticket.wait(detector->event()); });
    ASSERT_TRUE(hold->reached()) << "thread A read the abort state, which was not set, and is before its record";

    DetachedCall aborter([loader = loader_.get()] { loader->abort(); });
    ASSERT_TRUE(aborter.finished()) << "abort() does not wait for the waiter";
    EXPECT_TRUE(loader_->isAborted());
    EXPECT_FALSE(waiter.isDone());

    hold->release();
    ASSERT_TRUE(waiter.finished());
    // The record of thread A is permitted. The test does not examine it.
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    // A wait that starts after abort() returned records nothing.
    TicketImpl::getImpl(ticket)->setTestHooks(nullptr);
    RecordDetector later;
    ticket.wait(later.event());
    EXPECT_FALSE(later.recorded());
}

}  // namespace test
}  // namespace hip_demand
