// SPDX-License-Identifier: MIT
#pragma once

#include <hip/hip_runtime.h>
#include <DemandLoading/Logging.h>
#include <memory>
#include <new>
#include <utility>

#ifdef HIP_DEMAND_TEST_HOOKS
#include <functional>
#include <mutex>
#include <vector>
#endif

namespace hip_demand {
namespace internal {

enum class HipOperation {
    GetDevice, DeviceAllocation, HostAllocation, Initialize,
    AllocateArray, AllocateMipmapped, Upload, CreateSampler,
    FreeArray, FreeMipmapped, DestroySampler,
    // ContentMap has no caller: the hardware loader has no map of the hashes any more. The value
    // stays, so that the numbers of the values after it stay.
    CacheData, FilenameMap, SourceMap, ContentMap,
    // The HIP calls of launchPrepare(), and those of processRequests() that read the requests
    // of a launch. New values come last: a log line has the number of the operation.
    PrepareLaunch, ReadRequests,
    // The boundaries of the request pass of the VMM loader, where a test makes a failure: the
    // start of a pass on the thread of the caller, the planning in the stream callback, the
    // submission of the requests to the workers, one request, the last publication of a pass,
    // and the start of a worker. The last one is the retirement of an upload buffer.
    VmmStartPass, VmmPlanPass, VmmSubmitPass, VmmRequest, VmmPublish, VmmWorkerStart, VmmRetireUpload,
    // The other HIP calls of the hardware loader: hipSetDevice() of a load, the test of the mip
    // support of the device, hipGetMipmappedArrayLevel(), and the HIP calls of the teardown.
    SetDevice, MipmapSupport, MipLevel, Teardown,
    // No HIP call: the allocations of the hardware loader for one read of an image in a load, the
    // buffers of the texels. A test makes this point throw std::bad_alloc, before the read.
    LoadAllocation,
    // No HIP call: each step of a registration of the VMM loader that allocates, in createTexture()
    // and in createUdimTexture(). A test makes this point throw std::bad_alloc, before the step.
    VmmRegistration,
    // No HIP call: the place before each copy of the record of a texture to the device, in the VMM
    // loader. A test makes this point fail, and the copy is then not queued.
    VmmRecordUpload,
    // No HIP call: each step of a registration of the hardware loader that allocates and that has
    // no value of its own above: the image record, its place in the list of the loader, and the
    // room for the id in the list of the image. A test makes this point throw std::bad_alloc,
    // before the step.
    HardwareRegistration
};

#ifdef HIP_DEMAND_TEST_HOOKS
struct HipCallRecord {
    HipOperation operation;
    hipError_t error;
    bool injected;
    // True for a place of the code that makes a HIP call: HipCalls::call(). False for a place that
    // makes no HIP call and that a test can make fail: faultPoint() and registrationCheckpoint().
    bool hipCall;
};

// A loader captures this state at construction, so its workers use the same
// seam without affecting other loaders or relying on worker thread-local state.
class HipFaultState {
public:
    void fail(HipOperation operation, hipError_t error, size_t invocation = 1);
    hipError_t before(HipOperation operation);
    void record(HipOperation operation, hipError_t error, bool injected, bool hipCall);
    std::vector<HipCallRecord> records() const;
    // The number of the records of a place that makes a HIP call. A test that says "the function
    // makes no HIP call" compares this number, and not the number of the records.
    size_t hipCallCount() const;
    // A function of a test that runs before each call of the hook, on the thread of that call,
    // with the operation of the call. No lock of the hook is held then: a test from two threads
    // can hold the thread there. The thread keeps each lock that the loader holds at that call.
    void setBeforeCall(std::function<void(HipOperation)> beforeCall);
private:
    struct Rule { HipOperation operation; hipError_t error; size_t remaining; };
    mutable std::mutex mutex_;
    std::vector<Rule> rules_;
    std::vector<HipCallRecord> records_;
    std::function<void(HipOperation)> beforeCall_;
};

std::shared_ptr<HipFaultState> currentHipFaultState();
void setHipFaultState(std::shared_ptr<HipFaultState> state);

// What HipCalls::faultPoint() throws when a test makes it fail. It is no std::exception: a
// handler that catches std::exception only does not catch it.
struct InjectedFault {};
#endif

class HipCalls {
public:
    // One HIP call of the loader. Each HIP call of the hardware loader goes through this function,
    // so a test can count the calls and make one fail.
    template<class F> hipError_t call(HipOperation operation, F&& realCall) const {
        return hooked(operation, std::forward<F>(realCall), true);
    }

    // A place of the code that makes no HIP call and that a test can make fail. With a fault of
    // the test for the operation it throws InjectedFault. Without the test hooks it does nothing.
    void faultPoint(HipOperation operation) const {
#ifdef HIP_DEMAND_TEST_HOOKS
        if (hooked(operation, [] { return hipSuccess; }, false) != hipSuccess)
            throw InjectedFault{};
#else
        (void)operation;
#endif
    }

    void registrationCheckpoint(HipOperation operation) const {
#ifdef HIP_DEMAND_TEST_HOOKS
        if (hooked(operation, [] { return hipSuccess; }, false) != hipSuccess)
            throw std::bad_alloc();
#else
        (void)operation;
#endif
    }
private:
    // hipCall says whether the place makes a HIP call: see HipCallRecord.
    template<class F> hipError_t hooked(HipOperation operation, F&& realCall, bool hipCall) const {
        hipError_t error = hipSuccess;
        bool injected = false;
#ifdef HIP_DEMAND_TEST_HOOKS
        if (state_) {
            error = state_->before(operation);
            injected = error != hipSuccess;
        }
#endif
        if (!injected)
            error = realCall();
#ifdef HIP_DEMAND_TEST_HOOKS
        if (state_)
            state_->record(operation, error, injected, hipCall);
#else
        (void)hipCall;
#endif
        // The caller reports the error: an exception, or one line in the log for each texture. This
        // line is for a trace only, so that a failure that repeats with each launch does not fill
        // the log.
        if (error != hipSuccess)
            logMessage(LogLevel::Debug, "HIP operation %u failed: %s (%d)",
                       static_cast<unsigned>(operation), hipGetErrorString(error), static_cast<int>(error));
        return error;
    }

#ifdef HIP_DEMAND_TEST_HOOKS
    std::shared_ptr<HipFaultState> state_ = currentHipFaultState();
#endif
};

} // namespace internal
} // namespace hip_demand
