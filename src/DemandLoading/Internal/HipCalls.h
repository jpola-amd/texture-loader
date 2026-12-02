// SPDX-License-Identifier: MIT
#pragma once

#include <hip/hip_runtime.h>
#include <DemandLoading/Logging.h>
#include <memory>
#include <new>

#ifdef HIP_DEMAND_TEST_HOOKS
#include <mutex>
#include <vector>
#endif

namespace hip_demand {
namespace internal {

enum class HipOperation {
    GetDevice, DeviceAllocation, HostAllocation, Initialize,
    AllocateArray, AllocateMipmapped, Upload, CreateSampler,
    FreeArray, FreeMipmapped, DestroySampler,
    CacheData, FilenameMap, SourceMap, ContentMap,
    // The HIP calls of launchPrepare(), and those of processRequests() that read the requests
    // of a launch. New values come last: a log line has the number of the operation.
    PrepareLaunch, ReadRequests,
    // The boundaries of the request pass of the VMM loader, where a test makes a failure: the
    // start of a pass on the thread of the caller, the planning in the stream callback, the
    // submission of the requests to the workers, one request, the last publication of a pass,
    // and the start of a worker. The last one is the retirement of an upload buffer.
    VmmStartPass, VmmPlanPass, VmmSubmitPass, VmmRequest, VmmPublish, VmmWorkerStart, VmmRetireUpload
};

#ifdef HIP_DEMAND_TEST_HOOKS
struct HipCallRecord {
    HipOperation operation;
    hipError_t error;
    bool injected;
};

// A loader captures this state at construction, so its workers use the same
// seam without affecting other loaders or relying on worker thread-local state.
class HipFaultState {
public:
    void fail(HipOperation operation, hipError_t error, size_t invocation = 1);
    hipError_t before(HipOperation operation);
    void record(HipOperation operation, hipError_t error, bool injected);
    std::vector<HipCallRecord> records() const;
private:
    struct Rule { HipOperation operation; hipError_t error; size_t remaining; };
    mutable std::mutex mutex_;
    std::vector<Rule> rules_;
    std::vector<HipCallRecord> records_;
};

std::shared_ptr<HipFaultState> currentHipFaultState();
void setHipFaultState(std::shared_ptr<HipFaultState> state);

// What HipCalls::faultPoint() throws when a test makes it fail. It is no std::exception: a
// handler that catches std::exception only does not catch it.
struct InjectedFault {};
#endif

class HipCalls {
public:
    template<class F> hipError_t call(HipOperation operation, F&& realCall) const {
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
            state_->record(operation, error, injected);
#endif
        // The caller reports the error: an exception, or one line in the log for each texture. This
        // line is for a trace only, so that a failure that repeats with each launch does not fill
        // the log.
        if (error != hipSuccess)
            logMessage(LogLevel::Debug, "HIP operation %u failed: %s (%d)",
                       static_cast<unsigned>(operation), hipGetErrorString(error), static_cast<int>(error));
        return error;
    }

    // A place of the code that makes no HIP call and that a test can make fail. With a fault of
    // the test for the operation it throws InjectedFault. Without the test hooks it does nothing.
    void faultPoint(HipOperation operation) const {
#ifdef HIP_DEMAND_TEST_HOOKS
        if (call(operation, [] { return hipSuccess; }) != hipSuccess)
            throw InjectedFault{};
#else
        (void)operation;
#endif
    }

    void registrationCheckpoint(HipOperation operation) const {
#ifdef HIP_DEMAND_TEST_HOOKS
        if (call(operation, [] { return hipSuccess; }) != hipSuccess)
            throw std::bad_alloc();
#else
        (void)operation;
#endif
    }
private:
#ifdef HIP_DEMAND_TEST_HOOKS
    std::shared_ptr<HipFaultState> state_ = currentHipFaultState();
#endif
};

} // namespace internal
} // namespace hip_demand
