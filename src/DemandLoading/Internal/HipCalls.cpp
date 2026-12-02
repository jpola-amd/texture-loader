// SPDX-License-Identifier: MIT
#include "HipCalls.h"
#include <stdexcept>

#ifdef HIP_DEMAND_TEST_HOOKS
namespace hip_demand {
namespace internal {
namespace {
thread_local std::shared_ptr<HipFaultState> faultState;
}

std::shared_ptr<HipFaultState> currentHipFaultState() { return faultState; }
void setHipFaultState(std::shared_ptr<HipFaultState> state) { faultState = std::move(state); }

void HipFaultState::fail(HipOperation operation, hipError_t error, size_t invocation) {
    if (error == hipSuccess || invocation == 0)
        throw std::invalid_argument("A fault requires a non-success error and positive invocation");
    std::lock_guard<std::mutex> lock(mutex_);
    rules_.push_back({operation, error, invocation});
}

hipError_t HipFaultState::before(HipOperation operation) {
    // The function of the test runs first, outside the lock: it can hold the thread.
    std::function<void(HipOperation)> beforeCall;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        beforeCall = beforeCall_;
    }
    if (beforeCall)
        beforeCall(operation);
    std::lock_guard<std::mutex> lock(mutex_);
    hipError_t result = hipSuccess;
    for (auto& rule : rules_) {
        if (rule.operation == operation && rule.remaining && --rule.remaining == 0 && result == hipSuccess)
            result = rule.error;
    }
    return result;
}

void HipFaultState::record(HipOperation operation, hipError_t error, bool injected, bool hipCall) {
    std::lock_guard<std::mutex> lock(mutex_);
    records_.push_back({operation, error, injected, hipCall});
}

std::vector<HipCallRecord> HipFaultState::records() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return records_;
}

size_t HipFaultState::hipCallCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t count = 0;
    for (const HipCallRecord& record : records_)
        count += record.hipCall ? 1 : 0;
    return count;
}

void HipFaultState::setBeforeCall(std::function<void(HipOperation)> beforeCall) {
    std::lock_guard<std::mutex> lock(mutex_);
    beforeCall_ = std::move(beforeCall);
}
} // namespace internal
} // namespace hip_demand
#endif
