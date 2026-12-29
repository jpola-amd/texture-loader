#pragma once

// The one implementation of hip_demand::Ticket, for both loaders. This header is not installed.

#include "Internal/HipCheck.h"
#include <DemandLoading/DemandTextureLoader.h>
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <utility>
#ifdef HIP_DEMAND_TEST_HOOKS
#include <functional>
#endif

namespace hip_demand {

// The abort state of one loader. It is the abort flag of the loader: abort() sets it first, for good, and
// isAborted() reads it. The loader and each ticket that it makes share the state. So a ticket that was complete
// before abort() knows of abort() too, and a ticket that lives longer than its loader reads a valid flag.
struct AbortState
{
    std::atomic<bool> aborted{ false };
};

#ifdef HIP_DEMAND_TEST_HOOKS
// Places where a test from two threads sees or holds a thread that is in TicketImpl::wait(). The library has them
// only with the tests on.
struct TicketTestHooks
{
    // wait() calls it when the ticket is not complete, before it starts to wait. The mutex of the ticket is held:
    // the function must return at once, and must not call the ticket. A thread that then needs that mutex, as
    // abort() does, gets it only after the waiter is in its wait.
    std::function<void()> beforeBlock;
    // wait( event ) calls it after its read of the abort state, before its record. No lock is held: the function
    // can hold the thread there.
    std::function<void()> beforeRecord;
};
#endif

// The state of one request pass, which each copy of its Ticket shares. The pass counts its requests here: the VMM
// loader counts them down as its workers end them.
class TicketImpl
{
  public:
    // abortState is that of the loader that makes the ticket. It is not null.
    static Ticket create( hipStream_t stream, std::shared_ptr<const AbortState> abortState )
    {
        return Ticket( std::make_shared<TicketImpl>( stream, std::move( abortState ) ) );
    }
    // The ticket of a pass that is at its end: it took numTasks requests, and none of them remains.
    static Ticket createComplete( hipStream_t stream, std::shared_ptr<const AbortState> abortState, unsigned int numTasks )
    {
        Ticket ticket = create( stream, std::move( abortState ) );
        ticket.impl_->finish( numTasks );
        return ticket;
    }
    // A ticket that is complete and has no task, for a loader that is aborted.
    static Ticket createCancelled( hipStream_t stream, std::shared_ptr<const AbortState> abortState )
    {
        Ticket ticket = create( stream, std::move( abortState ) );
        ticket.impl_->cancel();
        return ticket;
    }
    static std::shared_ptr<TicketImpl>& getImpl( Ticket& ticket ) { return ticket.impl_; }

    TicketImpl( hipStream_t stream, std::shared_ptr<const AbortState> abortState )
        : stream_( stream )
        , abortState_( std::move( abortState ) )
    {
        assert( abortState_ );
    }

#ifdef HIP_DEMAND_TEST_HOOKS
    void setTestHooks( std::shared_ptr<const TicketTestHooks> hooks )
    {
        std::lock_guard lock( mutex_ );
        testHooks_ = std::move( hooks );
    }
#endif

    void initialize( unsigned int numTasks )
    {
        {
            std::unique_lock<std::mutex> lock( mutex_ );
            if( cancelled_ )
                return;
            numTasksTotal_     = numTasks;
            numTasksRemaining_ = numTasks;
        }
        if( numTasks == 0 )
            isDone_.notify_all();
    }

    // Ends the pass with numTasks requests as its total and with none that remains: wait() returns. For a pass that
    // did its work already, and for a pass that failed before its requests went to a worker.
    void finish( unsigned int numTasks )
    {
        {
            std::lock_guard lock( mutex_ );
            if( cancelled_ )
                return;
            numTasksTotal_     = numTasks;
            numTasksRemaining_ = 0;
        }
        isDone_.notify_all();
    }

    // Completes the ticket in whatever state it is, for a loader that is aborted: wait() returns, with no HIP call.
    // The stream callback and the workers of the pass may still come to the ticket afterwards. What they do with it
    // then changes nothing. The tasks that were not finished stay in numTasksTotal().
    void cancel()
    {
        {
            std::lock_guard lock( mutex_ );
            cancelled_ = true;
            if( numTasksTotal_ < 0 )
                numTasksTotal_ = 0;
            numTasksRemaining_ = 0;
        }
        isDone_.notify_all();
    }

    bool isCancelled() const
    {
        std::lock_guard lock( mutex_ );
        return cancelled_;
    }

    hipStream_t getStream() const { return stream_; }

    int numTasksTotal() const
    {
        std::unique_lock<std::mutex> lock( mutex_ );
        return numTasksTotal_;
    }

    int numTasksRemaining() const
    {
        std::unique_lock<std::mutex> lock( mutex_ );
        return numTasksRemaining_;
    }

    // Waits until the pass is at its end. With an event, it then records the event on the stream of the pass, when
    // the loader is not aborted. That holds for a ticket that abort() completed and for a ticket that was complete
    // before abort(): after abort() the function makes no HIP call.
    void wait( hipEvent_t* event = nullptr )
    {
        bool record = false;
#ifdef HIP_DEMAND_TEST_HOOKS
        std::shared_ptr<const TicketTestHooks> hooks;
#endif
        {
            std::unique_lock<std::mutex> lock( mutex_ );
#ifdef HIP_DEMAND_TEST_HOOKS
            hooks = testHooks_;
            if( numTasksRemaining_ != 0 && hooks && hooks->beforeBlock )
                hooks->beforeBlock();
#endif
            isDone_.wait( lock, [this] { return numTasksRemaining_ == 0; } );
            // The read of the abort state comes after the wait: abort() ends the wait.
            record = event && !cancelled_ && !abortState_->aborted.load();
        }
        // The record is outside the lock, and abort() takes no lock that this function holds during it: after a
        // GPU fault the record can have no end, and abort() must not wait for it. So abort() can come between the
        // read of the abort state and the record. That one record is permitted: abort() does not wait for a
        // wait( event ) that another thread has in work.
        if( record )
        {
#ifdef HIP_DEMAND_TEST_HOOKS
            if( hooks && hooks->beforeRecord )
                hooks->beforeRecord();
#endif
            HIP_CHECK( hipEventRecord( *event, stream_ ) );
        }
    }

    bool finishTaskAndClaimFinalization()
    {
        std::lock_guard lock( mutex_ );
        if( cancelled_ )
            return false;
        assert( numTasksRemaining_ > 0 );

        if( numTasksRemaining_ > 1 )
        {
            --numTasksRemaining_;
            return false;
        }

        return true;
    }

    void publishCompletion()
    {
        std::lock_guard lock( mutex_ );
        if( cancelled_ )
            return;
        assert( numTasksRemaining_ == 1 );
        numTasksRemaining_ = 0;
        isDone_.notify_all();
    }

  private:
    const hipStream_t stream_ = nullptr;
    // Of the loader that made the ticket.
    const std::shared_ptr<const AbortState> abortState_;
#ifdef HIP_DEMAND_TEST_HOOKS
    std::shared_ptr<const TicketTestHooks> testHooks_;
#endif
    int                     numTasksTotal_     = -1;
    int                     numTasksRemaining_ = -1;
    bool                    cancelled_         = false;
    mutable std::mutex      mutex_;
    std::condition_variable isDone_;
};

}  // namespace hip_demand
