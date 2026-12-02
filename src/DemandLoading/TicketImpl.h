#pragma once

// The one implementation of hip_demand::Ticket, for both loaders. This header is not installed.

#include "Internal/HipCheck.h"
#include <DemandLoading/DemandTextureLoader.h>
#include <cassert>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <utility>

namespace hip_demand {

// The state of one request pass, which each copy of its Ticket shares. The pass counts its requests here: the VMM
// loader counts them down as its workers end them.
class TicketImpl
{
  public:
    static Ticket create( hipStream_t stream ) { return Ticket( std::make_shared<TicketImpl>( stream ) ); }
    // The ticket of a pass that is at its end: it took numTasks requests, and none of them remains.
    static Ticket createComplete( hipStream_t stream, unsigned int numTasks )
    {
        Ticket ticket = create( stream );
        ticket.impl_->finish( numTasks );
        return ticket;
    }
    // A ticket that is complete and has no task, for a loader that is aborted.
    static Ticket createCancelled( hipStream_t stream )
    {
        Ticket ticket = create( stream );
        ticket.impl_->cancel();
        return ticket;
    }
    static std::shared_ptr<TicketImpl>& getImpl( Ticket& ticket ) { return ticket.impl_; }

    TicketImpl( hipStream_t stream )
        : stream_( stream )
    {
    }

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

    void wait( hipEvent_t* event = nullptr )
    {
        bool record = false;
        {
            std::unique_lock<std::mutex> lock( mutex_ );
            isDone_.wait( lock, [this] { return numTasksRemaining_ == 0; } );
            record = event && !cancelled_;
        }
        // Outside the lock: cancel() must not wait for a HIP call.
        if( record )
        {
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
    const hipStream_t       stream_            = nullptr;
    int                     numTasksTotal_     = -1;
    int                     numTasksRemaining_ = -1;
    bool                    cancelled_         = false;
    mutable std::mutex      mutex_;
    std::condition_variable isDone_;
};

}  // namespace hip_demand
