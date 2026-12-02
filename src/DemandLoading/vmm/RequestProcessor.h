#pragma once

#include "../Internal/HipCalls.h"
#include "../Internal/Utils.h"
#include "../TicketImpl.h"
#include "HipEventPool.h"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <list>
#include <mutex>
#include <thread>
#include <vector>

namespace hip_demand::vmm {

struct ResourceRequest
{
    uint32_t resourceId = 0;
    Ticket   ticket;

    explicit ResourceRequest( uint32_t resourceId_, Ticket ticket_ )
        : resourceId( resourceId_ )
        , ticket( ticket_ )
    {
    }

    ResourceRequest() {}
};

class RequestQueue : NonCopyble
{
  public:
    explicit RequestQueue( size_t maxQueueSize )
        : maxQueueSize_( maxQueueSize )
    {
        if( maxQueueSize_ == 0 )
            throw std::invalid_argument( "RequestQueue maxQueueSize must be greater than zero" );
    }

    // Submits the requests of one pass, and gives the ticket their count. The submission is all or nothing. Each
    // step that can fail comes first: the memory of the entries. Then one step that cannot fail sets the counts of
    // the ticket, puts the entries into the queue and wakes the workers. So there are two results only: the queue
    // has each request of the pass and the ticket has their count, or the function threw, the queue has no request
    // of the pass and the ticket has no count. The caller then ends the ticket.
    // faults is the place where a test makes the allocation fail. It can be null.
    void push( const uint32_t* resourceIds, uint32_t count, Ticket ticket, const internal::HipCalls* faults = nullptr )
    {
        // The entries of the pass, in a list of one node. The node goes into the queue with no allocation.
        std::list<Pass> pass( 1 );
        pass.front().resourceIds.assign( resourceIds, resourceIds + count );
        pass.front().ticket = ticket;
        if( faults )
            faults->faultPoint( internal::HipOperation::VmmSubmitPass );

        std::unique_lock<std::mutex> lock( mutex_ );

        // The ticket counts only queued requests, so that it completes when they are processed.
        if( closed_ )
            count = 0;
        else
            count = static_cast<uint32_t>( std::min<size_t>( count, maxQueueSize_ - size_ ) );

        // Nothing fails from here on.
        pass.front().resourceIds.resize( count );
        TicketImpl::getImpl( ticket )->initialize( count );
        if( count == 0 )
            return;

        size_ += count;
        passes_.splice( passes_.end(), pass );
        notEmpty_.notify_all();
    }

    bool pop( ResourceRequest& value )
    {
        std::unique_lock<std::mutex> lock( mutex_ );
        notEmpty_.wait( lock, [this] { return closed_ || !passes_.empty(); } );
        if( passes_.empty() )
            return false;

        Pass& pass       = passes_.front();
        value.resourceId = pass.resourceIds[pass.next++];
        value.ticket     = pass.ticket;
        --size_;
        if( pass.next == pass.resourceIds.size() )
            passes_.pop_front();
        return true;
    }

    // The number of requests that wait for a worker.
    size_t size() const
    {
        std::lock_guard<std::mutex> lock( mutex_ );
        return size_;
    }

    void close()
    {
        {
            std::lock_guard<std::mutex> lock( mutex_ );
            closed_ = true;
        }
        notEmpty_.notify_all();
    }

    // Closes the queue and drops the requests in it, so that pop() returns false from now on. The tickets of the
    // dropped requests are not told: the caller completes them.
    void abort()
    {
        std::list<Pass> dropped;
        {
            std::lock_guard<std::mutex> lock( mutex_ );
            closed_ = true;
            dropped.swap( passes_ );
            size_ = 0;
        }
        notEmpty_.notify_all();
    }

  private:
    // The requests of one pass that wait for a worker: those from next on.
    struct Pass
    {
        std::vector<uint32_t> resourceIds;
        size_t                next = 0;
        Ticket                ticket;
    };

    const size_t            maxQueueSize_;
    mutable std::mutex      mutex_;
    std::condition_variable notEmpty_;
    std::list<Pass>         passes_;      // No pass in it is empty.
    size_t                  size_ = 0;    // The requests of all passes that wait.
    bool                    closed_{ false };
};

class DemandTextureLoaderImpl;

class RequestProcessor : NonCopyble
{
  public:
    explicit RequestProcessor( DemandTextureLoaderImpl* loader, uint32_t maxThreads, uint32_t maxQueueSize );
    ~RequestProcessor();

    /// Gives the requests of one pass to the workers, and their count to the ticket. All or nothing: after an
    /// exception the queue has no request of the pass, and the ticket has no count (RequestQueue::push()).
    void submit( const uint32_t* resourceIds, uint32_t count, Ticket ticket );
    void stop();
    /// Stops taking requests and drops those in the queue, without a HIP call and without waiting for a worker. A
    /// worker that is in a request finishes it and then leaves, without the device update that ends a pass. The
    /// tickets are not told: the caller completes them. The destructor still joins the workers.
    void abort();

    uint32_t threadCount() const noexcept { return static_cast<uint32_t>( workers_.size() ); }
    /// The number of requests that wait for a worker.
    size_t queuedRequestCount() const { return queue_.size(); }

  private:
    void workerLoop();

    mutable std::mutex       mutex_;
    RequestQueue             queue_;
    std::vector<std::thread> workers_;
    bool                     stopped_ = false;
    std::atomic<bool>        aborted_{ false };
    DemandTextureLoaderImpl* loader_  = nullptr;
};

}  // namespace hip_demand::vmm
