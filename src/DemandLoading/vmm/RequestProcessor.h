#pragma once

#include "../Internal/Utils.h"
#include "../TicketImpl.h"
#include "HipEventPool.h"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <queue>
#include <thread>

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

    void push( const uint32_t* resourceIds, uint32_t count, Ticket ticket )
    {
        std::unique_lock<std::mutex> lock( mutex_ );

        // The ticket counts only queued requests, so that it completes when they are processed.
        if( closed_ )
            count = 0;
        else
            count = static_cast<uint32_t>( std::min<size_t>( count, maxQueueSize_ - requests_.size() ) );

        TicketImpl::getImpl( ticket )->initialize( count );
        if( count == 0 )
            return;

        for( uint32_t i = 0; i < count; i++ )
            requests_.emplace( resourceIds[i], ticket );

        notEmpty_.notify_all();
    }

    bool pop( ResourceRequest& value )
    {
        std::unique_lock<std::mutex> lock( mutex_ );
        notEmpty_.wait( lock, [this] { return closed_ || !requests_.empty(); } );
        if( requests_.empty() )
            return false;

        value = std::move( requests_.front() );
        requests_.pop();
        return true;
    }

    // The number of requests that wait for a worker.
    size_t size() const
    {
        std::lock_guard<std::mutex> lock( mutex_ );
        return requests_.size();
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
        std::queue<ResourceRequest> dropped;
        {
            std::lock_guard<std::mutex> lock( mutex_ );
            closed_ = true;
            dropped.swap( requests_ );
        }
        notEmpty_.notify_all();
    }

  private:
    const size_t                maxQueueSize_;
    mutable std::mutex          mutex_;
    std::condition_variable     notEmpty_;
    std::queue<ResourceRequest> requests_;
    bool                        closed_{ false };
};

class DemandTextureLoaderImpl;

class RequestProcessor : NonCopyble
{
  public:
    explicit RequestProcessor( DemandTextureLoaderImpl* loader, uint32_t maxThreads, uint32_t maxQueueSize );
    ~RequestProcessor();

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
