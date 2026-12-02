#include "RequestProcessor.h"
#include "DemandTextureLoaderImpl.h"
#include <DemandLoading/Logging.h>

namespace hip_demand::vmm {

RequestProcessor::RequestProcessor( DemandTextureLoaderImpl* loader, uint32_t maxThreads, uint32_t maxQueueSize )
    : queue_( maxQueueSize )
    , loader_( loader )
{
    if( maxThreads == 0 )
        maxThreads = std::thread::hardware_concurrency();

    try
    {
        workers_.reserve( maxThreads );
        for( uint32_t i = 0; i < maxThreads; ++i )
            workers_.emplace_back( [this] { workerLoop(); } );
    }
    catch( ... )
    {
        queue_.close();
        for( std::thread& worker : workers_ )
            worker.join();
        throw;
    }
}

RequestProcessor::~RequestProcessor()
{
    stop();
}

void RequestProcessor::stop()
{
    {
        std::lock_guard<std::mutex> lock( mutex_ );
        stopped_ = true;
    }
    queue_.close();

    for( std::thread& worker : workers_ )
    {
        if( worker.joinable() )
            worker.join();
    }
}

void RequestProcessor::abort()
{
    aborted_.store( true );
    {
        std::lock_guard<std::mutex> lock( mutex_ );
        stopped_ = true;
    }
    queue_.abort();
}

void RequestProcessor::submit( const uint32_t* resourceIds, uint32_t count, Ticket ticket )
{
    std::lock_guard<std::mutex> lock( mutex_ );
    if( stopped_ )
    {
        TicketImpl::getImpl( ticket )->initialize( 0 );
        return;
    }

    queue_.push( resourceIds, count, ticket, &loader_->hipCalls() );
}

// No exception leaves the loop: each boundary of a pass owns its failures, and brings the ticket to its end.
void RequestProcessor::workerLoop()
{
    // The start of a worker. A worker that cannot select the device does not leave the queue: with no worker left,
    // no later ticket completes. It takes requests, and fails each one.
    bool hasDevice = false;
    try
    {
        HIP_CHECK( loader_->hipCalls().call( internal::HipOperation::VmmWorkerStart,
                                             [&] { return hipSetDevice( loader_->device() ); } ) );
        hasDevice = true;
    }
    catch( const std::exception& e )
    {
        logMessage( LogLevel::Error, "vmm loader: a request worker has no device and fails each of its requests: %s", e.what() );
    }
    catch( ... )
    {
        logMessage( LogLevel::Error, "vmm loader: a request worker has no device and fails each of its requests" );
    }

    while( true )
    {
        ResourceRequest request;
        if( !queue_.pop( request ) )
            break;

        // The request. processRequest() owns its failures and throws nothing: the task of the ticket ends below
        // in each case.
        std::shared_ptr<TicketImpl>& ticket = TicketImpl::getImpl( request.ticket );
        if( hasDevice )
            loader_->processRequest( ticket->getStream(), request.resourceId );
        else
            loader_->failRequest( request.resourceId, "its worker has no device" );
        // The end of a pass is a device update, and nothing goes to the device after abort().
        if( aborted_.load() )
            break;
        if( ticket->finishTaskAndClaimFinalization() )
        {
            // The last publication. This worker owns its failure: the ticket completes in each case, and the worker
            // stays in its loop. The resources of a publication that failed stay in the list of the loader.
            // A worker with no device makes no HIP call: its publication fails with no try.
            if( !hasDevice )
            {
                loader_->failPublication( "its worker has no device" );
            }
            else
            {
                try
                {
                    loader_->updateProcessedResources( ticket->getStream() );
                }
                catch( const std::exception& e )
                {
                    loader_->failPublication( e.what() );
                }
                catch( ... )
                {
                    loader_->failPublication( "an exception that is no std::exception" );
                }
            }
            ticket->publishCompletion();
        }
    }
}

}  // namespace hip_demand::vmm
