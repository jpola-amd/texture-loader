#pragma once

#include "../Internal/HipCalls.h"
#include "../Internal/HipCheck.h"
#include "../Internal/Utils.h"
#include "HipEventPool.h"
#include <DemandLoading/Logging.h>
#include <DemandLoading/VmmDeviceContext.h>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace hip_demand::vmm {

class PinnedUploadPool : NonCopyble
{
  public:
    // faults is the place where a test makes a retirement fail. It can be null.
    PinnedUploadPool( size_t maxPendingUploads, const internal::HipCalls* faults = nullptr )
        : maxPendingUploads_( std::max<size_t>( maxPendingUploads, 1 ) )
        , faults_( faults )
        , eventPool_( 10 )
    {
    }

    ~PinnedUploadPool()
    {
        // A destructor throws nothing.
        try
        {
            drain();
        }
        catch( ... )
        {
            logMessage( LogLevel::Error, "vmm loader: the upload pool did not wait for each of its uploads" );
        }

        for( auto& [size, buffers] : available_ )
        {
            for( HostSpan<uint8_t> buffer : buffers )
                HIP_WARN( hipHostFree( buffer.ptr ) );
        }
    }

    /// For a loader that is aborted. A buffer that is given back afterwards is left as it is, with no HIP call: a
    /// copy from it may still be queued, and its memory is not used again. Takes no lock.
    void abandon() { abandoned_.store( true ); }

    // A pinned buffer for one upload. Its owner calls retire() at the end of its normal path: a retirement can
    // fail, and that failure is one of the owner. The destructor is for the unwinding only.
    template <typename T>
    class Buffer
    {
      public:
        explicit Buffer( PinnedUploadPool* pool, HostSpan<T> memory, hipStream_t stream )
            : pool_( pool )
            , memory_( memory )
            , stream_( stream )
        {
        }
        // For a buffer that its owner did not retire: the owner left by an exception. The destructor retires the
        // buffer and throws nothing. A retirement that fails here goes to the log, and the memory of the buffer
        // does not go back into the pool, as after abandon().
        ~Buffer()
        {
            if( pool_ && memory_.ptr )
                pool_->retireQuietly( memory_, stream_ );
            pool_   = nullptr;
            memory_ = {};
            stream_ = nullptr;
        }

        // Gives the buffer back to the pool. The pool uses the memory again after the stream ran the copies that
        // were queued before this call.
        // Throws for a HIP error. The memory then does not go back into the pool, as after abandon(). In each case
        // the buffer is empty after the call, and its destructor does nothing more.
        void retire()
        {
            if( !pool_ || !memory_.ptr )
                return;
            HostSpan<T> memory = memory_;
            memory_            = {};
            pool_->retire( memory, stream_ );
        }

        Buffer( const Buffer& )                      = delete;
        Buffer& operator=( const Buffer& )           = delete;
        Buffer( Buffer&& other )            noexcept = delete;
        Buffer& operator=( Buffer&& other ) noexcept = delete;

        HostSpan<T> span() const noexcept { return memory_; }
        T*          operator->() noexcept { return memory_.ptr; }
        T&          operator*() noexcept { return *memory_.ptr; }

      private:

        PinnedUploadPool* pool_{};
        HostSpan<T>       memory_{};
        hipStream_t       stream_{};
    };

    template <typename T>
    Buffer<T> acquire( size_t count, hipStream_t stream )
    {
        static_assert( std::is_trivially_copyable<T>::value, "Pinned uploads require trivially copyable elements" );

        HostSpan<uint8_t> bytes = acquireBytes( count * sizeof( T ) );
        return Buffer<T>( this, HostSpan<T>( reinterpret_cast<T*>( bytes.ptr ), count ), stream );
    }

    // Takes the memory of a buffer back. The memory waits for an event on the stream, behind the copies that were
    // queued from it, and then goes into the pool again.
    // Throws when a step fails: the event, its record, or the memory of the entry. The memory then does not go
    // back into the pool: a copy from it can still be queued, and without the event the pool does not know when
    // that copy ran. In each case span is empty after the call.
    template <typename T>
    void retire( HostSpan<T>& span, hipStream_t stream )
    {
        assert( span.ptr );
        const HostSpan<uint8_t> memory( reinterpret_cast<uint8_t*>( span.ptr ), span.sizeInBytes() );
        span = {};

        if( abandoned_.load() )
            return;

        std::lock_guard<std::mutex> lock( mutex_ );

        const hipEvent_t event = eventPool_.acquire();
        try
        {
            if( faults_ )
                HIP_CHECK( faults_->call( internal::HipOperation::VmmRetireUpload,
                                          [&] { return hipEventRecord( event, stream ); } ) );
            else
                HIP_CHECK( hipEventRecord( event, stream ) );
            pendingQueue_.push_back( Pending{ memory, event } );
        }
        catch( ... )
        {
            eventPool_.release( event );
            throw;
        }
    }

    // retire() for a destructor: it throws nothing. A retirement that fails goes to the log.
    template <typename T>
    void retireQuietly( HostSpan<T>& span, hipStream_t stream ) noexcept
    {
        const size_t bytes = span.sizeInBytes();
        try
        {
            try
            {
                retire( span, stream );
            }
            catch( const std::exception& e )
            {
                logMessage( LogLevel::Error,
                            "vmm loader: an upload buffer of %zu bytes did not go back into its pool: %s", bytes, e.what() );
            }
            catch( ... )
            {
                logMessage( LogLevel::Error, "vmm loader: an upload buffer of %zu bytes did not go back into its pool", bytes );
            }
        }
        catch( ... )
        {
        }
    }

    void drain()
    {
        std::lock_guard<std::mutex> lock( mutex_ );
        collectCompleted( true );
    }

  private:
    struct Pending
    {
        HostSpan<uint8_t> memory{};
        hipEvent_t        event{};
    };

    HostSpan<uint8_t> acquireBytes( size_t size )
    {
        assert( size > 0 );

        {
            std::lock_guard<std::mutex> lock( mutex_ );

            collectCompleted( false );

            auto& allocations = available_[size];
            if( !allocations.empty() )
            {
                HostSpan<uint8_t> result = allocations.back();
                allocations.pop_back();
                return result;
            }
        }

        return hostAllocArray<uint8_t>( size );
    }

    void collectCompleted( bool wait )
    {
        while( !pendingQueue_.empty() )
        {
            const Pending& pendingRelease   = pendingQueue_.front();
            hipError_t     eventQueryStatus = hipEventQuery( pendingRelease.event );
            if( eventQueryStatus == hipErrorNotReady )
            {
                if( wait || pendingQueue_.size() > maxPendingUploads_ )
                {
                    HIP_WARN( hipEventSynchronize( pendingRelease.event ) );
                }
                else
                {
                    break;
                }
            }
            else
            {
                HIP_WARN( eventQueryStatus );
            }

            eventPool_.release( pendingRelease.event );
            available_.at( pendingRelease.memory.len ).push_back( pendingRelease.memory );
            pendingQueue_.pop_front();
        }
    }

    const size_t                                     maxPendingUploads_;
    const internal::HipCalls* const                  faults_;
    std::atomic<bool>                                abandoned_{ false };
    std::mutex                                       mutex_;
    HipEventPool                                     eventPool_;
    std::deque<Pending>                              pendingQueue_;
    std::map<size_t, std::vector<HostSpan<uint8_t>>> available_;
};

}  // namespace hip_demand::vmm
