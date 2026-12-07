// SPDX-License-Identifier: MIT
// Helpers for the tests of the ticket of a request pass and of the ends of a pass, for both loaders.

#pragma once

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <chrono>
#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>

namespace hip_demand {
namespace test {

/// The number of threads of this process now, as the operating system counts them. -1 when the test
/// cannot read the number on this platform.
int processThreadCount();

/// Says whether a HIP event got a record. It is the detector of the tests that say "wait( &event )
/// records nothing".
/// The detector makes a HIP event with timing and does not record it. hipEventElapsedTime() with that
/// one event for the start and for the stop then says what came to the event. Measured with HIP 7.18
/// on Windows (gfx1201):
///  - hipErrorInvalidHandle: no record came to the event.
///  - hipErrorNotReady: a record came, and its stream did not run it yet.
///  - hipSuccess: a record came, and its stream ran it.
/// An event of hipEventDisableTiming gives hipErrorInvalidHandle in each case: it is no detector.
/// The detector counts no call inside the loader. It reads what HIP has.
class RecordDetector
{
  public:
    RecordDetector() { EXPECT_EQ( hipEventCreate( &event_ ), hipSuccess ); }
    ~RecordDetector()
    {
        if( event_ )
            EXPECT_EQ( hipEventDestroy( event_ ), hipSuccess );
    }
    RecordDetector( const RecordDetector& )            = delete;
    RecordDetector& operator=( const RecordDetector& ) = delete;

    /// The event, for Ticket::wait().
    hipEvent_t* event() { return &event_; }

    /// True when a record came to the event.
    bool recorded() const
    {
        const hipError_t error = state();
        return error == hipSuccess || error == hipErrorNotReady;
    }

    /// True when a record came to the event and its stream ran it.
    bool ran() const { return state() == hipSuccess; }

  private:
    hipError_t state() const
    {
        float            milliseconds = 0.0f;
        const hipError_t error        = hipEventElapsedTime( &milliseconds, event_, event_ );
        EXPECT_TRUE( error == hipSuccess || error == hipErrorNotReady || error == hipErrorInvalidHandle )
            << "hipEventElapsedTime() returned " << hipGetErrorString( error );
        return error;
    }

    hipEvent_t event_ = nullptr;
};

/// A host function on a stream that waits until the test lets it go: what follows it on the stream
/// does not run.
class StreamBlocker
{
  public:
    void block( hipStream_t stream )
    {
        auto* state = new std::shared_ptr<State>( state_ );
        ASSERT_EQ( hipLaunchHostFunc( stream, &StreamBlocker::wait, state ), hipSuccess );
    }

    void release()
    {
        {
            std::lock_guard<std::mutex> lock( state_->mutex );
            state_->released = true;
        }
        state_->changed.notify_all();
    }

    ~StreamBlocker() { release(); }

  private:
    // Shared with the host function, which can still wait when a test ends early.
    struct State
    {
        std::mutex              mutex;
        std::condition_variable changed;
        bool                    released = false;
    };

    static void wait( void* argument )
    {
        const std::unique_ptr<std::shared_ptr<State>> state( static_cast<std::shared_ptr<State>*>( argument ) );
        std::unique_lock<std::mutex>                  lock( ( *state )->mutex );
        ( *state )->changed.wait( lock, [&] { return ( *state )->released; } );
    }

    std::shared_ptr<State> state_ = std::make_shared<State>();
};

/// A place where a thread waits until the test lets it go. A test hook calls hold() on the thread
/// that the test wants to stop. The test waits for that thread with reached(), does its work, and
/// then calls release(). The destructor releases, so a test that ends early leaves no thread there.
class HoldPoint
{
  public:
    ~HoldPoint() { release(); }

    /// For a thread that the test only wants to see at this place: it does not wait.
    void pass()
    {
        {
            std::lock_guard<std::mutex> lock( mutex_ );
            ++holding_;
        }
        changed_.notify_all();
    }

    /// For the thread that the test stops: waits until release().
    void hold()
    {
        std::unique_lock<std::mutex> lock( mutex_ );
        ++holding_;
        changed_.notify_all();
        changed_.wait( lock, [this] { return released_; } );
    }

    /// Waits until a thread is in hold() or came to pass(). False after the time limit.
    bool reached( std::chrono::seconds limit = std::chrono::seconds( 20 ) )
    {
        std::unique_lock<std::mutex> lock( mutex_ );
        return changed_.wait_for( lock, limit, [this] { return holding_ > 0; } );
    }

    void release()
    {
        {
            std::lock_guard<std::mutex> lock( mutex_ );
            released_ = true;
        }
        changed_.notify_all();
    }

  private:
    std::mutex              mutex_;
    std::condition_variable changed_;
    unsigned int            holding_  = 0;
    bool                    released_ = false;
};

/// A call on a thread of its own, with a time limit for the test. A call that does not return gives
/// a failed test, and not a test program that does not end: the thread is detached, so no destructor
/// waits for it.
/// The call must own what it uses, through copies and shared pointers: the test can end before it.
class DetachedCall
{
  public:
    template <class Call>
    explicit DetachedCall( Call call )
    {
        std::thread( [state = state_, call = std::move( call )]() mutable {
            std::string error;
            try
            {
                call();
            }
            catch( const std::exception& e )
            {
                error = std::string( "the call threw: " ) + e.what();
            }
            catch( ... )
            {
                error = "the call threw an exception that is no std::exception";
            }
            {
                std::lock_guard<std::mutex> lock( state->mutex );
                state->done  = true;
                state->error = std::move( error );
            }
            state->changed.notify_all();
        } ).detach();
    }

    /// True when the call returned inside the time limit and threw nothing.
    bool finished( std::chrono::seconds limit = std::chrono::seconds( 20 ) )
    {
        std::unique_lock<std::mutex> lock( state_->mutex );
        if( !state_->changed.wait_for( lock, limit, [this] { return state_->done; } ) )
            return false;
        if( !state_->error.empty() )
        {
            ADD_FAILURE() << state_->error;
            return false;
        }
        return true;
    }

    /// True when the call returned. It does not wait.
    bool isDone() const
    {
        std::lock_guard<std::mutex> lock( state_->mutex );
        return state_->done;
    }

  private:
    struct State
    {
        std::mutex              mutex;
        std::condition_variable changed;
        bool                    done = false;
        std::string             error;
    };
    std::shared_ptr<State> state_ = std::make_shared<State>();
};

}  // namespace test
}  // namespace hip_demand
