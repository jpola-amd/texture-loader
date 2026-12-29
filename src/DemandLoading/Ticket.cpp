// SPDX-License-Identifier: MIT
// hip_demand::Ticket: the functions of the public class forward to the one implementation.

#include <hip/hip_runtime.h>

#include "TicketImpl.h"

namespace hip_demand {

int Ticket::numTasksTotal() const
{
    return impl_ ? impl_->numTasksTotal() : 0;
}

int Ticket::numTasksRemaining() const
{
    return impl_ ? impl_->numTasksRemaining() : 0;
}

void Ticket::wait( hipEvent_t* event )
{
    if( impl_ )
        impl_->wait( event );
}

}  // namespace hip_demand
