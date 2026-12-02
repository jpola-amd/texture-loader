// SPDX-License-Identifier: MIT
// The part of TicketTestUtils.h that needs a header of the operating system.

#include "TicketTestUtils.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
// windows.h comes first: tlhelp32.h needs its types.
// clang-format off
#include <windows.h>
#include <tlhelp32.h>
// clang-format on
#elif defined( __linux__ )
#include <dirent.h>
#endif

namespace hip_demand {
namespace test {

int processThreadCount()
{
#ifdef _WIN32
    const DWORD  process  = GetCurrentProcessId();
    const HANDLE snapshot = CreateToolhelp32Snapshot( TH32CS_SNAPTHREAD, 0 );
    if( snapshot == INVALID_HANDLE_VALUE )
        return -1;
    int           count = 0;
    THREADENTRY32 entry{};
    entry.dwSize = sizeof( entry );
    if( Thread32First( snapshot, &entry ) )
    {
        do
        {
            if( entry.th32OwnerProcessID == process )
                ++count;
        } while( Thread32Next( snapshot, &entry ) );
    }
    CloseHandle( snapshot );
    return count;
#elif defined( __linux__ )
    // One folder for each thread of the process.
    DIR* tasks = opendir( "/proc/self/task" );
    if( !tasks )
        return -1;
    int count = 0;
    while( const dirent* entry = readdir( tasks ) )
    {
        if( entry->d_name[0] != '.' )
            ++count;
    }
    closedir( tasks );
    return count;
#else
    return -1;
#endif
}

}  // namespace test
}  // namespace hip_demand
