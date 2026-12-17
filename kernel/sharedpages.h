// SPDX-License-Identifier: GPL-3.0-or-later

// The two pages XNU maps in every process, at the addresses the guest's own code uses.
//
// The dyld of /usr/lib/dyld reads both of them before it makes its first system call
// (its own _mach_absolute_time and _mach_continuous_time, disassembly of the dyld on the
// disk of this firmware):
//
//   0xC088FFFF0000  the timebase page. The byte at +8 says where the clock comes from:
//                   0 means "ask the kernel" (a mach trap), 2 and 3 mean a counter that
//                   the guest reads itself. The word at +0 is the base of the counter.
//
//   0xC098FFFF0000  the continuous time page. The byte at -8 says which counter to read
//                   (2: CNTPCT_EL0, 3: CNTPCTSS_EL0), the byte at -7 says whether the
//                   timebase is in memory (0) or in the counter, the word at +0 is the
//                   timebase and the word at +0x10 the base of the counter.
//
// Both are read with the word read twice and the read repeated until the two reads
// agree, so what is on the page has to be still. A page whose word keeps moving makes
// the guest spin in its own startup: it says nothing, it crashes nowhere, and it never
// gets past its first system call.
//
// The kernel answers the clock itself (a mach trap, commpage::absolute_time), so the
// pages are made to say so: the byte at +8 is 0 (ask the kernel) and the byte at -7 is 0
// (the timebase is in memory, and it does not move). Then the guest's continuous time is
// its absolute time, in the same unit, and the read it does twice agrees at once.
#pragma once
#include <cstddef>
#include <cstdint>

namespace idroid::shared_pages {

inline constexpr uint64_t kTimePage = 0xC088FFFF0000ull;
inline constexpr uint64_t kContPage = 0xC098FFFF0000ull;

// Maps the pages if they are not there or not what the guest needs, and says what was
// there. Call once, after vm::reserve_all().
void install();

// Whether the address can be read, without faulting.
bool peek(uint64_t addr, void* buf, size_t n);

}  // namespace idroid::shared_pages
