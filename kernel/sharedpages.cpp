// SPDX-License-Identifier: GPL-3.0-or-later

#include "sharedpages.h"

#include <errno.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>

#include "log.h"

namespace idroid::shared_pages {
namespace {

constexpr uint64_t kPage = 0x1000;

// Where the guest's code looks for the flags and the words.
constexpr uint64_t kTimeFlags = kTimePage + 8;     // 0: the clock comes from the kernel
constexpr uint64_t kContCounter = kContPage - 8;   // 2: CNTPCT_EL0
constexpr uint64_t kContInMemory = kContPage - 7;  // 0: the timebase is in memory
constexpr uint64_t kContWord = kContPage;          // the timebase
constexpr uint64_t kContBase = kContPage + 0x10;   // the base of the counter

// Maps the pages over what is there and fills them.
bool take_over(uint64_t lo, uint64_t hi) {
  const size_t len = static_cast<size_t>(hi - lo);
  void* p = mmap(reinterpret_cast<void*>(lo), len, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
  if (p == MAP_FAILED) {
    logf("ikernel: the guest's pages at %#llx: cannot map them: %s", (unsigned long long)lo,
         strerror(errno));
    return false;
  }
  memset(reinterpret_cast<void*>(lo), 0, len);
  return true;
}

}  // namespace

bool peek(uint64_t addr, void* buf, size_t n) {
  iovec local{buf, n};
  iovec remote{reinterpret_cast<void*>(addr), n};
  const int saved = errno;
  const ssize_t got = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
  errno = saved;
  return got == static_cast<ssize_t>(n);
}

void install() {
  // What is on the time page now: the byte that says where the clock comes from.
  uint8_t time_flags = 0xff;
  const bool time_mapped = peek(kTimeFlags, &time_flags, 1);

  // What is on the continuous time page: the two flags and the word that has to be still.
  uint8_t counter = 0xff, in_memory = 0xff;
  uint64_t word = 0, word_again = 0;
  const bool cont_mapped = peek(kContCounter, &counter, 1) && peek(kContInMemory, &in_memory, 1) &&
                           peek(kContWord, &word, sizeof word);
  bool word_moves = false;
  if (cont_mapped) {
    // The word is read twice and the read is repeated while it moves: read it twice
    // here as well, a moment apart, to see whether it is one that never settles.
    usleep(2000);
    peek(kContWord, &word_again, sizeof word_again);
    word_moves = word != word_again;
  }

  logf("ikernel: the guest's clock pages: the time page at %#llx is %s (its flag is %#x), "
       "the continuous time page at %#llx is %s (counter %#x, in memory %#x, the word is %s)",
       (unsigned long long)kTimePage, time_mapped ? "there" : "not there", time_flags,
       (unsigned long long)kContPage, cont_mapped ? "there" : "not there", counter, in_memory,
       cont_mapped ? (word_moves ? "moving" : "still") : "unknown");

  // The time page: the guest asks the kernel for the clock when the byte at +8 is 0.
  // What is there is only kept when it says so.
  if (!(time_mapped && time_flags == 0)) {
    if (take_over(kTimePage, kTimePage + kPage)) {
      *reinterpret_cast<uint8_t*>(kTimeFlags) = 0;  // the clock comes from the kernel
      logf("ikernel: the guest's time page at %#llx is the kernel's now", (unsigned long long)kTimePage);
    }
  }

  // The continuous time page: the guest reads the word in memory and waits for it to be
  // still. A page that is not there, or one whose word moves, or one that sends the
  // guest to a counter the host does not have, is replaced by one of our own.
  const bool usable = cont_mapped && in_memory == 0 && !word_moves;
  if (!usable) {
    // The flags live in the page below the word, so two pages are mapped.
    if (take_over(kContPage - kPage, kContPage + kPage)) {
      *reinterpret_cast<uint8_t*>(kContCounter) = 2;  // CNTPCT_EL0, for the path that is not taken
      *reinterpret_cast<uint8_t*>(kContInMemory) = 0;  // the timebase is in memory
      *reinterpret_cast<uint64_t*>(kContWord) = 0;     // and it does not move
      *reinterpret_cast<uint64_t*>(kContBase) = 0;
      logf("ikernel: the guest's continuous time page at %#llx is the kernel's now",
           (unsigned long long)kContPage);
    }
  }
}

}  // namespace idroid::shared_pages
