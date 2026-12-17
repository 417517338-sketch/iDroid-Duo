// SPDX-License-Identifier: GPL-3.0-or-later

#include "sharedpages.h"

#include <errno.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>

#include "log.h"
#include "vm.h"

namespace idroid::shared_pages {
namespace {

constexpr uint64_t kPage = 0x1000;

// Where the guest's code looks for the flags and the words of the continuous time page.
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
    logf("ikernel: the guest's continuous time page at %#llx: cannot map it: %s",
         (unsigned long long)lo, strerror(errno));
    return false;
  }
  memset(reinterpret_cast<void*>(lo), 0, len);
  return true;
}

// What the host has around an address: the lines of the map that are near it.
void log_near(uint64_t addr) {
  FILE* f = fopen("/proc/self/maps", "re");
  if (!f) return;
  char line[512];
  const uint64_t near = 1ull << 30;
  while (fgets(line, sizeof line, f)) {
    unsigned long lo = 0, hi = 0;
    if (sscanf(line, "%lx-%lx", &lo, &hi) != 2) continue;
    if (hi + near < addr || lo > addr + near) continue;
    char* nl = strchr(line, '\n');
    if (nl) *nl = 0;
    logf("ikernel:   the host has %s", line);
  }
  fclose(f);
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
  // The commpage: the guest's libsystem reads the absolute time there, at the commpage
  // plus 0x88 (the word) and plus 0x90 (the byte that says where the clock comes from:
  // 0 asks the kernel, 1 says the timebase is in the commpage and the counter is read
  // beside it). The kernel fills both when it installs the commpage; here they are only
  // looked at, so that the log says what the guest will find.
  uint64_t timebase = 0;
  uint8_t kind = 0xff;
  const bool commpage_there =
      peek(vm::kCommpage + 0x88, &timebase, sizeof timebase) && peek(vm::kCommpage + 0x90, &kind, 1);
  logf("ikernel: the guest's clock: the commpage at %#llx is %s (the timebase word is %#llx, "
       "the byte that says where the clock comes from is %u)",
       (unsigned long long)vm::kCommpage, commpage_there ? "there" : "not there",
       (unsigned long long)timebase, kind);

  // The continuous time page: the guest's libsystem reads it at 0xC098FFFF0000, with the
  // byte at -8 saying which counter to read, the byte at -7 saying whether the timebase
  // is in memory, the word at +0 the timebase itself and the word at +0x10 the base of
  // the counter. The timebase is read twice and the read is repeated while the two reads
  // differ, so what is on the page has to be still: a page whose word keeps moving makes
  // the guest spin in its own startup, with nothing said and nothing crashed.
  uint8_t counter = 0xff, in_memory = 0xff;
  uint64_t word = 0, word_again = 0;
  const bool cont_mapped = peek(kContCounter, &counter, 1) && peek(kContInMemory, &in_memory, 1) &&
                           peek(kContWord, &word, sizeof word);
  bool word_moves = false;
  if (cont_mapped) {
    // Read it twice, a moment apart, to see whether it is one that never settles.
    usleep(2000);
    peek(kContWord, &word_again, sizeof word_again);
    word_moves = word != word_again;
  }
  logf("ikernel: the guest's continuous time page at %#llx is %s (counter %u, in memory %u, "
       "the word is %s)",
       (unsigned long long)kContPage, cont_mapped ? "there" : "not there", counter, in_memory,
       cont_mapped ? (word_moves ? "moving" : "still") : "unknown");
  if (cont_mapped) log_near(kContPage);

  // Keep the page only when it would serve the guest: the flags have to be the ones the
  // guest can use and the word has to be still. Otherwise it is replaced by one of our
  // own: the flags say the timebase is in memory, and the word does not move, so the
  // guest's read of it twice agrees at once and its continuous time is its absolute time.
  const bool usable = cont_mapped && in_memory == 0 && !word_moves;
  if (usable) return;
  // The flags live in the page below the word, so two pages are mapped.
  if (take_over(kContPage - kPage, kContPage + kPage)) {
    *reinterpret_cast<uint8_t*>(kContCounter) = 2;  // CNTPCT_EL0, for the path not taken
    *reinterpret_cast<uint8_t*>(kContInMemory) = 0;  // the timebase is in memory
    *reinterpret_cast<uint64_t*>(kContWord) = 0;     // and it does not move
    *reinterpret_cast<uint64_t*>(kContBase) = 0;
    logf("ikernel: the guest's continuous time page at %#llx is the kernel's now",
         (unsigned long long)kContPage);
  }
}

}  // namespace idroid::shared_pages
