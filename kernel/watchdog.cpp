// SPDX-License-Identifier: GPL-3.0-or-later

// The guest's watchdog: it says how the guest is doing, and it says it when the guest
// stops doing anything.
//
// A guest that is stuck says nothing at all: no system call, no output, no crash. What is
// left is how much the guest has done (the heartbeat in trap.cpp) and the place it was
// at when it did it last. When the count does not move, the guest is either spinning (the
// cpu of its thread grows) or waiting for something that will not come (it does not),
// and the place says where.
//
// The place is only a number here. The dyld on the disk is written out when the guest
// goes quiet, so that the number can be named afterwards with scripts/x1/symbols.py.
#include "watchdog.h"

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <pthread.h>

#include "log.h"
#include "signals.h"
#include "trap.h"

namespace idroid {
namespace {

// How long the guest may be quiet before it is said so.
constexpr double kQuietSeconds = 8;
// How often the state of the guest is written down while all is well.
constexpr double kEverySeconds = 15;
// How often it is said again once the guest is quiet.
constexpr double kAgainSeconds = 30;
// How long a guest that has made no trap at all is given before it is said so: the
// firmware may still be being installed, and the kernel is not the guest yet.
constexpr double kNeverStarted = 120;

timespec now_ts() {
  timespec t{};
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t;
}

double since(const timespec& then, const timespec& now) {
  return (now.tv_sec - then.tv_sec) + (now.tv_nsec - then.tv_nsec) / 1e9;
}

// The cpu time of a thread of the host, in milliseconds: a guest that spins uses it, a
// guest that waits does not.
uint64_t cpu_ms(uint32_t tid) {
  if (!tid) return 0;
  char path[64];
  snprintf(path, sizeof path, "/proc/%u/stat", tid);
  const int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return 0;
  char buf[1024];
  const ssize_t n = read(fd, buf, sizeof buf - 1);
  close(fd);
  if (n <= 0) return 0;
  buf[n] = 0;
  // The command name may hold spaces and parentheses: the fields after the last ')'
  // start with the state, and the two cpu times are the twelfth and the thirteenth.
  const char* p = strrchr(buf, ')');
  if (!p) return 0;
  ++p;
  long utime = 0, stime = 0;
  int field = 0;
  while (*p) {
    while (*p == ' ') ++p;
    if (!*p) break;
    ++field;
    char* end = nullptr;
    const long value = strtol(p, &end, 10);
    if (end == p) break;
    if (field == 12) utime = value;
    if (field == 13) stime = value;
    p = end;
  }
  const long ticks = sysconf(_SC_CLK_TCK);
  if (ticks <= 0) return 0;
  return static_cast<uint64_t>(utime + stime) * 1000 / static_cast<uint64_t>(ticks);
}

}  // namespace

static void* watch(void*) {
  timespec last_change = now_ts();
  timespec last_said = last_change;
  uint64_t traps = 0;
  double said_at = 0;
  bool dumped = false;
  while (true) {
    sleep(2);
    const timespec now = now_ts();
    const uint64_t count = trap::guest_traps();
    if (count != traps) {
      // The guest did something: it is alive, and the place it did it at is where it is.
      traps = count;
      last_change = now;
      if (since(last_said, now) >= kEverySeconds) {
        last_said = now;
        logf("ikernel: the guest has made %llu traps; the last was %s at pc %#llx (%llu times at "
             "that place), and it has read the clock %llu times",
             (unsigned long long)count, trap::guest_last_trap_name(),
             (unsigned long long)trap::guest_last_trap_pc(),
             (unsigned long long)trap::guest_same_place(),
             (unsigned long long)trap::guest_clock_traps());
      }
      continue;
    }
    const double quiet = since(last_change, now);
    if (quiet < kQuietSeconds) continue;
    // A guest that has made no trap at all is given the time the firmware needs; after
    // that, a guest that still has made none is said so: that is where it stops.
    if (traps == 0 && quiet < kNeverStarted) continue;
    if (said_at != 0 && quiet - said_at < kAgainSeconds) continue;
    said_at = quiet;
    if (traps == 0) {
      logf("ikernel: the guest has made no trap at all in %.0f seconds: it never came to its "
           "first system call", quiet);
    } else {
      logf("ikernel: the guest has been quiet for %.0f seconds: %llu traps, the last was %s at pc "
           "%#llx (%llu times at that place); the thread %u has used %llu ms of cpu",
           quiet, (unsigned long long)traps, trap::guest_last_trap_name(),
           (unsigned long long)trap::guest_last_trap_pc(),
           (unsigned long long)trap::guest_same_place(), trap::guest_last_trap_tid(),
           (unsigned long long)cpu_ms(trap::guest_last_trap_tid()));
    }
    if (!dumped) {
      // The place is a number; the dyld on the disk is what makes it a name.
      dumped = true;
      dump_disk_dyld();
    }
  }
  return nullptr;
}

void watchdog_start() {
  pthread_t t;
  if (create_host_thread(&t, nullptr, watch, nullptr) != 0)
    logf("ikernel: the watchdog does not run: %s", strerror(errno));
  else
    pthread_detach(t);
}

}  // namespace idroid
