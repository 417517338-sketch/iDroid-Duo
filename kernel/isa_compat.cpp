// SPDX-License-Identifier: GPL-3.0-or-later

#include "isa_compat.h"

#include <asm/sigcontext.h>
#include <sys/auxv.h>
#include <sys/random.h>
#include <sys/uio.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <new>

#include "lock.h"
#include "log.h"
#include "plain_forms.h"
#include "vm.h"

namespace idroid::isa_compat {
namespace {

bool g_jscvt, g_address_pac, g_generic_pac, g_rcpc, g_sha3;
// The arm64e-v8.7 instructions of the A20 Pro's binaries: no processor runs them yet, so they
// are always written over and always done in software where the page cannot be.
bool g_arm64e_v87 = true;
std::atomic<bool> g_cntpct{false};
std::array<uint64_t, 2> g_generic_key;

// The instructions done in software, the last ones: the guest's values come from them, and a
// wrong one is the reason for a fault far away. A ring, so that the oldest are the ones lost.
struct Emulated {
  uint64_t pc;
  uint32_t insn;
  uint64_t detail;  // what the instruction computed, for the ones that compute a value
};
constexpr int kEmulatedRing = 64;
Emulated g_emulated[kEmulatedRing];
std::atomic<unsigned> g_emulated_next{0};
std::atomic<unsigned> g_emulated_count{0};
// What the last emulated instruction computed, for the ones that compute a value.
thread_local uint64_t g_last_detail = 0;

void note_emulated(uint64_t pc, uint32_t insn, uint64_t detail) {
  const unsigned at = g_emulated_next.fetch_add(1, std::memory_order_relaxed) % kEmulatedRing;
  g_emulated[at] = {pc, insn, detail};
  g_emulated_count.fetch_add(1, std::memory_order_relaxed);
}

fpsimd_context* fp_context(mcontext_t& m) {
  auto* p = m.__reserved;
  auto* end = p + sizeof m.__reserved;
  while (static_cast<size_t>(end - p) >= sizeof(_aarch64_ctx)) {
    auto* header = reinterpret_cast<_aarch64_ctx*>(p);
    if (header->size < sizeof *header || (header->size & 15) || header->size > end - p)
      break;
    if (header->magic == FPSIMD_MAGIC && header->size == sizeof(fpsimd_context))
      return reinterpret_cast<fpsimd_context*>(p);
    p += header->size;
  }
  return nullptr;
}

// FJCVTZS truncates toward zero modulo 2^32. The Z flag records whether the
// signed conversion was exact, with negative zero treated as inexact.
bool jscvt(mcontext_t& m, uint32_t insn) {
  auto* fp = fp_context(m);
  if (!fp || (fp->fpcr & 3)) return false;  // Alternate FP modes (AH/FIZ).
  const uint64_t bits = fp->vregs[(insn >> 5) & 31];
  const unsigned exponent = (bits >> 52) & 0x7ff;
  const uint64_t fraction = bits & ((1ull << 52) - 1);
  const bool negative = bits >> 63;
  constexpr uint32_t kInvalid = 1u, kInexact = 1u << 4, kInputDenormal = 1u << 7;
  uint32_t result = 0, exception = 0;
  bool exact = bits == 0;

  if (exponent == 0x7ff) {
    exception = kInvalid;
  } else if (exponent < 1023) {
    if (exponent || fraction)
      exception = exponent == 0 && (fp->fpcr & (1u << 24)) ? kInputDenormal : kInexact;
  } else {
    const unsigned shift = exponent - 1023;
    const uint64_t significand = (1ull << 52) | fraction;
    uint64_t magnitude = 0;
    bool integral = true;
    if (shift < 52) {
      const unsigned right = 52 - shift;
      magnitude = significand >> right;
      integral = (significand & ((1ull << right) - 1)) == 0;
    } else if (shift < 84) {
      magnitude = significand << (shift - 52);
    }
    result = static_cast<uint32_t>(negative ? 0 - magnitude : magnitude);
    const bool in_range = shift <= 31 && magnitude <= (negative ? 0x80000000ull : 0x7fffffffull);
    exception = !in_range ? kInvalid : !integral ? kInexact : 0;
    exact = exception == 0;
  }
  if (fp->fpcr & (exception << 8)) return false;  // Trapping FP exceptions.
  fp->fpsr |= exception;
  if ((insn & 31) != 31) m.regs[insn & 31] = result;
  m.pstate = (m.pstate & ~0xf0000000ull) | (exact ? 1ull << 30 : 0);
  m.pc += 4;
  return true;
}

// Software PACGA yields a keyed 32-bit code in the upper half of the result.
// Keep the key across guest forks so related processes compute the same code.
uint64_t generic_code(uint64_t pointer, uint64_t modifier) {
  const auto [k0, k1] = g_generic_key;
  uint64_t v0 = 0x736f6d6570736575ull ^ k0;
  uint64_t v1 = 0x646f72616e646f6dull ^ k1;
  uint64_t v2 = 0x6c7967656e657261ull ^ k0;
  uint64_t v3 = 0x7465646279746573ull ^ k1;
  // SipHash-2-4 over the two 64-bit operands.
  const auto round = [&] {
    v0 += v1;
    v1 = std::rotl(v1, 13) ^ v0;
    v0 = std::rotl(v0, 32);
    v2 += v3;
    v3 = std::rotl(v3, 16) ^ v2;
    v0 += v3;
    v3 = std::rotl(v3, 21) ^ v0;
    v2 += v1;
    v1 = std::rotl(v1, 17) ^ v2;
    v2 = std::rotl(v2, 32);
  };
  for (const uint64_t word : {pointer, modifier, uint64_t{16} << 56}) {
    v3 ^= word;
    round();
    round();
    v0 ^= word;
  }
  v2 ^= 0xff;
  for (unsigned i = 0; i < 4; ++i) round();
  return (v0 ^ v1 ^ v2 ^ v3) & 0xffffffff00000000ull;
}

// PACGA Xd, Xn, Xm|SP.
bool generic_pac(mcontext_t& m, unsigned rm, unsigned rn, unsigned rd) {
  if (rd != 31) m.regs[rd] = generic_code(rn == 31 ? 0 : m.regs[rn], rm == 31 ? m.sp : m.regs[rm]);
  m.pc += 4;
  return true;
}

// ---- traps replaced by plain instructions ----
//
// Each instruction the processor lacks costs a signal and its return, some microseconds, every
// time. The shared cache has its plain forms already (tools/fwprep/cache.go); the programs, their
// frameworks and the GPU's Metal bundle have not, and nearly every function of theirs returns with
// one. So the first trap in a page of such an image rewrites the page: only the pages that run are
// copied, and only what the Mach-O header calls instructions is looked at. PACGA and FJCVTZS have no
// plain form and go on being done in software.
plain_forms::CodeRanges g_ranges;
Lock g_ranges_lock;

plain_forms::Lacks lacks() {
  return {g_address_pac, g_rcpc, g_cntpct.load(std::memory_order_relaxed), g_arm64e_v87};
}

// The trap at pc: true when its page has been rewritten and the instruction is to run again.
bool rewrite_page(uint64_t pc) {
  static uint32_t words[vm::kPage / 4];  // (under the lock)
  const auto l = lacks();
  if (!l.address_pac && !l.rcpc && !l.cntpct && !l.arm64e_v87) return false;
  Hold hold(g_ranges_lock);
  if (!g_ranges.contains(pc)) return false;
  const uint64_t page = vm::round_down(pc), page_end = page + vm::kPage;
  // Runs of sections are written each for itself: what lies between them may not even be mapped.
  bool done = false;
  for (int i = 0; i < g_ranges.count; ++i) {
    const auto& r = g_ranges.ranges[i];
    const uint64_t lo = r.lo > page ? r.lo : page;
    const uint64_t hi = r.hi < page_end ? r.hi : page_end;
    if (lo >= hi) continue;
    const size_t count = (hi - lo) / 4;
    memcpy(words, reinterpret_cast<const void*>(lo), count * 4);
    bool changed = false;
    for (size_t k = 0; k < count; ++k)
      if (const uint32_t p = plain_forms::plain_form(words[k], l)) words[k] = p, changed = true;
    if (!changed) continue;
    if (!vm::write_code(lo, words, count * 4)) continue;
    if (pc >= lo && pc < hi) done = true;
  }
  return done;
}

// The trap at pc was taken before another thread rewrote its page: the word is plain by now.
bool rewritten_meanwhile(uint64_t pc) {
  const auto l = lacks();
  if (!l.address_pac && !l.rcpc && !l.cntpct && !l.arm64e_v87) return false;
  Hold hold(g_ranges_lock);
  return g_ranges.contains(pc) && plain_forms::is_plain(*reinterpret_cast<const uint32_t*>(pc));
}

// The cache already contains unsigned addresses and ikernel disables guest
// address-authentication keys on hosts that implement them. The shared cache's
// authenticated branches, PAC/AUT, XPACD and most LDRAA are rewritten to plain forms when
// it is prepared, and XPACI and the stubs' BRAA where fwprep ran on a host without PAuth
// (tools/fwprep/cache.go: rewriteCode); what reaches here is the LDRAA whose offset no LDR
// takes, corecrypto, and code outside the cache (dyld, the programs).
bool address_pac(mcontext_t& m, uint32_t insn) {
  const uint32_t op = insn & 0xffffe000u;
  const uint32_t unary = insn & 0xffffffe0u;
  if (op == 0xdac10000u || (op == 0xdac12000u && ((insn >> 5) & 31) == 31) ||
      unary == 0xdac143e0u || unary == 0xdac147e0u) {
    m.pc += 4;  // PAC/AUT, their zero-modifier variants, and XPAC.
    return true;
  }

  const uint32_t branch = insn & 0xffdff800u;
  const bool reg_branch = branch == 0xd71f0800u ||
      (branch == 0xd61f0800u && (insn & 31) == 31);
  const bool ret = insn == 0xd65f0bffu || insn == 0xd65f0fffu;
  if (reg_branch || ret) {
    const unsigned reg = ret ? 30 : (insn >> 5) & 31;
    if (reg == 31) return false;
    const uint64_t target = m.regs[reg];
    if ((target & 3) || !vm::range_in_guest(target, 4)) return false;
    if (!ret && (insn & (1u << 21))) m.regs[30] = m.pc + 4;
    m.pc = target;
    return true;
  }

  if ((insn & 0xff200400u) != 0xf8200400u) return false;  // LDRAA/LDRAB.
  const unsigned rn = (insn >> 5) & 31;
  const unsigned rt = insn & 31;
  const bool write_back = insn & (1u << 11);
  if (write_back && rn == rt && rn != 31) return false;
  if (rn == 31 && (m.sp & 15)) return false;
  const int imm = static_cast<int>((insn >> 12) & 0x1ff) - static_cast<int>((insn >> 13) & 0x200);
  const uint64_t addr = (rn == 31 ? m.sp : m.regs[rn]) + imm * 8;
  uint64_t value;
  if (!vm::range_in_guest(addr, sizeof value)) return false;
  iovec local{&value, sizeof value};
  iovec remote{reinterpret_cast<void*>(addr), sizeof value};
  // A bad guest operand should fail without faulting in the host signal handler.
  const int saved_errno = errno;
  const auto bytes = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
  errno = saved_errno;
  if (bytes != sizeof value) return false;
  if (rt != 31) m.regs[rt] = value;
  if (write_back) {
    if (rn == 31) m.sp = addr;
    else m.regs[rn] = addr;
  }
  m.pc += 4;
  return true;
}

// LDAPR{B,H}: a load-acquire, done as LDAR's stronger one. The shared cache's are LDAR
// already where fwprep ran on a host without RCpc (tools/fwprep/cache.go); this is for the
// rest (corecrypto, dyld, the programs).
bool ldapr(mcontext_t& m, uint32_t insn) {
  const unsigned size = 1u << (insn >> 30);
  const unsigned rn = (insn >> 5) & 31;
  const unsigned rt = insn & 31;
  const uint64_t addr = rn == 31 ? m.sp : m.regs[rn];
  // What the hardware would fault on faults here too: unaligned, or not readable (looked at
  // without touching it, so as not to fault in the signal handler).
  if ((addr & (size - 1)) || !vm::range_in_guest(addr, size)) return false;
  uint64_t probe;
  iovec local{&probe, size};
  iovec remote{reinterpret_cast<void*>(addr), size};
  const int saved_errno = errno;
  const auto bytes = process_vm_readv(getpid(), &local, 1, &remote, 1, 0);
  errno = saved_errno;
  if (bytes != static_cast<ssize_t>(size)) return false;
  uint64_t value;
  switch (size) {
    case 1: value = __atomic_load_n(reinterpret_cast<uint8_t*>(addr), __ATOMIC_ACQUIRE); break;
    case 2: value = __atomic_load_n(reinterpret_cast<uint16_t*>(addr), __ATOMIC_ACQUIRE); break;
    case 4: value = __atomic_load_n(reinterpret_cast<uint32_t*>(addr), __ATOMIC_ACQUIRE); break;
    default: value = __atomic_load_n(reinterpret_cast<uint64_t*>(addr), __ATOMIC_ACQUIRE); break;
  }
  if (rt != 31) m.regs[rt] = value;
  m.pc += 4;
  return true;
}

// FEAT_SHA3 (EOR3, BCAX, RAX1, XAR): Apple Silicon arm64e binaries (such as macOS
// Installer Progress and SecurityAgent) emit these without a runtime capability check,
// trapping with SIGILL on ARMv8.2-A CPUs like Cortex-A76/A55.
bool sha3(mcontext_t& m, uint32_t insn) {
  auto* fp = fp_context(m);
  if (!fp) return false;
  const unsigned rd = insn & 31;
  const unsigned rn = (insn >> 5) & 31;
  const unsigned rm = (insn >> 16) & 31;
  if ((insn & 0xffe08000u) == 0xce000000u) {  // EOR3 Vd.16B, Vn.16B, Vm.16B, Va.16B
    const unsigned ra = (insn >> 10) & 31;
    fp->vregs[rd] = fp->vregs[rn] ^ fp->vregs[rm] ^ fp->vregs[ra];
  } else if ((insn & 0xffe08000u) == 0xce200000u) {  // BCAX Vd.16B, Vn.16B, Vm.16B, Va.16B
    const unsigned ra = (insn >> 10) & 31;
    fp->vregs[rd] = fp->vregs[rn] ^ (fp->vregs[rm] & ~fp->vregs[ra]);
  } else if ((insn & 0xffe0fc00u) == 0xce608c00u) {  // RAX1 Vd.2D, Vn.2D, Vm.2D
    uint64_t n[2], b[2], d[2];
    memcpy(n, &fp->vregs[rn], sizeof n);
    memcpy(b, &fp->vregs[rm], sizeof b);
    d[0] = n[0] ^ std::rotl(b[0], 1);
    d[1] = n[1] ^ std::rotl(b[1], 1);
    memcpy(&fp->vregs[rd], d, sizeof d);
  } else if ((insn & 0xffe00000u) == 0xce800000u) {  // XAR Vd.2D, Vn.2D, Vm.2D, #imm6
    const int imm6 = static_cast<int>((insn >> 10) & 63u);
    uint64_t n[2], b[2], d[2];
    memcpy(n, &fp->vregs[rn], sizeof n);
    memcpy(b, &fp->vregs[rm], sizeof b);
    d[0] = std::rotr(n[0] ^ b[0], imm6);
    d[1] = std::rotr(n[1] ^ b[1], imm6);
    memcpy(&fp->vregs[rd], d, sizeof d);
  } else {
    return false;
  }
  m.pc += 4;
  return true;
}

}  // namespace

void init() {
  const unsigned long hwcap = getauxval(AT_HWCAP);
  g_jscvt = !(hwcap & HWCAP_JSCVT);
  g_address_pac = !(hwcap & HWCAP_PACA);
  g_generic_pac = !(hwcap & HWCAP_PACG);
  g_rcpc = !(hwcap & HWCAP_LRCPC);
  g_sha3 = !(hwcap & HWCAP_SHA3);
  // (also where the processor has PACGA: the shared cache may ask for it all the same, see emulate())
  if (getrandom(g_generic_key.data(), sizeof g_generic_key, 0) != sizeof g_generic_key)
    fatal("cannot initialize software PACGA key");
  if (g_jscvt || g_address_pac || g_generic_pac || g_rcpc || g_sha3)
    ILOG(kLoad, "software ARM64 instructions:%s%s%s%s%s", g_jscvt ? " JSCVT" : "",
         g_address_pac ? " address PAuth" : "", g_generic_pac ? " PACGA" : "",
         g_rcpc ? " RCpc" : "", g_sha3 ? " SHA3" : "");
}

// The host lets a guest read these counters only where its kernel enables them at EL0 (CNTKCTL_EL1),
// and Android leaves the physical counter off: a guest that times its frames reads CNTPCT_EL0 and
// takes SIGILL. Both counters count the same ticks at the same rate, so the physical one answers
// with the virtual one's reading, and CNTFRQ_EL0 with the host's rate.
static uint64_t host_counter() {
  uint64_t v;
  asm volatile("isb; mrs %0, cntvct_el0" : "=r"(v));
  return v;
}

static uint64_t host_frequency() {
  uint64_t f;
  asm volatile("mrs %0, cntfrq_el0" : "=r"(f));
  return f;
}

void note_image(uint64_t header, uint64_t len) {
  Hold hold(g_ranges_lock);
  g_ranges.forget(header, header + len);
  plain_forms::each_code_section(header, len, [](uint64_t lo, uint64_t hi) { g_ranges.add(lo, hi); });
}

void note_copy(uint64_t src, uint64_t dst, uint64_t len) {
  Hold hold(g_ranges_lock);
  g_ranges.copy(src, dst, len);
}

void forget(uint64_t addr, uint64_t len) {
  Hold hold(g_ranges_lock);
  g_ranges.forget(addr, addr + len);
}

void reset_after_fork() { new (&g_ranges_lock) Lock(); }  // (the lock may be another thread's, not here)

void forget_all() {
  reset_after_fork();
  g_ranges.count = 0;
}

// The families of the slice that are known: an instruction in one of them that nothing
// else here does is one the guest reached and nobody implemented.
static bool slice_family(uint32_t insn) {
  switch (insn & 0xffe00000u) {
    case 0x9ac00000u: case 0x1ac00000u: case 0x11c00000u: case 0x91c00000u:
    case 0x9a000000u: case 0x1a000000u: case 0xda000000u: case 0x5a000000u:
    case 0x9b600000u: case 0x1b600000u:
      return true;
    default:
      break;
  }
  if ((insn & 0xfff00000u) == 0x55200000u || (insn & 0xfff00000u) == 0xf3a00000u) return true;
  const uint32_t pac = insn & 0xffffe000u;
  return pac >= 0xdac18000u && pac <= 0xdac1f000u;
}

bool emulate_one(ucontext_t* uc) {
  auto& m = uc->uc_mcontext;
  uint32_t insn;
  memcpy(&insn, reinterpret_cast<void*>(m.pc), sizeof insn);
  // Before the feature flags: a host that has all of JSCVT, PAuth and RCpc still traps these.
  const uint32_t op = insn & 0xffffffe0u;
  if (op == 0xd53be020u) {  // mrs xN, CNTPCT_EL0
    g_cntpct.store(true, std::memory_order_relaxed);
    if (rewrite_page(m.pc)) return true;
  }
  if (op == 0xd53be000u ||  // mrs xN, CNTFRQ_EL0
      op == 0xd53be020u ||  // mrs xN, CNTPCT_EL0
      op == 0xd53be040u) {  // mrs xN, CNTVCT_EL0
    const unsigned rt = insn & 31;
    if (rt != 31) m.regs[rt] = op == 0xd53be000u ? host_frequency() : host_counter();
    m.pc += 4;
    return true;
  }
  // The arm64e-v8.7 instructions of the A20 Pro's binaries (iOS 27 and later): the new
  // return, in two encodings, and the M and Z variants of the pointer authentication family
  // (FEAT_PAuth3: PACMGA, AUTMGA, PACM, AUTM and their zero-modifier forms). No processor
  // runs them yet: a host with the address and generic PAuth has all the flags below set,
  // and would otherwise emulate nothing at all. Their plain form is written over the page
  // they are in, so that the trap comes once for the page and not once for the instruction:
  // the new return is in the end of every function, the authentication family in its start.
  if (plain_forms::plain_form(insn, lacks()) && rewrite_page(m.pc)) return true;
  {
    const uint32_t pac = insn & 0xffffe000u;
    if (pac >= 0xdac18000u && pac <= 0xdac1f000u) {  // PACMGA, AUTMGA, PACM, AUTM: no-ops
      m.pc += 4;
      return true;
    }
    if ((insn & 0xfff00000u) == 0x55200000u || (insn & 0xfff00000u) == 0xf3a00000u) {
      // The new branch of the slice: a branch to a place, not a return. The distance to
      // the place is in bits 15:5, in words, backwards, and the plain form of it is an
      // ordinary B to the same place (plain_forms.h): the compiler's assembler takes a
      // label for it, and a label is a place, not a register. The software does the same,
      // so that a page that could not be written over still goes to the right place: the
      // guest's keys are off, so what the branch authenticates is authenticated already.
      // A B goes to its own address plus four times its displacement, so the place here is
      // the address of the instruction less that distance (llvm-objdump says the same of
      // all 1994 of them in the dyld on the disk).
      const uint32_t back = (insn >> 5) & 0x7ff;
      const uint64_t target = m.pc - 4 * static_cast<uint64_t>(back);
      if ((target & 3) || !vm::range_in_guest(target, 4)) return false;
      m.pc = target;
      return true;
    }
    if ((insn & 0xffe00000u) == 0xda000000u || (insn & 0xffe00000u) == 0x5a000000u) {
      // The subtract with a shift, in the encoding of the slice: the opcode is the shift plus eight.
      const uint32_t op = (insn >> 10) & 0x3fu;
      if (op >= 8 && op <= 15) {
        const unsigned rm = (insn >> 16) & 31;
        const unsigned rn = (insn >> 5) & 31;
        const unsigned rd = insn & 31;
        const unsigned shift = op - 8;
        const uint64_t a = rn == 31 ? m.sp : m.regs[rn];
        const uint64_t b = rm == 31 ? m.sp : m.regs[rm];
        const uint64_t diff = insn & 0x80000000u ? a - (b << shift)
                                                : static_cast<uint32_t>(a) - (static_cast<uint32_t>(b) << shift);
        if (rd != 31) m.regs[rd] = diff;
        m.pc += 4;
        return true;
      }
    }
    if ((insn & 0xffe00000u) == 0x9b600000u || (insn & 0xffe00000u) == 0x1b600000u) {
      // The multiply and add, in the encoding of the slice: the addend's register is
      // in bits 14:10 and bit 15 says whether the product is subtracted from it.
      const unsigned rm = (insn >> 16) & 31;
      const unsigned rn = (insn >> 5) & 31;
      const unsigned rd = insn & 31;
      const unsigned addend = (insn >> 10) & 31;
      const bool sub = (insn & 0x8000u) != 0;
      const uint64_t a = rn == 31 ? m.sp : m.regs[rn];
      const uint64_t b = rm == 31 ? m.sp : m.regs[rm];
      const uint64_t c = addend == 31 ? m.sp : m.regs[addend];
      uint64_t sum;
      if (insn & 0x80000000u)
        sum = sub ? c - a * b : a * b + c;
      else
        sum = sub ? static_cast<uint32_t>(c) - static_cast<uint32_t>(a) * static_cast<uint32_t>(b)
                  : static_cast<uint32_t>(a) * static_cast<uint32_t>(b) + static_cast<uint32_t>(c);
      if (rd != 31) m.regs[rd] = sum;
      m.pc += 4;
      return true;
    }
    if ((insn & 0xffe00000u) == 0x9ac00000u || (insn & 0xffe00000u) == 0x1ac00000u) {
      // The compare and select, in the encoding of the slice: the opcode says which of the
      // four kinds it is, and the register takes the greater or the smaller of the two, with
      // the flags of the compare. The same library in the firmware of another phone (one
      // without the slice) has a compare and a conditional select in place of it.
      const uint32_t op = (insn >> 10) & 0x3fu;
      if (op >= 24 && op <= 27) {
        const unsigned rm = (insn >> 16) & 31;
        const unsigned rn = (insn >> 5) & 31;
        const unsigned rd = insn & 31;
        const unsigned kind = op - 24;  // 0: gt, 1: hi, 2: lt, 3: lo
        const bool signed_cmp = (kind & 1) == 0;  // gt and lt compare as signed
        const bool greater = (kind & 2) == 0;      // gt and hi take the greater
        const uint64_t a = rn == 31 ? m.sp : m.regs[rn];
        const uint64_t b = rm == 31 ? m.sp : m.regs[rm];
        uint64_t flags, result;
        if (insn & 0x80000000u) {  // the whole register
          const uint64_t diff = a - b;
          flags = (static_cast<uint64_t>(diff >> 63) << 3) |
                  (static_cast<uint64_t>(diff == 0) << 2) |
                  (static_cast<uint64_t>(a >= b) << 1) |
                  static_cast<uint64_t>(((a ^ b) & (a ^ diff)) >> 63);
          const bool ordered =
              signed_cmp ? static_cast<int64_t>(a) > static_cast<int64_t>(b) : a > b;
          const bool lesser =
              signed_cmp ? static_cast<int64_t>(a) < static_cast<int64_t>(b) : a < b;
          result = greater ? (ordered ? a : b) : (lesser ? a : b);
        } else {
          const uint32_t x = static_cast<uint32_t>(a), y = static_cast<uint32_t>(b);
          const uint32_t diff = x - y;
          flags = (static_cast<uint64_t>(diff >> 31) << 3) |
                  (static_cast<uint64_t>(diff == 0) << 2) |
                  (static_cast<uint64_t>(x >= y) << 1) |
                  static_cast<uint64_t>(((x ^ y) & (x ^ diff)) >> 31);
          const bool ordered =
              signed_cmp ? static_cast<int32_t>(x) > static_cast<int32_t>(y) : x > y;
          const bool lesser =
              signed_cmp ? static_cast<int32_t>(x) < static_cast<int32_t>(y) : x < y;
          result = greater ? (ordered ? x : y) : (lesser ? x : y);
        }
        m.pstate = (m.pstate & ~0xf0000000ull) | (flags << 28);
        if (rd != 31) m.regs[rd] = result;
        g_last_detail = result;
        m.pc += 4;
        return true;
      }
    }
    if ((insn & 0xffe00000u) == 0x9a000000u || (insn & 0xffe00000u) == 0x1a000000u) {
      // The add with a shift, in the encoding of the slice: the opcode is the shift plus eight.
      const uint32_t op = (insn >> 10) & 0x3fu;
      if (op >= 8 && op <= 15) {
        const unsigned rm = (insn >> 16) & 31;
        const unsigned rn = (insn >> 5) & 31;
        const unsigned rd = insn & 31;
        const unsigned shift = op - 8;
        const uint64_t a = rn == 31 ? m.sp : m.regs[rn];
        const uint64_t b = rm == 31 ? m.sp : m.regs[rm];
        uint64_t sum;
        if (insn & 0x80000000u) {
          sum = a + (b << shift);
        } else {
          sum = static_cast<uint32_t>(a) + (static_cast<uint32_t>(b) << shift);
        }
        if (rd != 31) m.regs[rd] = sum;
        m.pc += 4;
        return true;
      }
    }
    if ((insn & 0xfff00000u) == 0x11c00000u || (insn & 0xfff00000u) == 0x91c00000u) {
      // The select with an immediate: what the compiler of the A20 Pro emits in place of a
      // compare, a move of the immediate and a conditional select. The same library in the
      // firmware of another phone (one without the slice) has those three instructions; the
      // register takes the greater or the smaller of the two, and the flags are the ones of
      // the compare. The bits 20:18 say which of the four kinds it is: gt, hi, lt and lo.
      // The bit 31 of the instruction says whether the compare is of the whole register.
      const unsigned kind = (insn >> 18) & 7;
      const unsigned rn = (insn >> 5) & 31;
      const unsigned rd = insn & 31;
      const uint64_t imm = (insn >> 10) & 0x3fu;
      const bool signed_cmp = (kind & 1) == 0;  // gt and lt compare as signed
      const bool greater = (kind & 2) == 0;      // gt and hi take the greater
      const uint64_t value = rn == 31 ? m.sp : m.regs[rn];
      uint64_t flags, result;
      if (insn & 0x80000000u) {  // the whole register is compared
        const uint64_t diff = value - imm;
        flags = (static_cast<uint64_t>(diff >> 63) << 3) |
                (static_cast<uint64_t>(diff == 0) << 2) |
                (static_cast<uint64_t>(value >= imm) << 1) |
                static_cast<uint64_t>(((value ^ imm) & (value ^ diff)) >> 63);
        const bool ordered =
            signed_cmp ? static_cast<int64_t>(value) > static_cast<int64_t>(imm) : value > imm;
        const bool lesser =
            signed_cmp ? static_cast<int64_t>(value) < static_cast<int64_t>(imm) : value < imm;
        result = greater ? (ordered ? value : imm) : (lesser ? value : imm);
      } else {  // the lower half of it
        const uint32_t half = static_cast<uint32_t>(value);
        const uint32_t diff = half - static_cast<uint32_t>(imm);
        flags = (static_cast<uint64_t>(diff >> 31) << 3) |
                (static_cast<uint64_t>(diff == 0) << 2) |
                (static_cast<uint64_t>(half >= imm) << 1) |
                static_cast<uint64_t>(((half ^ imm) & (half ^ diff)) >> 31);
        const bool ordered =
            signed_cmp ? static_cast<int32_t>(half) > static_cast<int32_t>(imm) : half > imm;
        const bool lesser =
            signed_cmp ? static_cast<int32_t>(half) < static_cast<int32_t>(imm) : half < imm;
        result = greater ? (ordered ? half : imm) : (lesser ? half : imm);
      }
      m.pstate = (m.pstate & ~0xf0000000ull) | (flags << 28);
      if (rd != 31) m.regs[rd] = result;
      g_last_detail = result;
      m.pc += 4;
      return true;
    }
  }
  // The MTE instructions (FEAT_MTE): the guest's memory carries no tags here, and a host
  // without MTE would die of them (SIGILL) instead of doing them. The tags are the
  // guest's own (like its address keys, which are off as well), so the instructions that
  // read or write them are no-ops. Their encodings come from the compiler:
  // stg x3,[x4] = 0xd9200883, ldg x5,[x6] = 0xd96000c5, stzg = 0xd960096a, stz2g = 0xd9e009ac.
  if ((insn & 0xff000000u) == 0xd9000000u) {
    m.pc += 4;
    return true;
  }
  // IRG (insert a random tag): irg x0,x1,x2 = 0x9ac21020, op 4 of the 0x9ac0 family.
  if ((insn & 0xffe00000u) == 0x9ac00000u && ((insn >> 10) & 0x3fu) == 4) {
    m.pc += 4;
    return true;
  }
  // PACGA where fwprep found the host's cores to disagree on it: UDF #(1<<15 | m<<10 | n<<5 | d), in
  // the shared cache alone (tools/fwprep/cache.go: Options.SoftPacga).
  if ((insn & 0xffff8000u) == 0x8000u && m.pc >= vm::kSharedRegionBase && m.pc < vm::kAllocHint)
    return generic_pac(m, (insn >> 10) & 31, (insn >> 5) & 31, insn & 31);
  if (!g_jscvt && !g_address_pac && !g_generic_pac && !g_rcpc && !g_sha3) return false;
  if (plain_forms::plain_form(insn, lacks()) && rewrite_page(m.pc)) return true;
  if (g_jscvt && (insn & 0xfffffc00u) == 0x1e7e0000u)
    return jscvt(m, insn);
  if (g_sha3 && (insn & 0xff000000u) == 0xce000000u)
    return sha3(m, insn);
  if (g_generic_pac && (insn & 0xffe0fc00u) == 0x9ac03000u)
    return generic_pac(m, (insn >> 16) & 31, (insn >> 5) & 31, insn & 31);
  if (g_rcpc && (insn & 0x3ffffc00u) == 0x38bfc000u)
    return ldapr(m, insn);
  if (g_address_pac && address_pac(m, insn)) return true;
  // An instruction of the slice that nothing here knows: it is written down and stepped
  // over. The host would try to execute the encoding and die of it, and a fault there says
  // nothing about what the guest meant; here the guest goes on and the log says which
  // encoding was reached, so the next round knows what to implement.
  if (slice_family(insn)) {
    logf("ikernel: an instruction of the slice that is not implemented: %08x at %#llx",
          insn, (unsigned long long)m.pc);
    m.pc += 4;
    return true;
  }
  return rewritten_meanwhile(m.pc);
}

// The instructions the processor lacks and the kernel did in software are recorded, so that a
// fault far from them can be traced back to the one that computed a wrong value.
bool emulate(ucontext_t* uc) {
  auto& m = uc->uc_mcontext;
  const uint64_t pc = m.pc;
  uint32_t insn;
  memcpy(&insn, reinterpret_cast<void*>(pc), sizeof insn);
  g_last_detail = 0;
  if (!emulate_one(uc)) return false;
  note_emulated(pc, insn, g_last_detail);
  return true;
}

void dump_emulated() {
  unsigned count = g_emulated_count.load(std::memory_order_relaxed);
  if (count > kEmulatedRing) count = kEmulatedRing;
  if (!count) return;
  logf("ikernel: the %u instructions done in software (the oldest first):", count);
  const unsigned next = g_emulated_next.load(std::memory_order_relaxed);
  for (unsigned i = count; i-- > 0;) {
    const Emulated& e = g_emulated[(next - 1 - i) % kEmulatedRing];
    logf("  %#llx %08x -> %016llx", (unsigned long long)e.pc, e.insn, (unsigned long long)e.detail);
  }
}

}  // namespace idroid::isa_compat
