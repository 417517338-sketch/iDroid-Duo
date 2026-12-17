// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

namespace idroid {

// Starts the thread that watches the guest: it says how the guest is doing, and it says
// it when the guest stops doing anything. Call once, after the kernel's own setup.
void watchdog_start();

}  // namespace idroid
