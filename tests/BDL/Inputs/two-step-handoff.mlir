// Licensed under the Apache License, Version 2.0. See LICENSE for details.
// Two-step handoff across three M tiles and two N stripes.
module {
  bdl.program {acc_groups = 1 : i64, acc_handoff = 2 : i64, b_first = true, banks = "colored", defer_drain = true, depth = 2 : i64, drain_at = 24 : i64, event_consumer = "rvv", gemm_schedule = "auto", groups = 1 : i64, handoff_steps = 2 : i64, init = true, inplace = false, input_events = "merged", input_stages = 3 : i64, inputs_first = true, interleave_cd = false, k = 256 : i64, last_use = true, m = 96 : i64, mode = "double-buffer", n = 128 : i64, nk = true, order = "nm", pipeline = "both", prefetch_at = 4 : i64, relu = false, resident = true, retire_at = 16 : i64, tk = 256 : i64, tm = 32 : i64, tn = 64 : i64, writeback_at = 24 : i64, writeback_wait_at = 4 : i64} {
    bdl.tile.begin <delta = 0>
    bdl.rvm.config
    bdl.event.bind <id = 0>
    bdl.dma.load <id = 0, desc = 1, addr = 268443648, panel = 0, role = "B", first = true>
    bdl.dma.load <id = 0, desc = 0, addr = 268435456, panel = 0, role = "A", first = false>
    bdl.dma.load <id = 0, desc = 2, addr = 268460032, panel = 0, role = "C", first = false>
    bdl.tile.end
    bdl.event.wait <id = 0, count = 3, first = true>
    bdl.event.clear <id = 0>
    bdl.event.ack <id = 0>
    bdl.event.unbind <id = 0>
    bdl.tile.begin <delta = -1>
    bdl.rvm.mma <reg = 8, lhs = 6, rhs = 2>
    bdl.rvm.mma <reg = 12, lhs = 7, rhs = 2>
    bdl.tile.end
    bdl.tile.begin <delta = -1>
    bdl.rvm.load <reg = 2, addr = 268443872, stride = 256, role = "B">
    bdl.rvm.mma <reg = 9, lhs = 6, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 7, rhs = 3>
    bdl.tile.end
    bdl.tile.begin <delta = -1>
    bdl.rvm.mma <reg = 8, lhs = 0, rhs = 2>
    bdl.rvm.mma <reg = 12, lhs = 1, rhs = 2>
    bdl.rvm.store <reg = 8, addr = 268632064, stride = 256, role = "D">
    bdl.rvm.store <reg = 12, addr = 268636160, stride = 256, role = "D">
    bdl.tile.end
    bdl.rvm.load <reg = 2, addr = 268443648, stride = 256, role = "B">
    bdl.tile.begin <delta = -1>
    bdl.rvm.load <reg = 3, addr = 268447968, stride = 256, role = "B">
    bdl.rvm.mma <reg = 10, lhs = 6, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 7, rhs = 4>
    bdl.tile.end
    bdl.tile.begin <delta = -1>
    bdl.rvm.mma <reg = 9, lhs = 0, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 1, rhs = 3>
    bdl.rvm.store <reg = 9, addr = 268632128, stride = 256, role = "D">
    bdl.rvm.store <reg = 13, addr = 268636224, stride = 256, role = "D">
    bdl.tile.end
    bdl.rvm.load <reg = 3, addr = 268447744, stride = 256, role = "B">
    bdl.rvm.load <reg = 8, addr = 268460032, stride = 256, role = "C">
    bdl.rvm.load <reg = 12, addr = 268464128, stride = 256, role = "C">
    bdl.tile.begin <delta = -1>
    bdl.rvm.load <reg = 4, addr = 268452064, stride = 256, role = "B">
    bdl.rvm.mma <reg = 11, lhs = 6, rhs = 5>
    bdl.rvm.mma <reg = 15, lhs = 7, rhs = 5>
    bdl.tile.end
    bdl.rvm.load <reg = 6, addr = 268435456, stride = 256, role = "A">
    bdl.rvm.load <reg = 7, addr = 268439552, stride = 256, role = "A">
    bdl.tile.begin <delta = -1>
    bdl.rvm.mma <reg = 10, lhs = 0, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 1, rhs = 4>
    bdl.rvm.store <reg = 10, addr = 268632192, stride = 256, role = "D">
    bdl.rvm.store <reg = 14, addr = 268636288, stride = 256, role = "D">
    bdl.tile.end
    bdl.rvm.load <reg = 4, addr = 268451840, stride = 256, role = "B">
    bdl.rvm.load <reg = 9, addr = 268460096, stride = 256, role = "C">
    bdl.rvm.load <reg = 13, addr = 268464192, stride = 256, role = "C">
    bdl.tile.begin <delta = -1>
    bdl.rvm.load <reg = 5, addr = 268456160, stride = 256, role = "B">
    bdl.tile.end
    bdl.tile.begin <delta = -1>
    bdl.rvm.mma <reg = 11, lhs = 0, rhs = 5>
    bdl.rvm.mma <reg = 15, lhs = 1, rhs = 5>
    bdl.rvm.store <reg = 11, addr = 268632256, stride = 256, role = "D">
    bdl.rvm.store <reg = 15, addr = 268636352, stride = 256, role = "D">
    bdl.tile.end
    bdl.rvm.load <reg = 5, addr = 268455936, stride = 256, role = "B">
    bdl.rvm.load <reg = 10, addr = 268460160, stride = 256, role = "C">
    bdl.rvm.load <reg = 14, addr = 268464256, stride = 256, role = "C">
    bdl.tile.begin <delta = -1>
    bdl.event.bind <id = 2>
    bdl.rvm.arrive <id = 2>
    bdl.tile.end
    bdl.rvm.load <reg = 11, addr = 268460224, stride = 256, role = "C">
    bdl.rvm.mma <reg = 8, lhs = 6, rhs = 2>
    bdl.rvm.load <reg = 15, addr = 268464320, stride = 256, role = "C">
    bdl.rvm.mma <reg = 12, lhs = 7, rhs = 2>
    bdl.rvm.load <reg = 2, addr = 268443680, stride = 256, role = "B">
    bdl.rvm.mma <reg = 9, lhs = 6, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 7, rhs = 3>
    bdl.tile.begin <delta = -2>
    bdl.event.wait <id = 3, count = 1, first = false>
    bdl.event.clear <id = 3>
    bdl.event.ack <id = 3>
    bdl.event.unbind <id = 3>
    bdl.tile.end
    bdl.tile.begin <delta = 1>
    bdl.event.bind <id = 0>
    bdl.dma.load <id = 0, desc = 1, addr = 268443648, panel = 0, role = "B", first = true>
    bdl.dma.load <id = 0, desc = 0, addr = 268435456, panel = 0, role = "A", first = false>
    bdl.dma.load <id = 0, desc = 2, addr = 268460032, panel = 0, role = "C", first = false>
    bdl.tile.end
    bdl.rvm.load <reg = 3, addr = 268447776, stride = 256, role = "B">
    bdl.rvm.mma <reg = 10, lhs = 6, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 7, rhs = 4>
    bdl.rvm.load <reg = 4, addr = 268451872, stride = 256, role = "B">
    bdl.rvm.mma <reg = 11, lhs = 6, rhs = 5>
    bdl.rvm.load <reg = 0, addr = 268435488, stride = 256, role = "A">
    bdl.rvm.mma <reg = 15, lhs = 7, rhs = 5>
    bdl.rvm.load <reg = 1, addr = 268439584, stride = 256, role = "A">
    bdl.rvm.load <reg = 5, addr = 268455968, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 0, rhs = 2>
    bdl.rvm.mma <reg = 9, lhs = 0, rhs = 3>
    bdl.rvm.mma <reg = 10, lhs = 0, rhs = 4>
    bdl.rvm.mma <reg = 11, lhs = 0, rhs = 5>
    bdl.rvm.load <reg = 6, addr = 268435520, stride = 256, role = "A">
    bdl.rvm.mma <reg = 12, lhs = 1, rhs = 2>
    bdl.rvm.load <reg = 2, addr = 268443712, stride = 256, role = "B">
    bdl.rvm.mma <reg = 13, lhs = 1, rhs = 3>
    bdl.rvm.load <reg = 3, addr = 268447808, stride = 256, role = "B">
    bdl.rvm.mma <reg = 14, lhs = 1, rhs = 4>
    bdl.rvm.load <reg = 4, addr = 268451904, stride = 256, role = "B">
    bdl.rvm.mma <reg = 15, lhs = 1, rhs = 5>
    bdl.rvm.load <reg = 7, addr = 268439616, stride = 256, role = "A">
    bdl.rvm.load <reg = 5, addr = 268456000, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 6, rhs = 2>
    bdl.rvm.mma <reg = 9, lhs = 6, rhs = 3>
    bdl.rvm.mma <reg = 10, lhs = 6, rhs = 4>
    bdl.rvm.mma <reg = 11, lhs = 6, rhs = 5>
    bdl.rvm.load <reg = 0, addr = 268435552, stride = 256, role = "A">
    bdl.rvm.mma <reg = 12, lhs = 7, rhs = 2>
    bdl.rvm.load <reg = 2, addr = 268443744, stride = 256, role = "B">
    bdl.rvm.mma <reg = 13, lhs = 7, rhs = 3>
    bdl.rvm.load <reg = 3, addr = 268447840, stride = 256, role = "B">
    bdl.rvm.mma <reg = 14, lhs = 7, rhs = 4>
    bdl.rvm.load <reg = 4, addr = 268451936, stride = 256, role = "B">
    bdl.rvm.mma <reg = 15, lhs = 7, rhs = 5>
    bdl.tile.begin <delta = -1>
    bdl.event.wait <id = 2, count = 1, first = false>
    bdl.event.clear <id = 2>
    bdl.event.ack <id = 2>
    bdl.event.unbind <id = 2>
    bdl.tile.end
    bdl.tile.begin <delta = -1>
    bdl.event.bind <id = 3>
    bdl.dma.store <id = 3, desc = 3, addr = 268632064, panel = 0, role = "D", first = false>
    bdl.tile.end
    bdl.rvm.load <reg = 1, addr = 268439648, stride = 256, role = "A">
    bdl.rvm.load <reg = 5, addr = 268456032, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 0, rhs = 2>
    bdl.rvm.mma <reg = 9, lhs = 0, rhs = 3>
    bdl.rvm.mma <reg = 10, lhs = 0, rhs = 4>
    bdl.rvm.mma <reg = 11, lhs = 0, rhs = 5>
    bdl.rvm.load <reg = 6, addr = 268435584, stride = 256, role = "A">
    bdl.rvm.mma <reg = 12, lhs = 1, rhs = 2>
    bdl.rvm.load <reg = 2, addr = 268443776, stride = 256, role = "B">
    bdl.rvm.mma <reg = 13, lhs = 1, rhs = 3>
    bdl.rvm.load <reg = 3, addr = 268447872, stride = 256, role = "B">
    bdl.rvm.mma <reg = 14, lhs = 1, rhs = 4>
    bdl.rvm.load <reg = 4, addr = 268451968, stride = 256, role = "B">
    bdl.rvm.mma <reg = 15, lhs = 1, rhs = 5>
    bdl.rvm.load <reg = 7, addr = 268439680, stride = 256, role = "A">
    bdl.rvm.load <reg = 5, addr = 268456064, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 6, rhs = 2>
    bdl.rvm.mma <reg = 9, lhs = 6, rhs = 3>
    bdl.rvm.mma <reg = 10, lhs = 6, rhs = 4>
    bdl.rvm.mma <reg = 11, lhs = 6, rhs = 5>
    bdl.rvm.load <reg = 0, addr = 268435616, stride = 256, role = "A">
    bdl.rvm.mma <reg = 12, lhs = 7, rhs = 2>
    bdl.rvm.load <reg = 2, addr = 268443808, stride = 256, role = "B">
    bdl.rvm.mma <reg = 13, lhs = 7, rhs = 3>
    bdl.rvm.load <reg = 3, addr = 268447904, stride = 256, role = "B">
    bdl.rvm.mma <reg = 14, lhs = 7, rhs = 4>
    bdl.rvm.load <reg = 4, addr = 268452000, stride = 256, role = "B">
    bdl.rvm.mma <reg = 15, lhs = 7, rhs = 5>
    bdl.rvm.load <reg = 1, addr = 268439712, stride = 256, role = "A">
    bdl.rvm.load <reg = 5, addr = 268456096, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 0, rhs = 2>
    bdl.rvm.mma <reg = 9, lhs = 0, rhs = 3>
    bdl.rvm.mma <reg = 10, lhs = 0, rhs = 4>
    bdl.rvm.mma <reg = 11, lhs = 0, rhs = 5>
    bdl.rvm.load <reg = 6, addr = 268435648, stride = 256, role = "A">
    bdl.rvm.mma <reg = 12, lhs = 1, rhs = 2>
    bdl.rvm.load <reg = 2, addr = 268443840, stride = 256, role = "B">
    bdl.rvm.mma <reg = 13, lhs = 1, rhs = 3>
    bdl.rvm.load <reg = 3, addr = 268447936, stride = 256, role = "B">
    bdl.rvm.mma <reg = 14, lhs = 1, rhs = 4>
    bdl.rvm.load <reg = 4, addr = 268452032, stride = 256, role = "B">
    bdl.rvm.mma <reg = 15, lhs = 1, rhs = 5>
    bdl.rvm.load <reg = 7, addr = 268439744, stride = 256, role = "A">
    bdl.rvm.load <reg = 5, addr = 268456128, stride = 256, role = "B">
    bdl.rvm.load <reg = 0, addr = 268435680, stride = 256, role = "A">
    bdl.rvm.load <reg = 1, addr = 268439776, stride = 256, role = "A">
    bdl.tile.begin <delta = 2>
    bdl.event.wait <id = 3, count = 1, first = false>
    bdl.event.clear <id = 3>
    bdl.event.ack <id = 3>
    bdl.event.unbind <id = 3>
    bdl.rvm.mma <reg = 8, lhs = 6, rhs = 2>
    bdl.rvm.mma <reg = 12, lhs = 7, rhs = 2>
    bdl.rvm.load <reg = 2, addr = 268443872, stride = 256, role = "B">
    bdl.rvm.mma <reg = 9, lhs = 6, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 7, rhs = 3>
    bdl.rvm.mma <reg = 8, lhs = 0, rhs = 2>
    bdl.rvm.mma <reg = 12, lhs = 1, rhs = 2>
    bdl.rvm.store <reg = 8, addr = 268632064, stride = 256, role = "D">
    bdl.rvm.store <reg = 12, addr = 268636160, stride = 256, role = "D">
    bdl.rvm.load <reg = 3, addr = 268447968, stride = 256, role = "B">
    bdl.rvm.mma <reg = 10, lhs = 6, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 7, rhs = 4>
    bdl.rvm.mma <reg = 9, lhs = 0, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 1, rhs = 3>
    bdl.rvm.store <reg = 9, addr = 268632128, stride = 256, role = "D">
    bdl.rvm.store <reg = 13, addr = 268636224, stride = 256, role = "D">
    bdl.rvm.load <reg = 4, addr = 268452064, stride = 256, role = "B">
    bdl.rvm.mma <reg = 11, lhs = 6, rhs = 5>
    bdl.rvm.mma <reg = 15, lhs = 7, rhs = 5>
    bdl.rvm.mma <reg = 10, lhs = 0, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 1, rhs = 4>
    bdl.rvm.store <reg = 10, addr = 268632192, stride = 256, role = "D">
    bdl.rvm.store <reg = 14, addr = 268636288, stride = 256, role = "D">
    bdl.rvm.load <reg = 5, addr = 268456160, stride = 256, role = "B">
    bdl.rvm.mma <reg = 11, lhs = 0, rhs = 5>
    bdl.rvm.mma <reg = 15, lhs = 1, rhs = 5>
    bdl.rvm.store <reg = 11, addr = 268632256, stride = 256, role = "D">
    bdl.rvm.store <reg = 15, addr = 268636352, stride = 256, role = "D">
    bdl.event.bind <id = 2>
    bdl.rvm.arrive <id = 2>
    bdl.event.wait <id = 2, count = 1, first = false>
    bdl.event.clear <id = 2>
    bdl.event.ack <id = 2>
    bdl.event.unbind <id = 2>
    bdl.event.bind <id = 3>
    bdl.dma.store <id = 3, desc = 3, addr = 268632064, panel = 0, role = "D", first = false>
    bdl.event.wait <id = 3, count = 1, first = false>
    bdl.event.clear <id = 3>
    bdl.event.ack <id = 3>
    bdl.event.unbind <id = 3>
    bdl.tile.end
  }
}
