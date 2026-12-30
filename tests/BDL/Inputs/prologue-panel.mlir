// Licensed under the Apache License, Version 2.0. See LICENSE for details.
// Complete low-level two-panel pipeline across two output columns.
module {
  bdl.program {b_first = false, banks = "split", depth = 2 : i64, event_consumer = "rvv", gemm_schedule = "auto", groups = 1 : i64, init = true, inplace = false, inputs_first = true, k = 512 : i64, m = 32 : i64, mode = "double-buffer", n = 128 : i64, nk = true, order = "nm", panel_pipeline = "overlap", pipeline = "both", relu = false, resident = true, retire_at = 24 : i64, tk = 256 : i64, tm = 32 : i64, tn = 64 : i64} {
    bdl.tile.begin <delta = 0>
    bdl.rvm.config
    bdl.event.bind <id = 0>
    bdl.dma.load <id = 0, desc = 0, addr = 268517376, panel = 0, role = "A", first = false>
    bdl.dma.load <id = 0, desc = 1, addr = 268500992, panel = 0, role = "B", first = true>
    bdl.event.wait <id = 0, count = 2, first = true>
    bdl.event.clear <id = 0>
    bdl.event.ack <id = 0>
    bdl.event.unbind <id = 0>
    bdl.rvm.load <reg = 0, addr = 268517376, stride = 256, role = "A">
    bdl.rvm.load <reg = 1, addr = 268521472, stride = 256, role = "A">
    bdl.rvm.load <reg = 2, addr = 268500992, stride = 256, role = "B">
    bdl.rvm.mul <reg = 8, lhs = 0, rhs = 2>
    bdl.rvm.mul <reg = 12, lhs = 1, rhs = 2>
    bdl.rvm.load <reg = 3, addr = 268505088, stride = 256, role = "B">
    bdl.rvm.mul <reg = 9, lhs = 0, rhs = 3>
    bdl.rvm.mul <reg = 13, lhs = 1, rhs = 3>
    bdl.rvm.load <reg = 4, addr = 268509184, stride = 256, role = "B">
    bdl.rvm.mul <reg = 10, lhs = 0, rhs = 4>
    bdl.rvm.mul <reg = 14, lhs = 1, rhs = 4>
    bdl.rvm.load <reg = 5, addr = 268513280, stride = 256, role = "B">
    bdl.rvm.mul <reg = 11, lhs = 0, rhs = 5>
    bdl.rvm.mul <reg = 15, lhs = 1, rhs = 5>
    bdl.tile.end
    bdl.rvm.load <reg = 6, addr = 268517408, stride = 256, role = "A">
    bdl.rvm.load <reg = 7, addr = 268521504, stride = 256, role = "A">
    bdl.rvm.load <reg = 2, addr = 268501024, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 6, rhs = 2>
    bdl.rvm.mma <reg = 12, lhs = 7, rhs = 2>
    bdl.rvm.load <reg = 3, addr = 268505120, stride = 256, role = "B">
    bdl.rvm.mma <reg = 9, lhs = 6, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 7, rhs = 3>
    bdl.rvm.load <reg = 4, addr = 268509216, stride = 256, role = "B">
    bdl.rvm.mma <reg = 10, lhs = 6, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 7, rhs = 4>
    bdl.rvm.load <reg = 5, addr = 268513312, stride = 256, role = "B">
    bdl.rvm.mma <reg = 11, lhs = 6, rhs = 5>
    bdl.rvm.mma <reg = 15, lhs = 7, rhs = 5>
    bdl.rvm.load <reg = 0, addr = 268517440, stride = 256, role = "A">
    bdl.rvm.load <reg = 1, addr = 268521536, stride = 256, role = "A">
    bdl.rvm.load <reg = 2, addr = 268501056, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 0, rhs = 2>
    bdl.rvm.mma <reg = 12, lhs = 1, rhs = 2>
    bdl.rvm.load <reg = 3, addr = 268505152, stride = 256, role = "B">
    bdl.rvm.mma <reg = 9, lhs = 0, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 1, rhs = 3>
    bdl.rvm.load <reg = 4, addr = 268509248, stride = 256, role = "B">
    bdl.rvm.mma <reg = 10, lhs = 0, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 1, rhs = 4>
    bdl.rvm.load <reg = 5, addr = 268513344, stride = 256, role = "B">
    bdl.rvm.mma <reg = 11, lhs = 0, rhs = 5>
    bdl.rvm.mma <reg = 15, lhs = 1, rhs = 5>
    bdl.tile.begin <delta = -1>
    bdl.event.wait <id = 3, count = 1, first = false>
    bdl.event.clear <id = 3>
    bdl.event.ack <id = 3>
    bdl.event.unbind <id = 3>
    bdl.tile.end
    bdl.event.bind <id = 1>
    bdl.dma.load <id = 1, desc = 0, addr = 268492800, panel = 1, role = "A", first = false>
    bdl.dma.load <id = 1, desc = 1, addr = 268476416, panel = 1, role = "B", first = true>
    bdl.rvm.load <reg = 6, addr = 268517472, stride = 256, role = "A">
    bdl.rvm.load <reg = 7, addr = 268521568, stride = 256, role = "A">
    bdl.rvm.load <reg = 2, addr = 268501088, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 6, rhs = 2>
    bdl.rvm.mma <reg = 12, lhs = 7, rhs = 2>
    bdl.rvm.load <reg = 3, addr = 268505184, stride = 256, role = "B">
    bdl.rvm.mma <reg = 9, lhs = 6, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 7, rhs = 3>
    bdl.rvm.load <reg = 4, addr = 268509280, stride = 256, role = "B">
    bdl.rvm.mma <reg = 10, lhs = 6, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 7, rhs = 4>
    bdl.rvm.load <reg = 5, addr = 268513376, stride = 256, role = "B">
    bdl.rvm.mma <reg = 11, lhs = 6, rhs = 5>
    bdl.rvm.mma <reg = 15, lhs = 7, rhs = 5>
    bdl.tile.begin <delta = -1>
    bdl.rvv.add <addr = 268632064, lhs = 268566528, rhs = 268574720, count = 256>
    bdl.tile.end
    bdl.rvm.load <reg = 0, addr = 268517504, stride = 256, role = "A">
    bdl.rvm.load <reg = 1, addr = 268521600, stride = 256, role = "A">
    bdl.rvm.load <reg = 2, addr = 268501120, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 0, rhs = 2>
    bdl.rvm.mma <reg = 12, lhs = 1, rhs = 2>
    bdl.rvm.load <reg = 3, addr = 268505216, stride = 256, role = "B">
    bdl.rvm.mma <reg = 9, lhs = 0, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 1, rhs = 3>
    bdl.rvm.load <reg = 4, addr = 268509312, stride = 256, role = "B">
    bdl.rvm.mma <reg = 10, lhs = 0, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 1, rhs = 4>
    bdl.rvm.load <reg = 5, addr = 268513408, stride = 256, role = "B">
    bdl.rvm.mma <reg = 11, lhs = 0, rhs = 5>
    bdl.rvm.mma <reg = 15, lhs = 1, rhs = 5>
    bdl.tile.begin <delta = -1>
    bdl.rvv.add <addr = 268633088, lhs = 268567552, rhs = 268575744, count = 256>
    bdl.tile.end
    bdl.rvm.load <reg = 6, addr = 268517536, stride = 256, role = "A">
    bdl.rvm.load <reg = 7, addr = 268521632, stride = 256, role = "A">
    bdl.rvm.load <reg = 2, addr = 268501152, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 6, rhs = 2>
    bdl.rvm.mma <reg = 12, lhs = 7, rhs = 2>
    bdl.rvm.load <reg = 3, addr = 268505248, stride = 256, role = "B">
    bdl.rvm.mma <reg = 9, lhs = 6, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 7, rhs = 3>
    bdl.rvm.load <reg = 4, addr = 268509344, stride = 256, role = "B">
    bdl.rvm.mma <reg = 10, lhs = 6, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 7, rhs = 4>
    bdl.rvm.load <reg = 5, addr = 268513440, stride = 256, role = "B">
    bdl.rvm.mma <reg = 11, lhs = 6, rhs = 5>
    bdl.rvm.mma <reg = 15, lhs = 7, rhs = 5>
    bdl.tile.begin <delta = -1>
    bdl.rvv.add <addr = 268634112, lhs = 268568576, rhs = 268576768, count = 256>
    bdl.tile.end
    bdl.rvm.load <reg = 0, addr = 268517568, stride = 256, role = "A">
    bdl.rvm.load <reg = 1, addr = 268521664, stride = 256, role = "A">
    bdl.rvm.load <reg = 2, addr = 268501184, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 0, rhs = 2>
    bdl.rvm.mma <reg = 12, lhs = 1, rhs = 2>
    bdl.rvm.load <reg = 3, addr = 268505280, stride = 256, role = "B">
    bdl.rvm.mma <reg = 9, lhs = 0, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 1, rhs = 3>
    bdl.rvm.load <reg = 4, addr = 268509376, stride = 256, role = "B">
    bdl.rvm.mma <reg = 10, lhs = 0, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 1, rhs = 4>
    bdl.rvm.load <reg = 5, addr = 268513472, stride = 256, role = "B">
    bdl.rvm.mma <reg = 11, lhs = 0, rhs = 5>
    bdl.rvm.mma <reg = 15, lhs = 1, rhs = 5>
    bdl.tile.begin <delta = -1>
    bdl.rvv.add <addr = 268635136, lhs = 268569600, rhs = 268577792, count = 256>
    bdl.tile.end
    bdl.rvm.load <reg = 6, addr = 268517600, stride = 256, role = "A">
    bdl.rvm.load <reg = 7, addr = 268521696, stride = 256, role = "A">
    bdl.rvm.load <reg = 2, addr = 268501216, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 6, rhs = 2>
    bdl.rvm.mma <reg = 12, lhs = 7, rhs = 2>
    bdl.rvm.load <reg = 3, addr = 268505312, stride = 256, role = "B">
    bdl.rvm.mma <reg = 9, lhs = 6, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 7, rhs = 3>
    bdl.rvm.load <reg = 4, addr = 268509408, stride = 256, role = "B">
    bdl.rvm.mma <reg = 10, lhs = 6, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 7, rhs = 4>
    bdl.rvm.load <reg = 5, addr = 268513504, stride = 256, role = "B">
    bdl.rvm.mma <reg = 11, lhs = 6, rhs = 5>
    bdl.rvm.mma <reg = 15, lhs = 7, rhs = 5>
    bdl.tile.begin <delta = -1>
    bdl.rvv.add <addr = 268636160, lhs = 268570624, rhs = 268578816, count = 256>
    bdl.tile.end
    bdl.event.bind <id = 4>
    bdl.rvm.arrive <id = 4>
    bdl.event.wait <id = 1, count = 2, first = true>
    bdl.event.clear <id = 1>
    bdl.event.ack <id = 1>
    bdl.event.unbind <id = 1>
    bdl.rvm.load <reg = 0, addr = 268492800, stride = 256, role = "A">
    bdl.rvm.load <reg = 1, addr = 268496896, stride = 256, role = "A">
    bdl.rvm.load <reg = 2, addr = 268476416, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 0, rhs = 2>
    bdl.rvm.mma <reg = 12, lhs = 1, rhs = 2>
    bdl.rvm.load <reg = 3, addr = 268480512, stride = 256, role = "B">
    bdl.rvm.mma <reg = 9, lhs = 0, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 1, rhs = 3>
    bdl.rvm.load <reg = 4, addr = 268484608, stride = 256, role = "B">
    bdl.rvm.mma <reg = 10, lhs = 0, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 1, rhs = 4>
    bdl.rvm.load <reg = 5, addr = 268488704, stride = 256, role = "B">
    bdl.rvm.mma <reg = 11, lhs = 0, rhs = 5>
    bdl.rvm.mma <reg = 15, lhs = 1, rhs = 5>
    bdl.tile.begin <delta = -1>
    bdl.rvv.add <addr = 268637184, lhs = 268571648, rhs = 268579840, count = 256>
    bdl.tile.end
    bdl.rvm.load <reg = 6, addr = 268492832, stride = 256, role = "A">
    bdl.rvm.load <reg = 7, addr = 268496928, stride = 256, role = "A">
    bdl.rvm.load <reg = 2, addr = 268476448, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 6, rhs = 2>
    bdl.rvm.mma <reg = 12, lhs = 7, rhs = 2>
    bdl.rvm.load <reg = 3, addr = 268480544, stride = 256, role = "B">
    bdl.rvm.mma <reg = 9, lhs = 6, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 7, rhs = 3>
    bdl.rvm.load <reg = 4, addr = 268484640, stride = 256, role = "B">
    bdl.rvm.mma <reg = 10, lhs = 6, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 7, rhs = 4>
    bdl.rvm.load <reg = 5, addr = 268488736, stride = 256, role = "B">
    bdl.rvm.mma <reg = 11, lhs = 6, rhs = 5>
    bdl.rvm.mma <reg = 15, lhs = 7, rhs = 5>
    bdl.tile.begin <delta = -1>
    bdl.rvv.add <addr = 268638208, lhs = 268572672, rhs = 268580864, count = 256>
    bdl.tile.end
    bdl.event.wait <id = 4, count = 1, first = false>
    bdl.event.clear <id = 4>
    bdl.event.ack <id = 4>
    bdl.event.unbind <id = 4>
    bdl.tile.begin <delta = 1>
    bdl.event.bind <id = 0>
    bdl.dma.load <id = 0, desc = 0, addr = 268517376, panel = 0, role = "A", first = false>
    bdl.dma.load <id = 0, desc = 1, addr = 268500992, panel = 0, role = "B", first = true>
    bdl.tile.end
    bdl.rvm.load <reg = 0, addr = 268492864, stride = 256, role = "A">
    bdl.rvm.load <reg = 1, addr = 268496960, stride = 256, role = "A">
    bdl.rvm.load <reg = 2, addr = 268476480, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 0, rhs = 2>
    bdl.rvm.mma <reg = 12, lhs = 1, rhs = 2>
    bdl.rvm.load <reg = 3, addr = 268480576, stride = 256, role = "B">
    bdl.rvm.mma <reg = 9, lhs = 0, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 1, rhs = 3>
    bdl.rvm.load <reg = 4, addr = 268484672, stride = 256, role = "B">
    bdl.rvm.mma <reg = 10, lhs = 0, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 1, rhs = 4>
    bdl.rvm.load <reg = 5, addr = 268488768, stride = 256, role = "B">
    bdl.rvm.mma <reg = 11, lhs = 0, rhs = 5>
    bdl.rvm.mma <reg = 15, lhs = 1, rhs = 5>
    bdl.tile.begin <delta = -1>
    bdl.rvv.add <addr = 268639232, lhs = 268573696, rhs = 268581888, count = 256>
    bdl.event.bind <id = 7>
    bdl.rvv.arrive <id = 7>
    bdl.event.wait <id = 7, count = 1, first = false>
    bdl.event.clear <id = 7>
    bdl.event.ack <id = 7>
    bdl.event.unbind <id = 7>
    bdl.event.bind <id = 2>
    bdl.dma.store <id = 2, desc = 3, addr = 268632064, panel = 0, role = "D", first = false>
    bdl.tile.end
    bdl.rvm.load <reg = 6, addr = 268492896, stride = 256, role = "A">
    bdl.rvm.load <reg = 7, addr = 268496992, stride = 256, role = "A">
    bdl.rvm.load <reg = 2, addr = 268476512, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 6, rhs = 2>
    bdl.rvm.mma <reg = 12, lhs = 7, rhs = 2>
    bdl.rvm.load <reg = 3, addr = 268480608, stride = 256, role = "B">
    bdl.rvm.mma <reg = 9, lhs = 6, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 7, rhs = 3>
    bdl.rvm.load <reg = 4, addr = 268484704, stride = 256, role = "B">
    bdl.rvm.mma <reg = 10, lhs = 6, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 7, rhs = 4>
    bdl.rvm.load <reg = 5, addr = 268488800, stride = 256, role = "B">
    bdl.rvm.mma <reg = 11, lhs = 6, rhs = 5>
    bdl.rvm.mma <reg = 15, lhs = 7, rhs = 5>
    bdl.event.bind <id = 5>
    bdl.dma.load <id = 5, desc = 2, addr = 268574720, panel = 0, role = "C", first = false>
    bdl.rvm.load <reg = 0, addr = 268492928, stride = 256, role = "A">
    bdl.rvm.load <reg = 1, addr = 268497024, stride = 256, role = "A">
    bdl.rvm.load <reg = 2, addr = 268476544, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 0, rhs = 2>
    bdl.rvm.mma <reg = 12, lhs = 1, rhs = 2>
    bdl.rvm.load <reg = 3, addr = 268480640, stride = 256, role = "B">
    bdl.rvm.mma <reg = 9, lhs = 0, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 1, rhs = 3>
    bdl.rvm.load <reg = 4, addr = 268484736, stride = 256, role = "B">
    bdl.rvm.mma <reg = 10, lhs = 0, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 1, rhs = 4>
    bdl.rvm.load <reg = 5, addr = 268488832, stride = 256, role = "B">
    bdl.rvm.mma <reg = 11, lhs = 0, rhs = 5>
    bdl.rvm.mma <reg = 15, lhs = 1, rhs = 5>
    bdl.rvm.load <reg = 6, addr = 268492960, stride = 256, role = "A">
    bdl.rvm.load <reg = 7, addr = 268497056, stride = 256, role = "A">
    bdl.rvm.load <reg = 2, addr = 268476576, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 6, rhs = 2>
    bdl.rvm.mma <reg = 12, lhs = 7, rhs = 2>
    bdl.rvm.load <reg = 3, addr = 268480672, stride = 256, role = "B">
    bdl.rvm.mma <reg = 9, lhs = 6, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 7, rhs = 3>
    bdl.rvm.load <reg = 4, addr = 268484768, stride = 256, role = "B">
    bdl.rvm.mma <reg = 10, lhs = 6, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 7, rhs = 4>
    bdl.rvm.load <reg = 5, addr = 268488864, stride = 256, role = "B">
    bdl.rvm.mma <reg = 11, lhs = 6, rhs = 5>
    bdl.rvm.mma <reg = 15, lhs = 7, rhs = 5>
    bdl.rvm.load <reg = 0, addr = 268492992, stride = 256, role = "A">
    bdl.rvm.load <reg = 1, addr = 268497088, stride = 256, role = "A">
    bdl.rvm.load <reg = 2, addr = 268476608, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 0, rhs = 2>
    bdl.rvm.mma <reg = 12, lhs = 1, rhs = 2>
    bdl.rvm.load <reg = 3, addr = 268480704, stride = 256, role = "B">
    bdl.rvm.mma <reg = 9, lhs = 0, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 1, rhs = 3>
    bdl.rvm.load <reg = 4, addr = 268484800, stride = 256, role = "B">
    bdl.rvm.mma <reg = 10, lhs = 0, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 1, rhs = 4>
    bdl.rvm.load <reg = 5, addr = 268488896, stride = 256, role = "B">
    bdl.rvm.mma <reg = 11, lhs = 0, rhs = 5>
    bdl.rvm.mma <reg = 15, lhs = 1, rhs = 5>
    bdl.tile.begin <delta = 1>
    bdl.event.wait <id = 0, count = 2, first = true>
    bdl.event.clear <id = 0>
    bdl.event.ack <id = 0>
    bdl.event.unbind <id = 0>
    bdl.tile.end
    bdl.rvm.load <reg = 6, addr = 268493024, stride = 256, role = "A">
    bdl.rvm.load <reg = 7, addr = 268497120, stride = 256, role = "A">
    bdl.rvm.load <reg = 2, addr = 268476640, stride = 256, role = "B">
    bdl.rvm.mma <reg = 8, lhs = 6, rhs = 2>
    bdl.rvm.mma <reg = 12, lhs = 7, rhs = 2>
    bdl.rvm.load <reg = 3, addr = 268480736, stride = 256, role = "B">
    bdl.rvm.mma <reg = 9, lhs = 6, rhs = 3>
    bdl.rvm.mma <reg = 13, lhs = 7, rhs = 3>
    bdl.rvm.load <reg = 4, addr = 268484832, stride = 256, role = "B">
    bdl.rvm.mma <reg = 10, lhs = 6, rhs = 4>
    bdl.rvm.mma <reg = 14, lhs = 7, rhs = 4>
    bdl.rvm.load <reg = 5, addr = 268488928, stride = 256, role = "B">
    bdl.rvm.mma <reg = 11, lhs = 6, rhs = 5>
    bdl.rvm.mma <reg = 15, lhs = 7, rhs = 5>
    bdl.rvm.store <reg = 8, addr = 268566528, stride = 256, role = "D">
    bdl.tile.begin <delta = 1>
    bdl.rvm.load <reg = 0, addr = 268517376, stride = 256, role = "A">
    bdl.tile.end
    bdl.rvm.store <reg = 12, addr = 268570624, stride = 256, role = "D">
    bdl.tile.begin <delta = 1>
    bdl.rvm.load <reg = 1, addr = 268521472, stride = 256, role = "A">
    bdl.tile.end
    bdl.tile.begin <delta = 1>
    bdl.rvm.load <reg = 2, addr = 268500992, stride = 256, role = "B">
    bdl.tile.end
    bdl.rvm.store <reg = 9, addr = 268566592, stride = 256, role = "D">
    bdl.rvm.store <reg = 13, addr = 268570688, stride = 256, role = "D">
    bdl.tile.begin <delta = 1>
    bdl.rvm.mul <reg = 8, lhs = 0, rhs = 2>
    bdl.rvm.mul <reg = 12, lhs = 1, rhs = 2>
    bdl.tile.end
    bdl.tile.begin <delta = 1>
    bdl.rvm.load <reg = 3, addr = 268505088, stride = 256, role = "B">
    bdl.tile.end
    bdl.rvm.store <reg = 10, addr = 268566656, stride = 256, role = "D">
    bdl.rvm.store <reg = 14, addr = 268570752, stride = 256, role = "D">
    bdl.tile.begin <delta = 1>
    bdl.rvm.mul <reg = 9, lhs = 0, rhs = 3>
    bdl.rvm.mul <reg = 13, lhs = 1, rhs = 3>
    bdl.tile.end
    bdl.tile.begin <delta = 1>
    bdl.rvm.load <reg = 4, addr = 268509184, stride = 256, role = "B">
    bdl.tile.end
    bdl.rvm.store <reg = 11, addr = 268566720, stride = 256, role = "D">
    bdl.rvm.store <reg = 15, addr = 268570816, stride = 256, role = "D">
    bdl.tile.begin <delta = 1>
    bdl.rvm.mul <reg = 10, lhs = 0, rhs = 4>
    bdl.rvm.mul <reg = 14, lhs = 1, rhs = 4>
    bdl.tile.end
    bdl.tile.begin <delta = 1>
    bdl.rvm.load <reg = 5, addr = 268513280, stride = 256, role = "B">
    bdl.tile.end
    bdl.tile.begin <delta = 1>
    bdl.rvm.mul <reg = 11, lhs = 0, rhs = 5>
    bdl.rvm.mul <reg = 15, lhs = 1, rhs = 5>
    bdl.tile.end
    bdl.event.bind <id = 3>
    bdl.rvm.arrive <id = 3>
    bdl.tile.begin <delta = -1>
    bdl.event.wait <id = 2, count = 1, first = false>
    bdl.event.clear <id = 2>
    bdl.event.ack <id = 2>
    bdl.event.unbind <id = 2>
    bdl.tile.end
    bdl.event.wait <id = 5, count = 1, first = false>
    bdl.event.clear <id = 5>
    bdl.event.ack <id = 5>
    bdl.event.unbind <id = 5>
    bdl.tile.begin <delta = 2>
    bdl.event.wait <id = 3, count = 1, first = false>
    bdl.event.clear <id = 3>
    bdl.event.ack <id = 3>
    bdl.event.unbind <id = 3>
    bdl.rvv.add <addr = 268632064, lhs = 268566528, rhs = 268574720, count = 256>
    bdl.rvv.add <addr = 268633088, lhs = 268567552, rhs = 268575744, count = 256>
    bdl.rvv.add <addr = 268634112, lhs = 268568576, rhs = 268576768, count = 256>
    bdl.rvv.add <addr = 268635136, lhs = 268569600, rhs = 268577792, count = 256>
    bdl.rvv.add <addr = 268636160, lhs = 268570624, rhs = 268578816, count = 256>
    bdl.rvv.add <addr = 268637184, lhs = 268571648, rhs = 268579840, count = 256>
    bdl.rvv.add <addr = 268638208, lhs = 268572672, rhs = 268580864, count = 256>
    bdl.rvv.add <addr = 268639232, lhs = 268573696, rhs = 268581888, count = 256>
    bdl.event.bind <id = 7>
    bdl.rvv.arrive <id = 7>
    bdl.event.wait <id = 7, count = 1, first = false>
    bdl.event.clear <id = 7>
    bdl.event.ack <id = 7>
    bdl.event.unbind <id = 7>
    bdl.event.bind <id = 2>
    bdl.dma.store <id = 2, desc = 3, addr = 268632064, panel = 0, role = "D", first = false>
    bdl.event.wait <id = 2, count = 1, first = false>
    bdl.event.clear <id = 2>
    bdl.event.ack <id = 2>
    bdl.event.unbind <id = 2>
    bdl.tile.end
  }
}
