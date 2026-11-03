# BOSCAME measured hot accumulator placement

The V2 target policy `nr-e6-hot-p-v1` can place a narrowly matched private
i32 accumulator tile P in SPM. It is separate from private DDR legality and
from the full-K ACC register schedule. A private DDR operand still needs a
bounded, aligned, invocation-local frame and legal CPU/device visibility;
putting an allocation in DDR does not make that allocation an external entry
argument. SPM placement changes the storage and transfer recipe only after
the compiler proves its ownership and measures that recipe's benefit.

The first policy uses complete adapter measurements for four exact source
classes. It is not a bandwidth model or a general claim that SPM beats DDR
or ACC. Unsupported or unmeasured cases keep the legal DDR route. See
[BOSCAMEKernelContractPipeline.md](BOSCAMEKernelContractPipeline.md) for the
contract, planner and emitter boundaries.

## Source and ownership proof

`BOSCAMEMeasuredAccumulator.h` reconstructs the source after ordinary IR
forwarding and pointwise flattening, before placement. It does not accept a
serialized profile, cost, buffer role or schedule attribute as a proof.

- One externally entered, single-block function has four distinct unranked
  arguments A/B/C/snapshot, element types i8/i8/i32/i32, no results and the
  explicit aligned64, disjoint-arguments ABI. There are no calls or
  module-local function users.
- One private aligned64 allocation P has contiguous layout
  `memref<32x64xi32>`, zero offset and 8192 bytes. Its aliases do not escape.
  An exact, complete i32 zero fill precedes a serial K loop.
- The loop is i32 `0..6` or `0..24`, step 1, with no iter arguments or results.
  Its induction variable is multiplied by 128 and index-cast. That same
  dynamic offset forms direct A `32x128` views with strides `[K,1]` and B
  `128x64` views with strides `[1,K]`. K is exactly 768 or 3072.
- The sole loop computation is the actual signed-i8 matmul payload with i32
  modular accumulation. An explicit scalar order request does not qualify.
- Two complete terminal copies observe P, first C with row pitch K, then
  a contiguous snapshot. The complete function closure excludes extra
  computations, memory activity, loops, branches, candidates or observers.

Overwrite is zero fill, K loop, two output copies, P deallocation and return.
Normal-post-add additionally allocates a distinct ordinary DDR old-C tile
after K, copies the same C endpoint into it, and performs one exact flattened
modular i32 add into P before both output copies. Three distinct full collapse
aliases and the precise allocation/copy/add/deallocation order are required.
The old-C read is not moved to function entry.

A full-K ACC schedule has priority when its independent lifetime and boundary
proof succeeds. The measured hot-P class deliberately has two terminal
observers and materializes P. It does not replace or weaken ACC ownership.
Multiple candidates and extra executable context do not reuse a single-tile
measurement.

## Measured execution recipe

A matching source is necessary but not sufficient. The positive profile also
requires the actual planned recipe to match the calibration:

| Part | Required recipe |
| --- | --- |
| Matmul | AME tile M32/N64/K64; N subtiles 1, K subtiles 2; direct external A/B; P in SPM bank 0, offset 0 |
| Overwrite initialization | Deferred complete zero fill; first K iteration uses zero ACC, later iterations load P |
| Normal initialization | Real RVV zero fill, 64-byte vectors, 32 rows of 256 bytes; no deferred ACC initialization |
| Normal old-C snapshot | Ordinary private DDR tile and the measured CPU copy recipe |
| Normal post-add | Mixed SPM/DDR RVV add, 16 i32 lanes and 2048 elements |
| Terminal C and snapshot | Two ordered synchronous rowwise DMA transfers, 32 rows of 256 bytes, channel 0; each wait completes its transfer |

Alternate legal scalar computation, AME geometry, fill widths, matrix DMA,
segmented transfers or other boundary recipes do not inherit this timing.
The verifier reconstructs the source and compares canonical policy metadata
and the selected execution recipe; arbitrary serialized costs cannot grant
a placement. A recipe or runtime change requires new evidence and a profile
version update.

## Placement and explicit constraints

The only calibrated optional window is bank 0, byte offset 0, length 8192.
Every explicit target constraint is reserved before optional selection,
including roots that appear later in the source. A retained per-root
`plan.fixed_input = {bank, offset, capacity}` is the target adapter's input
constraint; its corresponding `plan.buffer` must be the exact canonical
fixed-input SPM placement. Bounds, storage capacity, overlap and final budget
are checked independently.

The first measured context permits no additional fixed root in either bank.
This also prevents a normal old-C tile from being moved to bank 1 while
retaining a timing measured with DDR old-C. No bank-1 fallback, offset bump,
eviction or additional fixed work is calibrated. An unavailable supported
window can safely decline placement without a performance extrapolation.

`plan.automatic_spm` is an explicit module bool debugging contract. Missing
means true; false retains DDR with the canonical debug-disabled reason.
It does not override fixed target constraints or legalize a different route.
Other canonical hot fallbacks identify no supported window, no measured
profile, or benefit within the observed margin. Ordinary nonfixed,
nonvirtual V2 workspaces retain canonical DDR placement until a separately
proved recipe selects them.

## Timing constants and evidence

The six completed FPGA tasks below cover overwrite/normal, K-loop trips 6/24
and both normal/stress data regimes. The timed window is `rdcycle` around the
complete typed adapter and final fence. Frame allocation, initialization,
copies, epilogue and cache-policy transitions inside the adapter are included.
Input initialization, cache prewarming and numerical oracle work are outside
the timed window. The ACC comparison includes its second output copy so its
observable two-output contract matches DDR and SPM.

The SPM calibration uses an explicit fixed physical P input adapter. It
measures the recipe the automatic compiler policy must reproduce; it does
not itself exercise automatic profitability selection. Compiler metadata
records these complete costs without adding fabricated per-byte or per-stage
coefficients.

All table values are twice cycles, preserving half-integral two-sample
medians as integers:

| Mode | Trips | K | DDR cycles x2 | SPM cycles x2 | Margin cycles x2 | Saving cycles x2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| overwrite | 6 | 768 | 1275161 | 177632 | 980 | 1097529 |
| overwrite | 24 | 3072 | 1628473 | 556539 | 1712 | 1071934 |
| normal-post-add | 6 | 768 | 2453211 | 677892 | 814 | 1775319 |
| normal-post-add | 24 | 3072 | 2807472 | 1047294 | 1314 | 1760178 |

For each stress, the order is DDR,SPM,DDR,SPM,DDR,ACC,DDR,ACC.
The DDR median used for SPM is the first pair of DDR control calls. The
compiler takes the lower paired DDR median across both stresses and the
higher SPM median across both stresses. Its margin is the largest observed
DDR or SPM range across both stresses, including all four DDR control calls.
The table stores twice each quantity. Selection requires checked subtraction
and `DDR - SPM > margin`, strictly. All four entries exceed this margin.
The small sample count and observed spread are not a statistical confidence
bound and do not establish profitability outside the exact profile.

| Mode/trips | Evidence task IDs |
| --- | --- |
| overwrite/6 | `573a4d65db6847b690ee5c29f37b4f0b` |
| overwrite/24 | `3217f5dc739740a58ef3e3a13ef40240` (stress 0), `a82c64e45ec0473c8368bd10e62b2674` (stress 1) |
| normal-post-add/6 | `1cf30d811eaa4bcb9f947041d3d18f0b` |
| normal-post-add/24 | `6a7ff0d0ec1d40cd9d42c3e6c2a43df4` (stress 0), `6c0b5c40159246488f0afd8c50bca1b2` (stress 1) |

K6 uses a complete 16-call image. K24 uses two complete eight-call split
images. Their three route sources, emitted IR and objects are byte-identical
to the corresponding full-16 build, and each split declares exactly its
selected stress and complete output ledger. A timed-out K24 full-16 task is
excluded; its partial calls contribute neither correctness nor performance.

Independent host validation checks every C and snapshot i32 word from all
64 calls: 262144 values, zero mismatches. It verifies task/image identities,
download length/SHA256, complete call schedules, independently generated
golden bytes and all generated route/object hashes. Runtime C/header and the
compiled runtime object match across all six tasks. Firmware additionally
checks input/padding, guards and frame lifetime. These are bit-identical
integer results. The K-product accumulation order is preserved. The proved
modulo-i32 transformation may move the old-C post-add into the ACC initial
value, after validating aliasing and lifetime; no numerical relaxation is
authorized. Materialized normal P instead keeps its measured real zero fill
and post-K old-C snapshot/add recipe.

The companion durable repository evidence is
`plan/validation-evidence/vit-hot-p-calibration-20261028.json` in the Triton
integration workspace. It records exact task/image/source/route/runtime
hashes, timestamps, sample medians/spreads, readmem results and the conservative
table. It preserves the reported node label and omits machine-specific paths,
hostnames, process/session identifiers and credentials. Later wrapper changes
are explicit; captured compiler inputs and harness bytes remain verified.

## Acceptance status

As of 2026-10-28, the fixed-SPM calibration and complete downloaded output
validation are complete. The independent immutable aggregate hash is
`50b754c61a87a1b232d9974c4b3a33c4c4fbed78ba3a4a1f6bbdad0cd5dc61e3`.
The subsequent automatic-policy acceptance also completed six unique FPGA
tasks and 64 calls. All 262144 downloaded i32 values matched independent
reference bytes; input, guard and frame errors were zero, and 32 frame
acquisitions matched 32 releases. SPM beat its alternating paired DDR controls
by 2.68068–7.21063x under these exact profiles; every paired difference exceeded
its observed spread. All actual samples and per-stress medians/spreads are
retained in the automatic evidence. The new observations do not replace or
bound the frozen profitability constants.

The physical SPM and ACC routes use final compiler SHA256

`168b0e266993324e536d72f80cd57e71a5ad067b509facb2d9720e2a0f4478fd`.

The physical DDR controls use the earlier frozen compiler

`251713cfb76200d51368f370200d4a199b8ab099d16b0ba1a0741b1ee7832e3f`.

For the same four exact DDR sources, the final compiler with supported
`buffer-placement=false` reproduced 28 source/emitted/backend/object artifact
pairs byte for byte. This offline bridge is not a newly linked or executed
final-compiler DDR image. Separately, all six automatic and fixed-SPM complete
ELF/bin pairs and 168 execution artifacts were byte-identical. Source closure,
recipe selection and rejection behavior are additionally covered by compiler
and simulator tests, rather than inferred from executable identity alone.

The automatic durable evidence is
`plan/validation-evidence/vit-hot-p-automatic-20261028.json`, SHA256
`5bc7f16c9f4dffb163fada4a2e537fc301b492a25ea681e0a415cfbbd323a5d0`.
It contains all task IDs, input/source/runtime/object/image identities,
readmem counts and raw cycle samples, together with the independent DDR bridge.
The first failed connection attempt was confirmed absent by original task ID;
it contributes zero calls or timings.

Final compiler regressions passed (575 compiler tests and 239 example tests,
with two unsupported in each group). The hot-P suite passed 25 fixtures and
50 dirty repeated executions, including 21 legal DDR fallbacks; 138 distinct
forged plans were rejected at both verifier and emitter gates (276 checks).
A fresh default-V2 suite built all 40 objects; the affected ten full-grid
simulations passed all 3624 programs and 6355824 i32 outputs exactly, with
stable reconstructible before/after source and frontend identities. Their
final production and diagnostic FPGA acceptance also passed: 28 unique tasks
(10 production and 18 diagnostic), 40 complete kernel calls, and 8474432 i32
firmware comparisons with zero output, input or guard errors. Independent
collection verified all ten cases have complete unique rounds 0/1/2. These
firmware comparisons are separate from the automatic-profile host readmem
checks. Full evidence is recorded in the integration workspace at
`plan/validation-evidence/vit-accumulator-repair-final-20261028.json`. Its
per-round cycle statistics describe different input/order regimes and do not
replace alternating microbenchmark performance evidence.

ACC priority is the retained legal-schedule policy, not a claim that ACC is
always fastest. The overwrite measurements here have lower SPM than ACC
medians; that observation compares same-stress route medians, rather than a
dedicated alternating SPM/ACC experiment. The ACC adapter includes its second
output copy. Actual alias and
SPM-capacity fallback graphs are simulator execution evidence, not physical
executions of those exact graphs. No full application speedup, physical bus
traffic, measured clock frequency or general cross-profile guarantee follows
from these numbers.
