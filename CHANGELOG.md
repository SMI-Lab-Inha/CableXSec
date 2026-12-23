<!-- SPDX-License-Identifier: Apache-2.0 -->

# Changelog

All notable changes to CableXSec are recorded in this file. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.3] - 2026-12-23

The Python interfaces are versioned but may change before `1.0.0`. The evidence for
every item below is in
[VALIDATION.md](https://github.com/SMI-Lab-Inha/CableXSec/blob/main/VALIDATION.md); its
generated table is reproduced by `python validation/scripts/run_validation.py`. This release
adds verification infrastructure: metamorphic relations, convergence records, a mutation pilot
and a comparison of the two armour friction models near the `auto` switch. Results change in
two places, each listed below: a layer with `xi = 0` (before, some paths stopped with an
error) and the opt-in critical-distance rule of conductor fatigue (lives equal or longer). One
validation row is added (Z-EI-T); every other row is unchanged.

### Added

- Metamorphic relations (`tests/test_metamorphic.py`, listed in `doc/verification.md`):
  rotation of the curvature path by whole wire pitches, true against effective tension of a
  capacity grid, refinement of a capacity grid, curvature scaling without friction, layers at
  the stress-free temperature, a sea state split into weighted copies, selected wires against
  the full evaluation and samples inserted on a planar constant-tension path. The inputs are
  drawn by Hypothesis (a new `dev` dependency) with a derandomised profile;
  `HYPOTHESIS_PROFILE=explore` draws 500 random examples per relation. Every relation also
  passed that profile.
- Convergence records (`tests/test_convergence_records.py`): sample spacing of a biaxial or
  varying-tension record, fibres around each wire and distributed helix nodes.
- `friction_model="auto"` within a factor of ten of its planarity switch evaluates every
  layer with the model it did not choose, where that model applies, and reports the
  disagreement: `FatigueResult.friction_model_comparison` gives per layer the other model,
  the largest damage with each and their ratio (`FrictionModelComparison`), the
  `FrictionModelProximityWarning` and the provenance quote the ratios, and the batch manifest
  records them per run (`friction_model_comparison`). The damage fields stay those of the
  chosen model; a layer that kept the direction-tied model because the distributed model does
  not cover it has no comparison, and if the other model fails (a distributed increment that
  does not converge) the chosen result is returned and the warning and the provenance name
  the failure. Near the switch this costs a second friction solution of the compared layers.
- Validation row Z-EI-T. Z-EI converts the measured stick secant to the true central
  curvature (×1.425, reading R2) but compares the slip slope on the plotted curvature.
  Z-EI-T converts both with the same factor. It was registered in a commit of its own
  before it was computed, but with its outcome known, so it is not independent.
  - Result: it passes. The slip slope is 12.32–13.82 kN·m² against EI_min 10.09 kN·m²; the
    stick secant is 141–240 kN·m² against EI_max 311.1 kN·m².
  - Elastic sections of EI_min and EI_max simulated in the rig read EI/1.425 at every
    amplitude.
  - The model's plotted-to-true ratio where the span slips is 1.329–1.363. With it, the slip
    slope would be 11.79–12.90 kN·m² (reported, not gated).
  - Z-EI keeps its registered definition and result (FAIL). `doc/benchmarks.md` no longer
    gives Z-EI as passing in its summary table and results table; those predated the bonded
    outer face.
- Mutation pilot (`validation/scripts/mutation_pilot.py`): plants one physics error at a time
  in a copy of the package (friction sign, pressure thrust dropped or doubled, tension
  convention, mean instead of largest fibre damage, termination stress factor dropped,
  capacity-grid clamp removed, thermal expansion dropped, curvature components swapped) and
  runs the test suite, and for a survivor the validation report, against it. The results are
  in `doc/verification.md`. The first run found the grid clamp unchecked: no test failed when
  a tension beyond the capacity grid was extrapolated instead of clamped. A new relation
  (`test_a_clamped_tension_beyond_the_grid_is_the_grid_edge`) now checks it.

### Changed

- CI reruns the jobs of a failed `python` run that GitHub never started because no hosted
  runner was acquired (the macOS pool runs short; such a job is cancelled after about 15
  minutes and ran none of the code), up to the fourth attempt. A job that ran and failed is
  never rerun (`.github/workflows/rerun-unacquired.yml`,
  `.github/scripts/rerun_unacquired.sh`). The workflow runs from the default branch, so it
  takes effect with the next release.

### Fixed

- A layer with a shear coefficient `xi = 0` (no stick stiffness, `k_f = xi E cos^2(a) = 0`)
  carries no friction stress and never slips on every friction path. Before, the compiled
  plain and progressive paths divided by `k_f` and stopped with a bare `ZeroDivisionError`,
  while the reference paths and the distributed model already returned zero. Straight
  bonded faces use `xi = 0` on purpose. `compute_mkappa_loop` and `energy_closure` now also
  accept such a layer (no moment, no dissipation, its wires stuck) instead of refusing it or
  dividing by zero.
- `HelicalLayerSpec` refuses a shear coefficient that is negative, non-finite or not a
  number, with a `CableInputError`.
- Conductor fatigue, opt-in critical-distance trellis rule (`critical_distance=`): the bulk
  stress at depth L/2 below a crossing is now that of the crossing's own face. The wire's own
  bending is linear across the wire, so it is scaled by (1 − L/d) on the outward face and
  changes sign on the inward face; before, both faces took the outer-fibre stress at the
  surface. Lives become equal or longer (×1.00–1.14 on the Nasution tension–bending cases);
  every CF3 gate outcome is unchanged and tension–tension is unchanged. `doc/benchmarks.md`
  ("Conductor fatigue version 3") gives the new table, and
  `validation/scripts/check_conductor_cf3.py` prints it. The default conductor assessment
  is not affected.

### Documentation

- `doc/verification.md`: the relations with their tests and tolerances, the substep
  discretisation of the distributed model, and the sampling convergence. On the bundled
  cables, a record with 35 and 50 samples per cycle gave a governing damage 0.4 % to 7.2 %
  below that of the record refined 64 times; refined 8 times, it was within 1 %. The local
  analysis guide (Section 4.3) states the sample-spacing dependence.
- Nasution sources: the measured copper wire-on-wire friction of 0.2 is now credited to
  Nasution et al. (2014a, Int. J. Fatigue 59), not to the Marine Structures paper (2014b) that
  restates it, in the materials library, the `compute_conductor_fatigue` docstring and the
  local analysis guide. `doc/benchmarks.md` lists the three Nasution sources and the
  corrigendum to 2014a (Int. J. Fatigue 68, 302–303), none of whose corrected items is used.
  The Chae coiling cable no longer points to the removed row CH-GJ. No value changes.

### Known limitations

- The measured comparisons that failed in 0.3.2 (BM1-loop, BM1-ID, Z-EI, HU-3PB, WITZ-ID,
  SV11-PLANE, SV11-GJ) still fail; their targets and tolerances are not relaxed. The
  validation table has 74 rows: 51 pass, 7 fail, 13 are stated without a target, 1 is
  partial (BM5), 1 not comparable and 1 not validated.
- Z-EI stays as registered (FAIL). Z-EI-T, which converts both slopes to the true curvature,
  passes, but it was registered with its outcome known and is not independent evidence.
- `friction_model="auto"` still switches model at a curvature-path out-of-plane ratio of
  1e-3, with damage steps of up to 41 % across the switch on the bundled cables. Near the
  switch the result now reports the other model's damage; choose the model explicitly in a
  controlled study.
- The opt-in conductor critical-distance rule still fails its CF3 gates: the 95 mm²
  tension–bending lives are four to ten times the tests.

## [0.3.2] - 2026-12-22

The Python interfaces are versioned but may change before `1.0.0`. The evidence for
every item below is in
[VALIDATION.md](https://github.com/SMI-Lab-Inha/CableXSec/blob/main/VALIDATION.md); its
generated table is reproduced by `python validation/scripts/run_validation.py`. This is a
correctness release from an external review. Results change in four places, each listed
below: the capacity envelope at a grid tension next to one without first slip, a true-tension
capacity grid with a sealed annulus, the sea-state batch damage of a cable with a
`termination_scf`, and SWT with a compressive curve mean. Every validation row is unchanged.

### Added

- `doc/model_selection.md`: for each armour friction model, contact model, batch start-up
  policy, batch damage basis and the thermal ladder, the required inputs, scope, assumptions,
  measured cost, evidence, known failure modes and intended use, with the advice to choose every
  model explicitly in a controlled study.
- `SeaStateBatchOptions.damage_basis` (`"bulk_with_termination"`, default, or `"bulk"`)
  selects the fixed-fibre damage field of the long-term sum, the life, the per-run maxima and
  critical layers; the manifest records it per section and per run.
- `SeaStateBatchOptions.lead_in` (`"trim"`, default and the behaviour of earlier releases, or
  `"carry"`): with `"carry"` the armour friction state runs from the start of each record and
  cycles are counted from `start_time_s` on (`compute_fatigue(count_from_sample=...)`).
- `SeaStateBatchOptions.keep_histories` (default `True`): with `False` the section histories are
  neither kept in the result nor written, so the memory of a batch does not grow with the record
  length times the number of runs. The results and digests do not depend on it.
- The batch manifest keeps every warning of the assessment (`"warnings"`: run, category,
  message, once per run and message), so an exported batch carries what the console showed.
- `FatigueResult.friction_model_per_layer` and `curvature_path_out_of_plane_ratio`: the armour
  friction model each layer was assessed with (the choice of `"auto"` included) and the planarity
  it was chosen on; the batch manifest records both per section and run.
- `FrictionModelProximityWarning`: `friction_model="auto"` warns, and the provenance records it,
  when the curvature path's out-of-plane ratio lies within a factor of ten of the planarity switch
  (`1e-4` to `1e-2`, `PLANAR_SWITCH_PROXIMITY`). The two models differ even on a planar path, so
  the damage steps at the switch.

### Changed

- `validation/scripts/run_validation.py` exits with 0 when every gated row passes, 3 when the
  report is current and registered FAIL rows remain, 4 when a row awaits review and 1 for a
  stale report, a crash or a bad argument. The CI step accepts 0 and 3 only; it passed on any
  status unless the stale-report message appeared, so a crash of the script could pass.
- The sea-state batch counts the termination SCF of the layers (`termination_scf`) by default.
  It summed the bulk field without it, so a `termination_scf` changed nothing in the batch
  result, while the per-run summary could name a critical layer from another field. Cables
  without a termination SCF give the same results and digests as before.
- The batch identity (`inputs_sha256` and the per-section assessment digest) covers every input
  of the result: each run's line and retained window, the definitions of user-registered S-N
  curves (a name may be registered with other parameters) and the thermal settings of a
  `ThermalHistory` (thermal expansion, temperature-dependent modulus, modulus transfer, polymer
  relaxation). Each enters only when it differs from the default, so the digests of earlier
  default assessments stay.
- A batch output folder is written under a temporary name and renamed when complete; section
  and run names that give the same output file (`a` + `b_c` and `a_b` + `c`) are refused before
  any run is read.

### Fixed

- Capacity envelope: a tabulated grid tension now recovers its own values exactly. A
  compression grid point next to a tension point without first slip (infinite) lost its
  lateral-buckling slip curvature, so the utilisation there depended on the grid: on the 33 kV
  three-core cable at -200 kN and 3.7e-4 1/m it read 0.43 (component limits) with the grid
  -600, -200, 0 kN and 2.01 (lateral buckling) with -100 kN added. Inside an interval with one
  infinite end, the first-slip curvature and an imported curvature capacity now hold the finite
  end (the lower limit) instead of becoming infinite; the level curves keep their previous
  interpolation.
- Capacity envelope: a grid of true or material (wall) tension is resolved to effective
  tension once, `T_e = T + p_ext A_o`, before the compression screen forms the armour drive.
  With `annulus="sealed"` the pressure thrust was subtracted from a true-tension grid a second
  time: at 5 MPa the same load read 1.061 as effective and 0.921 as true tension; both now read
  1.061. `"material"` is documented as the wall force, the same as `"true"`, and an unknown
  `tension_kind` is refused when the envelope is built.
- `check_capacity` refuses an unknown `out_of_range`, a non-finite or non-positive `mbr_m`, a
  non-finite or non-positive `extreme_duration_s` or one shorter than a block, and block
  maxima whose blocks hold fewer than two samples each (empty blocks were dropped while the
  requested block count still set the duration ratio). `CapacityEnvelope.utilisation` refuses an
  unknown `out_of_range` too.
- README: the IEC 60287 ladder applies the SL-type filler geometric factor to armoured
  three-core cables, and as a single radial ladder it can read the conductor temperature low;
  the README called it conservative and said the geometric factor was left out.
- SWT with a curve tested at a compressive mean (`reference_mean_stress_Pa < 0`): a cycle with
  no positive peak, which SWT counts as no damage, was moved to the curve's mean with an
  amplitude of `|mean|` (min -150, max -50 MPa at a curve mean of -50 MPa gave a 100 MPa
  range). It stays inactive.
- The JSON batch specification refuses values of the wrong type instead of coercing them
  (`line_id: 1.9` read as 1, `"false"` read as true for `fretting`, `twist_stress` and
  `allow_property_mismatch`) and a key given twice. `SeaStateBatchOptions` and `SectionRequest`
  refuse non-boolean switches.
- A cable YAML with a key given twice in one mapping is refused (the last value was kept).
- A time-history CSV heading with extra spaces (`Effective   Tension`) is read for its quantity
  kind with the normalisation used to select the column, so it still contradicts a declared
  `tension_kind="true"`.

### Known limitations

- The measured comparisons that failed in 0.3.1 (BM1-loop, BM1-ID, Z-EI, HU-3PB, WITZ-ID,
  SV11-PLANE, SV11-GJ) still fail; their targets and tolerances are not relaxed. The
  validation table has 73 rows: 50 pass, 7 fail, 13 are stated without a target, 1 is
  partial (BM5), 1 not comparable and 1 not validated.
- Z-EI compares the measured slip slope on the plotted curvature axis of the test (thesis
  Eq. 5.1 on the mid-span deflection) with EI_min, while its stick bound is converted to the
  true curvature (factor 1.425). In the simulated arrangement an elastic section of stiffness
  EI_min reads 0.70 EI_min on the plotted axis. The comparison is under review; the row stays
  as registered.
- `friction_model="auto"` switches model at a curvature-path out-of-plane ratio of 1e-3. On
  the bundled cables the distributed damage is 0.59 to 1.00 times the direction-tied damage
  on a planar path, so the damage steps by up to 41 % across the switch. Choose the model
  explicitly in a controlled study.

## [0.3.1] - 2026-12-11

The Python interfaces are versioned but may change before `1.0.0`. The evidence for
every item below is in
[VALIDATION.md](https://github.com/SMI-Lab-Inha/CableXSec/blob/main/VALIDATION.md); its
generated table is reproduced by `python validation/scripts/run_validation.py`. This release
lets the motion record of an armour section choose its friction law per layer. Every result of
0.3.0 is unchanged.

### Added

- `kinematic_history` accepts `friction_model="auto"` and chooses the armour friction law per
  layer, as `compute_neutral_axes` and `compute_fatigue` do: the direction-tied law on a planar
  curvature path, the distributed law on every other path where it applies to the layer, and
  otherwise the direction-tied law with a `FrictionModelFallbackWarning`. Each layer reports its
  law in `HelixField.friction_model`; `KinematicHistory.friction_model` keeps the model asked
  for. The explicit models give the same results as before.

### Known limitations

- The measured comparisons that failed in 0.3.0 (BM1-loop, BM1-ID, Z-EI, HU-3PB, WITZ-ID,
  SV11-PLANE, SV11-GJ) still fail; their targets and tolerances are not relaxed. The
  validation table has 73 rows: 50 pass, 7 fail, 13 are stated without a target, 1 is
  partial (BM5), 1 not comparable and 1 not validated.

## [0.3.0] - 2026-12-07

The Python interfaces are versioned but may change before `1.0.0`. The evidence for
every item below is in
[VALIDATION.md](https://github.com/SMI-Lab-Inha/CableXSec/blob/main/VALIDATION.md); its
generated table is reproduced by `python validation/scripts/run_validation.py`. This release
makes `friction_model="auto"` the default of the fatigue path, as announced since 0.2.0, which
changes the fatigue results of non-planar curvature records; makes `numba` a core dependency;
and stops the distributed friction model from running without end at a contact pressure near
zero. Mechanical, thermal and contact results, and the fatigue results of planar records, are
unchanged.

### Changed

- The default armour friction model of the fatigue path is `friction_model="auto"`, as announced
  since 0.2.0 for the release after the companion article: `compute_fatigue` (both APIs),
  `wire_stress_field` and the sea-state batch take the direction-tied law on a planar curvature
  path, with the same result as before, bit for bit, and the distributed helix model on any
  other path where it applies. Results of non-planar curvature records change: on the 66 kV
  record of tutorial 3 the largest inner-armour wire damage falls from 1.382e-8 to 1.168e-8 and
  the governing wire moves from 181.3° to 142.4°. Pass `friction_model="direction_tied"` to
  reproduce an earlier result. `DirectionTiedFrictionWarning`, which announced the change, is no
  longer emitted; the class stays for warning filters and imports that name it.
  The printed outputs and figures of tutorials 3 and 4, and the printed outputs of the how-to
  recipes for coiling and the fatigue utilities, are those of the new default.
- Tutorial 3 compares the recovered damage with `compute_fatigue` at an absolute tolerance of
  zero: `np.allclose` at its default absolute tolerance of 1e-8 accepted any damage of that
  size. Three test assertions on damage take the same tolerance.
- `numba` (`numba>=0.65`) is a core dependency; up to 0.2.x it was the extra `fast`. The
  default `"auto"` route runs the distributed friction model on every non-planar record, and
  uncompiled that model is some 300 times slower (a 400-sample record of the Ménard cable, three
  `compute_fatigue` calls: 0.8 s compiled, 250 s on the NumPy reference path), so an
  installation without the extra would have looked hung. The `fast` extra stays, so that install commands
  written for earlier releases still work. `CABLEXSEC_DISABLE_NUMBA=1` still selects the
  reference path, with the same results to round-off. The CI job "Tests without the compiled
  kernels" now runs the kernel and reference-path tests on that path instead of the whole
  suite. `test_forced_numpy_fallback_matches_compiled_path` switches off the kernels of the
  direction-tied law, so it now names that law: under the new default its non-planar record
  took the distributed model, whose kernel has its own test.
  `test_compute_fatigue_thermal_inputs_with_a_law`, which checks how the sample times reach
  the thermal history and the friction law, names the direction-tied law too.

### Fixed

- The distributed friction model (`friction_model="distributed"`, and `"auto"` on a non-planar
  path) no longer runs without end at a contact pressure near zero. It subdivides every sample
  step in units of the slip-onset curvature, which is proportional to the reference pressure;
  an unclamped layer at zero tension (the 66 kV template, which has no manufacturing clamping,
  under the solved contact model) returns a pressure of round-off size (about 5e-10 Pa), and
  a 50-sample record would have taken some 1e17 substeps. A reference pressure at or below
  `PRESSURE_ROUNDOFF_FRACTION` (1e-14) of the wire modulus now counts as zero (no friction, as
  an exact zero and the direction-tied law); a record that would take more substeps than its
  budget, `MAX_SUBSTEPS_PER_SAMPLE` (10 000) per sample and at least `MIN_SUBSTEP_BUDGET`
  (1 000 000), is refused with a `CableInputError` that names the slip-onset curvature, and
  `"auto"` keeps the direction-tied law for such a layer with a `FrictionModelFallbackWarning`.
  `distributed_substep_count` and `distributed_substep_budget` return the count and the budget.
  Every record within its budget gives the same result as before, bit for bit.

### Documentation

- The install commands of the README and the manual no longer name the `fast` extra, and the
  README quick start states that `numba` is a dependency and how to select the reference path.

### Known limitations

- The measured comparisons that failed in 0.2.4 (BM1-loop, BM1-ID, Z-EI, HU-3PB, WITZ-ID,
  SV11-PLANE, SV11-GJ) still fail; their targets and tolerances are not relaxed. The
  validation table has 73 rows: 50 pass, 7 fail, 13 are stated without a target, 1 is
  partial (BM5), 1 not comparable and 1 not validated.

## [0.2.4] - 2026-12-04

The Python interfaces are versioned but may change before `1.0.0`. The evidence for
every item below is in
[VALIDATION.md](https://github.com/SMI-Lab-Inha/CableXSec/blob/main/VALIDATION.md); its
generated table is reproduced by `python validation/scripts/run_validation.py`. The
mechanical, thermal, fatigue and contact results are unchanged. This release cites the
published companion article and fixes the error raised when a project is saved to or loaded
from a directory.

### Documentation

- The companion journal article is published: Seo, J. H. (2026), Global-to-local fatigue and
  fretting loading analysis of dynamic power cables for floating offshore wind turbines,
  *Ocean Engineering* 376, 129821, https://doi.org/10.1016/j.oceaneng.2026.129821.
  `CITATION.cff` gives it as the preferred citation; the README, the How to cite page (with
  BibTeX), the local-analysis guide and the paper-data README cite it.

### Fixed

- `Project.save` and `Project.load` given a directory raise `IsADirectoryError` naming the path
  on every platform; on Windows `save` raised `PermissionError` (WinError 5) from the final
  replacement and `load` raised `PermissionError`.

### Known limitations

- The measured comparisons that failed in 0.2.3 (BM1-loop, BM1-ID, Z-EI, HU-3PB, WITZ-ID,
  SV11-PLANE, SV11-GJ) still fail; their targets and tolerances are not relaxed. The
  validation table has 73 rows: 50 pass, 7 fail, 13 are stated without a target, 1 is
  partial (BM5), 1 not comparable and 1 not validated.

## [0.2.3] - 2026-12-03

The Python interfaces are versioned but may change before `1.0.0`. The evidence for
every item below is in
[VALIDATION.md](https://github.com/SMI-Lab-Inha/CableXSec/blob/main/VALIDATION.md); its
generated table is reproduced by `python validation/scripts/run_validation.py`. The
mechanical, thermal, fatigue and contact results are unchanged. By default,
`read_cabledyn_sections` now refuses a run whose provenance record shows the analysed line
outside the wave grid or a wave-grid resolution finding (`wave_grid_check="warn"` reads it
with a warning); a run without a record reads as before.

### Added

- Global-analysis provenance (`cablexsec.io.global_provenance`): every set of global histories
  carries a `GlobalProvenance` record of the run that produced it: the global solver (CableDyn
  with its version and host program, or a declared program such as `OrcaFlex 11.6e`), the wave
  route (`seastate_grid`, `seastate_spectral`, `deck` or `none`), the fingerprint of the wave
  components (which identifies the sea where a coupled run records no seed), the seed and input
  file of a standalone run, and per line the nodes outside the wave-kinematics grid, the grid
  resolution flags and the spectrally weighted velocity ratio. `read_cabledyn_sections` reads it
  from CableDyn's provenance file (schema `cabledyn.provenance/1`, checked field by field;
  another version is refused by name, and an unfinished run warns with `UnfinishedRunWarning`),
  or from the wave-grid messages of the run log (`log=`, `read_cabledyn_log`). The file is found
  beside each CableDyn result file (`x.CD.out` -> `x.CD.provenance.json`, `x.FarmCD.out` ->
  `x.FarmCD.provenance.json`, `x.out` -> `x.CD.provenance.json`); a run with status `init` or
  `stopped` warns and keeps its record. The record, with the analysed line, travels with
  `CableDynRead.provenance`, every `CableDynSectionHistory`, the `LoadCaseSeries` of every reader
  (`global_provenance=`), the exchange CSV (a `# global_provenance:` comment line), project files
  and the provenance of `fatigue_from_series`.
- Wave-grid policy for the analysed line (`check_wave_kinematics`): a line whose record shows
  nodes outside the wave grid with a spectrally weighted velocity ratio above
  `wave_grid_tolerance` (default 0.01; any node outside when the ratio is not recorded), or any
  grid resolution finding (it concerns every line in the water), is refused with
  `WaveKinematicsError` (`wave_grid_check="error"`, the default) or warned about with
  `WaveKinematicsWarning` (`"warn"`). Nodes of other lines outside
  the grid pass without a warning and are recorded. A missing record never fails a read: its
  fields are recorded as unknown.
- `read_cabledyn_sections` reads FAST.Farm's CableDyn table `<root>.FarmCD.out` (with
  `<root>.FarmCD.static.out` and its range file), which has the `.CD.out` layout, on the host's
  clock; `checks["route"]` names it. A root with both a `.CD.out` and a `.FarmCD.out` is refused.
- Sea-state batch: `SeaStateBatchOptions.wave_grid_check` and `wave_grid_tolerance`,
  `SeaStateRun.log` (run key `log` in JSON); the manifest writes each run's record
  (`runs[i].global_provenance`) and policy outcome (`runs[i].checks.wave_kinematics`), and names
  the runs without a record once in `notes`, which `cablexsec-batch` prints. The options and the
  record do not enter `inputs_sha256` or the assessment digests.

### Tests

- The two slowest tests build only the validation rows they check (sigma_B; BM1-loop and
  BM1-ID) instead of the whole report, and a report computes the SV11 predictions once
  instead of twice (the caches of `check_saevik2011` are keyed on the value of the friction
  coefficient). The report and its row order are unchanged.

### Known limitations

- The measured comparisons that failed in 0.2.2 (BM1-loop, BM1-ID, Z-EI, HU-3PB, WITZ-ID,
  SV11-PLANE, SV11-GJ) still fail; their targets and tolerances are not relaxed. The
  validation table has 73 rows: 50 pass, 7 fail, 13 are stated without a target, 1 is
  partial (BM5), 1 not comparable and 1 not validated.

## [0.2.2] - 2026-12-01

The Python interfaces are versioned but may change before `1.0.0`. The evidence for
every item below is in
[VALIDATION.md](https://github.com/SMI-Lab-Inha/CableXSec/blob/main/VALIDATION.md); its
generated table is reproduced by `python validation/scripts/run_validation.py`. The
thermal entries under Changed and Fixed change results (the loss terms are now computed
from the cable by default), and the rename of `read_riflex_ascii` breaks code that
imports it. The mechanical, fatigue and contact results through `cablexsec` and
`cablexsec.api` are unchanged; submodule functions called directly now read the cable's
own materials (Fixed).

### Added

- `ThermalResult.resistances`: the `T1`, `T2`, `T3` and `T4` of IEC 60287-1-1 Formula (1) that
  `compute_thermal` used (`T2` counts a per-core jacket `1/n`, as CIGRE TB 880 Guidance Point 45
  does). An annulus outside `k` of `m` armour layers goes `(1 - k/m)` to `T2` and `k/m` to `T3`,
  its share of the armour loss, so Formula (1) reproduces the solver for any number of armour
  layers (with one layer, the split at the armour).
- Rows TB880-C2 and TB880-C8 (registered before the first run): CIGRE TB 880 (2022) Case studies
  2 (3x630 mm2 18/30 kV, lead sheaths, steel wire armour) and 8 (3x1000 mm2 220 kV, lead sheaths,
  stainless armour) against `compute_thermal`, from cables built on the brochure's datasheets
  (`tests/data/tb880/`). `T1`, `T3`, `y_s`, `y_p` and `lambda1'` agree to the printed digits and
  `W_d` by +0.136 % (TB 880's `eps0 = 1e-9/(36 pi)` against IEC's 8.854e-12); `T2` (-5.1 %, +0.43
  %) and the ratings at 90 degC with TB 880's loss factors (841.50 A against 838.34 A, 1134.95 A
  against 1134.82 A) are stated.
- `BlockProgramme` and `FatigueTestBlock`: the block programme of a full-scale fatigue test (CIGRE
  TB 862 6.3.4): block and accumulated damage, damage shares, the Table 6-4 checks of test damage
  and mean tension against the service values, the test sequence with switching of 6.3.4.3
  (Table D.3) and conversion to `RigBlock`s. TB 862 Tables D.1 to D.3 are regression cases; Table
  D.3's damage of blocks 3A and 3B is 6.05e-5, not the printed 6.05e-4.
- Reported rows SV11-LK, SV11-SIDE, SV11-SUB and SV11-NORM (registered before the runs): what
  the SV11 measurements are. Lukassen's (2019) thesis plots both narrow sides of the tendon at
  stations 3.1-3.5 for LC 14 (digitised from the native PDF paths,
  `validation/scripts/digitise_lukassen2019.py`). Gjøsteen et al.'s loops are side b, and
  Sævik's normalised values are the larger side range (one implied static stress, CV 0.08, near
  the model's 271 MPa), not the axial range the rows compare with. Against the measured axial
  range the SV11-GJ chain over-predicts at the bending-plane stations by 1.72 (sectional) and
  1.97 (corrected). The SV11 metrics without the one-sided stations, with coincident pairs by
  geometric mean and with one common normaliser (a hypothesis) are reported. The coincident
  pairs differ by a fixed per-sensor bias (×1.40 and ×0.52 with the same sign in all 14 load
  cases). The Zeidan section adds what the paper's EPR layer holds, that the source compares
  monotonic curves in plotted curvature (not loops), and the record zero and centre. No
  target, band, gated input or default changes; SV11-PLANE and SV11-GJ stay FAIL.
- Thermal functions of IEC 60287-1-1:2023: `lay_length_factor` (Annex A),
  `conductor_resistance_20C` (IEC 60228:2023 Table 4), `sheath_reactance`,
  `sheath_eddy_loss_factor` (5.3.7.1, with the solid-bonding factor of 5.3.6 that CIGRE TB
  880 Guidance Point 31 applies), `sl_filler_geometric_factor` (IEC 60287-2-1:2023 5.6) and
  `DIELECTRIC_LOSS_U0_KV` (5.2). `ThermalResult.losses` holds the loss terms used. New
  inputs: `d_conductor_m` of a conductor (the IEC `d_c` of a stranded conductor),
  `insulation_type` of an `electrical` block, the material property
  `relative_permeability`, and the `compute_thermal` / `thermal_network` options
  `conductor_resistance_20C_ohm_m`, `k_s`, `k_p` and `include_dielectric_loss`
  (`thermal_network` also `rating_temperature_C` and `rating_current_A`).
- Rig test: `RigProtocol.cyclic(tension_phase_lag_deg=...)` lets the tension lag the
  bending (it could cycle only in phase); `RigProtocol.blocks` with `RigBlock` builds a
  programme of constant-tension blocks with linear transitions, as in the block programme of
  CIGRE TB 862 (2022) 6.3.4.1, and records each block's interval in
  `RigProtocol.block_times_s`; `tb862_specimen_checks` and `component_pitches` check the
  specimen lengths of TB 862 6.3.2 (fatigue, template and bend-stiffener set-ups), 6.4.2.2
  (bending stiffness) and 6.6.1.2 (compression) against the cable's lay pitches, tape
  windings and single-angle strand lays included; a withheld pitch makes the check an
  error.

### Changed

- `read_riflex_ascii` is renamed `read_ascii_columns` (module `cablexsec.io.ascii_columns_reader`,
  breaking). It reads whitespace-separated columns by position and was never checked against
  output of the program it was named after, so the docs, the how-to and the provenance no longer
  name one. Its arguments and results are unchanged.

- The thermal ladder follows IEC 60287-1-1:2023 and IEC 60287-2-1:2023, and the loss terms
  are computed from the cable unless given (they defaulted to zero, which put the conductor
  loss of a 630 mm² three-core cable about 9 % low, and more with its sheath loss):
  - `R0` from IEC 60228 Table 4 (per km of the complete cable, as its Annex A states), else
    `ρ/A` times the lay-up factor `C_LL`; `ρ` of copper 1.7241e-8 Ω m (IEC 60287-1-1 Table 1);
  - the skin factor over the three ranges of `x_s` (5.1.3) and the proximity factor of a two-
    or three-core cable (5.1.4, 5.1.5.1);
  - the sheath loss of the per-core screens of an SL-type cable: 5.3.11 (factor 1.5, `X`
    times `C_LL`) under magnetic armour, 5.3.2 otherwise (CIGRE TB 880 Guidance Point 38);
    `λ1″` = 0 as in IEC (TB 880 Guidance Point 6 keeps it; see `sheath_eddy_loss_factor`);
    single-core cables and common sheaths keep `λ1` = 0 with a note; the screen resistance
    is that of the wires of a wire screen over their lay (TB 880 Guidance Point 27), with a
    laminated foil over them in parallel and a metal tape left out (Guidance Point 29);
  - the dielectric loss from the `U0` of the insulation type (127 kV for XLPE), not from a
    100 kV line voltage, with the capacitance times `C_LL`; an insulation layer that
    declares its type without the loss data is an error from that type's `U0`;
  - per-core thermal resistances divided by `C_LL`; `T1` from the conductor diameter `d_c`,
    not from an area-equivalent radius (+7 % on the 66 kV template); the fillers and bedding
    of an armoured three-core SL-type cable carry `T2 = ρ/(6π) Ḡ` (IEC 60287-2-1 4.1.4.2,
    5.6; TB 880 Guidance Point 45) instead of the equal-area annulus.
  On the 66 kV template at 1093 A the conductor is at 118.3 °C under the assumed burial
  (95.3 °C before), and the AC resistance at 90 °C, 0.0395 Ω/km, rounds to the 0.04 Ω/km of
  IEA Wind Task 49 Table 13. The project `thermal` settings default to the computed values.
- Thermal resistivities: polyethylene 3.5 K m/W (IEC 60287-2-1 Table 1, was 2.5),
  polypropylene fillers and yarns 6.0 K m/W (IEC 60287-2-1 4.1.2.2.4 and CIGRE TB 880 Table
  2-3, was 4.5 without a source). Lead and aluminium sheaths have their IEC 60287-1-1 Table 1
  resistivities.
- The 220 kV cable of Poradowski and Anders (2025) is `poradowski2025_220kv.yaml`
  (`cx.poradowski2025_220kv_yaml_path()`), not `cigre_tb880_220kv.yaml`: its data are the
  paper's Table 1, not CIGRE TB 880. It has every layer of that table with its published
  resistivity: the semiconducting conductor and insulation screens, the swelling tape, the
  assembly (5.5 K m/W) and the air layers below and above the corrugated sheath (6.0 K m/W);
  its `T1` is 0.6578 K m/W against the paper's 0.6579. The export 220 kV template has its
  semiconducting screens; both left zero-resistance gaps there.
- BM5: with `R0` from IEC 60228 the tabulated network gives 85.8 °C (84.4 °C with `ρ/A`), and
  90.9 °C with the eddy loss that CIGRE TB 880 keeps (FEM 89.62, IEC 90 °C). The earlier
  diagnosis named only the eddy loss. The factor 1.5 of IEC 5.3.11 is for magnetic armour; with
  the stainless armour of this cable it would give 100 °C.

### Fixed

- The sheath reactance of the IEC 60287-1-1 5.3.2 route (SL-type cores, unarmoured or under
  non-magnetic armour) now carries the lay-up factor `C_LL`, as Annex A gives it to any per-metre
  property of laid-up cores and as 5.3.11 and CIGRE TB 880 Case study 8 apply it; `R_s` already
  did. TB 880 Case 8 read `lambda1'` 2.2 % low without it.
- Every public function of the submodules that takes a cable now reads the cable's own
  materials when it is called directly, as the functions of `cablexsec` and
  `cablexsec.api` already did. Before, `xi_for_layer`, `yun_shear_stack`, `ei_min_slip`
  and 87 other functions of 36 modules (mechanics, analysis, adapters, plotting) used the
  library values outside a material scope: Zeidan's inner armour gave ξ 1.000 instead of
  0.832. Results through `cablexsec` and `cablexsec.api` do not change. A nested call
  with the same cable object does not re-enter the scope (no measurable cost); a test
  now checks every module.

### Documentation

- The thermal docs state the accuracy limit of the IEC single-core-equivalent ladder for
  three-core cables: against 2-D finite-element models, Chatzipetros and Pilgrim (2018) found
  it reads the conductor temperature up to 8 °C low for SL-type lead sheaths and 4.9 to 5.9 °C
  low for foil screens.

- The thermal modules and guides cite the 2023 editions of IEC 60287-1-1, IEC 60287-2-1 and
  IEC 60228 by clause and drop the notes that the standards were not held. They state that a
  three-core cable with spaced-wire core screens is treated as belted by IEC 60287-2-1
  4.1.2.2.4, which this ladder does not implement (it takes the screen as an isotherm, a
  lower `T1`); a copper tape screen follows the SL-type route (4.1.2.3.1) that it does.
- Credit: the coupled intralayer slip of laid cores (`core_core_coupling="relative"`, 0.2.1)
  follows Skeie, Sødahl, Pettersen and Verde (2023, OMAE2023-104817,
  doi:10.1115/OMAE2023-104817), who formulated the relative slip of three cores, its onset
  and the coalescence of the slip zones; cited in `core_friction`, `station_coupling`, the
  local analysis guide and doc/template_66kv.md. The largest friction stress saturates at
  `π/3` times the onset, before the coalescence at `2π/(3√3) = 1.209`: the "full slip" of
  their Table 1. New reported row SK23-T1: with the contact load per metre of helix the
  onset is their Eq. 16 (2.2518e-5 1/mm against 2.25e-5), the saturation 1.0472 times the
  onset against 1.049 (their model) and 1.053 (their FE).
- The bonded outer face (0.2.1): stuck, the inner support and the bond act in parallel,
  `xi_tot = (K_s + K_b) / (K_s + K_b + k2)`. The 0.2.1 entry's "the stuck layer is
  unchanged" holds for a rigid support only (Zeidan's outer armour, ξ = 1); with ξ 0.5
  the bond raises it to 0.510. The friction cap stays the inner face's: the bond is a
  separate elastic shear flow, and scaling the cap by `1 - xi_bond` would count it twice
  (doc/benchmarks.md).
- The stuck-wire normal curvature `cos^4(a)` cites Sævik (2011) Eq. 50, the prescribed
  normal curvature of the stuck helix.
- Validation report cells escape a literal `|` (as in `|cos|`).
- Version references of 0.2.1 in doc/template_66kv.md, doc/citing.rst (BibTeX key) and
  DEVELOPMENT.md.
- The ULS guide cites the compression tests where they are given: CIGRE TB 862, Section
  6.6.1 (compression with cyclic bending at a safety factor of at least 1.3 on the force and
  at least 100 bending cycles; pure axial compression). MecLim II, Section 5.7, only refers
  to them.
- Material sources: the copper tensile strength is a standard annealed-copper value (IEC
  60228 sets no tensile limit for copper); the thermal conductivities of lead and aluminium
  are standard values (IEC 60287-2-1 lists no metal); the relative permittivity of
  `xlpe_qiao2025` is 2.5, the XLPE row of IEC 60287-1-1 Table 3 it cites (2.3 is the PE
  row). No analysis reads that permittivity: the dielectric loss takes the insulation
  layer's `electrical` block.
- The changelog of 0.2.0 and the benchmark register drop a model-to-model comparison
  without a measurement (the torsional stiffness of the Chae, Nam and Shim 2023 cable); the
  core-lay sensitivity stays.

### Tests

- The CableDyn curvature-component test compares the strain gradient with a relative
  tolerance of 1e-15 instead of exact equality.
- The per-worker numba cache folders of the tests have short names, below the 260-character
  path limit of Windows.

### Known limitations

- The thermal ladder is the IEC single-core-equivalent network. For three-core cables it can
  read the conductor temperature several degrees low against 2-D finite-element models
  (see Documentation), and a three-core cable with spaced-wire core screens, which IEC
  60287-2-1 4.1.2.2.4 treats as belted, follows the SL-type route instead.
- The measured comparisons that failed in 0.2.1 (BM1-loop, BM1-ID, Z-EI, HU-3PB, WITZ-ID,
  SV11-PLANE, SV11-GJ) still fail; their targets and tolerances are not relaxed. The
  validation table has 73 rows: 50 pass, 7 fail, 13 are stated without a target, 1 is
  partial (BM5), 1 not comparable and 1 not validated.

## [0.2.1] - 2026-11-23

The Python interfaces are versioned but may change before `1.0.0`. The evidence for
every item below is in
[VALIDATION.md](https://github.com/SMI-Lab-Inha/CableXSec/blob/main/VALIDATION.md); its
generated table is reproduced by `python validation/scripts/run_validation.py`. The
entries under Changed for the normal wire curvature and under Added for the Zeidan
(2025) input change results; the new options default to the 0.2.0 behaviour.

### Added

- `bonded_face: outer` on the outermost helical layer (gap G8): the outer face
  of the armour is bonded to the polymer outside it (a sheath extruded onto the
  wires with no tape, or a bitumen or compound bond) and does not slip.
  - The wires slide on their inner face only: the friction-setting pressure
    keeps the inner face's share of the bounded radial chain.
  - The bond is an elastic spring through the polymer outside, an inner-loaded
    layered annulus free at the cable surface
    (`annulus_mode1_compliance_inner`) plus the strip concentration. It keeps
    `xi_bond = K_b / (K_b + EA_w sin^2(a) / r_h^2)` of the layer's
    plane-section stiffness in full slip (`bonded_face_terms`,
    `bonded_face_ei`). The stuck layer is unchanged. At a zero lay angle the bond
    carries the whole layer: the slider has no stick stiffness and is elastic-only
    (no stress, slip or friction work; `elastic_only_history`).
  - Used by the bending law (`compute_mkappa`, `SectionLaw`, the exported law)
    and `compute_stiffness` (whose `ei_min_Nm2` then includes the bond). The
    wire-stress, fatigue and capacity routes refuse such a cable, because they
    would miss the bond's share of the wire force. Bounded contact model only,
    without winding stress or pretension.
  - The Zeidan (2025) input declares it. Its construction shows no tape between
    the outer armour and the sheath, and the bonded state is the one that
    matches the measured post-slip slope of the stabilised loops. It is an
    identified input, not a published one.

- `CoreFrictionSpec(core_core_coupling="relative")`: a coupled intralayer slip
  model of laid cores. Neighbouring cores touch at the same axial position, so
  the friction between them acts on their relative slip, while the filler and
  ring contacts keep the slip of each core against the plane section.
  - The stations of the cores at one axial position form a group whose
    intralayer friction shares sum to zero. The intralayer share of a station
    has the constant Coulomb bound `σ0 μ_cc (q_cc/q) |sin β| min(ψ, π/n)`, the
    interlayer share the Papailiou cap with `μ_a = (μ_cf q_cf + μ_cs q_cs)/q`.
    The return map is the closest point of the group
    (`cablexsec.mechanics.station_coupling`, a NumPy path and a numba kernel
    that agree to round-off).
  - Three cores in core–core contact only: same slip onset, the largest frozen
    friction stress 2/3 and the full-slip moment `√3/2` of the default law,
    full slip at `2π/(3√3) = 1.209` times the onset instead of `π/2`.
  - Verified against an independent field solver of the coupled axial
    equilibrium of the cores (`validation/scripts/coupled_core_slip_reference.py`):
    onset, full-slip curvature, moment–curvature, friction-force distribution
    and reversal loop, with and without interlayer friction
    (`tests/test_core_coupled_slip.py`).
  - Routes: `core_friction_history`, `compute_mkappa`, the bending-law export
    (group cap and transitions), the section properties, the core kinematics,
    the component states and the screen, tape and sheath fatigue of the cores.
    It is a direction-tied law: `friction_model="distributed"` raises and
    `"auto"` keeps it on a non-planar path with a `FrictionModelFallbackWarning`.
  - New helpers `core_station_history`, `core_station_bounds`,
    `core_full_slip_moment` and `core_full_slip_curvature`.
  - The default stays `"absolute"`; its results are unchanged, bit for bit.

### Changed

- The normal (out-of-surface, weak-axis) local bending of a helical wire follows the
  wire's axial slip state. This is a correction and the new default; it changes results.
  - Before, every recovery used the curve curvature of the deformed helix,
    `cos²α cos2α` per unit projected curvature (Out and von Morgen 1997 Eq. 41; Leroy
    and Estrier 2001 Eq. 13), in every slip state. That value belongs to a wire that
    carries no friction stress.
  - The bending strain of a wire is set by the rotation of its cross-section per unit
    material length. The helix starts with the normal curvature `sin²α / r`, so the
    axial strain `σ_f / E` that the wire carries adds `(sin²α / r) σ_f / E`
    (`cablexsec.mechanics.wire_stress.slip_state_normal_curvature`). A stuck wire with
    the plane-section strain takes `cos⁴α`; with the stick coefficient ξ,
    `cos²α cos2α + ξ sin²α cos²α`; a wire without friction stress keeps `cos²α cos2α`;
    a wire in Coulomb slip keeps that slope and carries the offset of its friction
    stress. On the outer face the term is `(t/2)(sin²α / r) σ_f`.
  - Before, a stuck wire's weak-axis bending stress was low by
    `cos⁴α / (cos²α cos2α) − 1`: 3.2 % at 10°, 15.5 % at 20.1° and 96 % at 35°. The
    stick and slip limits were checked against an independent finite-element model of
    a wire on a bent support (not published).
  - It enters the fatigue field (direction-tied, distributed and progressive friction,
    compiled and NumPy paths, with any termination increment), `compute_stress`, the
    wire-yield capacity, the helix field of `compute_kinematics`, the rig-test gauges,
    the laid cores (core normal curvature of `core_kinematics`, the component states and
    utilisation), the frictional tape state and the outer-fibre strand-slip parameters
    of conductors (stick slope `R cos²α + (d/2) cos⁴α`, friction amplitude times
    `1 + (d/2) sin²α / R`). The lateral term `cos α (1 + sin²α)` and the section
    stiffness are unchanged.
  - `local_bending_fibre_stress`, `local_bending_stress` and `local_bending_amplitude`
    take the friction stress and the helix radius as keyword arguments; without them
    they return the value of a wire without friction stress, as before.
  - Validation row σ_B now checks the three states (μ = 0 against Ménard Eq. 14, a stuck
    wire, a slipping wire); its target is unchanged. No other row changes. Tests:
    `tests/test_normal_term_slip_state.py`.
  - Effect on the power-cable examples is small, because their wires slip in most of each
    cycle and `(t/2) sin²α / r` is about 1e-3: on the 66 kV template record of
    doc/template_66kv.md Section 4 the largest wire damage rises 0.23–0.27 % (inner
    armour) and 0.05–0.06 % (outer armour) in all four model combinations; tutorial 3
    moves by −0.1 % (the governing inner face takes the term with the opposite sign) and
    the tutorial and how-to outputs are regenerated. The largest damage of the README quick
    start (the Ménard cable at 100 kN) rises 2.0 % (inner) and 1.5 % (outer armour). Riser
    armour at 35° in stick takes nearly twice the earlier weak-axis bending stress.

- **Figures use a MATLAB-style look** (`cablexsec.plotting.style`):
  - MATLAB's default line colours in MATLAB's order (`MATLAB_ORDER`; `COLORS` maps the names to those hues);
  - a Helvetica or Arial face at 10 pt;
  - a closed box with inward ticks on all sides and no grid;
  - a square, opaque legend.
- **Labels carry true Greek letters and sub- and superscripts** in the same face (κ, EI_min, σ_A, m⁻¹), with numerals upright. The new `style.LABELS` holds the standard axis labels.
- **The tutorial and how-to scripts apply the style.** Their figures were plain matplotlib defaults before; they are regenerated. The examples follow the same labels.

### Known limitations

- A bonded outer face (`bonded_face: outer`) is supported by the bending law and
  `compute_stiffness` only. The wire-stress, fatigue and capacity routes refuse such a
  cable, so `compute_mkappa` cannot check its curvature history against the wire-yield
  curvature and warns that it does not.
- The bonded state of the Zeidan (2025) cable is identified from its measured loops, not
  published. With it, Z-ID passes and Z-EI fails narrowly (`EI_min` 10.09 kN·m² against
  a measured slip slope of 8.65–9.70 kN·m² in the plotted curvature). The predicted
  cycle work differs from the measured by +9.9 / −4.7 / −9.0 % at 30 / 50 / 60 mm.
- The measured comparisons that failed in 0.2.0, other than Z-ID, still fail; their
  tolerances are not relaxed.

## [0.2.0] - 2026-11-21

The Python interfaces are versioned but may change before `1.0.0`. The evidence for
every item below is in
[VALIDATION.md](https://github.com/SMI-Lab-Inha/CableXSec/blob/main/VALIDATION.md); its
generated table is reproduced by `python validation/scripts/run_validation.py`. Entries
under Changed and Fixed can change the results of 0.1.0 inputs. Some entries record a
validation value that a later change in this release moved; each says so, and
VALIDATION.md holds the values of the release.

### Added

- `stick_support` keyword on `compute_mkappa`, `compute_stiffness`,
  `SectionLaw.from_cable`, `cable_to_mkappa_specs` and `xi_for_layer`.
  - It selects the model of the armour stick coefficient ξ. The default,
    `"yun_stack"`, is unchanged, bit for bit.
  - The opt-in `"annulus"` (`cablexsec.mechanics.stick_support`) solves the
    mode-1 antiplane shear of the layered polymer annulus under the armour,
    with its actual inner boundary (rigid support, free bore or axis), plus
    the concentration of the load on each wire's width.
  - On thin layers over a stiff support it agrees with the default within a
    few per cent. A soft or hollow core shears as a beam and gives a much
    smaller ξ (free bore: `R(1+ρ²)/(G(1−ρ²))` against the strip's `t/G`).
  - Closed-form limits and an independent finite-difference solution in
    `tests/test_stick_support.py`.
- Gap G8 documented as a known limitation for 0.2.0 (doc/benchmarks.md,
  VALIDATION.md, local analysis guide).
  - It covers what fails and by how much, and the eight mechanisms tested with
    source inputs and why each was ruled out.
  - It states where the model is reliable (rope-filler bundles) and where it
    under-predicts the slip stiffness (compact solid-filler bundles), the
    direction of the error, and the data that would settle it.
- Torsional wire stress in the fatigue path. `compute_fatigue` and `compute_conductor_fatigue`
  take `twist_rate_per_m`, the material twist rate of the cable [rad/m], positive in the sense
  that tightens a right-hand (Z) lay. Every armour wire gains the axial stress of its helix strain
  `s r sin(a) cos(a) tau` (Knapp 1981, Eqs. 2 and 11, fixed radii). With a tension history the
  tension is held, so the strain also changes by `-K_et tau / K_ee`. Every conductor ring wire
  gains the strain of the laid core and of the ring twisting with the cable. The reader forms the
  rate from CableDyn's `Twist<L>N<J>` channels: `CableDynSectionHistory.twist_rate_per_m` is the
  element rate inside an element and the mean of the two element rates on a deck node, the
  definition CableDyn uses for `Torq<L>N<J>`. `twist_stress_coefficient` gives the stress per unit
  rate. The sea-state batch applies it with `SeaStateBatchOptions(twist_stress=True)`.
  `TorsionalStressWarning` is issued in two cases: CableDyn writes twist or torque at a section
  but not the `Twist` channels its rate needs (the warning names them), or a batch omits a
  history's twist rate. `section_channels` lists the extra node. Without the input, every result
  is unchanged, bit for bit. Verification row TQ-FT; no measured wire strain under torsion is in
  the validation set yet.

- `validation/scripts/benchmark_throughput.py`: one-core throughput of sea-state fatigue on
  the 66 kV template (direction-tied and distributed models, every wire or 12 positions, 4 or
  32 fibres), the damage differences from an earlier build, and the sea-state batch time
  against the worker count. `tests/test_fast_fatigue_path.py` checks the fused counting and
  field assembly against the arithmetic they replace (no wall-clock assertion).
- CableDyn range graphs and VIV lift files are read: `read_cabledyn_range_graph`
  (`<root>.Line<L>.range.out`, OpenFAST `<root>.CD.Line<L>.range.out`) and
  `read_cabledyn_lift` (`<root>.Line<L>.V.out`), each checked column by column
  against CableDyn's layout. On the new `lw24v` run the range extremes equal the
  extremes of the node channels exactly, as CableDyn documents.
  `read_cabledyn_sections` checks either file it finds against the run (mesh,
  range window) and records its digest.
- The hang-off's turn about its own tangent reaches the material frame of a line
  CableDyn solves in torsion with End A restrained: a `Body<N>` holder turns it
  with its `Body<N>Rx/Ry/Rz` channels, a `Fixed` one holds it, and a vessel or
  platform holder takes the new `hang_off_rotation` (attitude matrices, a roll
  history, or `"none"`; also a `SeaStateRun` field). A line restrained at End B
  only turns its free End A by `-Twist<L>` against End B's frame. Before, the End
  A frame was transported in time without twist: a line turned rigidly with its
  body by 40 deg at a 60 deg hang-off read its components turned by 35 deg.
- `CableDynLine.end_connections` and `end_kinds`: the END CONNECTIONS rows and
  the holders of the ends, as CableDyn reads them.
- `read_cabledyn_sections(curvature_source="components")` takes CableDyn's
  `CurvX`/`CurvY` at the deck nodes around each section, on CableDyn's section
  axes: exact, with no node positions or angles.
- `SeaStateBatchOptions` takes the reader's curvature check tolerances
  (`curvature_check_rtol`, `curvature_check_end_rtol`, `curvature_check_atol_1_m`):
  a coarse run that fails the check at the default could not be read by the batch.
- Distributed form of the laid-core law: `core_friction_history(...,
  friction_model="distributed" | "auto")` solves the cores and the filler profiles with the
  distributed helix model of the armour (the axial force of each core as a field along its
  pitch, slip of every helix node in the direction of its own traction, no bending direction);
  `"auto"` keeps the direction-tied law on planar paths, as in the fatigue route, and falls back
  with `FrictionModelFallbackWarning` on a rigid interface. `compute_neutral_axes` takes
  `friction_model="auto"` for the armour and gives the cores the armour's model unless
  `core_friction_model` says otherwise; `SectionLaw.from_cable(friction_model="distributed")`
  solves the cores with it too. Checks CF-D (targets registered before the run): planar
  reduction of `"auto"` 0, lattice rotation 5.7e-15, dissipation and balance, μ = 0 bit for bit,
  stick tangent 2.0e-6, compiled kernel 3.4e-16; the full-slip moment misses the continuous
  closed form by 1.02e-4 against the registered 1e-4 at the default stations (FAIL, documented:
  station quadrature; the model reproduces the station sum to 1e-10). Under non-proportional
  curvature the distributed core law takes 1.3 (random walk) to 2.3 (circular orbit) times the
  friction work of the direction-tied one on the 66 kV template.
- `core_load_history`: the core and filler-profile contact loads of the contact model over a
  tension history (bounded estimate exact, solved model exact up to 33 tensions).

- One exported bending law per friction group, each with its own scale table
  (`BendingLawExport.slip_group_laws()`, `SlipGroupLaw`, `to_group_csv`), for a global model
  that sums the group laws `s_g(T) B_g(κ / s_g(T))` instead of carrying one scale. Rows
  MX-group-B and MX-group-E (targets registered before the run): on the 66 kV template with
  laid cores, filler profiles and 0 / 20 / 40 MPa armour winding stress, 10–200 kN, the summed
  group laws reproduce the exported backbone within 4.6e-4 (target 0.5 %) and the cycle work
  within 0.06 % (target ±1 %); one scale for all groups misses by up to 5.5 % and 7 % with
  clamping (MX-group-1, reported).

- Reported rows SV11-SPLIT, SV11-REACH and SV11-EQ88: where the SV11 termination increment
  comes from. With the bellmouth curvature imposed uniformly from the end-fitting face the
  end-fitting anchor alone moves the SV11-PLANE median from 1.00 to 1.01 and SV11-GJ from 1.24
  to 1.27 (registered correction 1.62 and 1.80); with the armour anchored 20 m upstream instead
  the corrected ranges do not change. The increment is the anchored chain's response to the
  curvature gradients at the bellmouth contact, with the stuck straight inlet as the anchor, on
  a curvature field that does not carry the anchoring. At 0.5° and 1° the pipe sticks and the
  correction is zero (R 0.45, 0.54), so SV11-PLANE cannot pass through any termination
  correction. Eq. 88 confirms Sævik's bellmouth end (1.72 m: 3.90 m and 15.9°; Gjøsteen et al.'s
  1.79 m gives 3.79 m and 17.0°). The benchmark page adds the rig, stick and shear-stack
  sensitivities (`check_saevik2011.py OUTPUT --sensitivity`): the corrected median moves from
  1.62 to 1.25 when the rocker turns about the end-fitting face, the sectional one by 9 %; with
  the Yun shear stack cut at the nearest helical layer below (ξ 0.52 → 0.88) the small-angle
  sectional ratios reach the band. No registered row, input or default is changed; the SV11
  harness beam takes its rig as a `Rig` value (the registered rig by default). These values
  precede the shear-stack fix under Fixed; in this release the end-fitting anchor alone gives
  1.23 and 1.36 against the registered 2.17 and 2.07 (SV11-SPLIT).

- Validation rows DAI20-KAPPA and DAI20-COULOMB (Dai, Sævik and Ye 2020, steel-tube umbilical
  in a bellmouth; targets registered before the run). The SV11 rig beam in the measured
  bellmouth (0.1 1/m, 3 m, 200 kN), bending stiffness identified on the S2 curvature at 4°
  (59.1 kN m²), predicts the angles at which the contact front reaches S2 and S3 0.87° and
  0.89° early (band ±1.0°, PASS; mesh-converged; the rig pivot, inlet and rigid lengths are
  declared assumptions with their sensitivities on the benchmark page). The sectional
  full-slip range of the helical tubes with the source's contact line forces reproduces the
  source's 2D values within 1.1 % and misses the measured Coulomb ranges by +89 / −55 %
  (radial) and +114 / +163 % (radial plus hoop): the documented radial-only limit.

- Validation rows Z-EI and Z-ID (targets registered before the runs): the four-point loops of
  Zeidan (2025, PhD thesis, Ch. 5) and Zeidan et al. (2026, IJSS 338, 114089) on a 112 mm
  three-core cable (`cables/zeidan2025.yaml`, 75 + 82 armour wires of 3.5 mm, zero tension),
  digitised in plotted order from the native PDF polylines
  (`validation/scripts/digitise_zeidan2025.py`) and simulated in the test's arrangement with
  its own reduction (`validation/scripts/check_zeidan2025.py`). The plotted curvature is the
  loading-point formula applied to the mid-span deflection, 26–29 % above the central
  curvature of the source's Fig. 18. Both rows FAIL: the measured stick secant (141–240 kN m²)
  is 12–20 times the packaged no-slip EI_max (12.0 kN m², armour ξ 0.009/0.016, because the
  series shear stack counts the 8.75 mm EPR of the cores), and no initial pressure reaches the
  measured 40 mm work (largest 41.9 against 445.1 J/m). In a diagnostic with the armour ξ from
  the bedding alone the work of all four amplitudes is within ±11 %, the moment range 33–48 %
  short (slipping slope near EI_min), and the laid cores change the work by less than 0.2 %.
  The laid-core law stays off by default (registered rule not met). After the shear-stack fix
  under Fixed, Z-EI passes (EI_max 311.1 kN m²) and Z-ID still fails (P0 760 kPa, moment
  range −33 to −46 %).
- Scorecard rows AW-DONG25 and AW-ZT14 (code-to-code, stated, not gated): the anchored-wire
  clamp solver against the published FE of Dong et al. (2025) (anchor 156.4 against 156.9 MPa,
  peak 207.8 against 204.5 MPa) and Zhu and Tan (2014) (1.19 / 1.70 against 2.22, an FE whose
  far field is not in slip), so far reported only on the benchmark page.

- `compute_neutral_axes(..., core_friction=...)`: the biaxial section moment adds the
  stick-slip law of the laid power cores, their internal wire rings and the filler profiles
  (`core_friction_history` over the same curvature history), so that a global model's
  `(kx, ky)` history gives the section moment of the full accounting, not only of the armour.
  The core contact loads are those of the bounded model at the reference tension (the first
  sample of the tension history), as in `compute_mkappa`; a planar history gives the moment
  of `compute_mkappa` with the same options to round-off (tests at 0 and 90 degrees).
  `NeutralAxisResult.core_moment_Nm` holds the core share and `ei_max_Nm2` adds the core stick
  stiffness. Without `core_friction` the result is unchanged bit for bit.

- Su et al. (2026) 35 kV torsion checked term by term against the source's analytical model
  (targets registered before the run): armour torque 193.3 / 170.8 kN m² clockwise /
  anticlockwise against its Fig. 19 shares 193.0 / 172.3 (band 2 %), and at 1000 N m the
  separations and pressures of its Table 11 (armour 1–2 and 3–4 open anticlockwise; pressures
  −7 to +11 %, band 20 %). The benchmark register decomposes the −12.0 % anticlockwise gap to
  the FE and the test: the source's model ties the ring to the cores (Eq. 36), so it compares
  with the filled section, not the filler-free one; its polymer share is twice the thin-wall
  terms of its own Eq. 11 (12.0 against the exact 6.1 kN m²); the rest is the armour's direction
  dependence (11.3 % here, 10.1 % in the source's model, 4.0 % FE, 4.1 % test), whose FE split
  and test conditions are not published. No input is changed and the 13 % band stays.

- Validation row BM1-ID (gap R1b), targets registered before the run: on the Ménard and
  Cartraud (2023) cable with the laid cores, the trefoil wedge and the filler profiles (μ 0.2 on
  every contact), the initial pressure identified on the cycle work of range (b) is 220 kPa
  (the source's calibration: 300 kPa). Range (b) ordered RMSE 2.99 % (target < 5 %); predicted
  work of ranges (a), (c), (d), (e), (f) +26.0, +23.7, +12.9, −6.5, −11.7 % against a target of
  ±20 %: FAIL on the two smallest ranges. The armour law identified the same way predicts +35.8,
  +33.5, +21.7, −6.1 and −11.4 %. The laid-core law stays off by default. Later changes in
  this release move these values: P0 is 215.9 kPa, and ranges (a) and (c) miss by +28.5 and
  +26.2 % (still FAIL).

- Frozen extrusion shrinkage of a concentric layer: `extrusion_shrinkage` (`hoop_strain`,
  `basis`, `source`; `cx.ExtrusionShrinkage`) declares the part of an extruded sheath's or
  bedding's cooling shrinkage that stays as a shrink fit on the layers inside it. The radial
  solutions carry it as an in-plane initial strain of the layer: the solved radial state (the
  ring around a trefoil bundle included, so the laid-core law reads the clamped trefoil) and the
  concentric `qp` route; `include_manufacturing=False` leaves it out. The bounded pressure chain,
  which has no displacement compatibility, refuses a non-zero value. A shrinkage outside an
  armour layer counts as that layer's clamping declaration. Checked against the Lamé shrink fit
  of a sleeve with an in-plane eigenstrain on a stiff core (both radial solvers, 1e-4).
- `calibration_scope` (`armour_only` or `all_contacts`) on a calibrated `initial_state` and on a
  `published_calibration` armour clamping. The laid-core stick-slip law warns
  (`cx.ClampingCalibrationWarning`) when it is combined with a value fitted with the armour
  friction alone, which already holds the friction of the other contacts. The Ménard and
  Cartraud (2023) pressure is tagged `all_contacts` (its source FE has friction on every
  contact) and the identified Witz (1996) pressures `armour_only`.
- Laid filler profiles in the core stick-slip law: `CoreFrictionSpec(filler_profiles=True)` (and
  `mu_filler_profile`) turns the interstitial filler annulus into three profiles laid with the
  cores that stick and slip with the same direction-tied cap. Their radius `√(J_f/A_f)` and lay
  angle come from the annulus less the core circles, so the stuck profiles add `ξ_f E J_f cos³β_f
  / 2`; each carries the ring force on both faces and has its own Yun `ξ_f`. They form their own
  slip-scale group (`filler_profiles`) in the exported bending law and are reported by the core
  lay stage of the Section properties analysis. Off by default. Checked by validation row CFW
  (profile full-slip moment against the closed form, μ = 0 bitwise, stick tangent against
  `EI_max + E J_f cos³β_f / 2`).
- `CoreFrictionSpec(central_filler=...)` selects the support of the inward core loads in the
  bounded core contact estimate: the neighbouring cores of a touching trefoil (default) or a
  central filler.
- A cylindrical layer defined by its section stiffness: `stiffness: {EA_N, EI_Nm2, GJ_Nm2,
  mass_kg_per_m, source}` (optional `poisson_ratio`) replaces `material` for a component whose
  properties come from a datasheet. It adds its `EA` to the axial stiffness and the load
  sharing, its `EI` to the stick and slip bending stiffness, its `GJ` to the torsional stiffness
  and its mass to the section; the radii place it in the bounded contact chain. A stand-in
  material, an isotropic solid filling the annulus (`E = EA/A`, `EI/I`, `m/A`, Poisson ratio
  0.3 unless given, no thermal expansion), serves the calculations that read a material. The
  coupled radial models refuse the layer. A stiffness block that repeats a material layer's
  values reproduces its stiffness, mass and fatigue damage to round-off.
- A serving layer: `construction: serving` on a `cylindrical` layer declares a served yarn or a
  wound tape. It keeps its mass, its radial and hoop stiffness (an annulus of its material in
  plane stress along the cable axis, in the concentric and the meshed three-core radial
  solutions) and its shear compliance under the armour, and carries no axial force, bending
  moment or torque: no contribution to the axial, bending (stick and slip) or torsional
  stiffness or to the load sharing; in the component response it is outside the load path, as a
  loose screen (kinematic upper-bound stress). A serving is non-structural (`structural: true` is refused) and never an interstitial filler. Layers
  without the key are unchanged. Checked in closed form: at zero Poisson ratio a serving gives
  the solid annulus's radial response with exactly its `E A` and `G J` removed, and an outer
  serving under external pressure has the plane-stress thick-cylinder displacements.
- Selected-position fatigue: `compute_fatigue(..., wire_positions=...)` evaluates chosen wires
  instead of every wire: `N` equally spaced positions per armour layer, explicit azimuths in
  degrees (the nearest wire to each) or a mapping per layer. Each selected wire's damage, fibre
  damage and critical fibre equal those of the evaluation of every wire bit for bit (each wire's
  friction recursion, stress field and rainflow count are independent of the others), in every
  friction model, contact-life branch, termination increment, friction law and S-N option.
  `FatigueResult.wire_index` and `wire_azimuth_deg` name the rows; the critical wire and the
  sums are over the selected wires. The direction-tied kernel then solves only the selected
  wires: on the 66 kV template, one hour at 10 Hz (36 000 samples), both armour layers, one
  thread, 12 positions per layer take 0.11 s instead of 1.24 s (4 fibres) and 0.31 s instead of
  3.72 s (32 fibres). The distributed model solves the helix of the whole layer, so there only
  the counting is saved (24.0 s to 23.3 s): its time is all in the compiled increment solver
  (23.1 of 24.0 s; 2.96 million substeps of 0.1 `κ_on`, 1.1–1.3 Newton solves each, about
  14 ns per helix node and substep), set by the substep rule at the template's small slip-onset
  curvature (`κ_on` 5.1e-5 and 1.6e-4 1/m with tension-only contact); no avoidable overhead was
  found outside it. `SeaStateBatchOptions(wire_positions=...)` passes the selection to every
  run, and `compute_long_term_fatigue` requires the same wires in every case and reports the
  critical wire by its number.
- The armour friction coefficient can depend on the contact pressure:
  `FrictionLaw(pressure_factor=((P, f), ...))`, a piecewise-linear factor `f(P)` on the
  coefficient, clamped at the table ends, evaluated at the local friction-setting pressure
  `(P1 + P2) g` of each wire (direction-tied kernel, NumPy reference and compiled) or helix node
  (distributed kernel) at every sample, so it follows a tension or pressure history in
  `compute_mkappa` and `compute_fatigue`. Measured coefficients of armour wire on anti-wear tape
  fall with pressure (μ_d 0.32, 0.20, 0.18 at 1, 4 and 8 MPa; Dai, Sævik and Ye 2018, p. 428).
  It combines with the static/dynamic and rate factors (`m f(P) μ`), needs no time base and
  is refused where a friction law is (progressive model, laid-core friction, termination clamp
  increment). The exported bending law accepts a law with only a pressure factor at the fixed
  contact state of each tension, and refuses it with `slip_scale=True`: `f(P)` breaks the
  homogeneity `M(κ; ρ) = ρ M(κ/ρ; 1)` the scaling rests on. `slider_history` takes
  `contact_pressure_Pa`. No table (or a table of unit factors) reproduces every result bit for
  bit within each code path. Checked by a spring-slider under pressure steps in closed form, the
  full-slip bound of every wire at its local pressure, the energy identity, a constant table
  against the scaled coefficient and the compiled kernel against the NumPy reference (new
  validation row FL-P).
- Measured friction loops of armour wire on anti-wear tape (Dai, Sævik and Ye, Marine Structures
  59 (2018) 423–443, Fig. 4: Test 1 at 8, 4 and 1 MPa; Test 3 at 0.01–0.2 Hz), digitised with
  provenance and a reproducible procedure (`validation/paper_data/dai2018_fig4a_test1.csv`,
  `dai2018_fig4c_test3.csv`; `validation/scripts/digitise_dai2018_fig4.py`), are compared with
  the static/dynamic `FrictionLaw` on one spring-slider (`check_dai2018_friction.py`, rows
  DAI18-DIG, DAI18-RS, DAI18-T1, DAI18-T3). Gated and passing: the digitised loop maxima against
  the printed static coefficients, and a re-stick peak at every reversal of all seven loops,
  which the law reproduces with `stick_time_s = 0` and not with the default `inf`. Stated, not
  gated: with the printed coefficients the peaks are within 1.8 % and the +x-stroke levels
  within 3.3 % (the measured −x-stroke levels run 4–14 % lower); the law drops to the dynamic
  level in one step where the measured force decays over 0.6–2.3 mm, so the work is 1–5 % low;
  the static peak rises 10.6 % from 0.01 to 0.2 Hz, which the law cannot represent, while the
  dynamic level does not move with frequency (no rate term supported at 0.13–2.5 mm/s).
- `friction_model="auto"` in `compute_fatigue` (public and `cablexsec.analysis.fatigue`) and
  `wire_stress_field`: the direction-tied cap for a planar curvature path and the distributed
  helix model for any other. A path is planar when its out-of-plane ratio
  (`curvature_path_out_of_plane_ratio`, below) is at most `PLANAR_PATH_TOLERANCE = 1e-3`. A
  layer that the distributed model does not cover (`ξ ≥ 1`, a stick modulus that changes over
  the record, a rate-dependent friction law) keeps the direction-tied cap. The provenance
  records the ratio, the model of every layer and the reason for a fallback. The default stays
  `"direction_tied"` in this release, bit for bit (see Deprecated).
- `DirectionTiedFrictionWarning` (a `FutureWarning`): `compute_fatigue` warns once per call when
  `friction_model` is left at its default and the curvature path is not planar. The
  direction-tied cap turns with the bending direction. Under a steadily rotating curvature at
  twice the slip onset its largest per-wire friction-stress range on the 66 kV inner armour was
  0.94 of the distributed model's with the template interface (`ξ = 0.81`) and 0.86 with a
  near-rigid one (`ξ = 0.99`): bulk damage 0.79 and 0.55 of it at an S–N slope of 4 where the
  friction range governs. Its friction work per revolution was 0.38–0.69 of the planar cycle,
  against 1.8–2.6 in the distributed model. On planar and flat paths (minor over major axis up
  to about 0.3) its ranges are at or above the distributed ones. The result is unchanged; an
  explicit `friction_model` keeps the chosen law without the warning. Cost of the distributed
  model on one thread: 1.0–1.3 times the direction-tied time on the shipped fatigue examples,
  about 4 times on the 66 kV template (substeps of 0.1 `κ_on`; see Changed for the faster
  kernel); with `"auto"` the largest damage
  of the shipped examples changes by at most 0.02 %, on an hour of the 66 kV template at 10 Hz
  it is 0.92 of the direction-tied value. Tests: tests/test_biaxial_friction_default.py.
- A bound option of the distributed friction model, `distributed_bound` in `compute_fatigue`
  (public and `cablexsec.analysis.fatigue`) and `wire_stress_field`, `bound` in
  `distributed_friction_history` and `distributed_wire_friction_stress`: `"signed"` (default,
  `b = ρ g + λ n` with the capstan term on the signed bending force of the wire, unchanged bit
  for bit) or `"uniform"` (`b = ρ g`, no capstan term, the same stress unit and onset). In
  planar full slip the uniform bound gives the linear Coulomb field `σ0 λ x` and the signed one
  `σ0 (C exp(λx) − 1)`, both spanning `σ0 λπ`, and the cycle work of the two forms differs by
  less than 0.04 % on the 66 kV template armour (tested). A capstan term on the total wire force
  (bending plus tension share) is not offered: the clamping `P1+P2` that scales `g` already
  holds the radial load of the tension share, which it would count twice.
- `cablexsec.analysis.fatigue.curvature_path_out_of_plane_ratio`: the largest distance of a
  curvature sample from the principal line through the origin over the largest curvature (zero
  for a planar path in any plane, `b/a` for an ellipse, one for a circle), and
  `PLANAR_PATH_TOLERANCE = 1e-3`, the planarity of `friction_model="auto"`.
- An anchored armour wire can be held by an elastic anchor instead of a rigid one, in every
  route that anchors a wire: the termination correction (`TerminationSpec(k_anchor_N_m=K)`,
  clamp and along-wire solvers, with or without a curvature field), the along-wire chain
  (`along_wire_history(..., anchor_stiffness_N_m=(K_start, K_end))`, `WireChain.build`) and
  the along-wire bending test that solves the beam with the wires (`AlongWireSpec(
  k_anchor_N_m=...)`); `anchored_wire_response` and `anchored_wire_field_response` take the
  normalised stiffness `anchor_stiffness = K R/(EA sin α)`. `K` [N/m] is the axial force on
  the wire end per unit axial displacement of the wire end at the anchor, per wire (the
  potting of an end fitting). The anchor node carries the spring in parallel with the
  friction of its half segment; `0` is a free wire end and `None` (default) or `inf` the rigid
  anchor on the unchanged code path, so existing results are unchanged bit for bit. The local
  analysis guide (Section 5, Step 6) derives a shear-lag estimate for a potted fitting, about
  `1e8` to `2e9` N/m per tendon (an order-of-magnitude estimate, not a sourced value). Checked
  against the closed form of a wire with a spring anchor next to a slip zone (anchor force, slip
  length and dissipation, rigid and elastic stick), the free-end and rigid limits, two
  independent kernels to round-off, the energy identity, the station Jacobian and the
  closed-cycle work of a bending test (doc/benchmarks.md, TA-V1 to TA-V6). The Sævik (2011)
  termination rows are reported over the stiffness range as a sensitivity study
  (`validation/scripts/check_saevik2011_anchor.py`), not fitted and not gated: from the rigid anchor to a free wire end the termination-corrected
  SV11-PLANE median stays 1.62 and SV11-GJ 1.80 (changes at round-off), the along-wire variant
  3.11 and 4.19 (changes below 5e-4). The end fitting sits 2.3 m before the bellmouth where the
  curvature is about 1% of its peak, so the wire next to it stays in stick and the anchor
  condition does not reach the stations; the over-prediction is a curvature-gradient effect.
  Section records of the sea-state batch carry the new key; records without it load as rigid.
- A friction law with a static/dynamic and a rate-dependent coefficient (`FrictionLaw`,
  `compute_mkappa(..., friction_law=, time_s=)`, `compute_fatigue(..., friction_law=, time_s=)`).
  Before, every contact pair had one rate-independent Coulomb coefficient. The law gives each
  wire (direction-tied model) or helix node (distributed model) a factor on its coefficient:
  `static_factor` until it slips, `dynamic_factor` while it slips and until it has stuck for
  `stick_time_s`, either order (`mu_s > mu_d` gives a breakaway peak, `mu_s < mu_d` velocity
  strengthening), times `R(v) = 1 + c ln(1 + v/v0) + v/v_eta` at slip rate `v`. The last term
  is a regularised Coulomb law `t = b sign(v) + eta v` with `eta = b/v_eta`, solved as a
  backward-Euler (Perzyna) return that is exact for each step (a bracketed Newton iteration
  with bisection that converges however steep the rate term is, and a return that does not
  converge is refused); `BendingWork.viscous_J_per_m`
  reports its dissipation and the work balance closes with it to round-off. The direction-tied
  kernel takes every option (NumPy reference and compiled kernel), the distributed kernel the
  static/dynamic option; the progressive model, the laid-core friction and the termination
  clamp increment refuse a non-neutral law, and so does the exported bending law (a Masing/Iwan
  law is rate independent). A law that depends on time needs the sample times and is refused
  without them. Neutral parameters reproduce every result bit for bit. `slider_history` runs
  the law on one spring-slider: breakaway peak, healing, steady logarithmic rate and the
  viscous loop area `pi eta omega x0^2` are tested in closed form. No rate law of armour
  friction is validated (the measured wire-on-tape loops above show no rate effect on the dynamic level).
- `compute_mkappa` can let the armour contact pressure follow the bending history:
  `contact_tension_history_N` sets the per-sample `P1+P2` from a tension history through the
  contact model (the histories `compute_fatigue` forms from `tension_N`), and
  `contact_pressure_Pa` takes the per-sample `P1+P2` of every structural armour layer. Before,
  one bending calculation held one contact pressure. The pressure moves only the friction bound
  of each wire's return map, with the slip state carried across, so no material-work term
  arises: a falling bound releases the elastic energy `A cos α (c0² − c1²)/(2k)` of a slipping
  wire as friction work, and a rising bound leaves a sticking wire unchanged. The stick and
  full-slip stiffnesses, the laid-core and ring contact loads and the wire-yield range check
  stay at the reference state (the first sample of a tension history). A history equal to the
  fixed pressure reproduces the fixed-pressure loop bit for bit, and the result returns the
  pressures used (`MkappaResult.contact_pressure_Pa`). New validation row MK-Tcyc: a tension
  cycle inside the bending cycles gives the fatigue path's friction stress (3.4e-16 of the
  moment) and closes the work balance (1.1e-15 of the friction work). `SectionLaw` and the bending-test simulator keep a
  fixed pressure (their leg solver evaluates trial curvatures without a sample time), and so
  does the exported bending law.
- The exported bending law can carry a slip scaling variable: `export_bending_law(...,
  slip_scale=True)` adds `BendingLawExport.slip_scale`, a `SlipScaleTable` with the law at a
  reference tension split into friction groups (one per armour layer, `laid_cores` for the core
  lay stage) and each group's scale `ρ_g = R_g/R_g,ref` of its full-slip friction moment over a
  table of tensions and, optionally, external pressures (`slip_scale_tensions_N`,
  `slip_scale_external_pressure_Pa`), with the single cap-weighted scale `s` and the derivatives
  `∂/∂T` and `∂/∂p_e`. The friction bounds of the direction-tied law are proportional to `P1+P2`
  at fixed stick stiffness, so a group's law at another state is the reference law with fixed
  element stiffnesses and yield curvatures times `ρ_g`, and under a changing state every element
  follows the return map with the new cap (`SlipScaleTable.moment`, `.law_at`,
  `.dissipated_energy`). New validation row MX-scale: the section law is homogeneous in the
  bound (4e-16), the group yield curvatures scale exactly (8e-14), and a tension cycle inside the
  bending cycles adds nothing to the fixed-tension residual of the Iwan law (ratio 1.02; with
  symmetric wire bounds the scaled law is the contact-tension history of `compute_mkappa` to
  1e-14). One scale for all groups is exact when they scale alike (66 kV template, tension) and
  misses the per-group law by up to 0.3 % (33 kV three-core), 12 % (Ménard) and 21 % (66 kV with
  external pressure). The JSON law with a slip scale is format `cablexsec.bending_law/2` (a new
  `slip_scale` object; version-1 fields unchanged); `SlipScaleTable.to_csv` writes the table.
  Torque is not a table variable, and the internal-ring slip of resolved strands is refused.
  Project files written before `BendingLawExport.slip_scale` existed still load: the project
  codec accepts a missing field that has a default. `export_bending_law` refuses
  `contact_pressure_Pa` and `contact_tension_history_N` as options.
- Reported comparison of the anchored-wire (clamp) solver with two published finite-element
  studies of one armour wire fixed at an end fitting under uniform curvature
  (`validation/scripts/check_anchored_wire_fe.py`, `tests/test_anchored_wire_fe.py`, digitised
  curves in `validation/paper_data/`; doc/benchmarks.md, AW-DONG25 and AW-ZT14; not gated). Dong
  et al. (2025) are reproduced at their verification case (156.4 against 156.9 MPa at a
  neutral-axis anchor, peak within 1.6 %); Zhu and Tan (2014) are not (1.70 against about 2.2
  times the free-field peak): their FE far field does not slip, and their analytical friction
  field breaks the Coulomb flow rule. The friction regime parameter of Zhu and Tan, not printed,
  follows from their Table 2. No solver change.
- An umbilical utilisation basis of the capacity envelope:
  `build_capacity_envelope(..., basis="iso_13628_5")` applies one utilisation factor `k_u` to
  every element of the section (allowable stress `k_u σ_y` of the armour wires, the conductor's
  0.2 % proof stress, screens and sheaths; allowable strain `k_u ε_allow` of polymers; the
  buckling screen), the form of the umbilical capacity curve in Skeie et al. (2012, Sec. 3.1).
  `ISO_13628_5_UTILISATION_FACTORS` holds the factors MecLim II (Sec. 3.5, p. 19) reports for
  the practice of API 17E / ISO 13628-5: 0.80 normal operation, 1.00 load-controlled and 0.75
  displacement-controlled installation, 1.00 abnormal operation; 0.80 is the default. The
  standard's own text is not reproduced: its element stress definitions and load categories are
  not in a public source and are not implemented. The envelope records its `basis`; the default
  `"power_cable"` (DNV-RP-F401 armour factor, MecLim II component factor) is unchanged.

### Deprecated

- Planned change: the default `friction_model` of `compute_fatigue` (public and
  `cablexsec.analysis.fatigue`) changes from `"direction_tied"` to `"auto"` in a later release.
  On a planar curvature path the two are the same, bit for bit; on a non-planar path the
  default will solve the distributed helix model: higher friction-stress ranges than the
  direction-tied cap under near-circular rotation, equal or lower ones on flat paths (see Added).
  Until then the default is unchanged and warns (`DirectionTiedFrictionWarning`) on non-planar
  paths; pass `friction_model` explicitly to keep the current behaviour.

### Changed

- `compute_fatigue` is 2.5–2.8 times faster on the direction-tied model, with every damage
  value bit for bit unchanged. One-hour sea state on the 66 kV template (20 000 samples, both
  armour layers, numba, one thread, `validation/scripts/benchmark_throughput.py`): all 284
  wires 0.73 s → 0.27 s (4 fibres) and 2.34 s → 0.84 s (32 fibres, 12.9 → 4.6 ns per fibre
  sample); 12 positions per layer 0.068 s → 0.027 s. The fixed fibres of a layer are counted in
  one compiled pass (`fast_rainflow.fibre_miner_damage`): each fibre history is reduced to its
  turning points while it is formed, the reversal scan feeds the three-point stack directly,
  and one count serves the unit and the termination stress-range factor; entries where the
  reference sum would raise are recomputed on the reference path in the former order. The
  stress field is assembled in one compiled pass (`fast_field.assemble_wire_field`, the NumPy
  operations in the same order); without numba the NumPy path forms the local bending stress
  once instead of twice. The distributed model is limited by its increment solver, as before
  (29.2 s → 27.5 s on all wires with 4 fibres).
- `SeaStateBatchOptions(workers=...)` and `cablexsec-batch --workers` have no upper limit
  (`MAX_WORKERS` is removed); the pool starts at most one worker per run, and the 16
  persistent numba cache slots of the workers stay as they were (a worker beyond them gets a
  temporary cache). On 48 one-hour runs the batch takes 42.6 s with 1 worker and 26.9 s with
  2 (107.6 s and 61.1 s before); the rest of the time at many workers is the start-up of each
  worker (about 2 s: imports and loading the compiled kernels).

- The laid-core and filler-profile contact loads follow the tension history by default:
  `compute_neutral_axes(..., core_loads="follow")` with `tension_N` or `contact_tension_N`, and
  `compute_mkappa(..., core_loads="follow")` with `contact_tension_history_N`; before, they were
  held at the first sample, which stays available as `core_loads="reference"`. Check CF-T
  (registered before the run): a tension cycle of 10–70 kN inside bending cycles now meets the
  slip-scaled exported law within 0.49–1.19 times its fixed-tension residual (target 1.25);
  with the loads held it missed by up to 20 % of the moment range.

- The default slip-scale table of `export_bending_law(..., slip_scale=True)` starts at zero
  tension, with the caps of the contact model there (zero without clamping, the clamping caps
  otherwise; row MX-group-0), so the scale runs to zero instead of ending at the lowest
  exported tension. An explicit `slip_scale_tensions_N` is used as given.

- CI runs the tests in parallel: the test matrix, the NumPy reference path and both coverage
  passes run on one pytest-xdist worker per core (`pytest-xdist` joins the `dev` extra).
  Every concurrent process writes its own numba cache: numba numbers a new cache entry from
  the index it last read, so two processes compiling one kernel for different signatures at
  once can overwrite each other's entries. `release/check_coverage.py --numprocesses N` and
  `run_validation.py --jobs=N` take a worker count; `--jobs` evaluates the independent row
  groups in worker processes and runs the three taxonomy groups concurrently. The coverage
  run and the validation report check run side by side in two jobs, and the required check
  "Coverage and validation report" passes only when both pass. The tests, the 95 % threshold,
  the kernel coverage pass, the rows, the report and its staleness check are unchanged.

- The rows that compare with the measured loops of Ménard and Cartraud (2023) are gated. The
  unreliable quantity is the source's 0.3 MPa clamping, a tuning parameter of its own FE model,
  not the measured loops. Until now BM1-loop used that 0.3 MPa as its input. It now identifies
  the clamping on the measured cycle work of range (a), the ±0.05 cycle the source calibrated on
  (190 kPa with the armour law), and predicts range (b): ordered RMSE 5.45 %, work 44.4 against
  62.3 J/m (−28.8 %), FAIL against the unchanged targets (RMSE < 5 %, work within 10 %). With the
  0.3 MPa it gave +11.8 % (reported in the benchmark register, not gated). BM1-ID (identified on
  range (b), five ranges predicted) is gated: FAIL on ranges (a) and (c) (+28.5, +26.2 %).
  BM1-loop-uniform, which gave the same numbers at uniform curvature, is removed. For a short
  time these rows were reported as INFO, "stated, not gated", on a broader reading that took
  the measurements to be unreliable as well. The register keeps the limits of the test: one specimen, end
  effects not investigated, table and figure disagreeing on equal-span ranges, and an
  independent FE reconstruction (Kwon et al. 2026) that does not match.
- The benchmark register states the free torsional stiffness of the Chae, Nam and Shim
  (2023) coiling cable as a sensitivity, not a validation row: nothing is measured, and the
  stiffness depends on the core lay. S-lay cores give 21–31 % less than straight cores, so
  the core lay must be stated with any torsional or coiling result.

- `read_cabledyn_sections` places the `Dec`/`Azi` tangents of a finite-EI line (any section
  with `EI > 0`) at their nodes, as CableDyn 0.4.2 and later write them: the node's own
  cubic-Hermite tangent. Every value was placed at the mid-arc of the chord between the
  neighbouring nodes, so an end node's tangent (the hang-off) sat half an element inside the
  line, and on a non-uniform mesh the interior tangents near a change of element length were
  shifted too. On the 128-element lazy-wave test run of CableDyn 0.4.2 (0.2 m elements at the
  hang-off) the curvature at node 2 departed from CableDyn's `Curv` by 52 % and at node 3 by
  15 %, so the read failed its curvature check where `Curv` channels were written near the
  hang-off; without them it returned a largest curvature 0.25 m from the hang-off 14.5 % high
  (9.59e-3 against 8.37e-3 1/m). Now all checked nodes agree to 2.5e-4. Chords of an `EI = 0`
  line stay at their mid-arcs. `run_sea_state_batch` takes the option as
  `SeaStateBatchOptions.tangent_placement`. The output files carry no version marker; `tangent_placement="chord"` reads
  finite-EI output of CableDyn 0.4.1 and earlier, the placement is recorded in
  `checks["tangent_placement"]` and the provenance, and a failed curvature check names the
  option. The test run `tests/data/cabledyn/lw128` is now CableDyn 0.4.2 output (its nodal
  tension recovery moves the mean sag-bend `Te` of how-to 10 from 1.75 to 1.33 kN); the v0.1.0
  run is kept as `lw128_v010`.
- Templates whose source describes a layer as a yarn serving now declare it as one. The Chae,
  Nam and Shim (2023) coiling cable's two yarn layers: full-slip EI 47.3 to 30.6 kN·m², stick EI
  876 to 860 kN·m², fixed-end EA 631 to 626 MN, solved torsional secant under the source's
  torque at pitch 1.8 m 106.5 to 89.5 kN·m², least armour surface stress under that torque
  −204.8 to −216.9 MPa. Thies et al. (2016) 30 kV outer PP yarn serving: fixed-end EA 328.3 to
  325.8 MN, free-end EA 125.7 to 123.2 MN, bending stiffness unchanged (it was already
  non-structural). Layers the source does not call a serving are unchanged, among them the 66 kV
  template's PPY beddings (the source's footnote names the material polypyrrole).
- The validation report's test-taxonomy lines record the passed count only: the deselected
  count is the rest of the suite, so a test added anywhere else marked the committed report
  stale without changing a gate. CI checks the committed report before the coverage run, so a
  stale report fails within about 15 minutes instead of after the 45-minute coverage run.

- Janocha et al. (2024) comparisons (66 kV template, gap R1b) are code to code: the source is a
  finite-element model that states no initial contact state. The Fig. 12b knee moments and stick
  slope are retired as targets: Fig. 12b gives about twice the Fig. 6 moment of the same model
  at 0.2 1/m and 50 kN, and its inset rises at a secant of 2,500–3,000 kN·m², above the
  1653 kN·m² plane-section bound of the published section. With the cores and filler profiles
  the Fig. 6 half-height is 0.38 / 0.37 kN·m (bounded / solved) against about 1.0 kN·m read
  from the figure. `doc/template_66kv.md` Section 4.1 and the benchmarks are rewritten
  accordingly.
- `MissingClampingStateWarning` now states that at low tension the friction moment and the
  bending hysteresis tend to zero without a declared clamping state, so a low-tension
  hysteresis is unreliable, and names the extrusion shrinkage among the declarations.
- Bounded core contact loads of the laid-core law: the inward resultant of a core (capstan load
  plus its share of the ring line force) is now reacted by its two neighbours, whose contact
  forces sum to the resultant over `sin(π/n)`, besides the ring share on the outer face. The
  earlier estimate put both parts on one contact and left out the reaction. On the 66 kV
  template at 50 kN the core load rises from 9.6 to 16.4 kN/m and the loop half-height with core
  friction from 0.19 to 0.25 kN·m (bounded; the solved route is unchanged). Results without
  `core_friction` are unchanged.
- The distributed helix friction model (`friction_model="distributed"`, and `"auto"` on
  non-planar paths) runs about three times faster on the 66 kV template. `compute_fatigue` on
  one thread, warm, an hour of the 66 kV template at 10 Hz (36 001 samples, both armour
  layers): 43.0 s before, 13.1 s after, against 3.2 s for the direction-tied cap (13.6 times
  before, 4.1 times after). Shipped fatigue examples: 1.14–1.59 times the direction-tied time
  before, 1.01–1.28 times after. All of the time was in the compiled increment solver: about
  1.28 million substeps of 0.1 `κ_on`, each with 3.8 Newton solves on average and several passes
  over the 556–580 helix nodes per solve. The substep rule, the equations, the convergence
  tests and the defaults are unchanged; a new compiled kernel solves each increment faster:
  Newton starts from the increment of the last substep (the substeps of a sample are equal
  steps, so this usually has the converged stick/slip pattern: 1.2–1.6 solves per substep), the
  factorisation of its Jacobian is kept between solves and eliminated from both ends towards
  the middle row, so a row that changes refactors only the rows between it and the middle, and
  the residual, bound and pattern of an iterate are formed in one pass. An increment is solved
  again from zero, as before, if that start fails. The previous kernel is
  kept as the reference: it runs without numba (`CABLEXSEC_DISABLE_NUMBA=1`) and the tests
  compare the two (tests/test_distributed_fast.py: planar, rotating, one-sided and full-slip
  paths, both bound forms, contact shape, pressure history, pressure factor and static/dynamic
  law, kept kinematics; the recorded values of the independent stick_check solver hold for
  both). Differences are round-off: wire stress at most 3.4e-15 of the largest, damage
  1.2e-15 (66 kV template) and at most 1.4e-12 relative (shipped examples, damages of order
  1e-12), energies 1e-15 of the largest, kept displacement and slip fields to round-off (both
  kernels fix the slide of a full-slip increment by the same rule, see Fixed). With a finite
  healing time of a friction law a node's heal and break-away events can move by a substep
  under any round-off change (on a 32-node helix with the uniform bound a relative change of
  1e-15 in the curvature moves the reference stress by 0.24 %; the kernels differ by 0.24 %
  there and by 4e-15 with the default nodes).

- The distributed friction model of the fatigue path accepts a constant stick modulus other than
  the layer's (one block of a thermal history, which recomputes `ξ` from its moduli) as the Yun
  coefficient `ξ = k/(E cos²α)` of that state. Before, any stick modulus other than the layer's
  was refused; a stick modulus that changes over the record still is.

### Fixed

- `export_bending_law(..., stick_support="annulus")` prepares its slip transitions and the
  laws of its slip-scale table with the selected stick support. Before, these took the
  default `"yun_stack"` while the exported backbones took the annulus, so the group laws
  missed the backbone at the reference tension (by 0.14 % of the moment range on the 66 kV
  template). The default is unchanged.
- The provenance of `compute_coiling` lists CH-CR as its only gate. It also named CH-EI, CH-P
  and CH-D, rows that were removed before 0.1.0 and no longer exist in the validation report.
- `read_cabledyn_sections` reads a section placed on a deck node from that node's channels
  alone: `CurvX`/`CurvY` on the components route, and `Ten`, `Twist` and `Torq` on every route.
  Before, every section needed the channels of both nodes of its element, so a station written
  at one node (the usual OUTPUTS request) could not be read without the next node's channels;
  where both are written, the values are unchanged. A section just off a node (a
  rounded arc length a few micrometres away) still needs both, and the error now names the
  node and its arc length. On the components route the twist and torque histories are kept
  at every section whose nodes write them; before, one section without `Twist` channels (a
  hang-off node, say) dropped the twist of all of them, and `checks["torsion"]` called the
  read twist-free although CableDyn's axes carry the twist.
- The documented residual of the exported Iwan bending law against `compute_mkappa` holds for
  cycles of one amplitude near full slip, about 0.1 % of the moment range. On nested irregular
  histories it is larger, and the documentation now says so. It peaks on reloading branches in
  the doubled (Masing) transition zone and grows with the capstan factor λ = μ |sin α|: about
  0.1 % of the moment range at λ ≈ 0.03, 0.3–0.4 % at λ ≈ 0.07 and 0.4–0.6 % at λ ≈ 0.09
  (0.9–1.2 % of the full-slip friction moment). These are the largest values over random
  turning-point histories on three cables. Outside that zone the residual returns to 0.01 %, so
  the wipe-out of closed cycles is unaffected. The law itself is unchanged.
- A constant curvature cycles nothing in the distributed helix model. A sample that repeats the
  last one under the Coulomb bound now keeps the state in both kernels: its outputs equal the
  last sample's bit for bit and it takes no substep. Before, the compiled kernel started such a
  sample from the increment of the last substep and converged to a drift of the Newton
  tolerance (2e-6 Pa per sample on the 33 kV template's inner armour at 0.01 1/m and 200 kN),
  counted as 1e-58 damage where the reference kernel gave 0. Both kernels also moved the
  segment forces by one ulp on a repeated sample (1e-69 damage on the outer armour), and the
  critical angle of such a damage was arbitrary. Under a friction law a repeated sample is
  still solved, since a node can heal while it sticks; the compiled kernel now starts it from
  a zero increment, as the reference does. Only histories with exactly repeated samples
  change: the repeated samples themselves, and the later ones at round-off.
- The capstan bounds of the compiled direction-tied and progressive kernels give `inf` past
  the floating-point range when the kernels run as Python, as they do compiled
  (`friction_law._expm1_or_inf`). Before, `math.expm1` raised `OverflowError` there. Without
  numba this made `compute_fatigue(..., friction_model="progressive", mu=1e6)` fail. The
  reference progressive history holds such a sub-element cap at 1e300 Pa, as the reference
  Papailiou bound does, so it sticks where the compiled kernel sticks: at `mu = 1e6` both
  give the damage of `mu = 3e4` on the probe history. Compiled results are unchanged.
- CableDyn deck reader mirrors CableDyn's record checks: a section header CableDyn
  does not know is refused with the deck line (was skipped silently), as are a
  record over 512 bytes without a comment, a NUL or non-ASCII whitespace
  character outside a comment, a subnormal number, and END CONNECTIONS rows
  CableDyn refuses (`none` or `-` torsion stiffness, zero `Ez`, a zero or
  parallel `Nx` at a restrained end, two rows for one end, an unknown line, an
  `EI = 0` line). Bytes that are not UTF-8 no longer stop the reader.
- On a line CableDyn solves in torsion the reconstructed section axes start at
  End A's torsion normal `Nx` (End B's on a line restrained at End B only), as
  CableDyn's `CurvX`/`CurvY` axes do; they started at the reference vector and
  stood 90 deg away on the coupled VolturnUS-S fixture `vu_torsion`, whose
  components now agree within 0.3 to 1.2 %. `frame="section"` is refused on such
  a line. An OpenFAST root holding the glue-code `<root>.out` beside
  `<root>.CD.out` was refused as two runs; the CableDyn file is read.
- `read_cabledyn_sections` refuses a standalone deck without `TMax` or with
  `TMax 0` (a static run, one row) and a standalone record that ends before
  `TMax` (a run that stopped early), naming the cause; an OpenFAST `.CD.out` is
  no longer held against the deck's `dtM` (OpenFAST rounds it to whole glue
  steps) or `TMax`. Malformed output rows, non-numeric profile cells and
  non-text files raise `CableSchemaError` naming the file and line instead of
  `ValueError`, `IndexError` or `UnicodeDecodeError`; NaN or negative curvature
  check tolerances, a non-integer `line_id` and non-numeric section arcs are
  refused.
- Fallbacks are an error or a warning, never silent (`tests/test_silent_fallbacks.py`).
  `fretting_regime.range_at_cycles` bisected on [1e-6, 1e6] MPa and returned the bound when the
  life lay outside it (1e12 Pa for a life shorter than the curve's at 1e6 MPa, 1 Pa for a NaN
  life); it refuses a life that is not finite and positive or outside its bracket. The
  wire-yield guard of `compute_mkappa` swallowed every `ValueError`, so a bound that could not
  be evaluated left no trace; it now warns (`ExtrapolationWarning`), and a cable without a
  yield-stressed armour layer, which has no bound, is skipped as before. The bending-test
  inversion returned its closest cached point as converged when it had no new point to try; it
  bisects the bracket first (a target inside a step a few ulps wide, where the
  interpolants round onto cached points, is resolved to the step) and raises
  `CableSolverError` with the miss only when no point is left. A kinematic history whose
  laid cores have no friction law held them to the cable axis silently; it warns and records
  it in the provenance.
- `compute_sheave` and the rig-test M-kappa loops ran their internal calls under
  `warnings.simplefilter("ignore")`, dropping a wire-yield or clamping warning about the
  caller's own curvature; each distinct warning is now relayed once
  (`provenance.relayed_warnings`).
- Adversarial inputs of the public API (`tests/test_robustness_inputs.py`): a friction
  coefficient so large that the capstan factor overflows (`mu = 1e6`) stopped the reference
  return map ("wire history exceeds floating-point range") while the compiled kernels held the
  wires stuck; both paths now give the stuck answer, and so does `compute_mkappa`, which raised
  on both (on the 33 kV template its loop at `mu = 1e6` equals the one at `mu = 100`). The
  critical fibre, wire and layer of `compute_fatigue` are the first of the values within 1e-12
  of the largest, so a round-off difference between the kernel paths no longer moves them (63
  deg on one, 243 deg on the other, at equal damage). `compute_thermal` refuses a negative
  current, temperatures below absolute zero and a core count that is not a positive integer
  (`n_cores = 0` divided by zero), and so does `thermal_network` (a NaN ambient built a network
  of NaN temperatures) with its steady, transient and matrix states (negative currents, ambients
  below absolute zero); `export_bending_law` refuses a non-integer `n_points` (was numpy's
  `TypeError`). A layer's schema error names the layer, its index and the file instead of the
  union of layer kinds. `read_series_csv` refuses a file that is not UTF-8 with
  `CableSchemaError` (was `UnicodeDecodeError`) and skips rows of spaces or separators only;
  both CSV readers refuse a cell that is not a decimal number (`float` alone took `1_0` as 10).
  `SeaStateBatchOptions` checks `n_fibres`, `chunk_rows`, `mu`, `exposure_years` and
  `design_fatigue_factor` before any run is read, and `SeaStateRun` its `line_id`.
- The series shear stack of the armour stick coefficient ξ (`xi_for_layer`, Yun et al. 2020)
  stops at the layer's support. Walking inward, it adds each concentric cylindrical layer with
  a modulus (interstitial fillers still skipped) and stops at the first helical layer inside and
  at the laid power cores; no layer of an offset core is in it, and a single core on the axis
  keeps its concentric insulation (`yun_shear_stack` returns the layers). Before, it counted
  every layer inside the armour: the insulation of the offset cores of three-core cables and,
  in flexible pipes, the pressure sheath under the steel pressure armour. ξ before → after:
  Zeidan 2025 0.009 / 0.016 → 0.832 / 1.000 (EI_max 12.0 → 311.1 kN m²); Sævik 2011 tensile
  armours 0.52 / 0.51 → 0.88 / 0.89; Witz 1996 0.141 / 0.138 → 0.422 / 0.466; Ménard 2023
  0.208 / 0.248 → 0.686 / 0.888 (EI_max 59.1 → 189.8 kN m²); IEA 66 kV 0.775 / 0.857 →
  0.934 / 0.992; the 33 kV and 220 kV three-core cables, Thies 2016 and Chae 2023 likewise; the
  inner armour of the single-core 33 kV cable and of CIGRE TB 880 is unchanged, their outer
  armour becomes 1 or 0.985. GJ, EA and the full-slip EI_min do not change. The rule, the
  re-evaluated rows and held-out predictions were registered before the run
  (doc/benchmarks.md, "Yun shear stack cut at the support"); no band or target changed. Z-EI
  FAIL → PASS and SV11 (both diagnosed on, not independent): SV11-PLANE 1.62 → 2.17 (sectional
  1.00 → 1.19, 12 of 14), SV11-GJ 1.80 → 2.07 (1.24 → 1.27), both still FAIL; Z-ID still FAIL
  (P0 now identifiable, moment range −33 to −46 %). Held out: WITZ-ID 300-bar energy −14.2 →
  −12.8 % (still FAIL on the width), BM1-loop work +8.8 → +11.8 % (stated, not gated; its
  registered 10 % target now fails), BM1-ID (a) +26.0 → +28.5 %; each as predicted. The ring
  stack of a core's wire screen (`compute_core_screen_fatigue`) stops at another resolved wire
  screen inside, the same rule (no packaged cable changes). An armour on the armour inside it
  now has ξ = 1: the distributed helix model (`friction_model="distributed"`) takes that rigid
  interface with the along-wire chain's `RIGID_K_HAT` instead of refusing it, while
  `friction_model="auto"` and the frictional heat keep the direction-tied cap for it as before.
  `SectionLaw.from_cable(..., distributed_max_increment=0.02)` substeps the distributed law
  more finely than the fatigue default (0.1), because the test solver bisects along legs: on
  the Ménard cable in three-point bending the stiffer stick left a sampling residual of 8.5e-8
  at 0.1 (2e-9 at 0.02). The README and quickstart outputs, which had drifted before this
  change (peak 548 N m and 219.8 J/m printed against 541 N m and 212.0 J/m computed), are
  regenerated.

- `run_sea_state_batch` with `workers > 1`: each worker process writes a numba cache of its own
  instead of sharing the caller's. numba numbers a new on-disk cache entry from the index it
  last read and saves the index before the data, so two workers compiling one kernel for
  different signatures at the same time could leave the index pointing at the other's machine
  code, which a later process would load. Worker caches are slot folders `slot-<i>` under
  `cablexsec/numba-batch` in the user cache directory (`CABLEXSEC_BATCH_CACHE_DIR` overrides
  it), kept for later batches. Each worker locks its slot itself for as long as it runs (so
  the slot stays taken even if the calling process ends first), a batch beside another takes
  the next free slots, and a worker without a free slot or a writable folder gets a temporary
  cache. Results are unchanged, and runs go to whichever worker is free, as before.

- An interface of the radial section is open when its contact carries no line force, as the
  contact solver decides it (`RadialSectionResult.interface_open`, `open_interfaces`); the
  how-to recipe and the coiling check counted gaps above 1e-9 m. A closed contact reports
  the round-off of the linear solve as its gap: about 1.5e-10 m on two interfaces carrying
  1.1 MN/m of the 66 kV template at 100 kN and a sealed 2 MPa, within the solver's own
  complementarity tolerance in metres (2e-10 to 4e-10 m there). macOS runs crossed 1e-9 m and
  printed "open gaps 1" against the page's 0.

- `SectionLaw.from_cable` reads the cable's own materials (its `materials:` block) when the law
  is built and every time it is evaluated. Outside `simulate_bending_test` it read the library
  instead, and a layer whose material the library lacks silently dropped out of the stiffness
  (the Zeidan cable: a small-curvature secant of 4.48 instead of 6.99 kN m²).
- The public 66 kV template (`iea_task49_66kv.yaml`) and its derived 300 mm² section model the
  core screens as the source's section model does (Janocha et al. 2024, Table 3), not as solid
  copper annuli. Table 1 labels the 2.00 mm conductor screen copper tape and the 3.15 mm
  insulation screen copper; read as solid copper, the insulation screen alone held 602 mm² of
  copper per core and the cable weighed 76.33 kg/m against the published 55.76 kg/m
  ([IEATask49] Table 13; 547 N/m in air, the source's Table 5), +36.9 %. Table 3 merges the
  conductor screen into the 630 mm² conductor body and the insulation screen into the XLPE
  insulation. The layers `cu_conductor_screen` and `cu_wire_screen` become `conductor_screen`
  (loose, semiconducting, XLPE properties), `insulation_screen` (semiconducting, XLPE
  properties, carries load with the core) and `cu_tape_screen` (a loose 0.10 mm copper tape of
  assumed thickness, the metallic screen of the electrical and thermal analyses). Against the
  published values: mass 55.41 kg/m (−0.6 %; 300 mm²: 40.45 against 36.66 kg/m, earlier +55 %),
  EA 638.5 MN (−3.0 %, was 636.8), full-slip EI 21.74 kN·m² (−49 %, was 20.98; the source's own
  figures disagree on this value and no component bending of its section reaches 42 kN·m²),
  armour no-slip EI 1215 kN·m² (was 1260; the insulation screens add shear compliance to the
  armour support). The semiconducting screens are thermal resistance: the conductor reaches
  95.3 °C at 1093 A (88.9 °C with the copper annuli), and the solved armour contact at 50 kN
  rises (Fig. 6 half-height 0.115 against 0.081 kN·m armour only). The energised tables of
  doc/template_66kv.md Section 4.2 keep the earlier values as a record, with the regenerated
  reported state; benchmark TQ6 now differs by 1.5 % (band 1 %, FAIL), because the
  fixed-radius model now carries the insulation screens that the solved section already did.

- The capacity documentation states the copper plastic-limit mechanism: the conductor's 0.2 %
  proof stress at its extreme wire fibre, on the strand basis of its bending stiffness, is a
  component limit of the envelope (the `yielding` mode of the conductor layer), separate from
  conductor fracture. The 66 kV template page no longer says the envelope lacks it (it governs
  the template's capacity, Section 4.6).
- The interstitial filler of a trefoil bundle twists as separate lobes with their own warping,
  not about the cable axis. The solved section added the filler's polar moment about the cable
  axis to the twist rigidity, as if the filler were bonded to the ring with no warping, although
  it touches the cores and the ring through frictionless contacts that carry no axial shear and
  the three outer interstices are disjoint. `saint_venant_rigidity` (in
  `cablexsec.mechanics.trefoil_section`) solves the warping of the filler lobes on the section
  mesh; cores (about their centres) and bonded ring layers (about the cable axis) are unchanged.
  The filler term falls from 7.9 to 0.32 kN m² on the Chae, Nam and Shim (2023) cable, whose free
  torsional stiffness at the source's twist of 0.125 rad/m (unwinding) falls from 89.5 to
  81.9 kN m² at an armour pitch of 1.8 m and from 58.1 to 50.5 kN m² at 3.0 m; and from 3.6 to
  0.14 kN m² on the Su et al. (2026) 35 kV cable, whose torsional stiffness with the ends fixed
  axially becomes 199.5 / 177.0 kN m² (clockwise / anticlockwise; FE 209.5 / 201.2, test
  209.8 / 201.3; previously 203.0 / 180.5). The band of that anticlockwise check is widened
  from 12 to 13 % and stated. New validation row TQ-SV checks the warping solver against the
  series solution of a rectangle and the polar moment of a mirrored annulus sector.
- `export_bending_law` keeps the stick stiffness at every tension. Its geometric curvature grid
  started at `1e-4 κ_max` whatever the tension, so a slip onset below that floor (66 kV template,
  `κ_max` 0.4 1/m: outer armour 7.3e-6 1/m and inner 2.3e-5 1/m at 10 kN) was inside the first
  chord, and the law started partly or fully slipped: stick stiffness 5.80e5 instead of the
  section's 1.26e6 N m² at 10 kN (1.255e6 at 50 kN). With `slip_scale=True` the default reference
  is the smallest tension, so every scaled tension inherited the softened group laws (secant
  `M/κ` of the scaled law 0.46–0.65 of `compute_mkappa` below full slip at 50–200 kN). The grid
  now extends below its floor at the same ratio until its first point lies under half the
  smallest first-slip curvature (the neutral-axis onset times the compression-side factor
  `m(λ)`, and the smallest sub-element cap of the uniform progressive density), and carries the
  onset and full-slip curvature of every armour layer and of the laid cores at every exported
  tension and at the slip-scale reference. On the 66 kV template at 10–200 kN the exported and
  the scaled laws start at the section's stick stiffness to round-off and match `compute_mkappa`
  between grid points within 5.2e-4 of the moment; the core, progressive, pressure-factor and
  solved-contact exports start at `EI_max` too. `kappa_1_m` now holds more than `n_points`
  points (the base grid is unchanged); the linear spacing gets one stick point and the slip
  points, and warns when a transition is narrower than its step; a law that still misses the
  stick stiffness warns. The exported laws of the validation and benchmark rows (MX-1, MX-2,
  MX-scale) do not change at their printed precision.
- The sea-state batch takes the default armour friction model of `compute_fatigue`:
  `SeaStateBatchOptions.friction_model` is `None` by default (was an explicit
  `"direction_tied"`), so the batch and `cablexsec-batch` follow the planned change of the
  default and warn with `DirectionTiedFrictionWarning` on non-planar records, which they never
  did. The default is still `"direction_tied"`: results are unchanged, bit for bit, and the
  manifest and the assessment digests record the model the default resolves to, so they are
  unchanged too (new `cablexsec.analysis.fatigue.DEFAULT_FRICTION_MODEL`). Warnings of the
  worker processes (`workers > 1`) were shown on the workers' standard error only; they are now
  issued again in the calling process.
- `friction_model="auto"` warns when it keeps the direction-tied law on a non-planar path
  (`FrictionModelFallbackWarning`, once per layer, from `compute_fatigue` and
  `wire_stress_field`): a rate-dependent friction law, a rigid interface (`ξ ≥ 1`) or a stick
  modulus that changes over the record. Before, only the provenance limitations recorded it.
- `curvature_path_out_of_plane_ratio` (the planarity test of `friction_model="auto"` and of the
  default-change notice) judged the out-of-plane distance against the largest curvature, so a
  static bend hid cycles normal to it: a static 0.05 1/m with ±4e-5 1/m normal cycles was 8e-4
  out of plane (planar) and `"auto"` took the direction-tied law, whose cap follows the static
  bending direction. The distance is now judged against the smaller of the largest curvature and
  the largest distance from the mean curvature, the latter floored at 1e-2 of the largest
  curvature (so a nearly constant curvature written with six significant digits, each component
  within 5e-6 of the largest, stays planar at 7.1e-4 or less): that path is 0.08 out of plane,
  with ±4e-4 1/m cycles 0.8. Paths without a static offset (every bundled check: planar
  paths, centred ellipses and circles) keep their ratio; a planar path with a static offset in
  its plane stays planar. Over the 1 203 tests that reach the planarity test and the shipped
  fatigue examples and tutorials, no path other than the new checks changes its verdict.

- `read_cabledyn_sections` reads runs whose static solve refined the mesh of a finite-EI line
  (`adaptive_mesh`, `tensile_safety` or CableDyn's automatic refinement). It rejected them with
  "mesh of line … differs from the deck sections": `.static.out`, `.elements.out` and the
  per-line files list every node of the refined mesh, while the node channels name the deck
  nodes. The current CableDyn refines the 24 deck elements of the test deck `lw24.dat` to 43, so
  that run could not be read. The reader now locates the deck nodes among the mesh nodes by the
  `DeckNode` column of `.static.out` or the `# DeckNode` line of `.Line<L>.p.out` (failing both,
  by their arc lengths in `.elements.out`), reads the node channels at the deck nodes and the
  positions and segment tensions on the refined mesh, and records the mesh in
  `checks["mesh"]`. A deck that does not match the output is still rejected: the files must
  list the same number of nodes, every `DeckNode` numbering must name the deck nodes in order
  and agree with the others, and the deck nodes must lie at the arc lengths of the deck sections
  in `.elements.out`. Without `.elements.out` (no placement of the added nodes) the positions are
  read at the deck nodes, `tension_source="auto"` takes the node channels and
  `tension_source="segments"` or chord tangents are refused by name. `adaptive_mesh` without
  `.elements.out` is no longer refused: the files show whether the mesh was refined. Real
  CableDyn 0.4.2 output of the refined run is in `tests/data/cabledyn/lw24r.*`; from the refined
  positions the curvature meets every `Curv` channel within the default 5 %.
- `read_cabledyn_deck` reads the LINE TYPES tokens of CableDyn 0.4.x: `GJ|K` and `GJ|K|Bt`
  (torque–tension coupling and torsional damping, CableDyn 0.4.0) in the `GJ` column, and
  `EI|Bb`, `EI|-zeta|f` and `EI|-zeta|f1|f2` (bending and Rayleigh damping) in the `EI` column.
  It rejected them as "not numeric", so no deck using them could be read. The line type keeps
  the numeric `EI` and `GJ` and the extra parts as CableDyn resolves them
  (`bending_damping_Nm2s`, `mass_damping_1_s`, `torque_tension_coupling_Nm`,
  `torsional_damping`, `polar_inertia_kg_m`, and the columns as written in `ei_token` and
  `gj_token`), with CableDyn's checks (`0 < ζ < 1`, positive frequencies, damping and coupling
  only on a finite-EI type, `K² < EA·GJ`). The tables are now read by position, as CableDyn
  reads them, instead of by header name: a row without a number token is a header or units
  row, and the token count selects the row form. An 11-column LINE TYPES row is the 10 columns
  and the VIV `Cl`, so a header naming its last column `GJ` no longer turns `Cl` into a `GJ`
  (CableDyn reads `GJ` only from the 14-column row), and stock-MoorDyn headers (`Mass/m`,
  `Cd Ca CdAx CaAx`) read. END CONNECTIONS `TorsStiffness` `Free`, `Zero` or `0` now leaves the
  end free in torsion (any token but `none`, `-` and `0` restrained it, so a deck with `Free`
  was refused for want of `Twist` channels), `EndA`/`End_A` name End A, and the restrained ends
  follow the anchor-first swap (`CableDynLine.torsion_restrained_ends`). A finite-EI line from
  a `Fixed` point to a rod end is swapped as CableDyn swaps it, an `END` row closes the OUTPUTS
  list, a quoted name may hold spaces, exponents may be written with `D`, and a duplicate line
  type or line id is refused. A line solved in torsion whose type couples torque and tension
  twists as it stretches, so `read_cabledyn_sections` needs its `Twist` channels even when only
  one end is restrained, and `section_channels` lists `Twist`/`Torq` for a line restrained at
  either end. `tests/data/cabledyn/lw24g.*` is a CableDyn 0.4.2 run of a deck with these
  tokens.
- CableDyn reader, remaining differences from CableDyn's deck reader:
  - `EQUIVALENT BUOYANCY` (also `EQUIVALENT SECTIONS`, `BUOYANCY SECTIONS`) was ignored, so a
    line type showed the `Diam` and `MassDenInAir` of its LINE TYPES row, not the values CableDyn
    ran with. As in CableDyn, a row now replaces the diameter and sets the mass to
    `rhoW π D²/4 + w/g` (deck `rhoW` and `g`); `line_types_diameter_m`, `line_types_mass_kg_m`
    and `equivalent_submerged_weight_N_m` keep the row's values. CableDyn 0.4.2 gives
    byte-identical output for the `lw24` deck with the row `buoy 0.30 -100.0` and for the deck
    with `buoy` written with this diameter and mass. Its checks are mirrored (three columns, a
    known type, one row per type, `D > 0`, a non-negative mass).
  - Records are cut and split as CableDyn cuts and splits them: `--` starts a comment at the
    start of a record or after a separator (a LINES row ending in `-- comment` was refused for
    its column count), a record holding `---` is a section header named by its other
    characters, a byte-order mark is dropped, a section header met again continues the section
    (it was refused as a duplicate), and a token opening with a quote runs past its closing
    quote to the next separator. `#` and `!` still cut a record anywhere, inside quotes too, as
    CableDyn does (its `doc/options.rst` says so for file paths). OUTPUTS rows split on spaces,
    tabs and commas with the quotes dropped, and only an unquoted `END` closes the list (CableDyn
    reads a quoted one as a channel name).
  - LINE TYPES rows with a negative `Cd_n`, `Cd_t`, `Ca_n` or `Ca_t`, or a 14-column row whose
    `GAs`, `GJ`, `Irt` and `Irn` are neither all zero nor all positive, are refused, as by
    CableDyn.
  - A line restrained in torsion at one end only is solved in torsion by CableDyn only when
    every section gives `GJ`, End B is `Fixed`, a dynamic run is force-blended and a restrained
    End A is on a `Fixed` rod's end or a Rigid6 body if on either; otherwise it runs as without
    the torsion columns. `CableDynLine.torsion_solved` and `torsion_note` follow these rules (the
    deck's BODIES and RODS rows are read for them), `section_channels` lists `Twist`/`Torq` only
    on a solved line (CableDyn refuses them on any other), and `checks["torsion"]` records the
    result. A solved line restrained at one end without torque–tension coupling twists in the
    dynamics (torsional waves of its polar inertia, the roll of the restrained end's vessel or
    body), so a dynamic run of it is now refused without its `Twist` channels, where it was
    read twist-free: `tests/data/cabledyn/lw24k.*`, the `lw24g` deck with `K = 0` run by
    CableDyn 0.4.2, twists by up to −1.7e-3° in 1 s (0.18° in a 30 s run). Its statics stay
    twist-free and are read without them.
  - The anchor-first swap of a line from a `Fixed` NodeA to a `Free` or `Connect` NodeB applies
    only when NodeA is not above NodeB, as in CableDyn; a weight hung from an overhead point
    keeps its written order. A line end on a rod fixed to a body is a point of that body, and a
    zero-length rod is the point it collapses to.
- `run_sea_state_batch` compares the deck's `GJ` and torque–tension coupling `K` with the
  section's lay torsional stiffness `K_tt` and coupling `K_et` (on a 14-column LINE TYPES row;
  the check compared `EA` and `EI` only). `GJ` must lie within `torsion_rtol` (new option,
  default 25 %) of `K_tt`, and the coupling ratio `K/sqrt(EA GJ)` within `torsion_rtol` of
  `K_et/sqrt(EA_fixed K_tt)`. A mismatch stops the batch, as one of `EA` or `EI` does, unless
  `allow_property_mismatch=True`, and the manifest records both values and the ratios. The
  tolerance is wider than `property_rtol` because `K_tt` leaves out the components' own torsion
  and the radial relaxation of the layers.
- `read_cabledyn_sections` closes every output file it reads. The per-line `.p.out` and
  `.t.out` readers were left open after a read (and after a failed one) until garbage
  collection, which raised `ResourceWarning`. The files of one run must now also end on the same
  row: a per-line file with more or fewer rows than the main table is rejected ("different row
  counts"), where before the extra rows were dropped when the chunk boundaries hid them.
- `read_cabledyn_deck` reads the OPTIONS record forms of CableDyn: `value keyword [commentary]`,
  positional records with the model first and the keyword after the numbers
  (`uniform 0.0 0.6 0.0 current` was read as a keyword `0.0` with the value `uniform`), the
  keyword-first `dynamic_solver` row, and a ` - ` description. The last record of a keyword
  wins, as in CableDyn (the first won), and the aliases `gravity`, `WtrDnsty`/`water_density`,
  `water_depth` and `dt` set `g`, `rhoW`, `WtrDpth` and `dtM` (they were ignored, so a deck
  that set the water density as `WtrDnsty` got the default 1025 kg/m³ in the hydrostatic
  pressure).
- `run_sea_state_batch` checks and digests `cable_source` before it reads any run; a missing
  file failed only after every section of every run had been computed.
- The global–local guide (Sections 1, 2, 2.1 and 7), `ARCHITECTURE.md` and the CableDyn reader
  describe CableDyn 0.4.x: node tension, curvature and bend moment recovered from nodal
  equilibrium (since CableDyn 0.2.0), the signed section-axis components `CurvX`/`CurvY` and
  torsion of lines restrained at one end (since 0.4.0), and the node tangent of finite-EI lines
  in the `Dec`/`Azi` channels (since 0.4.2; see Changed). The `compute_mkappa` docstring states that
  `tension_N` is the true wall tension, as in `compute_fatigue`.
- The slip of the distributed friction model over a full-slip increment (every helix node on its
  bound) is now unique. The equations fix the forces, the tractions and `u − p` there, but not a
  slide common to the displacement `u` and the slip `p` of all nodes; the solver left one node
  exactly on its bound, chosen between candidate nodes at round-off, so the kept slip field
  (`DistributedFrictionHistory.kinematic_field`) and the armour slip of
  `kinematic_history(..., friction_model="distributed")` (`slip_m`, built from `p`; `slipping`,
  from the step slip) could move with any round-off change. On a 32-node helix in full slip a
  relative change of 1e-15 in the curvature moved the slip by 12 % of the largest step slip
  (uniform bound), and the pitch-mean slip jumped by up to 2.7 % of the step slip from one
  full-slip step to the next. The increment now takes the slide that gives the step slip a zero
  pitch mean, or the admissible slide nearest to it (every node keeps slipping in the direction
  of its traction): a uniform curvature puts no net axial force on a wire over a pitch and slides
  no wire as a whole, the convention of the pointwise laws in `kinematic_history`, which keep the
  pitch mean of the slip over a step in which no station sticks. Partial slip is unchanged (the
  stick nodes fix the slide). Measured on the 66 kV template with `kinematic_history`
  (`friction_model="distributed"`, planar and rotating bending at 0.01 and 0.05 1/m, 121 and 601
  samples, 0–100 % of the samples in full slip): the armour slip changes by at most 4.9 µm, 0.3 %
  of the station slip amplitudes of 0.3–2.0 mm; no `slipping` flag changes; the pitch-mean slip
  no longer moves over full-slip steps in planar bending (it moved by up to 0.024 µm per step);
  wire stresses and friction work change by at most 1.7e-15 relative (round-off). The Menard
  2023 cable does not reach full slip in these histories and is unchanged. No validation row
  and no documentation example output changes (the examples use the direction-tied law). Tests:
  tests/test_distributed_slide.py.

- Provenance of the default armour coefficient `mu_on_hdpe = 0.20` (and `mu_on_steel = 0.20` of
  `steel_saevik2011`); the values are unchanged. The source is Dai, Sævik and Ye, Marine
  Structures 55 (2017) 137–161, Sec. 4.3.1, p. 156 (cited as Sec. 4.3 before): an estimate
  between anti-wear tape and inner armour and between two steel armour layers "at 20 MPa
  internal pressure", quoted from Sævik (1992). The interface is an anti-wear tape, not HDPE,
  and the 20 MPa is an internal pressure; the contact pressure is 2–4 MPa (Dai, Sævik and Ye
  2018, p. 428), where the measured dynamic coefficient of armour wire on in-service tape is
  0.32, 0.20 and 0.18 at 1, 4 and 8 MPa.
- The documentation said that the direction-tied and distributed friction laws give the same
  stress ranges under biaxial bending ("within 10 %", "fatigue is not affected"). That holds for
  the template interface from about four times the slip onset; on a near-rigid interface the
  direction-tied ranges on a circular orbit are 0.85–0.97 of the distributed ones from 1.5 to 8
  times the onset. The local analysis guide (Section 9, with the measured table), the concepts
  page and the notes of `wire_slip_history` and `thermal_coupling` now give the measurements.
- The pitch mean of the direction-tied friction stress is documented: its bounds integrate the
  capstan growth from the neutral axis (zero friction stress there), so in planar full slip the
  stress `σ0 (exp(λx) − 1)` has the pitch mean `σ0 (sinh(x₀)/x₀ − 1)`, `x₀ = λπ/2`, about `λπ/12`
  of the peak tensile friction stress (1.1 % on the 66 kV inner armour, 0.054 MPa), while the
  periodic field of a uniformly bent pitch, as in the distributed model, has zero mean (tested).
  The offset is kept: a zero-mean condition couples the wires, which the independent
  spring–sliders of the law do not, and a uniform shift would move wire stresses out of their
  own bounds. Removing it would leave the moment unchanged and change the largest per-wire
  stress range by less than `1e-4` (planar, one-sided and rotating cycles); it raises the mean
  stress of every wire by the offset.
- `anchored_heat_profile` documents that its anchoring ratio is solved with a constant friction
  bound while the sectional heat it multiplies carries the signed capstan bound. On a uniformly
  bent section the two bounds give cycle works within 0.25 % (66 kV template armour, 1.2 to 32
  times the slip onset); near an anchor, where the mean wire force reaches about `0.85 √a` bounds
  per radian, a capstan term would move the local bound by up to `λ 0.85 √a`, which the
  constant-bound solver does not resolve. A capstan bound breaks the translation invariance of
  its exact chain projection, so the solver is unchanged.
- The exported bending law no longer claims to follow `compute_mkappa` exactly. With the signed
  capstan bound the slip interval of a wire is asymmetric (the falling bound is the rising one
  times `exp(−λψ)`), which no Masing element carries; the Iwan law misses the section law's loops
  by about 0.1 % of the moment range on bending cycles near full slip (0.08–0.26 % on the 66 kV,
  Ménard and 33 kV three-core templates), and by 0.02 % at μ = 0.02. The provenance of
  `export_bending_law` and `cabledyn_bending_law`, the module notes and the global–local guide
  say so; the law itself is unchanged.
- The frictional heat of `compute_thermal_fatigue` (`frictional_heat_W_m`, `pi2` and
  `friction_temperature_rise_K` of every block) is now the dissipation of the distributed
  helix friction law, whatever friction law the fatigue uses. It was the work of the
  direction-tied cap, which turns with the bending direction and under rotating curvature
  dissipates too little: on a circular orbit 0.16 of the distributed work at twice the slip
  onset and 0.57 at large amplitude (orbit over planar work `π (sinh x₀ − λ)/(4 λ cosh x₀)`,
  `x₀ = λπ/2`, against `π/4` for the distributed law, now tested). Planar records change by
  less than 3 % from twice the slip onset; on the synthetic 66 kV record of the manual the
  largest block heat rises from 0.57 to 0.77 W/m with the signed capstan bound below
  (doc/template_66kv.md Section 4.2). Stresses and damage are unchanged. A
  layer with `ξ = 1` keeps the direction-tied work, and the provenance records it
  (`thermal_coupling.record_friction_work`).
- The capstan term of the armour friction bound is signed, as in Papailiou (1997),
  Eqs. 11, 13-15 and 21, which use the signed helix angle: a rising wire stress is bounded by
  `σ0 (exp(λψ) − 1)` and a falling one by `−σ0 (1 − exp(−λψ))`, `λ = μ |sin α|`
  (`wire_slip_stress_bounds`). Before, the tension bound was applied on both sides, as if
  a wire whose force falls pressed harder on its bed. A full reversal of a slipping wire now
  spans `2 σ0 sinh(λψ)`; the peak tensile friction stress, and so the yield and capacity
  checks on the tension side, are unchanged. The fix applies to the direction-tied,
  progressive, distributed (`b = ρ g + λ n`) and along-wire laws, the tape and laid-core
  laws, the station model of `compute_mkappa_papailiou` and the monotonic stress
  snapshots. The direction-hold threshold is now `f m(λ) κ_on`, `m = 1 − 3λ²/8 + O(λ³)`,
  the compression-side first slip, so that no wire slips below it.
- Size of the correction: the former bound overstated the full-slip extreme-fibre friction
  stress range by `2/(1 + exp(−λπ/2))`, +2.8 to +6.7 % for the bundled power-cable
  templates (`λ` 0.035 to 0.085), and the full-slip loop work by about `(π − 2)λ/2`
  (+6.5 % at 35°, μ 0.2). The bulk damage of the bundled templates falls by 0 to 16 % (the
  former values were 0 to 19 % high): no change while a layer sticks, the largest change
  once the friction range governs the bulk range. Below about three times the onset
  curvature the compression side now slips earlier and a loop can dissipate more.
- Validation rows (VALIDATION.md): BM1-loop and BM1-loop-uniform pass (ordered RMSE
  3.16 % to 2.71 %, cycle work +12.9 % to +8.8 % against the unchanged 10 % target);
  SV11-PLANE and SV11-GJ move closer to the measurements and still fail; WITZ-ID moves
  slightly further (300-bar energy −12.6 % to −14.2 %, width still failing), with the
  initial pressure of `witz1996.yaml` re-identified (1.037 to 1.071 MPa); the
  laid-core closed form of row CF is the signed one. Later changes in this release supersede
  the BM1 and WITZ values: BM1-loop now identifies its clamping on the measured cycle work and
  fails, BM1-loop-uniform is removed (see Changed), and the WITZ-ID 300-bar energy is −12.8 %
  (see the shear-stack entry).
- `full_slip_curvature` takes the bound of each wire's side; the station slip fraction of
  the Papailiou diagnostic uses the same signed intervals as the moment.

### Known limitations

- Compact, solid-filler three-core sections (gap G8, Z-ID): the stick branch is too stiff
  and the slip branch about 3.5 times too soft against the Zeidan (2025) loops. With rope
  fillers (Ménard and Cartraud 2023) the full-slip stiffness is right (BM1). The error is
  conservative for curvature-driven quantities (armour stress ranges, fatigue from
  curvature) and not conservative for the section moment and the loads on interfaces
  (bend stiffeners, hang-offs, contact and friction forces inside the section). Eight
  mechanisms tested with source inputs did not close it (doc/benchmarks.md, "Known
  limitation: slip-branch stiffness of compact sections").
- The termination-corrected (anchored-wire) armour stress is an upper estimate that the
  near-termination measurements do not support (SV11-PLANE median ratio 2.17, SV11-GJ
  2.07); the sectional result is closer to them (median 1.19 with 12 of 14 load cases in
  band; 1.27 for SV11-GJ). Both rows fail.
- The other measured comparisons that miss their registered targets are BM1-loop, BM1-ID,
  Z-ID, HU-3PB and WITZ-ID; they are reported as failed in
  [VALIDATION.md](https://github.com/SMI-Lab-Inha/CableXSec/blob/main/VALIDATION.md)
  and their targets are not relaxed. BM5 is partial, HU-uniform not comparable and BM4 not
  validated.
- The default armour friction law of `compute_fatigue` stays `"direction_tied"`. On a
  non-planar curvature path its friction-stress ranges can fall below those of the
  distributed helix model (`friction_model="auto"`), and the default warns there
  (`DirectionTiedFrictionWarning`).
- The supported model does not solve the cyclic redistribution of three-core contact.
  Fretting is excluded from the long-term fatigue projections, and contact stress functions
  use prescribed tractions.
- A passing test does not establish that the model predicts every physical cable
  construction or a validated service life.

## [0.1.0] - 2026-11-14

First public release. The Python interfaces are versioned but may change before `1.0.0`.
The evidence for every item below is in
[VALIDATION.md](https://github.com/SMI-Lab-Inha/CableXSec/blob/main/VALIDATION.md); its
generated table is reproduced by `python validation/scripts/run_validation.py`.

### Added

#### Cable definitions

- Schema-checked YAML cable definitions: helical wire layers (round wires and rectangular
  tendons), stranded conductors, solid and annular polymer layers, offset cores of
  three-core cables, metallic shells and tapes, with a source recorded for every material
  property. A value that cannot be shared may be written as `null` and supplied from a
  separate file (`load_cable(..., geometry_override=...)`); an incompletely specified
  cable is refused by every calculation with the missing fields named.
- Geometry that cannot exist is refused when a cable is built, with the item named:
  layers out of radial order or overlapping, cores that overlap or form more than one
  family, wires larger than their radial room, lay angles outside [0, 90) degrees
  (handedness is given by `lay_direction` only), non-integer counts, temperatures below
  absolute zero and termination factors below one. Unknown keys are refused at every
  level of a definition and of a geometry override. Round wires that do not fit side by
  side at their helix radius give a `WireFillWarning`.
- Bundled public cables: the three-core cable of Ménard and Cartraud (2023), with and
  without fillers; the IEA Wind Task 49 66 kV reference cable (Janocha et al., 2024) and a
  300 mm² variant; the CIGRE TB 880 220 kV export cable; the flexible pipes of Witz (1996)
  and Sævik (2011), with round wires and rectangular tendons; the 30 kV cable of Thies et al.
  (2016); the coiling cross-section of Chae et al. (2023); and representative 33 kV
  single-core, 33 kV three-core and 220 kV three-core templates.
- A material library with a cited source for every constant, S–N, strain–life and SWT
  curves with explicit unit assignment, and refusal of curves whose source is not yet
  available.

#### Section mechanics

- Axial, torsional and bending stiffness: fixed-radius axial–torsional Schur complement,
  full-slip and no-slip bending bounds, plane-section and shear-compliant no-slip bending,
  load sharing between layers, the neutral axes of the section under a biaxial curvature
  history (bending direction, strain neutral axis and the stress neutral axis of each
  armour layer), and the slip onset and full-slip curvature of each armour layer against
  tension (`armour_slip_curvatures`).
- Solved radial contact state: thick-cylinder compliances of every layer, a contact
  quadratic programme for concentric sections, winding (manufacturing) clamping on both
  armour faces, tension- and pressure-induced contact, effective and true tension, sealed
  and flooded annuli, and thermal strains.
- Hysteretic moment–curvature response of helical armour with frictional slip: the
  neutral-axis slip front (Papailiou), Coulomb saturation, return mapping, shear-compliant
  stick (Yun coefficient), progressive and distributed friction, and laid-core friction of
  three-core cables, with the stored and dissipated work of every history.
- Wire and component stresses at fixed material points: axial, local bending and frictional
  stresses of every wire; conductor strand slip; screen, sheath and tape strains; the
  section stress field; transverse slip and its work on the geodesic.
- Contact mechanics: elliptical Hertz contact with subsurface stress tensors, Mindlin
  partial slip, fretting regime maps (Fouvry), energy wear and SWT critical-plane recovery.
- Thermal analysis: an IEC 60287 thermal ladder for the steady conductor temperature with
  the cited loss factors (for three-core cables without the geometric factor and the sheath
  eddy loss, which makes it conservative), a transient thermal network, frictional heating
  and the thermal change of the clamping.
- Capacity and ultimate limit states: armour yield and sheath strain envelopes, armour
  compression (lateral and radial bird-caging), coiling into a static tank, cable over a
  sheave, critical curvature and the capacity check of time series with Gumbel extremes.
- Termination and bend-stiffener fields: termination-adjusted fatigue, bend restrictors and
  stiffener roots.

#### Fatigue and global-to-local post-processing

- Rainflow counting with residual half cycles and Miner damage at fixed material fibres of
  every wire, for bulk and conductor fatigue; contact (fretting) fatigue where a contact
  curve is available (copper through SWT, steel with a user-registered slip-amplitude curve;
  the bundled cables use bulk fatigue only); metallic sheath (no lead curve), tape,
  core-screen and thermal fatigue; electrical life screening.
- Probability-weighted long-term fatigue over a scatter of sea states.
- Readers for CableDyn section tables and curvature components, time-history CSV exports
  of global analyses, RIFLEX ASCII results and generic CSV series, with recorded sign conventions; a synthetic JONSWAP-type load series.
- `cablexsec-batch`: weighted annual armour damage from a set of CableDyn sea-state runs,
  with a manifest of input digests, checks, options and results.
- Hysteretic bending-law export for global analysis.
- Rig-test and bending-test simulation (three-point, four-point and cantilever
  arrangements) and strain-gauge planning.
- Versioned project files that keep the inputs, results, environment and provenance of
  every calculation, and a preflight report of the inputs.
- Optional compiled kernels (`numba`, the `fast` extra) for per-wire slip stress and rainflow
  counting; results agree with the NumPy reference to floating-point round-off and rainflow
  counts are bitwise equal.

#### Documentation

- A concepts page, four tutorials (a first cable; bending hysteresis against measurements;
  from a global time history to armour fatigue; contact loading and fretting), how-to
  recipes for the remaining capabilities, a file-formats reference and a glossary. Every
  tutorial and recipe is a script whose printed output is checked against its page in the
  test suite.

### Known limitations

- The supported model does not solve the cyclic redistribution of three-core contact.
  Fretting is excluded from the long-term fatigue projections, and contact stress functions
  use prescribed tractions.
- Several measured comparisons do not meet their registered targets; they are reported as
  failed in [VALIDATION.md](https://github.com/SMI-Lab-Inha/CableXSec/blob/main/VALIDATION.md)
  and their tolerances are not relaxed.
- A passing test does not establish that the model predicts every physical cable
  construction or a validated service life.

[0.3.3]: https://github.com/SMI-Lab-Inha/CableXSec/releases/tag/v0.3.3
[0.3.2]: https://github.com/SMI-Lab-Inha/CableXSec/releases/tag/v0.3.2
[0.3.1]: https://github.com/SMI-Lab-Inha/CableXSec/releases/tag/v0.3.1
[0.3.0]: https://github.com/SMI-Lab-Inha/CableXSec/releases/tag/v0.3.0
[0.2.4]: https://github.com/SMI-Lab-Inha/CableXSec/releases/tag/v0.2.4
[0.2.3]: https://github.com/SMI-Lab-Inha/CableXSec/releases/tag/v0.2.3
[0.2.2]: https://github.com/SMI-Lab-Inha/CableXSec/releases/tag/v0.2.2
[0.2.1]: https://github.com/SMI-Lab-Inha/CableXSec/releases/tag/v0.2.1
[0.2.0]: https://github.com/SMI-Lab-Inha/CableXSec/releases/tag/v0.2.0
[0.1.0]: https://github.com/SMI-Lab-Inha/CableXSec/releases/tag/v0.1.0
