<!-- SPDX-License-Identifier: Apache-2.0 -->

# Verification relations

Verification asks whether the equations are solved correctly
([validation_policy.md](validation_policy.md)). Besides closed-form solutions and
independent methods, CableXSec checks **metamorphic relations**: a transformation
of the inputs whose effect on the result is known exactly, even where the result
itself is not. The relations below are tested with inputs drawn by
[Hypothesis](https://hypothesis.readthedocs.io) over both bundled cables and the
direction-tied and distributed friction models. The draws are derandomised, so
every run checks the same examples; `HYPOTHESIS_PROFILE=explore` draws 500
random examples per relation.

## Relations

| Transformation | Required result | Holds | Test |
| --- | --- | --- | --- |
| Rotate the curvature path by k wire pitches of a layer | Each wire's damage moves k wires on | to round-off (direction-tied); within the substep discretisation error (distributed, see below) | `tests/test_metamorphic.py::test_rotation_by_whole_wire_pitches_shifts_the_wire_damage` |
| Replace a true-tension capacity grid by the effective grid `T + p A_o`, flooded or sealed | Same utilisation | to round-off | `tests/test_metamorphic.py::test_true_tension_with_its_thrust_is_the_effective_tension` |
| Add tensions to a capacity grid | Utilisation at the original grid points unchanged | to round-off | `tests/test_metamorphic.py::test_a_refined_tension_grid_keeps_every_original_grid_value` |
| Move a tension beyond the end of a capacity grid, `out_of_range="clamp"` | Utilisation and governing mechanism of the grid end; every sample counted as outside the grid | bit for bit | `tests/test_metamorphic.py::test_a_clamped_tension_beyond_the_grid_is_the_grid_edge` |
| Set the friction coefficient to zero, scale the curvature by `s` at constant tension, single-slope S-N curve of slope `m` | Damage scales by `s**m` | to round-off | `tests/test_metamorphic.py::test_without_friction_damage_scales_with_the_curve_slope` |
| Hold every layer at the stress-free temperature, over several time nodes | Unenergised result with the solved contact model | bit for bit | `tests/test_metamorphic.py::test_every_layer_at_the_reference_temperature_is_the_unheated_result` |
| Split a sea state into two copies with probabilities `f p` and `(1 - f) p`, reorder the cases | Same annual damage field | to round-off | `tests/test_metamorphic.py::test_splitting_a_sea_state_into_two_weighted_copies_keeps_the_annual_damage` |
| Evaluate selected wires instead of all wires | The rows of the full evaluation | bit for bit | `tests/test_metamorphic.py::test_selected_wires_equal_their_rows_of_the_full_evaluation` |
| Insert samples on straight stretches of a planar path at constant tension | Same damage (the friction laws are rate-independent) | to round-off (direction-tied); within the substep discretisation error (distributed) | `tests/test_metamorphic.py::test_samples_inserted_on_a_planar_constant_tension_path_change_nothing` |
| Refine a biaxial record, or one with varying tension | Convergence | 16 times refined within 1 % of 64 times | `tests/test_convergence_records.py` |
| Change the number of batch worker processes | Same batch result and digests | bit for bit with one BLAS thread per process, 1e-10 otherwise | `tests/test_sea_state_batch_workers.py` |
| Change an input of a batch result (window, curve definition, thermal setting, hang-off rotation) | New input digest | always | `tests/test_sea_state_batch_identity.py`, `tests/test_sea_state_batch.py` |

## The distributed substeps

The distributed model divides each sample step into substeps of at most
`distributed_max_increment` slip-onset curvatures (default 0.1), and halves a
substep that fails to converge. A rotated input differs from the original by
round-off, which can change one of these discrete choices, and an inserted
sample moves the substep boundaries. For this model the rotation and the
insertion relations hold within the substep discretisation error, not to
round-off. On the outer armour of the bundled three-core cable (67 wires), one
wire pitch of rotation gave a difference of 4.9e-4 of the largest damage with
the default increment, 1.7e-5 with 0.03 and 4e-14 with 0.003. The tests bound
the difference by twice the change between the default increment and half of
it, computed from the same record, and at least by 1e-7: the solver treats a
helix node within 1e-9 of its friction bound as on the bound, and the damage, a
power of up to six of the stress, carries a change of that size at about 1e-8.

## Sampling convergence

The friction state is updated at the samples of a record, each step a straight
segment in curvature and tension. On a biaxial path, or with a varying tension,
the curvature direction and the friction capacity change within a step, so the
damage depends on the sample spacing. One record (curvature periods 10 s and 7 s,
300 samples over 60 s: 50 and 35 samples per cycle; tension constant at 150 kN
or 150 kN ± 40 kN with a period of 9 s) was refined by linear interpolation.
Governing damage relative to the record refined 64 times:

| Cable | Tension | Friction model | As sampled | 2× | 4× | 8× | 16× | 32× |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| single core | constant | direction-tied | −3.61 % | −2.70 % | −1.52 % | −0.64 % | −0.21 % | −0.12 % |
| single core | constant | distributed | −7.18 % | −3.71 % | −2.56 % | −0.69 % | −0.33 % | −0.21 % |
| single core | varying | direction-tied | −4.31 % | −0.18 % | −0.01 % | −0.31 % | −0.23 % | −0.06 % |
| single core | varying | distributed | −1.70 % | −0.94 % | −0.94 % | −0.27 % | −0.10 % | −0.10 % |
| three core | constant | direction-tied | −3.69 % | −2.34 % | −0.44 % | −0.35 % | −0.23 % | −0.08 % |
| three core | constant | distributed | −0.43 % | −0.10 % | −0.05 % | −0.02 % | −0.01 % | −0.00 % |
| three core | varying | direction-tied | −2.12 % | −1.93 % | −1.02 % | −0.95 % | −0.34 % | −0.01 % |
| three core | varying | distributed | −0.80 % | −0.06 % | −0.04 % | −0.02 % | −0.01 % | −0.00 % |

In these cases the record as sampled gave the lower damage. The convergence is
not monotone in every case. Linear interpolation between the samples of a global
analysis is itself an assumption about the path; the refinement measures the
sensitivity of the local result to the spacing, not the error against the
continuous load history.

## Discretisation records

The same record (tension varying) with the default discretisation against a
finer one, governing damage (`tests/test_convergence_records.py`):

| Quantity | Default | Finer | Difference |
| --- | --- | --- | --- |
| Fibres around each wire (`n_fibres`) | 32 | 256 | 0.000 % to 0.106 % (largest: three-core cable, direction-tied) |
| Distributed helix nodes per pitch (`distributed_nodes_per_pitch`) | 4 per wire | 32 per wire | 0.024 % (single core) and 0.038 % (three-core) |

The tests gate both at 0.2 %. The capacity envelope interpolates linearly
between grid tensions. At a curvature of 0.1 1/m the utilisation of the
single-core cable between grid points was the same, to round-off, for every
grid from 4 to 181 tensions over -300 to 600 kN; for the three-core cable a
grid of 4 tensions differed by 2.3 % from one of 181, and grids from 7
tensions on agreed to round-off. Between grid points the utilisation is linear
in tension, so the grid must resolve where it bends.

## Mutation pilot

A relation, or any test, is only as good as the errors it catches.
`validation/scripts/mutation_pilot.py` plants one physics error at a time in a
copy of the package (a sign, a convention, a dropped or doubled term), runs the
test suite against the copy and, if every test passes, checks the validation
report too. The checkout itself is never changed, and the unmutated copy must
pass first: the suite, and before the first report check, the report (it must
be current, so that a stale report cannot be credited to a mutation). A
planted error is *killed* when a test fails or the report check differs from
the unmutated one, and *survives* when the suite and the report both pass.

```bash
python validation/scripts/mutation_pilot.py --jobs 4 --validation
```

| Mutation | Planted error | Result | Failing tests | Test modules |
|---|---|---|---|---|
| `friction-sign` | direction-tied friction: stick increment with the wrong sign | killed | 75 | `test_compiled_counter.py`, `test_core_screens_sheaths.py`, `test_curvature_sign_probe.py`, `test_direction_hold.py`, `test_distributed_friction.py`, `test_fast_slip.py`, `test_friction_law.py`, `test_friction_pressure.py`, `test_howto_recipes.py`, `test_kinematics.py`, `test_kinematics_history.py`, `test_mkappa_pressure_history.py`, `test_normal_term_slip_state.py`, `test_progressive_friction.py`, `test_robustness_inputs.py`, `test_saevik2011_benchmark.py`, `test_section_history.py`, `test_signed_capstan.py`, `test_tutorials_03_04.py` |
| `thrust-removed` | capacity grid: end-cap pressure thrust of a true tension dropped | killed | 5 | `test_capacity_consistency.py`, `test_metamorphic.py` |
| `thrust-twice` | capacity grid: end-cap pressure thrust of a true tension applied twice | killed | 5 | `test_capacity_consistency.py`, `test_metamorphic.py` |
| `tension-convention` | true tension from effective: pressure terms with swapped signs | killed | 9 | `test_api_contracts.py`, `test_cabledyn_inputs.py`, `test_cabledyn_reader.py`, `test_exported_load_conventions.py`, `test_howto_recipes.py`, `test_sea_state_batch.py`, `test_section_conventions.py` |
| `max-to-mean` | wire damage: mean over the fibres instead of the largest | killed | 11 | `test_convergence_records.py`, `test_fatigue_damage_rows.py`, `test_fatigue_fixed_fibres.py`, `test_fatigue_lead_in.py`, `test_howto_recipes.py`, `test_metamorphic.py`, `test_robustness_inputs.py`, `test_termination_fatigue.py`, `test_tutorials_03_04.py` |
| `termination-scf` | termination stress concentration factor not applied | killed | 19 | `test_compiled_counter.py`, `test_fast_fatigue_path.py`, `test_fatigue.py`, `test_long_term_termination.py`, `test_sea_state_batch_identity.py`, `test_selected_wire_positions.py`, `test_termination_fatigue.py` |
| `grid-boundary` | capacity-grid interpolation: tensions outside the grid not clamped | killed | 1 | `test_metamorphic.py` |
| `thermal-expansion` | radial model: thermal expansion strain omitted | killed | 14 | `test_frictional_heating.py`, `test_howto_recipes.py`, `test_radial_cable_inputs.py`, `test_radial_solution.py`, `test_rig_test.py`, `test_thermal_history.py`, `test_thermal_reference_relaxation.py` |
| `curvature-swap` | fatigue: curvature components kappa_x and kappa_y swapped on input | killed | 14 | `test_fatigue_damage_rows.py`, `test_fatigue_fixed_fibres.py`, `test_fatigue_lead_in.py`, `test_fretting_slip_cycles.py`, `test_howto_recipes.py`, `test_metamorphic.py`, `test_robustness_inputs.py`, `test_termination_fatigue.py`, `test_tutorials_03_04.py` |

Result of the full run on commit c874f47 (unmutated suite passed first): 9 of
9 killed. The package source is unchanged up to 620019f. The script also
prints the name of every failing test.

The first run found the clamp of the capacity grid unchecked: with tensions
beyond the grid extrapolated linearly instead of held at the grid end, every
test and the validation report still passed. The relation
`test_a_clamped_tension_beyond_the_grid_is_the_grid_edge` was added and kills
it.

The count of failing tests is not a score. A planted error that one exact
relation catches is caught as surely as one that fails many tests. The count
shows where an error would be noticed: in the physics checks (closed forms,
benchmarks, the relations above) or only by an agreement check between two
implementations of the same equations (compiled and reference kernels), which
would miss the error if it were planted in both. Each mutation above is caught
by at least one check of the first kind. The grid clamp is caught only by the
relation added for it, and the pressure thrust only by the true-against-effective
tension checks.
