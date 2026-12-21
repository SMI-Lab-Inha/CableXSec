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
