<!-- SPDX-License-Identifier: Apache-2.0 -->

# Choosing a model

CableXSec offers several models for the same physical effect. This page tells
you, for each family, what a model needs, where it applies, what it assumes,
what it costs, what evidence supports it and how it is known to fail. For a
controlled study (a sensitivity, an optimisation, a comparison of global
solvers or of fatigue convergence) **choose every model explicitly**: an
automatic choice can switch between models when an input changes slightly.

The timings below were measured on the 66 kV template cable
(`iea_task49_66kv.yaml`) with one 2000-sample record, one thread, and the
compiled kernels warm. They show the order of the costs; they are not a
benchmark of a machine.

## Armour friction model (`friction_model` of `compute_fatigue`)

| Model | Required inputs | Applies to | Assumptions | Cost (2000 samples, bounded contact) | Evidence | Known failure modes | Use it for |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `"direction_tied"` | friction coefficient, contact pressures | every helical armour layer | pointwise Papailiou cap held at the bending direction | 0.07 s | the bending-hysteresis benchmarks ([benchmarks.md](benchmarks.md)) | under rotating curvature the cap turns with the bending direction: friction-stress ranges 0.86 to 0.94 of the distributed model, bulk damage 0.55 to 0.79 of it where friction governs (66 kV template inner armour) | planar or nearly planar curvature paths; the reference model of earlier releases |
| `"distributed"` | as above, plus a stick modulus constant over the record (`section_states`) and one thermal state per call | layers whose interface is not rigid (`xi < 1`) | elastic–Coulomb friction field along the helix, capstan bound `mu abs(sin a)`, Yun interface stiffness | 0.8 s | the rotating-curvature comparison with the direction-tied law ([local_analysis_guide.md](local_analysis_guide.md), "Choosing the armour friction model") | refused for a rigid interface, a stick modulus that changes over the record, a rate-dependent friction law, and records whose curvature steps are large against the slip-onset curvature (contact pressure near zero) | non-planar curvature paths |
| `"progressive"` | as direction-tied, plus `ProgressiveFriction` settings | as direction-tied | each wire split into parallel sub-elements whose caps average to the direction-tied cap (gap G8) | 0.25 s | the slip-stiffness study of gap G8 ([benchmarks.md](benchmarks.md)) | refused with a friction law and a termination correction together | studies of the slip-branch stiffness |
| `"auto"` (default) | as distributed | every layer | direction-tied on a planar path (out-of-plane ratio at or below 1e-3), distributed otherwise where it applies, direction-tied with a `FrictionModelFallbackWarning` where it does not | that of the model chosen | as the model chosen | **a switch**: two records whose out-of-plane ratios lie either side of 1e-3 take different models, and their damages differ by the planar difference of the two models (distributed 0.59 to 1.00 of direction-tied on the bundled cables) for a change of a fraction of a per cent in the minor curvature; within a factor of ten of the switch both applicable models are evaluated, the disagreement is reported (`friction_model_comparison`) and `FrictionModelProximityWarning` quotes it | screening; record the model of every layer (`friction_model_per_layer`, also in the batch manifest) |

Near the switch (`curvature_path_out_of_plane_ratio` within a factor of ten of
1e-3), run both explicit models and report both, or choose one model for the
whole study.

## Contact model (`contact_model`)

| Model | Required inputs | Applies to | Assumptions | Cost (direction-tied, 2000 samples) | Evidence | Known failure modes | Use it for |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `"bounded"` (default) | cable definition | every construction | the default contact chain of the published bending comparisons | 0.07 s | the bending benchmarks ([benchmarks.md](benchmarks.md)) | no coupled radial solution; manufacturing residual stress not included | fatigue screening and the published comparisons |
| `"solved"` | cable definition; a manufacturing clamping state for friction-dependent results | concentric and three-core cables | coupled radial contact solution with the manufacturing residual wire stress ([radial_model.md](radial_model.md)) | about 2.5 s more | the radial-model gates ([radial_model.md](radial_model.md)) | a cable without a declared clamping state gives tension-induced contact only (`MissingClampingStateWarning`) | energised (thermal) analyses and studies of the clamping |
| `"qp"` | cable definition | concentric cables only | KKT radial-compliance solver | not timed | cross-model studies | refuses non-concentric and three-core cables; can be singular on synthetic sections | controlled comparisons with the bounded chain |

## Start-up removal in a sea-state batch (`lead_in`)

| Option | Assumption | Known effect |
| --- | --- | --- |
| `"trim"` (default) | the friction state starts at the first retained sample | the friction state of the start-up is lost |
| `"carry"` | the friction state runs from the start of the record; cycles count from `start_time_s` | needs no contact-life branch; the start-up itself must be physically meaningful |

The two differ in damage where the start-up loads the friction state
differently from the retained record. State the choice with the result.

## Damage basis of a sea-state batch (`damage_basis`)

`"bulk_with_termination"` (default) counts the stress ranges amplified by each
layer's `termination_scf`; `"bulk"` leaves the factor out. Without a
termination SCF the two are the same field.

## Thermal ladder

The IEC 60287 ladder treats a three-core cable as one radial ladder with the
filler geometric factor of IEC 60287-2-1 4.1.4.2 (armoured SL-type cables).
Against 2-D finite elements such a ladder reads the conductor temperature
several degrees low ([local_analysis_guide.md](local_analysis_guide.md) Section 2); it is not conservative
by construction. The sheath eddy loss and the armour loss are supplied by the
caller.

## Inputs that dominate the uncertainty

The detailed mechanics rest on inputs that are often assumed: manufacturing
clamping pressure, interlayer friction coefficients, polymer shear stiffness
and relaxation, the representation of fillers, conductor strand interaction,
end-fitting restraint and component fatigue curves. Where any of them is
assumed rather than measured, vary it and report the spread with the result.
The registered experimental discrepancies (loop work, identified clamping,
slip stiffness, conductor hysteresis, pressure-dependent friction, stress near
a termination) are listed with their targets in the
[validation report](validation.md).
