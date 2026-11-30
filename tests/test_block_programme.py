# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
"""Block programmes of full-scale fatigue tests against CIGRE TB 862 Appendix D.

Tables D.1 to D.3 of TB 862 (2022) as regression cases. The damage per cycle
is printed to three significant figures, so the block damages are compared
within 0.5 % (2.57e-9 +- 0.005e-9 alone is +-0.19 %). Table D.3 prints 6.05e-4
for blocks 3A and 3B; 61 116 cycles at 9.90e-10 give 6.05e-5, which its total
4.68e-4 uses.
"""

from __future__ import annotations

import pytest

import cablexsec as cx
from cablexsec.exceptions import CableInputError

pytestmark = pytest.mark.analytical_sanity

_PRINTED = 5e-3  # printed to three significant figures

_D1_CYCLES = (973_459, 370_043, 122_231, 25_979, 6_623, 1_815, 253)
_D1_CURVATURE = (0.029, 0.057, 0.085, 0.11, 0.135, 0.16, 0.207)
_D1_DPC = (3.27e-12, 9.59e-11, 7.08e-10, 2.57e-9, 7.16e-9, 1.67e-8, 6.05e-8)
_D1_DAMAGE = (3.18e-6, 3.55e-5, 8.65e-5, 6.67e-5, 4.74e-5, 3.03e-5, 1.53e-5)

_D2_CYCLES = (*_D1_CYCLES, 61)
_D2_TENSION_KN = (80,) * 7 + (110,)
_D2_CURVATURE = (*_D1_CURVATURE, 0.341)
_D2_DPC = (4.58e-12, 1.34e-10, 9.90e-10, 3.60e-9, 1.00e-8, 2.34e-8, 8.49e-8, 1.11e-6)
_D2_DAMAGE = (4.46e-6, 4.97e-5, 1.21e-4, 9.34e-5, 6.63e-5, 4.25e-5, 2.15e-5, 6.76e-5)

# Table D.3, with 6.05e-5 for blocks 3A and 3B (printed 6.05e-4).
_D3_HALF = (486_730, 185_022, 61_116, 12_990, 3_312, 908, 127, 31)
_D3_DAMAGE = (2.23e-6, 2.48e-5, 6.05e-5, 4.68e-5, 3.31e-5, 2.12e-5, 1.08e-5, 3.44e-5)


def _d1() -> cx.BlockProgramme:
    return cx.BlockProgramme(
        tuple(
            cx.FatigueTestBlock(n, 10e3, k, d, label=str(i + 1))
            for i, (n, k, d) in enumerate(
                zip(_D1_CYCLES, _D1_CURVATURE, _D1_DPC, strict=True)
            )
        )
    )


def _d2() -> cx.BlockProgramme:
    return cx.BlockProgramme(
        tuple(
            cx.FatigueTestBlock(n, t * 1e3, k, d, label=str(i + 1))
            for i, (n, t, k, d) in enumerate(
                zip(_D2_CYCLES, _D2_TENSION_KN, _D2_CURVATURE, _D2_DPC, strict=True)
            )
        )
    )


def test_table_d1() -> None:
    prog = _d1()
    assert prog.total_cycles == 1_500_403
    for block, printed in zip(prog.blocks, _D1_DAMAGE, strict=True):
        assert block.damage == pytest.approx(printed, rel=_PRINTED)
    assert prog.total_damage == pytest.approx(2.85e-4, rel=_PRINTED)
    assert sum(prog.damage_shares) == pytest.approx(1.0, rel=1e-14)
    assert prog.accumulated_damage[-1] == pytest.approx(prog.total_damage, rel=1e-14)
    # The test damage equals the 25-year damage at the sag bend (TB 862 D.2).
    (damage,) = prog.check(25 * 1.14e-5)
    assert damage.given == pytest.approx(damage.required, rel=_PRINTED)


def test_table_d2() -> None:
    prog = _d2()
    assert prog.total_cycles == 1_500_464
    for block, printed in zip(prog.blocks, _D2_DAMAGE, strict=True):
        assert block.damage == pytest.approx(printed, rel=_PRINTED)
    assert prog.total_damage == pytest.approx(4.67e-4, rel=_PRINTED)
    # Larger than the damage at both hot spots: 2.85e-4 at 62.5 m (and about
    # half of it at 1.75 m), TB 862 D.3.
    damage, tension = prog.check(2.85e-4, service_mean_tension_N=10e3)
    assert damage.passed and tension.passed
    # TB 862 D.3 gives the mean tension at 1.75 m as 82 kN but runs the blocks
    # at 80 kN: the strict Table 6-4 check does not pass on its own example.
    _, tension_175 = prog.check(2.85e-4, service_mean_tension_N=82e3)
    assert not tension_175.passed and tension_175.given == 80e3


def test_table_d3_sequence() -> None:
    prog = _d2()
    seq = prog.test_sequence(rounding="up")
    labels = [b.label for b in seq]
    assert labels == [f"{i}A" for i in range(1, 9)] + [f"{i}B" for i in range(1, 9)]
    assert [b.n_cycles for b in seq] == list(_D3_HALF) * 2
    for block, printed in zip(seq, _D3_DAMAGE * 2, strict=True):
        assert block.damage == pytest.approx(printed, rel=_PRINTED)
    assert seq[2].damage == pytest.approx(6.05e-5, rel=_PRINTED)  # not 6.05e-4
    assert cx.BlockProgramme(seq).total_cycles == 1_500_472
    assert cx.BlockProgramme(seq).total_damage == pytest.approx(4.68e-4, rel=_PRINTED)


def test_exact_split_keeps_the_cycles() -> None:
    prog = _d2()
    seq = prog.test_sequence()
    assert cx.BlockProgramme(seq).total_cycles == prog.total_cycles
    assert [b.n_cycles for b in seq[:8]] == [
        486_730,
        185_022,
        61_116,
        12_990,
        3_312,
        908,
        127,
        31,
    ]
    assert [b.n_cycles for b in seq[8:]] == [
        486_729,
        185_021,
        61_115,
        12_989,
        3_311,
        907,
        126,
        30,
    ]
    # No part above half its block, except one cycle of an odd block.
    for part in seq:
        whole = prog.blocks[int(part.label[:-1]) - 1].n_cycles
        assert part.n_cycles <= whole // 2 + whole % 2


def test_three_parts_and_small_blocks() -> None:
    prog = cx.BlockProgramme(
        (
            cx.FatigueTestBlock(1000, 1e3, 0.1, 1e-9, label="big"),
            cx.FatigueTestBlock(2, 1e3, 0.3, 1e-6, label="tiny"),
            cx.FatigueTestBlock(2, 1e3, 0.4, 2e-6, label="tiny2"),
        )
    )
    seq = prog.test_sequence(max_fraction=0.34)
    # Every two parts of the big block have another block between them,
    # which a plain round order (bigA, tiny, tiny2, bigB, bigC) misses.
    assert [b.label for b in seq] == ["bigA", "tiny", "bigB", "tiny2", "bigC"]
    assert [b.n_cycles for b in seq] == [334, 2, 333, 2, 333]


def test_switching_impossible_raises() -> None:
    # Three parts of the big block need two other parts between them.
    prog = cx.BlockProgramme(
        (
            cx.FatigueTestBlock(1000, 1e3, 0.1, 1e-9, label="big"),
            cx.FatigueTestBlock(2, 1e3, 0.3, 1e-6, label="tiny"),
        )
    )
    with pytest.raises(CableInputError, match="6.3.4.3"):
        prog.test_sequence(max_fraction=0.34)
    single = cx.BlockProgramme((cx.FatigueTestBlock(1000, 1e3, 0.1, 1e-9),))
    with pytest.raises(CableInputError, match="6.3.4.3"):
        single.test_sequence()


def test_float_cycle_count_is_stored_as_int() -> None:
    block = cx.FatigueTestBlock(10.0, 1e3, 0.1, 1e-9)  # type: ignore[arg-type]
    assert isinstance(block.n_cycles, int) and block.n_cycles == 10


def test_to_rig_blocks() -> None:
    rig = _d2().to_rig_blocks(simulated_cycles=3)
    assert rig[0].amplitude == pytest.approx(0.0145)
    assert rig[-1].tension_N == 110e3 and rig[-1].n_cycles == 3
    protocol = cx.RigProtocol.blocks(rig, quantity="curvature", temperature_C=20.0)
    assert len(protocol.block_times_s) == 8


def test_input_errors() -> None:
    with pytest.raises(CableInputError):
        cx.BlockProgramme(())
    with pytest.raises(CableInputError):
        cx.FatigueTestBlock(0, 1e3, 0.1, 1e-9)
    with pytest.raises(CableInputError):
        cx.FatigueTestBlock(10, 1e3, -0.1, 1e-9)
    with pytest.raises(CableInputError):
        _d1().test_sequence(max_fraction=0.0)
    with pytest.raises(CableInputError):
        _d1().test_sequence(rounding="down")  # type: ignore[arg-type]
    big_one = cx.BlockProgramme((cx.FatigueTestBlock(1, 1e3, 0.1, 1e-9),))
    with pytest.raises(CableInputError, match="fewer than the 2 parts"):
        big_one.test_sequence()
