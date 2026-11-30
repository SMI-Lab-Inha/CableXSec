# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jae Hoon Seo, SMI Lab, Inha University
r"""Block programmes of full-scale fatigue tests (CIGRE TB 862 (2022) 6.3.4).

A full-scale fatigue test of a dynamic cable runs a few blocks of constant
tension and constant curvature range, with far fewer cycles than in service but
an accumulated damage at least the service damage and a similar distribution of
damage between small and large cycles (TB 862 6.3.4.1). This module holds the
bookkeeping of such a programme:

* :class:`FatigueTestBlock`: cycles, tension, curvature range and the damage
  per cycle of one block. The damage per cycle comes from the same fatigue
  calculation as the service analysis (TB 862 6.3.4.1), for instance a
  CableXSec stress and S-N chain at the block's tension and curvature range.
* :class:`BlockProgramme`: totals, the damage share of each block, the
  requirements of TB 862 Table 6-4 that a programme can check by itself
  (accumulated damage and mean tension against the service values), and the
  test sequence of TB 862 6.3.4.3: a block holding more than 1 % of all cycles
  is not run in one row and at most half of a block's cycles are applied before
  switching to another block (TB 862 Appendix D.4).

TB 862 Appendix D Tables D.1 to D.3 are reproduced in the tests; Table D.3
prints 6.05e-4 for the damage of blocks 3A and 3B, where 61 116 cycles at
9.90e-10 give 6.05e-5 (its total, 4.68e-4, uses 6.05e-5).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from cablexsec.analysis.rig_test import RigBlock
from cablexsec.exceptions import CableInputError
from cablexsec.provenance import require_finite

__all__ = ["BlockProgramme", "FatigueTestBlock", "ProgrammeCheck"]


@dataclass(frozen=True)
class FatigueTestBlock:
    """One block of a full-scale fatigue test (TB 862 Tables 6-1, 6-2, D.1).

    Attributes
    ----------
    n_cycles : int
        Test cycles of the block (at least 1).
    tension_N : float
        Constant tension of the block [N] (TB 862 6.3.4.1).
    curvature_range_1_m : float
        Curvature range of the cycles [1/m] (maximum minus minimum).
    damage_per_cycle : float
        Fatigue damage of one cycle at this tension and curvature range, from
        the fatigue calculation of the service analysis.
    label : str
        Name of the block in tables and sequences (``"1"``, ``"3A"``).
    """

    n_cycles: int
    tension_N: float
    curvature_range_1_m: float
    damage_per_cycle: float
    label: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.n_cycles, bool) or int(self.n_cycles) != self.n_cycles:
            raise CableInputError("FatigueTestBlock n_cycles must be an integer")
        if self.n_cycles < 1:
            raise CableInputError("FatigueTestBlock n_cycles must be at least 1")
        object.__setattr__(self, "n_cycles", int(self.n_cycles))
        for name in ("tension_N", "curvature_range_1_m", "damage_per_cycle"):
            require_finite(getattr(self, name), name)
            if getattr(self, name) < 0.0:
                raise CableInputError(f"FatigueTestBlock {name} must be non-negative")

    @property
    def damage(self) -> float:
        """Damage of the block, ``n_cycles * damage_per_cycle``."""
        return self.n_cycles * self.damage_per_cycle


@dataclass(frozen=True)
class ProgrammeCheck:
    """One requirement of TB 862 Table 6-4 checked on a block programme.

    ``required`` and ``given`` are in the unit of the requirement (damage or
    N); ``passed`` is ``given >= required``.
    """

    requirement: str
    clause: str
    required: float
    given: float

    @property
    def passed(self) -> bool:
        return self.given >= self.required


@dataclass(frozen=True)
class BlockProgramme:
    """The blocks of a full-scale fatigue test, in programme order.

    Attributes
    ----------
    blocks : tuple of FatigueTestBlock
        The blocks (at least one).
    """

    blocks: tuple[FatigueTestBlock, ...]

    def __post_init__(self) -> None:
        if not self.blocks:
            raise CableInputError("a block programme needs at least one block")
        if not all(isinstance(b, FatigueTestBlock) for b in self.blocks):
            raise CableInputError("BlockProgramme blocks must be FatigueTestBlock")
        object.__setattr__(self, "blocks", tuple(self.blocks))

    @property
    def total_cycles(self) -> int:
        """Cycles of all blocks."""
        return sum(b.n_cycles for b in self.blocks)

    @property
    def total_damage(self) -> float:
        """Accumulated damage of all blocks (Miner sum)."""
        return math.fsum(b.damage for b in self.blocks)

    @property
    def damage_shares(self) -> tuple[float, ...]:
        """Share of each block in the total damage (TB 862 Fig. D.12)."""
        total = self.total_damage
        if total == 0.0:
            raise CableInputError("the programme has no damage")
        return tuple(b.damage / total for b in self.blocks)

    @property
    def accumulated_damage(self) -> tuple[float, ...]:
        """Damage accumulated after each block (TB 862 Tables 6-1 and 6-2)."""
        out: list[float] = []
        running = 0.0
        for b in self.blocks:
            running += b.damage
            out.append(running)
        return tuple(out)

    def check(
        self,
        service_damage: float,
        *,
        service_mean_tension_N: float | None = None,
    ) -> tuple[ProgrammeCheck, ...]:
        """Requirements of TB 862 Table 6-4 that the programme can check.

        The accumulated test damage must be at least the damage expected in
        service at the location (TB 862 6.3.4.1: equal or greater; a safety
        factor is a matter of agreement, so pass it in ``service_damage``).
        With ``service_mean_tension_N`` every block must have at least that
        tension, so that the radial contact of the armour onto the core in the
        test is at least that in service (TB 862 Appendix D.3, Table 6-4). The
        similarity of the damage distribution with the service distribution
        is not checked here: compare :attr:`damage_shares` with it.
        """
        require_finite(service_damage, "service_damage")
        if service_damage < 0.0:
            raise CableInputError("service_damage must be non-negative")
        checks = [
            ProgrammeCheck(
                "accumulated test damage >= service damage",
                "TB 862 6.3.4.1, Table 6-4",
                service_damage,
                self.total_damage,
            )
        ]
        if service_mean_tension_N is not None:
            require_finite(service_mean_tension_N, "service_mean_tension_N")
            checks.append(
                ProgrammeCheck(
                    "block tension >= service mean tension (lowest block)",
                    "TB 862 Table 6-4, Appendix D.3",
                    service_mean_tension_N,
                    min(b.tension_N for b in self.blocks),
                )
            )
        return tuple(checks)

    def test_sequence(
        self,
        *,
        max_fraction: float = 0.5,
        row_fraction: float = 0.01,
        rounding: Literal["exact", "up"] = "exact",
    ) -> tuple[FatigueTestBlock, ...]:
        """The order of running the blocks, with switching (TB 862 6.3.4.3).

        A block holding more than ``row_fraction`` of all cycles is not run in
        one row, and at most ``max_fraction`` of a block's cycles is applied
        before switching to another block. Each block is cut into
        ``ceil(1 / max_fraction)`` parts (two at the default 50 %). A block at
        or below ``row_fraction`` of all cycles is cut the same way when it has
        as many cycles as parts, as in Table D.3; one with fewer cycles runs
        whole. Labels get ``A``, ``B``, ...

        The parts are ordered so that no two parts of one block follow each
        other: each step runs the next part of the block with the most parts
        left, other than the block just run, ties going to programme order.
        With equal part counts this is the rounds of TB 862 Table D.3 (1A to
        8A, then 1B to 8B). If a block that must be split has too many parts
        to be separated by the others (one block alone, or three parts against
        a single other part), no sequence meets 6.3.4.3 and
        :class:`~cablexsec.exceptions.CableInputError` is raised.

        ``rounding="exact"`` keeps every block's cycles: the parts differ by at
        most one cycle, the larger ones first, so a part of an odd block can be
        one cycle over the fraction. ``rounding="up"`` gives every part
        ``ceil(n / parts)`` cycles, as Table D.3 does (it adds up to
        ``parts - 1`` cycles to a block and never applies fewer cycles than the
        programme).
        """
        require_finite(max_fraction, "max_fraction")
        require_finite(row_fraction, "row_fraction")
        if not 0.0 < max_fraction <= 1.0:
            raise CableInputError("max_fraction must lie in (0, 1]")
        if not 0.0 <= row_fraction < 1.0:
            raise CableInputError("row_fraction must lie in [0, 1)")
        if rounding not in ("exact", "up"):
            raise CableInputError("rounding must be 'exact' or 'up'")
        parts = math.ceil(1.0 / max_fraction - 1e-12)
        total = self.total_cycles
        split: list[list[FatigueTestBlock]] = []
        names: list[str] = []
        must: list[bool] = []
        for index, block in enumerate(self.blocks):
            name = block.label or str(index + 1)
            must_split = block.n_cycles > row_fraction * total
            k = parts if (must_split or block.n_cycles >= parts) else 1
            if must_split and block.n_cycles < parts:
                raise CableInputError(
                    f"block {name!r} holds more than {row_fraction:.0%} of the cycles "
                    f"but fewer than the {parts} parts its switching needs"
                )
            names.append(name)
            must.append(must_split and k > 1)
            if k == 1:
                split.append([_relabel(block, block.n_cycles, name)])
                continue
            if rounding == "up":
                counts = [math.ceil(block.n_cycles / k)] * k
            else:
                base, extra = divmod(block.n_cycles, k)
                counts = [base + (1 if i < extra else 0) for i in range(k)]
            split.append(
                [
                    _relabel(block, n, f"{name}{chr(ord('A') + i)}")
                    for i, n in enumerate(counts)
                ]
            )
        nxt = [0] * len(split)
        order: list[int] = []
        previous = -1
        for _ in range(sum(len(s) for s in split)):
            left = [
                (len(s) - nxt[i], -i)
                for i, s in enumerate(split)
                if nxt[i] < len(s) and i != previous
            ]
            # Only the block just run can have parts left when ``left`` is empty.
            i = previous if not left else -max(left)[1]
            if i == previous and must[i]:
                raise CableInputError(
                    f"block {names[i]!r} cannot be split into {parts} parts with "
                    "another block between every two of them (TB 862 6.3.4.3): "
                    "the programme has too few other blocks"
                )
            order.append(i)
            nxt[i] += 1
            previous = i
        seen = [0] * len(split)
        out: list[FatigueTestBlock] = []
        for i in order:
            out.append(split[i][seen[i]])
            seen[i] += 1
        return tuple(out)

    def to_rig_blocks(self, *, simulated_cycles: int = 1) -> list[RigBlock]:
        """The blocks as :class:`~cablexsec.analysis.rig_test.RigBlock` of curvature.

        Each block becomes a rig block of its tension and of the curvature
        amplitude ``range / 2`` about zero mean, with ``simulated_cycles``
        cycles for :meth:`RigProtocol.blocks` (``quantity="curvature"``); the
        rig simulation runs a few representative cycles, not the test count.
        """
        return [
            RigBlock(
                tension_N=b.tension_N,
                amplitude=0.5 * b.curvature_range_1_m,
                n_cycles=simulated_cycles,
            )
            for b in self.blocks
        ]


def _relabel(block: FatigueTestBlock, n_cycles: int, label: str) -> FatigueTestBlock:
    return FatigueTestBlock(
        n_cycles=n_cycles,
        tension_N=block.tension_N,
        curvature_range_1_m=block.curvature_range_1_m,
        damage_per_cycle=block.damage_per_cycle,
        label=label,
    )
