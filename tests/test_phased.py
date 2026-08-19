"""The phased protect-and-draft expansion mechanic."""

from __future__ import annotations

from collections import Counter

import pytest

from ff_expansion.models import SLOT_ELIGIBILITY
from ff_expansion.phased import (
    DEFAULT_POSITION_PROTECTIONS,
    DraftRound,
    ProtectionRound,
    simulate_phased_draft,
)
from ff_expansion.scenarios import PositionalProtectStrategy
from ff_expansion.teams import optimal_lineup

NEW_TEAMS = 2

#: The synthetic fixture's players cycle QB/RB/WR/WR/TE, which gives RB half
#: WR's density and leaves every team with only 2-3 of them. Protecting the
#: default 2 RB per team (:data:`DEFAULT_POSITION_PROTECTIONS`) exposes only 3
#: RB league-wide — not enough for two expansion teams needing 4 between them.
#: That is a genuine, fixture-specific scarcity, not a bug (the same thing
#: :mod:`test_draft` works around by asserting an unfilled slot is only ever
#: allowed when the undrafted pool truly has nothing left to fill it — see
#: ``test_unfilled_slots_are_only_left_when_nothing_could_have_filled_them``
#: below). Tests that assert a *complete* lineup use this roomier quota
#: instead, so RB depth isn't the thing under test.
_ROOMY_PROTECTIONS = {"QB": 1, "RB": 1, "WR": 1, "TE": 1}


def _run(analysis, phases, **kwargs):
    return simulate_phased_draft(
        analysis.snapshot.valuations,
        analysis.snapshot.rosters,
        analysis.settings,
        new_teams=NEW_TEAMS,
        phases=phases,
        **kwargs,
    )


def _full_draft(analysis, **kwargs):
    """A single draft round sized to fill the whole starting lineup."""
    return _run(
        analysis, [DraftRound(picks_per_team=analysis.settings.starter_count)], **kwargs
    )


# ---------------------------------------------------------- initial protection


def test_initial_protection_is_the_top_n_per_position_by_value(analysis):
    result = _full_draft(analysis)
    for team in analysis.snapshot.valuations:
        protected = result.initial_protected[team.roster_id]
        for position, quota in DEFAULT_POSITION_PROTECTIONS.items():
            at_position = sorted(
                (a for a in team.normalized_players if a.position == position),
                key=lambda a: (-a.value, a.name),
            )
            expected = {a.asset_id for a in at_position[:quota]}
            got = {a.asset_id for a in protected if a.position == position}
            assert got == expected


def test_a_team_short_at_a_position_protects_what_it_has(analysis):
    """The fixture has no kickers at all, so a K quota can never be met."""
    result = _full_draft(analysis, position_protections={"QB": 2, "K": 3})
    for team in analysis.snapshot.valuations:
        protected = result.initial_protected[team.roster_id]
        assert not any(a.position == "K" for a in protected)


def test_taxi_players_never_appear_in_the_pool_or_a_selection(analysis):
    result = _full_draft(analysis)
    taxi_ids = {a.asset_id for team in analysis.snapshot.valuations for a in team.taxi}
    assert taxi_ids, "fixture should carry taxi players to make this test meaningful"

    protected_ids = {
        a.asset_id for assets in result.initial_protected.values() for a in assets
    }
    selected_ids = {s.asset.asset_id for s in result.draft.selections}
    undrafted_ids = {a.asset_id for a in result.draft.undrafted}
    assert not taxi_ids & protected_ids
    assert not taxi_ids & selected_ids
    assert not taxi_ids & undrafted_ids


# -------------------------------------------------------------- draft rounds


def test_no_existing_team_loses_more_than_one_player_within_a_round(analysis):
    """With enough depth to draw from, the cap never needs to yield."""
    result = _run(
        analysis,
        [DraftRound(4), DraftRound(4)],
        position_protections=_ROOMY_PROTECTIONS,
    )
    for round_number in {s.round for s in result.draft.selections}:
        counts = Counter(
            s.from_roster_id for s in result.draft.selections if s.round == round_number
        )
        assert max(counts.values()) <= 1


def test_a_team_can_lose_more_than_one_player_across_rounds(analysis):
    result = _run(
        analysis,
        [DraftRound(4), DraftRound(4)],
        position_protections=_ROOMY_PROTECTIONS,
    )
    counts = Counter(s.from_roster_id for s in result.draft.selections)
    assert max(counts.values()) > 1


def test_the_leading_expansion_team_alternates_between_draft_rounds(analysis):
    result = _run(analysis, [DraftRound(4), DraftRound(4)])
    first_round_opener = next(
        s.expansion_roster_id for s in result.draft.selections if s.round == 1
    )
    second_round_opener = next(
        s.expansion_roster_id for s in result.draft.selections if s.round == 2
    )
    assert first_round_opener != second_round_opener


def test_picks_alternate_within_a_single_round(analysis):
    """A single round sized to the whole lineup, cap wide open so nothing
    forces a departure from the plain alternation this test checks."""
    starters = analysis.settings.starter_count
    result = _run(
        analysis,
        [DraftRound(picks_per_team=starters, max_per_existing_team=starters)],
        position_protections=_ROOMY_PROTECTIONS,
    )
    picking = [s.expansion_roster_id for s in result.draft.selections if s.round == 1]
    assert picking == [picking[0], picking[1]] * (len(picking) // 2)
    assert len(set(picking)) == NEW_TEAMS


def test_each_expansion_team_ends_with_a_full_lineup(analysis):
    result = _run(
        analysis,
        [DraftRound(4), DraftRound(4)],
        position_protections=_ROOMY_PROTECTIONS,
    )
    starters = analysis.settings.starter_count
    for team in result.draft.expansion_rosters:
        players = [a for a in team.assets if a.is_player]
        assert len(players) == starters
        assert optimal_lineup(players, analysis.settings).unfilled == []


def test_expansion_rosters_only_ever_hold_active_players(analysis):
    """No donations, development or picks in this mechanic — just the lineup."""
    result = _run(analysis, [DraftRound(4), DraftRound(4)])
    for team in result.draft.expansion_rosters:
        assert all(a.is_player for a in team.assets)


# ------------------------------------------------------------ protection rounds


def _still_exposed_by_team(analysis, taken_ids):
    """What each team would still have in the pool, absent the phased draft."""
    out: dict[int, list] = {}
    for team in analysis.snapshot.valuations:
        exposure = PositionalProtectStrategy().build(team, analysis.context)
        out[team.roster_id] = [
            a for a in exposure.exposed if a.asset_id not in taken_ids
        ]
    return out


def test_protection_round_takes_the_most_valuable_still_exposed_players(analysis):
    result = _run(analysis, [DraftRound(3), ProtectionRound(1), DraftRound(5)])
    round1_ids = {s.asset.asset_id for s in result.draft.selections if s.round == 1}
    still_exposed = _still_exposed_by_team(analysis, round1_ids)
    protection = result.round_protected[0]

    for roster_id, candidates in still_exposed.items():
        got = protection[roster_id]
        if not candidates:
            assert got == []
            continue
        expected_best = sorted(candidates, key=lambda a: (-a.value, a.name))[0]
        assert len(got) == 1
        assert got[0].asset_id == expected_best.asset_id


def test_protected_players_are_never_drafted_afterwards(analysis):
    result = _run(analysis, [DraftRound(3), ProtectionRound(1), DraftRound(5)])
    protected_ids = {
        a.asset_id for assets in result.round_protected[0].values() for a in assets
    }
    assert protected_ids, "expected at least one protection to compare against"
    later_ids = {s.asset.asset_id for s in result.draft.selections if s.round == 2}
    assert not protected_ids & later_ids


def test_protection_round_protects_fewer_when_a_team_is_running_thin(analysis):
    """A team with less left exposed than the quota just protects the rest."""
    result = _run(
        analysis,
        [DraftRound(6), ProtectionRound(20), DraftRound(2)],
    )
    protection = result.round_protected[0]
    for protected in protection.values():
        assert len(protected) <= 20


def test_a_protection_round_between_every_draft_round_still_fills_lineups(analysis):
    result = _run(
        analysis,
        [
            DraftRound(3),
            ProtectionRound(1),
            DraftRound(3),
            ProtectionRound(1),
            DraftRound(2),
        ],
        position_protections=_ROOMY_PROTECTIONS,
    )
    starters = analysis.settings.starter_count
    for team in result.draft.expansion_rosters:
        players = [a for a in team.assets if a.is_player]
        assert len(players) == starters
        assert optimal_lineup(players, analysis.settings).unfilled == []
    assert len(result.round_protected) == 2


# -------------------------------------------------------------------- validation


def test_mismatched_picks_vs_starter_count_raises_value_error(analysis):
    with pytest.raises(ValueError, match="starter_count"):
        _run(analysis, [DraftRound(2), DraftRound(2)])


def test_no_draft_rounds_at_all_also_raises(analysis):
    with pytest.raises(ValueError, match="starter_count"):
        _run(analysis, [ProtectionRound(1)])


# --------------------------------------------------------------- describe()


def test_describe_reports_round_and_pick_counts(analysis):
    result = _run(analysis, [DraftRound(4), ProtectionRound(2), DraftRound(4)])
    text = result.describe()
    assert "2 draft round" in text
    assert "1 protection round" in text
    assert "8 picks per expansion team" in text
    assert f"{len(result.draft.selections)} players taken" in text


# ------------------------------------------------------ full-lineup sanity check


@pytest.mark.parametrize(
    "phases",
    [
        pytest.param(
            [DraftRound(4), ProtectionRound(1), DraftRound(4)], id="A-one-protection"
        ),
        pytest.param(
            [DraftRound(4), ProtectionRound(2), DraftRound(4)], id="B-two-protection"
        ),
        pytest.param(
            [
                DraftRound(3),
                ProtectionRound(1),
                DraftRound(3),
                ProtectionRound(1),
                DraftRound(2),
            ],
            id="C-two-protection-rounds",
        ),
    ],
)
def test_phase_sequences_run_and_produce_full_lineups(analysis, phases):
    result = _run(analysis, phases, position_protections=_ROOMY_PROTECTIONS)
    starters = analysis.settings.starter_count
    for team in result.draft.expansion_rosters:
        players = [a for a in team.assets if a.is_player]
        assert len(players) == starters
        lineup = optimal_lineup(players, analysis.settings)
        assert lineup.unfilled == [], (
            f"{team.team_name} left a slot empty; leftover positions: "
            f"{sorted({a.position for a in result.draft.undrafted})}"
        )


def test_undrafted_and_selected_players_never_overlap(analysis):
    result = _run(analysis, [DraftRound(4), ProtectionRound(1), DraftRound(4)])
    selected = {s.asset.asset_id for s in result.draft.selections}
    undrafted = {a.asset_id for a in result.draft.undrafted}
    assert not selected & undrafted


def test_no_player_is_drafted_or_protected_twice(analysis):
    result = _run(analysis, [DraftRound(3), ProtectionRound(1), DraftRound(5)])
    selected = [s.asset.asset_id for s in result.draft.selections]
    assert len(selected) == len(set(selected))

    all_protected = [
        a.asset_id for assets in result.initial_protected.values() for a in assets
    ] + [
        a.asset_id
        for round_dict in result.round_protected
        for assets in round_dict.values()
        for a in assets
    ]
    assert len(all_protected) == len(set(all_protected))
    assert not (set(selected) & set(all_protected))


def test_unfilled_slots_are_only_left_when_nothing_could_have_filled_them(analysis):
    result = _run(analysis, [DraftRound(4), ProtectionRound(1), DraftRound(4)])
    leftover_positions = {a.position for a in result.draft.undrafted}
    for team in result.draft.expansion_rosters:
        players = [a for a in team.assets if a.is_player]
        for slot in optimal_lineup(players, analysis.settings).unfilled:
            assert not SLOT_ELIGIBILITY[slot] & leftover_positions
