"""Property claims bind exact settings and separate tested from guaranteed (MIT licensed)."""

from dataclasses import replace

from preference_fixtures import api


def test_property_cards_bind_each_config_and_preserve_research_maturity():
    from gepa_mindfulness.participatory_agency.preference_cards import property_card

    for method in ("condorcet_single_round", "condorcet_recursive", "split_cycle", "ranked_pairs"):
        config = api().ResolutionConfig(method)
        card = property_card(config, enabled=True)
        assert card.config == config
        assert card.maturity == "experimental"
        assert "positive_involvement" in card.relaxed_properties
        assert "bounded_voter_resolvability" in card.relaxed_properties
        assert (
            card.responsible_authority == "Host-authenticated legitimate collective decision owner"
        )
        assert type(card).from_dict(card.to_dict()) == card
        changed = property_card(replace(config, min_observed_fraction=1.0), enabled=True)
        assert changed.card_id != card.card_id
        assert any(c.evidence_kind == "implementation_invariant" for c in card.claims)
        assert any(c.evidence_kind == "tested_finite_domain" for c in card.claims)
    assert property_card(object()) is None
