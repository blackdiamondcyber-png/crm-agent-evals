"""World determinism and shape tests. No network, ever."""

from __future__ import annotations

from crm_agent_evals import tools, world

# Hard-coded from a known-good build. If this ever changes, the generator
# changed and every committed trace/result needs regenerating.
EXPECTED_FINGERPRINT = "f1d84b05fe38c4f6af0d9bfb403b61f63addaabf162169b22f613db78d55f92f"


def test_fingerprint_matches_known_value() -> None:
    conn = world.build_world()
    assert world.world_fingerprint(conn) == EXPECTED_FINGERPRINT


def test_two_builds_are_byte_identical() -> None:
    conn_a = world.build_world()
    conn_b = world.build_world()
    assert world.dump_world(conn_a) == world.dump_world(conn_b)
    assert world.world_fingerprint(conn_a) == world.world_fingerprint(conn_b)


def test_different_seed_gives_different_fingerprint() -> None:
    conn_a = world.build_world(seed=world.SEED)
    conn_b = world.build_world(seed=world.SEED + 1)
    assert world.world_fingerprint(conn_a) != world.world_fingerprint(conn_b)


def test_office_count() -> None:
    conn = world.build_world()
    offices = tools.office_filter_rows(conn)
    assert len(offices) == world.TOTAL_OFFICES == 120


def test_offices_have_expected_shape() -> None:
    conn = world.build_world()
    offices = tools.office_filter_rows(conn)
    for office in offices:
        assert str(office["id"]).startswith("OFF-")
        assert office["specialty"] in world.SPECIALTIES
        assert office["status"] in world.OFFICE_STATUSES
        assert office["city"] in world.CITIES
        assert office["zip"] in world.CITIES[str(office["city"])]


def test_contacts_between_one_and_three_per_office() -> None:
    conn = world.build_world()
    offices = tools.office_filter_rows(conn)
    for office in offices:
        office_id = str(office["id"])
        record = tools.get_office(conn, office_id)
        contacts = record["contacts"]
        assert isinstance(contacts, list)
        assert 1 <= len(contacts) <= 3


def test_duplicate_pairs_exist_and_are_ambiguous() -> None:
    conn = world.build_world()
    assert len(world.DUPLICATE_PAIRS) >= 3
    for pair in world.DUPLICATE_PAIRS:
        matches = tools.office_filter_rows(conn, name_contains=pair.word)
        names = {str(r["name"]) for r in matches}
        assert len(matches) >= 2
        assert pair.name_a in names
        assert pair.name_b in names


def test_last_visit_date_consistent_with_activity_history() -> None:
    conn = world.build_world()
    offices = tools.office_filter_rows(conn)
    for office in offices:
        office_id = str(office["id"])
        history = tools.get_activity_history(conn, office_id, limit=1000)
        activities = history["activities"]
        assert isinstance(activities, list)
        visit_dates = [
            str(a["activity_date"])
            for a in activities
            if isinstance(a, dict) and a["activity_type"] == "visit"
        ]
        expected_last_visit = max(visit_dates) if visit_dates else None
        assert office["last_visit_date"] == expected_last_visit


def test_world_fingerprint_is_sha256_hex() -> None:
    conn = world.build_world()
    fingerprint = world.world_fingerprint(conn)
    assert len(fingerprint) == 64
    int(fingerprint, 16)  # raises if not valid hex
