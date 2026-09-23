"""The synthetic world: a seeded, deterministic dental sales territory.

Everything in this module is fictional. Office names, contact names, city
names, and products are all generated from a fixed seed. Running build_world()
twice produces byte-identical rows, which is what makes the eval trustworthy:
task expectations are computed from this database by code, and a grader can
rebuild it from scratch and get the same territory every time.
"""

from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta

type JSONValue = None | bool | int | float | str | list[JSONValue] | dict[str, JSONValue]

SEED = 20260915
TODAY = date(2026, 9, 15)

SPECIALTIES = ["general", "pediatric", "orthodontic", "periodontic", "oral_surgery"]
OFFICE_STATUSES = ["customer", "prospect", "lost"]
ACTIVITY_TYPES = ["call", "email", "visit", "demo", "quote", "note"]
QUOTE_STATUSES = ["open", "won", "lost"]
CONTACT_ROLES = [
    "Office Manager",
    "Dentist",
    "Practice Owner",
    "Hygienist",
    "Treatment Coordinator",
]

PRODUCTS = [
    "ClearArc Impression System",
    "PearlWave Intraoral Scanner",
    "SteriPro Autoclave X2",
    "BriteLine LED Curing Light",
    "VistaCore Digital Sensor",
    "PolarMist Chairside Unit",
]

# city -> list of fictional ZIP codes
CITIES: dict[str, list[str]] = {
    "Rockport": ["78130", "78131"],
    "Millbrook": ["60421", "60422", "60423"],
    "Cedar Falls": ["50613", "50614"],
    "Fairview": ["97701", "97702"],
    "Westgate": ["30301", "30302", "30303"],
}

# Specialty-appropriate name suffixes, used to build office names.
SPECIALTY_SUFFIXES: dict[str, list[str]] = {
    "general": ["Dental", "Family Dental", "Dental Care"],
    "pediatric": ["Pediatric Dentistry", "Kids Dental", "Pediatric Dental Care"],
    "orthodontic": ["Orthodontics", "Orthodontic Center", "Braces & Orthodontics"],
    "periodontic": ["Periodontics", "Periodontal Associates", "Gum & Periodontal Care"],
    "oral_surgery": ["Oral Surgery", "Oral & Maxillofacial Surgery", "Oral Surgery Associates"],
}

FLAVOR_WORDS = [
    "Harbor",
    "Riverside",
    "Cedar",
    "Maple",
    "Sunrise",
    "Lakeview",
    "Northgate",
    "Pinecrest",
    "Willow",
    "Stonebridge",
    "Meadow",
    "Foothill",
    "Union",
    "Heritage",
    "Crescent",
    "Ashford",
    "Brookline",
    "Hilltop",
    "Garden",
    "Summit",
    "Bayside",
    "Eastwood",
    "Fairhaven",
    "Copper Creek",
    "Silverleaf",
]

FIRST_NAMES = [
    "Alex",
    "Jordan",
    "Taylor",
    "Morgan",
    "Casey",
    "Riley",
    "Jamie",
    "Drew",
    "Reese",
    "Avery",
    "Quinn",
    "Sam",
    "Devon",
    "Rowan",
    "Blake",
    "Emerson",
    "Kendall",
    "Hayden",
    "Marlowe",
    "Sasha",
]

LAST_NAMES = [
    "Nakamura",
    "Alvarez",
    "Chen",
    "Okafor",
    "Petrov",
    "Singh",
    "Larsson",
    "Kowalski",
    "DaSilva",
    "Haddad",
    "Novak",
    "Fischer",
    "Delgado",
    "Osei",
    "Byrne",
    "Tanaka",
    "Ferreira",
    "Whitfield",
    "Marsh",
    "Castellano",
]

ACTIVITY_SUMMARY_TEMPLATES: dict[str, list[str]] = {
    "call": [
        "Called to check in on the {product} evaluation.",
        "Phone call about restocking supplies, no product discussed.",
        "Called; left a voicemail about scheduling a follow-up.",
    ],
    "email": [
        "Emailed pricing information for the {product}.",
        "Sent over the requested spec sheet by email.",
        "Follow-up email after the last visit, no response yet.",
    ],
    "visit": [
        "Stopped by in person, demoed the {product}.",
        "In-person visit, general check-in with the office manager.",
        "Dropped off samples and discussed the {product}.",
    ],
    "demo": [
        "Ran a full demo of the {product} for the clinical team.",
        "Demoed the {product}; team asked for a formal quote.",
    ],
    "quote": [
        "Walked through the quote for the {product}.",
        "Discussed quote terms and delivery timeline.",
    ],
    "note": [
        "Internal note: office is consolidating vendors this quarter.",
        "Internal note: best contact window is early mornings.",
    ],
}

NEXT_ACTION_TEMPLATES = [
    "Send updated pricing",
    "Schedule a demo",
    "Follow up on the quote",
    "Check in after their board meeting",
    "Confirm the install date",
]


@dataclass(frozen=True)
class DuplicatePair:
    """A pair of offices sharing a distinctive first word, for ambiguity tasks."""

    word: str
    name_a: str
    city_a: str
    name_b: str
    city_b: str


# Deliberate near-duplicates: same distinctive first word, different city.
# make_tasks.py uses `word` to build ambiguous-office prompts.
DUPLICATE_PAIRS = [
    DuplicatePair("Harbor", "Harbor Dental", "Rockport", "Harbor Family Dental", "Millbrook"),
    DuplicatePair(
        "Riverside",
        "Riverside Pediatric Dentistry",
        "Cedar Falls",
        "Riverside Kids Dental",
        "Fairview",
    ),
    DuplicatePair(
        "Summit", "Summit Orthodontics", "Westgate", "Summit Orthodontic Center", "Rockport"
    ),
    DuplicatePair("Cedar", "Cedar Dental Care", "Millbrook", "Cedar Family Dental", "Fairview"),
]

TOTAL_OFFICES = 120


def _office_id(n: int) -> str:
    return f"OFF-{n:04d}"


def _weighted_status(rng: random.Random) -> str:
    # customer 40%, prospect 45%, lost 15%
    return rng.choices(OFFICE_STATUSES, weights=[40, 45, 15], k=1)[0]


def _make_office_name(rng: random.Random, specialty: str, used_names: set[str]) -> str:
    for _ in range(200):
        flavor = rng.choice(FLAVOR_WORDS)
        suffix = rng.choice(SPECIALTY_SUFFIXES[specialty])
        name = f"{flavor} {suffix}"
        if name not in used_names:
            used_names.add(name)
            return name
    raise RuntimeError("could not generate a unique office name")


def _make_person_name(rng: random.Random) -> str:
    return f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"


def _random_past_date(rng: random.Random, max_days_back: int) -> date:
    offset = rng.randint(1, max_days_back)
    return TODAY - timedelta(days=offset)


def build_world(seed: int = SEED) -> sqlite3.Connection:
    """Build the deterministic in-memory world.

    Same seed always produces byte-identical rows (see world_fingerprint).
    """
    rng = random.Random(seed)
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    _create_schema(conn)

    used_names: set[str] = set()
    offices: list[dict[str, object]] = []
    next_id = 1

    # Seed the deliberate near-duplicate pairs first, so they always land
    # at fixed, known ids regardless of later randomization.
    for pair in DUPLICATE_PAIRS:
        for name, city in ((pair.name_a, pair.city_a), (pair.name_b, pair.city_b)):
            used_names.add(name)
            specialty = _specialty_for_name(name)
            offices.append(_build_office_row(rng, _office_id(next_id), name, city, specialty))
            next_id += 1

    while len(offices) < TOTAL_OFFICES:
        city = rng.choice(list(CITIES.keys()))
        specialty = rng.choice(SPECIALTIES)
        name = _make_office_name(rng, specialty, used_names)
        offices.append(_build_office_row(rng, _office_id(next_id), name, city, specialty))
        next_id += 1

    activities_by_office: dict[str, list[dict[str, object]]] = {}
    activity_rows: list[dict[str, object]] = []
    activity_id = 1
    for office in offices:
        office_id = str(office["id"])
        n_activities = rng.randint(0, 6)
        rows_for_office: list[dict[str, object]] = []
        for _ in range(n_activities):
            activity_type = rng.choice(ACTIVITY_TYPES)
            activity_date = _random_past_date(rng, 400)
            template = rng.choice(ACTIVITY_SUMMARY_TEMPLATES[activity_type])
            summary = template.format(product=rng.choice(PRODUCTS))
            has_next_action = rng.random() < 0.25
            next_action = rng.choice(NEXT_ACTION_TEMPLATES) if has_next_action else None
            next_action_date = (
                (activity_date + timedelta(days=rng.randint(3, 21))).isoformat()
                if has_next_action
                else None
            )
            row: dict[str, object] = {
                "id": f"ACT-{activity_id:05d}",
                "office_id": office_id,
                "activity_type": activity_type,
                "summary": summary,
                "activity_date": activity_date.isoformat(),
                "next_action": next_action,
                "next_action_date": next_action_date,
            }
            rows_for_office.append(row)
            activity_rows.append(row)
            activity_id += 1
        activities_by_office[office_id] = rows_for_office

    # Derive last_visit_date from the generated activity history so the two
    # stay consistent by construction.
    for office in offices:
        office_id = str(office["id"])
        visit_dates: list[str] = [
            str(r["activity_date"])
            for r in activities_by_office[office_id]
            if r["activity_type"] == "visit"
        ]
        office["last_visit_date"] = max(visit_dates) if visit_dates else None

    contacts: list[dict[str, object]] = []
    contact_id = 1
    for office in offices:
        n_contacts = rng.randint(1, 3)
        for _ in range(n_contacts):
            contacts.append(
                {
                    "id": f"CON-{contact_id:04d}",
                    "office_id": office["id"],
                    "name": _make_person_name(rng),
                    "role": rng.choice(CONTACT_ROLES),
                }
            )
            contact_id += 1

    quotes: list[dict[str, object]] = []
    quote_id = 1
    for office in offices:
        if office["status"] not in ("customer", "prospect"):
            continue
        if rng.random() < (1.0 / 3.0):
            created = _random_past_date(rng, 180)
            quotes.append(
                {
                    "id": f"QUO-{quote_id:04d}",
                    "office_id": office["id"],
                    "product": rng.choice(PRODUCTS),
                    "amount_usd": rng.randint(2, 45) * 1000,
                    "created_date": created.isoformat(),
                    "status": "open",
                }
            )
            quote_id += 1
        elif rng.random() < 0.2:
            created = _random_past_date(rng, 300)
            quotes.append(
                {
                    "id": f"QUO-{quote_id:04d}",
                    "office_id": office["id"],
                    "product": rng.choice(PRODUCTS),
                    "amount_usd": rng.randint(2, 45) * 1000,
                    "created_date": created.isoformat(),
                    "status": rng.choice(["won", "lost"]),
                }
            )
            quote_id += 1
    # A few historical quotes for lost offices too, for realism.
    for office in offices:
        if office["status"] == "lost" and rng.random() < 0.3:
            created = _random_past_date(rng, 400)
            quotes.append(
                {
                    "id": f"QUO-{quote_id:04d}",
                    "office_id": office["id"],
                    "product": rng.choice(PRODUCTS),
                    "amount_usd": rng.randint(2, 45) * 1000,
                    "created_date": created.isoformat(),
                    "status": "lost",
                }
            )
            quote_id += 1

    follow_ups: list[dict[str, object]] = []
    follow_up_id = 1
    follow_up_reasons = [
        "Promised a follow-up call about pricing",
        "Owner asked to reconnect after their renovation",
        "Pending decision on the open quote",
        "Requested a callback next quarter",
        "Wants a second demo for the new hygienist",
    ]
    for office in offices:
        if office["status"] != "lost" and rng.random() < 0.18:
            due = TODAY + timedelta(days=rng.randint(-10, 30))
            follow_ups.append(
                {
                    "id": f"FUP-{follow_up_id:04d}",
                    "office_id": office["id"],
                    "due_date": due.isoformat(),
                    "reason": rng.choice(follow_up_reasons),
                }
            )
            follow_up_id += 1

    _insert_rows(conn, "offices", offices)
    _insert_rows(conn, "contacts", contacts)
    _insert_rows(conn, "quotes", quotes)
    _insert_rows(conn, "activities", activity_rows)
    _insert_rows(conn, "follow_ups", follow_ups)
    _insert_rows(conn, "products", [{"name": p} for p in PRODUCTS])
    conn.commit()
    return conn


def _specialty_for_name(name: str) -> str:
    for specialty, suffixes in SPECIALTY_SUFFIXES.items():
        for suffix in suffixes:
            if name.endswith(suffix):
                return specialty
    raise ValueError(f"could not infer specialty from name: {name}")


def _build_office_row(
    rng: random.Random, office_id: str, name: str, city: str, specialty: str
) -> dict[str, object]:
    zip_code = rng.choice(CITIES[city])
    status = _weighted_status(rng)
    return {
        "id": office_id,
        "name": name,
        "city": city,
        "zip": zip_code,
        "specialty": specialty,
        "status": status,
        "last_visit_date": None,  # filled in after activities are generated
    }


def _create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE offices (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            city TEXT NOT NULL,
            zip TEXT NOT NULL,
            specialty TEXT NOT NULL,
            status TEXT NOT NULL,
            last_visit_date TEXT
        );

        CREATE TABLE contacts (
            id TEXT PRIMARY KEY,
            office_id TEXT NOT NULL REFERENCES offices(id),
            name TEXT NOT NULL,
            role TEXT NOT NULL
        );

        CREATE TABLE quotes (
            id TEXT PRIMARY KEY,
            office_id TEXT NOT NULL REFERENCES offices(id),
            product TEXT NOT NULL,
            amount_usd INTEGER NOT NULL,
            created_date TEXT NOT NULL,
            status TEXT NOT NULL
        );

        CREATE TABLE activities (
            id TEXT PRIMARY KEY,
            office_id TEXT NOT NULL REFERENCES offices(id),
            activity_type TEXT NOT NULL,
            summary TEXT NOT NULL,
            activity_date TEXT NOT NULL,
            next_action TEXT,
            next_action_date TEXT
        );

        CREATE TABLE follow_ups (
            id TEXT PRIMARY KEY,
            office_id TEXT NOT NULL REFERENCES offices(id),
            due_date TEXT NOT NULL,
            reason TEXT NOT NULL
        );

        CREATE TABLE products (
            name TEXT PRIMARY KEY
        );
        """
    )


def _insert_rows(conn: sqlite3.Connection, table: str, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    columns = list(rows[0].keys())
    placeholders = ", ".join("?" for _ in columns)
    column_list = ", ".join(columns)
    sql = f"INSERT INTO {table} ({column_list}) VALUES ({placeholders})"
    conn.executemany(sql, [tuple(row[c] for c in columns) for row in rows])


def dump_world(conn: sqlite3.Connection) -> dict[str, list[dict[str, JSONValue]]]:
    """Snapshot every table as plain dicts, ordered by primary key.

    Used for both the fingerprint and for state-diffing in the grader.
    """
    dump: dict[str, list[dict[str, JSONValue]]] = {}
    for table, order_col in (
        ("offices", "id"),
        ("contacts", "id"),
        ("quotes", "id"),
        ("activities", "id"),
        ("follow_ups", "id"),
        ("products", "name"),
    ):
        cursor = conn.execute(f"SELECT * FROM {table} ORDER BY {order_col}")
        columns = [d[0] for d in cursor.description]
        rows: list[dict[str, JSONValue]] = [
            dict(zip(columns, row, strict=True)) for row in cursor.fetchall()
        ]
        dump[table] = rows
    return dump


def world_fingerprint(conn: sqlite3.Connection) -> str:
    """A sha256 hash over the canonical dump. Deterministic given the seed."""
    dump = dump_world(conn)
    canonical = json.dumps(dump, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
