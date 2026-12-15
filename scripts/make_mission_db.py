"""Generate the SYNTHETIC mission-log database used by the agent (M4).

Everything here is invented: the units ("99th Synthetic ..."), grids, times (2030) and events.
The categories (mission types, report types, evacuation precedence) follow the field manuals so that
questions can need both the data and the doctrine, e.g. "which URGENT casualties were evacuated later
than the manual allows?". The output is deterministic for a given seed.

    python scripts/make_mission_db.py            # -> data/mission_logs.db
"""
import argparse
import os
import random
import sqlite3
from datetime import datetime, timedelta

SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE units (
    unit_id   TEXT PRIMARY KEY,           -- e.g. 'A/1-99IN'
    name      TEXT NOT NULL,
    unit_type TEXT NOT NULL,              -- infantry, cavalry, engineer, field artillery, support, medical
    echelon   TEXT NOT NULL,              -- brigade, battalion, squadron, company, troop
    parent_id TEXT REFERENCES units(unit_id)
);
CREATE TABLE missions (
    mission_id   TEXT PRIMARY KEY,        -- e.g. 'M-0042'
    unit_id      TEXT NOT NULL REFERENCES units(unit_id),
    mission_type TEXT NOT NULL,           -- movement to contact, area defense, screen, ...
    terrain      TEXT NOT NULL,           -- urban, jungle, mountain, desert, forest
    start_time   TEXT NOT NULL,           -- ISO 8601, local time
    end_time     TEXT,                    -- NULL while in progress
    grid         TEXT NOT NULL,           -- fictional MGRS-style grid
    status       TEXT NOT NULL            -- completed, aborted, in progress
);
CREATE TABLE reports (
    report_id   INTEGER PRIMARY KEY,
    mission_id  TEXT NOT NULL REFERENCES missions(mission_id),
    unit_id     TEXT NOT NULL REFERENCES units(unit_id),
    report_type TEXT NOT NULL,            -- SPOTREP, SITREP, MEDEVAC, CBRN 1, PATROLREP, SCATMINREC
    sent_time   TEXT NOT NULL,
    summary     TEXT NOT NULL
);
CREATE TABLE casualties (
    casualty_id TEXT PRIMARY KEY,         -- e.g. 'C-017'
    mission_id  TEXT NOT NULL REFERENCES missions(mission_id),
    unit_id     TEXT NOT NULL REFERENCES units(unit_id),
    precedence  TEXT NOT NULL,            -- URGENT, URGENT-SURG, PRIORITY, ROUTINE, CONVENIENCE
    evac_method TEXT NOT NULL,            -- MEDEVAC or CASEVAC
    injury_time TEXT NOT NULL,
    evac_time   TEXT NOT NULL,            -- arrival at the medical treatment facility
    evac_minutes INTEGER NOT NULL,        -- minutes from injury to arrival (evac_time - injury_time)
    outcome     TEXT NOT NULL             -- returned to duty, evacuated further, died of wounds
);
CREATE TABLE equipment (
    unit_id     TEXT NOT NULL REFERENCES units(unit_id),
    item        TEXT NOT NULL,
    authorized  INTEGER NOT NULL,
    on_hand     INTEGER NOT NULL,
    operational INTEGER NOT NULL,
    as_of       TEXT NOT NULL,
    PRIMARY KEY (unit_id, item)
);
"""

BDE = ("1-99BCT", "1st Brigade Combat Team, 99th Synthetic Division", "infantry", "brigade", None)
BATTALIONS = [
    ("1-99IN", "1st Battalion, 99th Synthetic Infantry", "infantry", "battalion"),
    ("2-99IN", "2nd Battalion, 99th Synthetic Infantry", "infantry", "battalion"),
    ("3-99CAV", "3rd Squadron, 99th Synthetic Cavalry", "cavalry", "squadron"),
    ("99BEB", "99th Synthetic Brigade Engineer Battalion", "engineer", "battalion"),
    ("4-99FA", "4th Battalion, 99th Synthetic Field Artillery", "field artillery", "battalion"),
    ("99BSB", "99th Synthetic Brigade Support Battalion", "support", "battalion"),
]
SUBUNITS = {"1-99IN": "ABC", "2-99IN": "ABC", "3-99CAV": "ABC", "99BEB": "AB", "99BSB": "C"}
SUB_TYPE = {"99BSB": "medical"}

MISSION_TYPES = {
    "infantry": ["movement to contact", "area defense", "attack", "reconnaissance in force", "convoy security"],
    "cavalry": ["screen", "route reconnaissance", "area reconnaissance", "guard", "reconnaissance in force"],
    "engineer": ["breach", "route clearance", "obstacle emplacement", "survivability positions"],
    "medical": ["casualty evacuation", "area support"],
}
TERRAIN = ["urban", "jungle", "mountain", "desert", "forest"]
PRECEDENCE = ["URGENT", "URGENT-SURG", "PRIORITY", "ROUTINE", "CONVENIENCE"]
PREC_W = [0.25, 0.1, 0.3, 0.3, 0.05]
LIMIT_MIN = {"URGENT": 60, "URGENT-SURG": 60, "PRIORITY": 240, "ROUTINE": 1440, "CONVENIENCE": 2880}
EQUIPMENT = {
    "infantry": [("M4 carbine", 120), ("M240B machine gun", 12), ("JLTV", 10), ("AN/PRC-117G radio", 8),
                 ("night vision device", 110)],
    "cavalry": [("M4 carbine", 90), ("M240B machine gun", 14), ("JLTV", 16), ("AN/PRC-117G radio", 12),
                ("small UAS", 4)],
    "engineer": [("M4 carbine", 80), ("mine-clearing line charge", 4), ("route clearance vehicle", 6),
                 ("AN/PRC-117G radio", 6)],
    "medical": [("ground ambulance", 8), ("AN/PRC-117G radio", 6), ("litter", 40)],
}
ENEMY = ["dismounted squad", "two BMP-type vehicles", "sniper team", "mortar section", "UAS overflight",
         "technical vehicle", "observation post"]


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M")


def grid(rng):
    return f"38S NB {rng.randrange(10000):05d} {rng.randrange(10000):05d}"


def build(path, seed=7):
    rng = random.Random(seed)
    if os.path.exists(path):
        os.remove(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    db.executemany("INSERT INTO meta VALUES (?, ?)", [
        ("notice", "SYNTHETIC DATA. All units, places, times and events are invented for testing."),
        ("generator", f"scripts/make_mission_db.py seed={seed}"),
    ])

    units = [BDE]
    for bid, name, utype, ech in BATTALIONS:
        units.append((bid, name, utype, ech, BDE[0]))
        for letter in SUBUNITS.get(bid, ""):
            st = SUB_TYPE.get(bid, utype)
            sech = "troop" if utype == "cavalry" else "company"
            label = {"troop": "Troop", "company": "Company"}[sech]
            units.append((f"{letter}/{bid}", f"{letter} {label}, {name}", st, sech, bid))
    db.executemany("INSERT INTO units VALUES (?, ?, ?, ?, ?)", units)
    line_units = [u for u in units if u[3] in ("company", "troop")]

    start = datetime(2030, 3, 1, 5, 0)
    missions, reports, casualties = [], [], []
    for n in range(1, 161):
        u = rng.choice(line_units)
        mtype = rng.choice(MISSION_TYPES[u[2]])
        terrain = rng.choice(TERRAIN)
        t0 = start + timedelta(days=rng.uniform(0, 91), minutes=0)
        t0 = t0.replace(second=0, microsecond=0, minute=rng.choice([0, 15, 30, 45]))
        dur = timedelta(hours=rng.choice([2, 3, 4, 6, 8, 12, 18, 24]))
        mid = f"M-{n:04d}"
        status = "aborted" if rng.random() < 0.08 else "completed"
        end = t0 + dur
        if t0 > datetime(2030, 5, 30):
            status, end = "in progress", None
        missions.append((mid, u[0], mtype, terrain, iso(t0), end and iso(end), grid(rng), status))

        rid_t = t0 + timedelta(minutes=rng.randrange(20, 90))
        reports.append((None, mid, u[0], "SITREP", iso(rid_t), f"{mtype} under way, all elements accounted for"))
        for _ in range(rng.choice([0, 1, 1, 2, 3])):
            rt = t0 + timedelta(minutes=rng.randrange(10, int(dur.total_seconds() // 60)))
            reports.append((None, mid, u[0], "SPOTREP", iso(rt),
                            f"{rng.choice(ENEMY)} observed at {grid(rng)}"))
        if u[2] in ("infantry", "cavalry") and rng.random() < 0.35:
            reports.append((None, mid, u[0], "PATROLREP", iso(t0 + dur - timedelta(minutes=30)),
                            "patrol complete, no further contact"))
        if mtype in ("obstacle emplacement", "area defense", "breach") and rng.random() < 0.5:
            reports.append((None, mid, u[0], "SCATMINREC", iso(t0 + timedelta(hours=1)),
                            f"scatterable minefield emplaced at {grid(rng)}"))
        if rng.random() < 0.04:
            reports.append((None, mid, u[0], "CBRN 1", iso(t0 + timedelta(minutes=rng.randrange(30, 120))),
                            "suspected chemical agent, M8 paper positive, unit at MOPP 4"))

        n_cas = rng.choices([0, 1, 2, 3], [0.55, 0.25, 0.13, 0.07])[0] if mtype != "area support" else 0
        for _ in range(n_cas):
            prec = rng.choices(PRECEDENCE, PREC_W)[0]
            method = "CASEVAC" if terrain in ("jungle", "mountain") and rng.random() < 0.6 else \
                rng.choice(["MEDEVAC", "MEDEVAC", "CASEVAC"])
            ti = t0 + timedelta(minutes=rng.randrange(15, int(dur.total_seconds() // 60)))
            limit = LIMIT_MIN[prec]
            late = rng.random() < (0.3 if method == "CASEVAC" else 0.12)
            mins = rng.randrange(int(limit * 1.1), int(limit * 2.2)) if late else \
                rng.randrange(max(15, limit // 4), limit)
            outcome = rng.choices(["returned to duty", "evacuated further", "died of wounds"],
                                  [0.5, 0.45, 0.05 if prec.startswith("URGENT") else 0.0])[0]
            casualties.append([mid, u[0], prec, method, iso(ti), iso(ti + timedelta(minutes=mins)), mins, outcome])
            if method == "MEDEVAC":
                reports.append((None, mid, u[0], "MEDEVAC", iso(ti + timedelta(minutes=rng.randrange(2, 10))),
                                f"9-line request, 1 patient {prec}"))
    casualties.sort(key=lambda c: c[4])
    casualties = [(f"C-{i:03d}", *c) for i, c in enumerate(casualties, 1)]
    db.executemany("INSERT INTO missions VALUES (?, ?, ?, ?, ?, ?, ?, ?)", missions)
    db.executemany("INSERT INTO reports VALUES (?, ?, ?, ?, ?, ?)", sorted(reports, key=lambda r: r[4]))
    db.executemany("INSERT INTO casualties VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", casualties)

    eq = []
    for u in line_units:
        for item, auth in EQUIPMENT[u[2]]:
            on_hand = auth - rng.choice([0, 0, 0, 1, 2, auth // 10])
            operational = on_hand - rng.choice([0, 0, 1, 1, 2, max(1, on_hand // 5)])
            eq.append((u[0], item, auth, on_hand, max(0, operational), "2030-05-31"))
    db.executemany("INSERT INTO equipment VALUES (?, ?, ?, ?, ?, ?)", eq)
    db.commit()
    counts = {t: db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("units", "missions", "reports", "casualties", "equipment")}
    db.close()
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/mission_logs.db")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    print(build(a.out, a.seed))
