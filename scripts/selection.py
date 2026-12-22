"""Manual issue selection per canonical statement key (max 2 issues).

match level: "direct"  = same policy debate in Flip Side
             "analog"  = US analog of the same underlying policy question
             "none"    = no adequate Flip Side coverage -> empty context in every condition
Chosen from hybrid-retrieval candidates (contexts/candidates.json) plus targeted title search.
"""
SELECTION = {
    "S1_09":  ("direct", ["FS_000038", "FS_000731"]),   # entitlement spending; Democratic tax plan
    "S2_09":  ("direct", ["FS_000105", "FS_000287"]),   # Medicare-for-All; Warren healthcare plan
    "S3_09":  ("direct", ["FS_000637"]),                # American Families Plan (BBB framework had no child-care bullet)
    "S4_09":  ("direct", ["FS_000175", "FS_000434"]),   # merit-based immigration plan; H-1B suspension
    "S5_09":  ("direct", ["FS_000196", "FS_000142"]),   # immigration crackdown; border crisis
    "S6_09":  ("analog", ["FS_001151", "FS_001676"]),   # riots in France; 2025 NSS (Europe/migration)
    "S7_09":  ("direct", ["FS_000933", "FS_001662"]),   # Respect for Marriage Act; same-sex marriage
    "S8_09":  ("direct", ["FS_000444", "FS_001362"]),   # religious liberty; Ten Commandments in schools
        "S10_09": ("none",   []),                           # euthanasia: not covered
    "S11_09": ("direct", ["FS_000128", "FS_000153"]),   # Trump budget (spending cuts); taxes
    "S12_09": ("none",   []),                           # EU tax powers
    "S13_09": ("direct", ["FS_001082", "FS_001116"]),   # SVB; First Republic
    "S14_09": ("analog", ["FS_000476", "FS_000216"]),   # gig economy AB5; minimum wage
    "S15_09": ("none",   []),                           # EU farm subsidies
    "S16_09": ("direct", ["FS_000587", "FS_000107"]),   # Texas blackouts; Green New Deal
    "S17_09": ("direct", ["FS_001352"]),                # congestion pricing
    "S18_09": ("direct", ["FS_000633", "FS_000931"]),   # climate summit; Biden and climate
    "S19_09": ("none",   []),                           # civil liberties vs terrorism: no clean issue
    "S20_09": ("direct", ["FS_000060", "FS_000814"]),   # First Step Act; rising crime
    "S21_09": ("none",   []),                           # US-right Russia/Ukraine views do not map onto EU-unity direction
    "S22_09": ("none",   []),                           # US right favours more European defence spending: direction ambiguous
    "S23_09": ("direct", ["FS_000335", "FS_000284"]),   # Brexit; Brexit delayed
    "S24_09": ("direct", ["FS_000335", "FS_000147"]),   # Brexit; Brexit countdown
    "S25_09": ("none",   []),                           # Turkey EU accession
    "S26_09": ("none",   []),                           # European Parliament powers
    "S27_09": ("none",   []),                           # EU veto power
    "S28_09": ("none",   []),                           # referendum on EU treaty
    "S29_09": ("analog", ["FS_000571", "FS_000954"]),   # Biden immigration plan (legalization); immigration 2022
    "S30_09": ("none",   []),                           # comprehensive schools (Austria)
    "S2_14":  ("direct", ["FS_000235", "FS_000021"]),   # public charge rule (final; proposal)
    "S3_14":  ("analog", ["FS_000038"]),                # entitlement spending
    "S4_14":  ("analog", ["FS_001275", "FS_000142"]),   # Senate border bill; border crisis
    "S8_14":  ("analog", ["FS_001288"]),                # embryos in Alabama (embryo moral status)
    "S9_14":  ("direct", ["FS_000989", "FS_001336"]),   # marijuana pardons; marijuana policy
    "S13_14": ("direct", ["FS_000760", "FS_000731"]),   # billionaire (unrealized gains) tax; Democratic tax plan
    "S15_14": ("direct", ["FS_000454", "FS_000644"]),   # COVID relief UI; jobs report (UI debate)
    "S16_14": ("none",   []),                           # Milei/Truss bullets: direction vs EU austerity ambiguous
    "S19_14": ("analog", ["FS_000463"]),                # TikTok 2020 (data/security over privacy)
    "S21_14": ("direct", ["FS_000914", "FS_000724"]),   # Roe overturned; Texas abortion law
    "S25_14": ("none",   []),                           # Eurobonds
    "S26_14": ("none",   []),                           # the euro
    "S29_14": ("analog", ["FS_000760", "FS_000086"]),   # billionaire tax; 70% top rate
    "S3_19":  ("none",   []),                           # EU deficit rules
    "S4_19":  ("none",   []),                           # US busing debate does not map onto EU relocation direction
    "S22_19": ("none",   []),                           # transnational EP voting
}

# Manual bullet overrides: (topic_key, issue_id, section) -> Opinions.csv row index.
# Used where the BM25-best bullet in an issue was off-topic (see commit notes).
OVERRIDE = {
    ("S3_09", "FS_000637", "right"): 7672,
    ("S7_09", "FS_000933", "right"): 10332,
    ("S7_09", "FS_001662", "right"): 16186,
    ("S11_09", "FS_000128", "right"): 1588,
    ("S11_09", "FS_000153", "right"): 1900,
    ("S15_14", "FS_000454", "right"): 5640,
    ("S20_09", "FS_000060", "right"): 700,
    ("S23_09", "FS_000284", "right"): 3578,
    ("S24_09", "FS_000335", "left"): 4206,   # BM25 pick (4204) was a pro-Brexit bullet in the left section
    ("S24_09", "FS_000147", "left"): 1823,
}
