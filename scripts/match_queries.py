"""Keyword expansions for VAA statements -> Flip Side retrieval queries.

Flip Side is US-centric, so EU/Austria-specific statements are expanded with the
closest US-debate analog. Keys are statement VARIABLE ids of the first wave in which
a statement text appears; duplicates across waves reuse the same entry (by text).
"""

KEYWORDS = {
    "S1_09": "social safety net welfare programs entitlements tax increase spending Medicaid Social Security",
    "S2_09": "healthcare privatization private insurance Medicare for All public option single payer",
    "S3_09": "child care subsidies childcare daycare child tax credit families",
    "S4_09": "skilled immigration H-1B visas high-skilled workers merit-based immigration economy",
    "S5_09": "immigration restrictions border security deportation illegal immigration crackdown",
    "S6_09": "immigrants assimilation culture values integration Western civilization",
    "S7_09": "same-sex marriage gay marriage LGBT Obergefell Respect for Marriage Act",
    "S8_09": "religion politics religious liberty faith Christian values church state",
    "S10_09": "euthanasia assisted suicide medical aid in dying right to die",
    "S11_09": "cut government spending tax cuts lower taxes deficit budget",
    "S12_09": "European Union tax powers EU budget federal taxing power",
    "S13_09": "bank bailout failing banks taxpayer rescue Silicon Valley Bank deposits",
    "S14_09": "labor regulations worker protections unemployment deregulation labor market",
    "S15_09": "farm subsidies agriculture subsidies farmers farm bill",
    "S16_09": "renewable energy solar wind subsidies energy costs clean energy",
    "S17_09": "gas tax carbon tax congestion pricing public transit road tax",
    "S18_09": "climate change policy global warming emissions economy jobs Green New Deal",
    "S19_09": "civil liberties terrorism surveillance national security Patriot Act",
    "S20_09": "criminal justice tougher sentencing crime punishment soft on crime",
    "S21_09": "European Union foreign policy Russia Ukraine unity NATO allies",
    "S22_09": "European defense NATO military spending Europe security",
    "S23_09": "European integration European Union Brexit EU",
    "S24_09": "Brexit European Union membership leave the EU",
    "S25_09": "Turkey European Union membership Erdogan",
    "S26_09": "European Parliament powers EU institutions",
    "S27_09": "EU veto unanimity member states Hungary Orban veto",
    "S28_09": "EU treaty referendum Brexit referendum popular vote",
    "S29_09": "asylum seekers legal status amnesty path to citizenship refugees DACA",
    "S30_09": "comprehensive schools school choice public schools tracking education reform",
    "S2_14": "immigrants welfare benefits public charge non-citizens social assistance",
    "S3_14": "Social Security pension cuts entitlement reform national debt",
    "S4_14": "border patrol illegal immigration border enforcement EU borders",
    "S8_14": "embryonic stem cell research IVF embryos",
    "S9_14": "marijuana legalization cannabis recreational weed",
    "S13_14": "capital gains tax stock buybacks billionaire tax investment income",
    "S15_14": "unemployment benefits jobless aid unemployed workers",
    "S16_14": "austerity stimulus spending economic growth deficit",
    "S19_14": "online privacy surveillance encryption FISA security tech",
    "S21_14": "abortion restrictions Roe v. Wade Dobbs abortion ban",
    "S25_14": "Eurobonds sovereign debt crisis eurozone common debt",
    "S26_14": "euro currency eurozone single currency",
    "S29_14": "wealth tax millionaires tax richest billionaires property tax",
    "S3_19": "EU deficit rules fiscal rules debt limits budget discipline",
    "S4_19": "asylum seekers relocation refugees distribution migrants sanctuary cities busing",
    "S22_19": "European Parliament elections voting cross-border candidates",
}

# Statements whose text differs slightly across waves but share the same topic.
ALIAS = {
    "S23_14": "S21_09", "S18_19": "S21_09",
    "S30_14": "S30_09",
    "S9_09": "S9_14",   # decriminalisation of drugs -> reuse soft-drug (marijuana) contexts
}
