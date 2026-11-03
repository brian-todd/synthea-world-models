"""Column names and types for the Synthea v4.0.0 CSV tables we use.

Checked against the headers Synthea v4.0.0 actually writes, not only the data dictionary
(which, for example, calls the immunization cost column ``Cost``; the file says
``BASE_COST``). Ingest fails if a header differs from this.

Types: timestamps are ISO 8601 UTC (``TIMESTAMPTZ``). Condition and careplan START/STOP and
patient BIRTHDATE/DEATHDATE are dates with no time (``DATE``), written in the JVM's
timezone, which generation pins to UTC.
"""

from dataclasses import dataclass

TS = "TIMESTAMPTZ"
DATE = "DATE"
STR = "VARCHAR"
NUM = "DOUBLE"


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    required: bool = False


def _cols(*spec: tuple[str, str, bool]) -> tuple[Column, ...]:
    return tuple(Column(n, t, r) for n, t, r in spec)


SCHEMAS: dict[str, tuple[Column, ...]] = {
    "patients": _cols(
        ("Id", STR, True),
        ("BIRTHDATE", DATE, True),
        ("DEATHDATE", DATE, False),
        ("SSN", STR, False),
        ("DRIVERS", STR, False),
        ("PASSPORT", STR, False),
        ("PREFIX", STR, False),
        ("FIRST", STR, False),
        ("MIDDLE", STR, False),
        ("LAST", STR, False),
        ("SUFFIX", STR, False),
        ("MAIDEN", STR, False),
        ("MARITAL", STR, False),
        ("RACE", STR, True),
        ("ETHNICITY", STR, True),
        ("GENDER", STR, True),
        ("BIRTHPLACE", STR, False),
        ("ADDRESS", STR, False),
        ("CITY", STR, False),
        ("STATE", STR, True),
        ("COUNTY", STR, False),
        ("FIPS", STR, False),
        ("ZIP", STR, False),
        ("LAT", NUM, False),
        ("LON", NUM, False),
        ("HEALTHCARE_EXPENSES", NUM, False),
        ("HEALTHCARE_COVERAGE", NUM, False),
        ("INCOME", NUM, False),
    ),
    "encounters": _cols(
        ("Id", STR, True),
        ("START", TS, True),
        ("STOP", TS, False),
        ("PATIENT", STR, True),
        ("ORGANIZATION", STR, False),
        ("PROVIDER", STR, False),
        ("PAYER", STR, False),
        ("ENCOUNTERCLASS", STR, True),
        ("CODE", STR, True),
        ("DESCRIPTION", STR, False),
        ("BASE_ENCOUNTER_COST", NUM, False),
        ("TOTAL_CLAIM_COST", NUM, False),
        ("PAYER_COVERAGE", NUM, False),
        ("REASONCODE", STR, False),
        ("REASONDESCRIPTION", STR, False),
    ),
    "conditions": _cols(
        ("START", DATE, True),
        ("STOP", DATE, False),
        ("PATIENT", STR, True),
        ("ENCOUNTER", STR, True),
        ("SYSTEM", STR, False),
        ("CODE", STR, True),
        ("DESCRIPTION", STR, False),
    ),
    "medications": _cols(
        ("START", TS, True),
        ("STOP", TS, False),
        ("PATIENT", STR, True),
        ("PAYER", STR, False),
        ("ENCOUNTER", STR, True),
        ("CODE", STR, True),
        ("DESCRIPTION", STR, False),
        ("BASE_COST", NUM, False),
        ("PAYER_COVERAGE", NUM, False),
        ("DISPENSES", NUM, False),
        ("TOTALCOST", NUM, False),
        ("REASONCODE", STR, False),
        ("REASONDESCRIPTION", STR, False),
    ),
    "procedures": _cols(
        ("START", TS, True),
        ("STOP", TS, False),
        ("PATIENT", STR, True),
        ("ENCOUNTER", STR, True),
        ("SYSTEM", STR, False),
        ("CODE", STR, True),
        ("DESCRIPTION", STR, False),
        ("BASE_COST", NUM, False),
        ("REASONCODE", STR, False),
        ("REASONDESCRIPTION", STR, False),
    ),
    "observations": _cols(
        ("DATE", TS, True),
        ("PATIENT", STR, True),
        ("ENCOUNTER", STR, False),
        ("CATEGORY", STR, False),
        ("CODE", STR, True),
        ("DESCRIPTION", STR, False),
        ("VALUE", STR, False),
        ("UNITS", STR, False),
        ("TYPE", STR, True),
    ),
    "immunizations": _cols(
        ("DATE", TS, True),
        ("PATIENT", STR, True),
        ("ENCOUNTER", STR, True),
        ("CODE", STR, True),
        ("DESCRIPTION", STR, False),
        ("BASE_COST", NUM, False),
    ),
    "careplans": _cols(
        ("Id", STR, True),
        ("START", DATE, True),
        ("STOP", DATE, False),
        ("PATIENT", STR, True),
        ("ENCOUNTER", STR, True),
        ("CODE", STR, True),
        ("DESCRIPTION", STR, False),
        ("REASONCODE", STR, False),
        ("REASONDESCRIPTION", STR, False),
    ),
}


def parquet_name(column: str) -> str:
    """Column name in the interim Parquet files: lower case (``ENCOUNTERCLASS`` ->
    ``encounterclass``)."""
    return column.lower()
