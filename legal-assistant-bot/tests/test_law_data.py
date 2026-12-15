"""The fines here were read by hand in the official catalogue (BKatV, version of 12 August 2026)."""
import pytest

from src.calculators import licence_country, penalty, read_speeding, speeding_fine


@pytest.mark.parametrize("number, expected", [
    ("132", "€90 and 1 point"), ("132.3", "€200, 2 points and a 1-month driving ban"),
    ("246.1", "€100 and 1 point"), ("246.2", "€150, 2 points and a 1-month driving ban"),
    ("241", "€500, 2 points and a 1-month driving ban"), ("243b", "€250 and 1 point"),
    ("50", "€200, 2 points and a 1-month driving ban"),
])
def test_fines(law, number, expected):
    assert penalty(law["fines"][number]) == expected


@pytest.mark.parametrize("over, place, expected", [
    (31, "in", "€260, 2 points and a 1-month driving ban"), (40, "in", "€260, 2 points and a 1-month driving ban"),
    (31, "out", "€200 and 1 point"), (40, "out", "€200 and 1 point"),
])
def test_speeding_table(law, over, place, expected):
    assert penalty(speeding_fine(law, over)[place]) == expected


def test_speeding_table_has_no_gaps(law):
    for vehicle in ("car", "heavy", "dangerous_goods_or_bus"):
        fines = [speeding_fine(law, over, vehicle) for over in range(1, 200)]
        for place in ("in", "out"):
            euros = [f[place]["euro"] for f in fines]
            assert euros == sorted(euros), "Driving faster must never be cheaper"


def test_size_of_the_catalogue(law):
    assert len(law["fines"]) > 500 and len(law["sections"]) > 450 and len(law["licences"]) > 80


@pytest.mark.parametrize("question, expected", [
    ("I drove 80 in a 50 zone", {"over": 30, "place": None, "vehicle": "car"}),
    ("25 km/h over the limit in town", {"over": 25, "place": "in", "vehicle": "car"}),
    ("98 instead of 80 with a trailer on a country road", {"over": 18, "place": "out", "vehicle": "heavy"}),
    ("Ich war 21 km/h zu schnell außerorts", {"over": 21, "place": "out", "vehicle": "car"}),
    ("Can I park 5 m before a crossing?", None), ("What is the speed limit in town?", None),
])
def test_read_speeding(question, expected):
    assert read_speeding(question) == expected


def test_licence_countries(law):
    japan = licence_country(law, "Can I convert my Japanese driver's license?")
    assert japan["row"]["theory_test"] == japan["row"]["driving_test"] == "nein"
    assert licence_country(law, "Can I use my Indian licence?")["row"] is None
    assert licence_country(law, "my US driver license")["by_state"]
    assert licence_country(law, "Can I park on the pavement?") is None
