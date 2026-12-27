"""The synthetic labels must agree with the WHO haemoglobin cut-offs.

They did not once: "Non-Anemic" reached down to 11.0 g/dL for women and 12.0 for
men, so the model trained on this data learned the wrong boundary and missed 103
of 573 anemic people on real NHANES blood counts. These tests pin the cut-offs.

Run with:  pytest
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))

from generate_data import generate_anemia_data  # noqa: E402

# WHO, non-pregnant people aged 15 and over, haemoglobin in g/dL.
ANEMIA_CUTOFF = {"Male": 13.0, "Female": 12.0}
MODERATE_CEILING = 11.0
SEVERE_CEILING = 8.0


@pytest.fixture(scope="module")
def df():
    return generate_anemia_data(2000, seed=7)


def test_every_non_anemic_row_is_above_the_who_cutoff(df):
    healthy = df[df.Result == "Non-Anemic"]
    below = healthy[healthy.Hemoglobin < healthy.Gender.map(ANEMIA_CUTOFF)]
    assert below.empty, f"{len(below)} 'Non-Anemic' rows below the WHO cut-off"


def test_every_anemic_row_is_below_the_who_cutoff(df):
    anemic = df[df.Result != "Non-Anemic"]
    above = anemic[anemic.Hemoglobin >= anemic.Gender.map(ANEMIA_CUTOFF)]
    assert above.empty, f"{len(above)} anemic rows at or above the WHO cut-off"


def test_severity_bands_do_not_overlap(df):
    assert df[df.Result == "Severe"].Hemoglobin.max() < SEVERE_CEILING
    moderate = df[df.Result == "Moderate"].Hemoglobin
    assert moderate.min() >= SEVERE_CEILING
    assert moderate.max() < MODERATE_CEILING
    assert df[df.Result == "Mild"].Hemoglobin.min() >= MODERATE_CEILING


def test_all_four_classes_are_present(df):
    assert set(df.Result) == {"Non-Anemic", "Mild", "Moderate", "Severe"}


def test_generation_is_reproducible():
    assert generate_anemia_data(200, seed=1).equals(generate_anemia_data(200, seed=1))


def test_indices_stay_inside_physiological_ranges(df):
    assert df.Hemoglobin.between(4.0, 20.0).all()
    assert df.Hematocrit.between(10.0, 60.0).all()
    assert df.RBC.between(1.0, 8.0).all()
    assert df.MCV.between(50, 120).all()
    assert df.MCH.between(15, 40).all()
    assert df.MCHC.between(24, 38).all()
    assert df.Age.between(15, 84).all()


def test_red_cell_indices_match_their_definitions(df):
    """MCV, MCH and MCHC are derived from Hb, Hct and RBC, plus small noise."""
    assert ((df.MCV - (df.Hematocrit / df.RBC) * 10).abs() < 12).mean() > 0.95
    assert ((df.MCH - (df.Hemoglobin / df.RBC) * 10).abs() < 5).mean() > 0.95
    assert ((df.MCHC - (df.Hemoglobin / df.Hematocrit) * 100).abs() < 3).mean() > 0.95
