import pytest

from gbi_rag.textfix import clean, fix_garbled, suspicious


@pytest.mark.parametrize("garbled, fixed", [
    ("Path Z: W Widgetry idgetry - Sample", "Path Z: Widgetry - Sample"),
    ("Sample Spro\nSprocket\ncket\nCounter", "Sample Sprocket\nCounter"),
    ("Widget R\nRatio\natio (WR)", "Widget Ratio (WR)"),
    ("BUILDING ENVEL ENVELOPE OPE", "BUILDING ENVELOPE"),
    ("PRO PROJECT JECT MANA MANAGEMENT GEMENT", "PROJECT MANAGEMENT"),
    ("ANSI/A ANSI/ASHRAE/IES SHRAE/IES S Standard tandard 90 90..1-2010 1-2010,, Appendix G",
     "ANSI/ASHRAE/IES Standard 90.1-2010, Appendix G"),
    ("Indoor Air Quality (IA (IAQ) Q) Testing", "Indoor Air Quality (IAQ) Testing"),
    ("Requirements, equirements, and", "Requirements, and"),
    ("Sound LLevel\nevel limits", "Sound Level limits"),
    ("MANA MANAGEMENT plan", "MANAGEMENT plan"),
    ("Site Location ocation map", "Site Location map"),
    ("Water Inde Indexx", "Water Index"),
    ("B. Guy Guy, Modern", "B. Guy, Modern"),
])
def test_garbled_layers_are_repaired(garbled, fixed):
    assert clean(garbled) == fixed


@pytest.mark.parametrize("text", [
    "the the",                                   # real repeated word
    "It is what it is.",
    "had had a meeting that that team held",
    "in inside side",                            # both fragments ordinary words: left alone
    "to today day",
    "Standard 90.1-2010, Appendix G",
    "an EPA EPD",                                # caps but not a prefix echo
    "HVAC HVAC systems",                         # exact repeat, not a strict prefix
    "USA USAGE",                                 # caps prefix shorter than 4 letters
    "Level 2 and level 3",
    "...and so on.. wait",                       # dots not between digits
    "www.example.com",
    "| a | b |\n|---|---|",
])
def test_real_text_is_not_changed(text):
    assert clean(text) == text


def test_fixes_are_reported():
    _, fixes = fix_garbled("P Performance erformance and S Standard tandard")
    assert len(fixes) == 2 and all(f.startswith("triple:") for f in fixes)


def test_whitespace_around_a_fix_is_kept():
    assert clean("x\n\nP Performance erformance\n\ny") == "x\n\nPerformance\n\ny"


def test_suspicious_flags_unhandled_overlap():
    assert "HV HVA" in suspicious("Design Guidelines for HV HVA AC-R C-Related")
    assert suspicious("Plain correct text about HVAC systems.") == []
