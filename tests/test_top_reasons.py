"""top_reasons: which findings the results page shows next to the verdict."""

import pytest

from src.evidence import GENUINE_CODES
from src.models import Flag, ModuleResult
from src.scoring import collect_all_flags, create_analysis_result
from src.scoring.authenticity import ISSUER_SIGNED_CODES
from src.scoring.doubts import UNVERIFIED_ORIGIN_CODES
from src.preview import collect_numbered_boxes
from src.summary import MAX_TOP_REASONS, generate_rich_summary, get_flag_sentence, top_reasons


def _flag(severity: str, code: str) -> Flag:
    return Flag(severity=severity, code=code, message=code)


def test_keeps_the_most_severe_and_stops_at_the_limit():
    flags = [
        _flag("critical", "A"),
        _flag("high", "B"),
        _flag("high", "C"),
        _flag("high", "D"),
        _flag("medium", "E"),
    ]
    assert [f.code for f in top_reasons(flags)] == ["A", "B", "C", "D"]
    assert MAX_TOP_REASONS == 4


def test_low_severity_is_never_a_reason():
    flags = [_flag("medium", "A"), _flag("low", "B")]
    assert [f.code for f in top_reasons(flags)] == ["A"]


def _analysed(*flags: Flag, document_type: str = "invoice", **options):
    modules = [ModuleResult(module="metadata", flags=list(flags), score=90, confidence=1.0)]
    return create_analysis_result(file_hash="h", module_results=modules, document_type=document_type, analysis_time_ms=1,
                                  **options)


def test_what_holds_the_verdict_is_a_reason_whatever_its_severity():
    """An orange verdict came with no reason at all (#398)."""
    for code in sorted(UNVERIFIED_ORIGIN_CODES):
        result = _analysed(_flag("low", code), _flag("low", "META_NO_AUTHOR"))
        assert result.band == "REVIEW"
        reasons = top_reasons(collect_all_flags(result.modules), band=result.band, holding=result.holding_codes)
        assert [f.code for f in reasons] == [code]
        assert len(generate_rich_summary(result, "fr").bullets) == 1        # the JSON report


@pytest.mark.parametrize("others", [[], [_flag("medium", code) for code in sorted(ISSUER_SIGNED_CODES)]])
def test_a_crashed_detector_is_a_reason(others):
    result = _analysed(_flag("low", "MODULE_ERROR"), *others, hard_detector_blinded=True)
    assert (result.band, result.holding_codes) == ("REVIEW", {"MODULE_ERROR"})
    reasons = top_reasons(collect_all_flags(result.modules), band=result.band, holding=result.holding_codes)
    assert [f.code for f in reasons] == ["MODULE_ERROR"]
    assert len(generate_rich_summary(result, "fr").bullets) == 1


def test_the_report_names_it_beside_two_worse_findings_of_its_theme():
    result = _analysed(_flag("medium", "META_IMAGE_CONVERSION"), _flag("medium", "META_NO_METADATA"),
                       _flag("low", "META_VIRTUAL_PRINTER"))
    assert result.holding_codes == {"META_VIRTUAL_PRINTER"}
    assert any("imprimante virtuelle" in bullet for bullet in generate_rich_summary(result, "fr").bullets)


def test_four_worse_findings_do_not_push_out_what_holds_the_verdict():
    flags = [_flag("high", "A"), _flag("high", "B"), _flag("medium", "C"), _flag("medium", "D"), _flag("low", "H")]
    assert [f.code for f in top_reasons(flags, holding={"H"})] == ["A", "B", "C", "H"]


def test_several_findings_that_hold_the_verdict_do_not_push_out_the_worst_ones():
    flags = [_flag("critical", "A"), _flag("high", "B"), _flag("medium", "C"), _flag("medium", "D"),
             *(_flag("low", code) for code in "HIJK")]
    assert [f.code for f in top_reasons(flags, holding=set("HIJK"))] == ["A", "B", "C", "H"]
    # One of them is already among the four worst: nothing moves.
    assert [f.code for f in top_reasons(flags, holding=set("BHIJK"))] == ["A", "B", "C", "D"]


def test_the_report_names_a_medium_finding_that_holds_the_verdict_behind_two_others():
    result = _analysed(_flag("medium", "META_IMAGE_CONVERSION"), _flag("medium", "META_NO_METADATA"),
                       _flag("medium", "META_VIRTUAL_PRINTER"))
    assert result.holding_codes == {"META_VIRTUAL_PRINTER"}
    assert any("imprimante virtuelle" in bullet for bullet in generate_rich_summary(result, "fr").bullets)


def test_a_low_finding_that_holds_nothing_stays_in_the_details():
    green = _analysed(_flag("low", "META_VIRTUAL_PRINTER"), document_type="cv")
    assert (green.band, green.holding_codes) == ("GENUINE", set())
    red = _analysed(_flag("high", "META_ONLINE_CONVERTER"), _flag("low", "META_VIRTUAL_PRINTER"))
    assert (red.band, red.holding_codes) == ("SUSPICIOUS", {"META_ONLINE_CONVERTER"})


def test_genuine_direction_codes_are_never_a_reason():
    # Every code, not next(iter(...)): a frozenset's order changes with the
    # hash seed, so picking one made the test random. The issuer's signature
    # also outweighs "A" itself: tests/test_pades.py covers that case.
    for genuine in sorted(GENUINE_CODES - ISSUER_SIGNED_CODES):
        flags = [_flag("high", genuine), _flag("medium", "A")]
        assert [f.code for f in top_reasons(flags)] == ["A"], genuine


def test_no_flags_gives_no_reasons():
    assert top_reasons([]) == []


def test_converter_name_keeps_the_spelling_of_the_file():
    from src.summary import get_flag_sentence
    flag = Flag(severity="high", code="META_ONLINE_CONVERTER", message="m",
                details={"detected_tool": "ilovepdf", "producer": "iLovePDF"})
    assert get_flag_sentence(flag, "fr").startswith("Traité par iLovePDF, un éditeur en ligne : ")


def test_the_same_sentence_is_one_reason_with_every_box():
    def at(x, code="A", message="same"):
        return Flag("high", code, message, {"page": 0, "bbox": (x, 0, x + 5, 5)})

    others = [Flag("medium", code, code) for code in ("B", "C", "D")]
    reasons = top_reasons([at(0), at(10), at(10), at(20), *others])

    # The repeats take one place: the three other reasons are all shown.
    assert [f.code for f in reasons] == ["A", "B", "C", "D"]
    assert [box for box, number in collect_numbered_boxes(reasons, 0) if number == 1] == [
        (0.0, 0.0, 5.0, 5.0), (10.0, 0.0, 15.0, 5.0), (20.0, 0.0, 25.0, 5.0)]


def test_a_repeat_keeps_the_sentence_of_its_finding():
    def hidden(page):
        return Flag("high", "INVISIBLE_TEXT_MISMATCH", "hidden text",
                    {"instances": [{"page": page, "bbox": (0, 0, 5, 5)}]})

    [reason] = top_reasons([hidden(0), hidden(1)])

    assert get_flag_sentence(reason, "fr") == get_flag_sentence(hidden(0), "fr")
    assert [len(collect_numbered_boxes([reason], page)) for page in (0, 1)] == [1, 1]
