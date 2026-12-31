"""When the software a file names came out: "Microsoft® Word 2021", "Skia/PDF m131", "macOS Version 15.1"."""

import re
from bisect import bisect_right
from collections.abc import Iterator
from datetime import datetime, timedelta

# Test versions go around for months before the release: macOS 12 in July for October, Chrome in advance of ten weeks.
BEFORE_RELEASE = timedelta(days=200)

_Releases = dict[tuple[int, ...], datetime]


def _days(releases: dict[str, str]) -> _Releases:
    return {tuple(map(int, version.split("."))): datetime.fromisoformat(day) for version, day in releases.items()}


# A version that is not listed counts as the last one before it, so a table that is
# not up to date accuses less, never wrongly.
_SOFTWARE: tuple[tuple[re.Pattern, _Releases], ...] = (
    # chromiumdash.appspot.com, stable versions. Skia is the part of Chrome that writes the PDF
    (re.compile(r"\b(?:Skia/PDF m|(?:HeadlessChrome|Chrome|Chromium|Edg)/)(\d{2,3})\b"), _days({
        "55": "2016-11-29", "60": "2017-07-25", "65": "2018-03-06", "70": "2018-10-16", "75": "2019-06-04", "80": "2020-02-04",
        "85": "2020-08-25", "90": "2021-04-13", "95": "2021-10-19", "100": "2022-03-29", "105": "2022-08-30", "110": "2023-02-07",
        "115": "2023-07-18", "120": "2023-12-05", "125": "2024-05-14", "130": "2024-10-15", "135": "2025-04-01", "140": "2025-09-02",
        "145": "2026-02-10", "150": "2026-06-30", "155": "2026-10-06"})),
    # endoflife.date
    (re.compile(r"\b(?:macOS|Mac OS X)(?: Version)? (\d{2}(?:\.\d{1,2})?)\b"), _days({
        "10.5": "2007-10-26", "10.6": "2009-08-28", "10.7": "2011-07-20", "10.8": "2012-07-25", "10.9": "2013-10-22", "10.10": "2014-10-16",
        "10.11": "2015-09-30", "10.12": "2016-09-20", "10.13": "2017-09-25", "10.14": "2018-09-24", "10.15": "2019-10-07", "11": "2020-11-12",
        "12": "2021-10-25", "13": "2022-10-24", "14": "2023-09-26", "15": "2024-09-16", "26": "2025-09-15", "27": "2026-09-14"})),
    (re.compile(r"\b(?:iOS|iPadOS)(?: Version)? (\d{1,2})\b"), _days({
        "9": "2015-09-16", "10": "2016-09-13", "11": "2017-09-19", "12": "2018-09-17", "13": "2019-09-19", "14": "2020-09-16", "15": "2021-09-20",
        "16": "2022-09-12", "17": "2023-09-18", "18": "2024-09-16", "26": "2025-09-15", "27": "2026-09-14"})),
    (re.compile(r"\bLibreOffice[ /](\d{1,2}\.\d)\b"), _days({
        "4.0": "2013-01-10", "5.0": "2015-06-21", "5.2": "2016-06-23", "5.4": "2017-06-26", "6.0": "2017-12-21", "6.2": "2018-12-20", "6.4": "2019-12-20",
        "7.0": "2020-07-06", "7.2": "2021-07-13", "7.4": "2022-07-10", "7.6": "2023-07-10", "24.2": "2024-01-08", "24.8": "2024-07-09",
        "25.2": "2024-12-22", "25.8": "2025-07-09", "26.2": "2026-02-04", "26.8": "2026-08-26"})),
    # Up to 6 characters after the name: "®", or "&#xAE;" in the XMP
    (re.compile(r"\bMicrosoft\S{0,6} (?:Office )?(?:Word|Excel|PowerPoint|Publisher|Visio)\S{0,6} (20\d\d)\b"), _days({
        "2007": "2006-11-30", "2010": "2010-04-15", "2013": "2013-01-09", "2016": "2015-09-22", "2019": "2018-09-24", "2021": "2021-10-05", "2024": "2024-10-01"})),
    # "Word for Microsoft 365", in any language: "Word for Office 365" until 22 April 2020
    (re.compile(r"\bMicrosoft\S{0,6} (?:Word|Excel|PowerPoint|Publisher|Visio)\S{0,6} .{0,12}\bMicrosoft (365)\b"), _days({"365": "2020-04-22"})),
    # "iText® 5.5.13.3 ©2000-2022 iText Group NV"
    (re.compile(r"\biText[^\n©]{1,40}©\d{4}-(20\d\d)\b"), {(year,): datetime(year, 1, 1) for year in range(2000, 2100)}),
)


def software_releases(names: str) -> Iterator[tuple[datetime, str]]:
    """The release of each dated software named in a text, with the words that name it.

    Example:
        >>> list(software_releases("Skia/PDF m131"))
        [(datetime.datetime(2024, 10, 15, 0, 0), 'Skia/PDF m131')]
    """
    for pattern, releases in _SOFTWARE:
        versions = sorted(releases)
        for match in pattern.finditer(names):
            place = bisect_right(versions, tuple(map(int, match[1].split("."))))
            if place:
                yield releases[versions[place - 1]], match[0]
