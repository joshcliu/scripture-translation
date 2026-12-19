from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from project.bible_books import CHAPTERS

from project.recovery_version_scraper import (
    NEW_TESTAMENT_BOOKS,
    OLD_TESTAMENT_BOOKS,
    discover_chapter_urls,
    get_site_base_url,
    parse_chapter_page,
    parse_chapter_selection,
    scrape_book,
    scrape_books,
)


INDEX_HTML = """
<html><body>
<a class="gospels" href="43_John_1.htm">John</a>
<a class="gospels" href="42_Luke_1.htm">Luke</a>
</body></html>
"""

JOHN_1_HTML = """
<html>
<head><title>John Recovery Version</title></head>
<body>
<div class="chapter-links">
<a href="43_John_1.htm">1</a> <a href="43_John_2.htm">2</a>
</div>
<section id="verses">
<p id="Joh1-1" class="verse"><b><a href="43_John_1.htm">John 1</a><a href="43_John_1.htm">:1</a> </b>In the beginning was the Word.</p>
<p id="Joh1-2" class="verse"><b><a href="43_John_1.htm">John 1</a><a href="43_John_1.htm">:2</a> </b>He was in the beginning with God.</p>
</section>
</body>
</html>
"""

JOHN_2_HTML = """
<html>
<head><title>John Recovery Version</title></head>
<body>
<div class="chapter-links">
<a href="43_John_1.htm">1</a> <a href="43_John_2.htm">2</a>
</div>
<section id="verses">
<p id="Joh2-1" class="verse"><b><a href="43_John_2.htm">John 2</a><a href="43_John_2.htm">:1</a> </b>And the third day a wedding took place in Cana of Galilee.</p>
</section>
</body>
</html>
"""

LUKE_1_HTML = """
<html>
<head><title>Luke Recovery Version</title></head>
<body>
<div class="chapter-links">
<a href="42_Luke_1.htm">1</a>
</div>
<section id="verses">
<p id="Luk1-1" class="verse"><b><a href="42_Luke_1.htm">Luke 1</a><a href="42_Luke_1.htm">:1</a> </b>Since many have undertaken to draw up a narrative.</p>
</section>
</body>
</html>
"""

SPANISH_JOHN_1_HTML = """
<html>
<head><title>Juan Versión Recobro</title></head>
<body>
<div class="chapter-links">
<a href="#Joh1">1</a> <a class="chapter" href="43_John_2.htm#Joh2">2</a>
<a href="43_John_2.htm#Joh2">2</a> <a href="42_Luke_3.htm">3</a>
</div>
<section id="verses">
<p id="Joh1-1" class="verse"><b><a href="43_John_1.htm">Juan 1</a><a href="43_John_1.htm">:1</a> </b>En el principio era la Palabra.</p>
</section>
</body>
</html>
"""


class RecoveryVersionScraperTests(unittest.TestCase):
    def setUp(self):
        # The HTML fixtures represent miniature books with one or two chapters.
        patcher = patch.dict(CHAPTERS, {"John": 2, "Matthew": 2, "Luke": 1})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_parse_chapter_page_extracts_verse_records(self) -> None:
        verses = parse_chapter_page(JOHN_1_HTML, "https://text.recoveryversion.bible/43_John_1.htm")
        self.assertEqual(len(verses), 2)
        self.assertEqual(verses[0].id, "john_1_1")
        self.assertEqual(verses[0].text, "In the beginning was the Word.")

    def test_parse_chapter_page_keeps_canonical_ids_for_spanish_pages(self) -> None:
        verses = parse_chapter_page(
            SPANISH_JOHN_1_HTML,
            "https://texto.versionrecobro.org/43_John_1.htm",
            canonical_book="John",
        )
        self.assertEqual(len(verses), 1)
        self.assertEqual(verses[0].id, "john_1_1")
        self.assertEqual(verses[0].book, "Juan")

    def test_discover_chapter_urls_reads_book_index_and_chapters(self) -> None:
        responses = {
            "https://text.recoveryversion.bible/": INDEX_HTML,
            "https://text.recoveryversion.bible/43_John_1.htm": JOHN_1_HTML,
        }

        def fetcher(url: str) -> str:
            return responses[url]

        urls = discover_chapter_urls("John", fetcher=fetcher)
        self.assertEqual(
            urls,
            [
                "https://text.recoveryversion.bible/43_John_1.htm",
                "https://text.recoveryversion.bible/43_John_2.htm",
            ],
        )

    def test_discover_chapter_urls_supports_full_book_name_aliases(self) -> None:
        responses = {
            "https://text.recoveryversion.bible/": """
                <html><body><a class="gospels" href="40_Matthew_1.htm">Matt</a></body></html>
            """,
            "https://text.recoveryversion.bible/40_Matthew_1.htm": """
                <html><head><title>Matthew Recovery Version</title></head><body>
                <div class="chapter-links"><a href="40_Matthew_1.htm">1</a> <a href="40_Matthew_2.htm">2</a></div>
                <section id="verses"><p id="Mat1-1" class="verse"><b>x</b>Book of the generation of Jesus Christ.</p></section>
                </body></html>
            """,
        }

        def fetcher(url: str) -> str:
            return responses[url]

        urls = discover_chapter_urls("Matthew", fetcher=fetcher)
        self.assertEqual(
            urls,
            [
                "https://text.recoveryversion.bible/40_Matthew_1.htm",
                "https://text.recoveryversion.bible/40_Matthew_2.htm",
            ],
        )

    def test_scrape_book_writes_json_records(self) -> None:
        responses = {
            "https://text.recoveryversion.bible/": INDEX_HTML,
            "https://text.recoveryversion.bible/43_John_1.htm": JOHN_1_HTML,
            "https://text.recoveryversion.bible/43_John_2.htm": JOHN_2_HTML,
        }

        def fetcher(url: str) -> str:
            return responses[url]

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "john.json"
            scrape_book("John", output_path=output_path, fetcher=fetcher)
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(len(payload), 3)
            self.assertEqual(payload[2]["id"], "john_2_1")

    def test_scrape_book_can_write_spanish_language_suffix(self) -> None:
        responses = {
            "https://texto.versionrecobro.org/": '<html><body><a class="gospels" href="43_John_1.htm">Juan</a></body></html>',
            "https://texto.versionrecobro.org/43_John_1.htm": SPANISH_JOHN_1_HTML,
        }

        def fetcher(url: str) -> str:
            return responses[url]

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "recovery_version_john_es.json"
            scrape_book(
                "John",
                output_path=output_path,
                fetcher=fetcher,
                chapters=[1],
                base_url=get_site_base_url("es"),
                language_code="es",
            )
            payload = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(payload[0]["id"], "john_1_1")
            self.assertEqual(payload[0]["book"], "Juan")

    def test_parse_chapter_selection_supports_ranges(self) -> None:
        self.assertEqual(parse_chapter_selection("1,3,5-7"), [1, 3, 5, 6, 7])

    def test_scrape_books_writes_expected_filenames(self) -> None:
        responses = {
            "https://text.recoveryversion.bible/": INDEX_HTML,
            "https://text.recoveryversion.bible/43_John_1.htm": JOHN_1_HTML,
            "https://text.recoveryversion.bible/43_John_2.htm": JOHN_2_HTML,
            "https://text.recoveryversion.bible/42_Luke_1.htm": LUKE_1_HTML,
        }

        def fetcher(url: str) -> str:
            return responses[url]

        with tempfile.TemporaryDirectory() as temp_dir:
            paths = scrape_books(
                books=["John", "Luke"],
                output_dir=temp_dir,
                fetcher=fetcher,
                chapter_delay_seconds=0.0,
                book_delay_seconds=0.0,
            )
            self.assertEqual([path.name for path in paths], ["recovery_version_john_en.json", "recovery_version_luke_en.json"])

    def test_testament_book_lists_include_expected_books(self) -> None:
        self.assertIn("Genesis", OLD_TESTAMENT_BOOKS)
        self.assertIn("John", NEW_TESTAMENT_BOOKS)
        self.assertEqual(len(OLD_TESTAMENT_BOOKS), 39)
        self.assertEqual(len(NEW_TESTAMENT_BOOKS), 27)

    def test_partial_or_empty_cache_is_repaired_then_reused(self):
        responses = {
            get_site_base_url("en"): INDEX_HTML,
            get_site_base_url("en") + "43_John_1.htm": JOHN_1_HTML,
            get_site_base_url("en") + "43_John_2.htm": JOHN_2_HTML,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "recovery_version_john_en.json"
            for content in ("[]", json.dumps([vars(v) for v in parse_chapter_page(
                    JOHN_1_HTML, get_site_base_url("en") + "43_John_1.htm")])):
                path.write_text(content)
                scrape_books(["John"], temp_dir, responses.__getitem__, chapter_delay_seconds=0)
                self.assertEqual(len(json.loads(path.read_text())), 3)
            def no_fetch(url):
                self.fail(f"Unexpected fetch {url}")
            self.assertEqual(scrape_books(["John"], temp_dir, no_fetch), [path])

    def test_missing_chapter_link_is_an_error_and_preserves_prior_output(self):
        base = get_site_base_url("en")
        responses = {base: INDEX_HTML, base + "43_John_1.htm":
                     JOHN_1_HTML.replace('<a href="43_John_2.htm">2</a>', '')}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "book.json"
            path.write_text("previous")
            with self.assertRaisesRegex(ValueError, "Incomplete chapter navigation"):
                scrape_book("John", path, fetcher=responses.__getitem__)
            self.assertEqual(path.read_text(), "previous")

    def test_verse_parser_handles_markup_and_rejects_a_missing_final_anchor(self):
        url = get_site_base_url("es") + "62_1John_2.htm"
        html = """<title>1 JUAN 2 Versión Recobro</title>
        <p class='verse extra' id='FJo2-1'><b>1 Jn 2:1</b>Uno &amp; dos<br>tres.</p>"""
        verse, = parse_chapter_page(html, url)
        self.assertEqual((verse.id, verse.text), ("1john_2_1", "Uno & dos tres."))
        with self.assertRaisesRegex(ValueError, "Invalid verse anchor"):
            parse_chapter_page(html + "<p class='verse'>missing</p>", url)

    def test_spanish_ot_uses_english_filename_but_reads_spanish_content(self):
        en, es = get_site_base_url("en"), get_site_base_url("es")
        responses = {en: '<a href="31_Obadiah_1.htm">Oba</a>',
                     es: '<a href="43_John_1.htm">Juan</a>',
                     es + "31_Obadiah_1.htm": "<title>Abdías Versión Recobro</title>"}
        self.assertEqual(discover_chapter_urls("Obadiah", responses.__getitem__, es),
                         [es + "31_Obadiah_1.htm"])


if __name__ == "__main__":
    unittest.main()
