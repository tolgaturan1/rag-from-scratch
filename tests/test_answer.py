import json
import unittest

from src.answer import render_claims
from src.ingestion import Chunk, DocumentPage


class AnswerTests(unittest.TestCase):
    def setUp(self) -> None:
        page = DocumentPage("guide.md", 2, "Install the package.\nRun the server.")
        self.chunks = [Chunk(page, 0, page.text)]
        self.claim = {
            "claim": "Install the package and start the server.",
            "citation": "[guide.md:2]",
            "quote": "Install the package. Run the server.",
        }

    def render(self, *claims: dict) -> str:
        return render_claims(json.dumps({"claims": claims}), self.chunks)

    def test_renders_verified_quote_with_its_citation(self) -> None:
        self.assertEqual(
            self.render(self.claim),
            "- Install the package and start the server. [guide.md:2]\n"
            "  > Install the package. Run the server.",
        )

    def test_rejects_unknown_source_and_mismatched_quote(self) -> None:
        for change in ({"citation": "[guide.md:3]"}, {"quote": "Uninstall the package."}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.render(self.claim, self.claim | change)

    def test_rejects_missing_fields(self) -> None:
        with self.assertRaises(ValueError):
            self.render({"claim": "A claim without evidence."})

    def test_empty_claims_allow_the_demo_to_fall_back(self) -> None:
        self.assertEqual(self.render(), "")

    def test_renders_repeated_claim_once(self) -> None:
        self.assertEqual(self.render(self.claim, self.claim), self.render(self.claim))
