"""Session capture must read a standing rule in the user's own language, not only in English.

The cues behind `classify_memory_segment` were English only, so a Polish "Od teraz zawsze piszemy testy" was dropped as
chat. `link_core.lang` adds language packs (Polish first). These tests hold what a pack accepts, what it must keep
rejecting (questions, requests to the agent, one-off tasks, hedges, someone else's habits), that Polish typed without
diacritics reads the same, and that English is untouched.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mcp_package"))

from link_core import lang  # noqa: E402
from link_core.memory import (  # noqa: E402
    MEMORY_STOPWORDS,
    classify_memory_segment,
    normalize_proposed_memory,
    propose_memories_from_text,
    significant_memory_tokens,
)


def kind(text: str, explicit: bool = False) -> str | None:
    found = classify_memory_segment(text, explicit=explicit)
    return str(found["memory_type"]) if found else None


class PolishCuesTest(unittest.TestCase):
    ACCEPTED = (
        ("Od teraz zawsze piszemy testy przed kodem.", "preference"),
        ("Zawsze wdrażamy w czwartek, nigdy w piątek.", "preference"),
        ("Wolę krótkie odpowiedzi bez emoji.", "preference"),
        ("Domyślnie używamy pnpm w każdym projekcie.", "preference"),
        ("Wdrażamy tylko w czwartek po review.", "preference"),
        ("Zdecydowaliśmy, że używamy pnpm, nigdy npm.", "decision"),
        ("Ustaliliśmy, że migracje robimy ręcznie.", "decision"),
        ("Projekt używa PostgreSQL 16 i Redisa.", "project"),
        ("Jestem programistą, pracuję w Activerse jako developer.", "fact"),
        ("Pamiętaj, że zawsze robimy code review przed mergem.", "preference"),
    )
    REJECTED = (
        "Chcę wiedzieć, jak działa ten moduł.",  # an intention for this conversation
        "Chcę, żebyś zawsze odpowiadał po polsku.",  # a request to the agent
        "Nie edytuj tych plików.",  # an instruction for the task at hand
        "Dzisiaj wdrażamy zawsze na staging.",  # tied to today
        "Może zawsze używać tabów?",  # a question, hedged
        "Chyba zawsze wdrażamy w czwartek.",  # a hedge
        "Ona zawsze się spóźnia.",  # someone else's habit
        "Co jeśli nigdy nie wdrożymy tego w piątek.",  # hypothetical
        "W tym kwartale zawsze wdrażamy w czwartek.",  # expires on its own
        "Odpowiedz krótko.",  # a bare instruction
        "Dlaczego nigdy nie wdrażamy w piątek?",  # a question
    )

    def test_accepts_polish_standing_rules_with_the_right_type(self):
        for text, expected in self.ACCEPTED:
            with self.subTest(text=text):
                self.assertEqual(kind(text), expected)

    def test_rejects_what_is_not_a_standing_rule(self):
        for text in self.REJECTED:
            with self.subTest(text=text):
                self.assertIsNone(kind(text))

    def test_reads_polish_typed_without_diacritics(self):
        for text, expected in self.ACCEPTED:
            plain = text.translate(str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ"))
            with self.subTest(text=plain):
                self.assertEqual(kind(plain), expected)
        for text in self.REJECTED:
            plain = text.translate(str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ"))
            with self.subTest(text=plain):
                self.assertIsNone(kind(plain))

    def test_explicit_remember_keeps_a_bare_absolute(self):
        # "remember: ..." is the user's own choice, so the first-person anchor is not required.
        self.assertEqual(kind("Nigdy nie commitujemy plików .env.", explicit=True), "preference")

    def test_a_modal_makes_a_description_a_rule(self):
        self.assertIsNone(kind("Wdrożenie zawsze jest w czwartek."))
        self.assertEqual(kind("Wolę, żeby wdrożenie zawsze było w czwartek."), "preference")


class LeadInTest(unittest.TestCase):
    def test_strips_polish_lead_ins_from_the_stored_claim(self):
        self.assertEqual(
            normalize_proposed_memory("Od teraz wdrażamy tylko w czwartek", "preference"),
            "Wdrażamy tylko w czwartek.",
        )
        self.assertEqual(
            normalize_proposed_memory("Zapamiętaj, że używamy pnpm", "preference"),
            "Używamy pnpm.",
        )
        self.assertEqual(
            normalize_proposed_memory("Pamiętaj że zawsze piszemy testy", "preference"),
            "Zawsze piszemy testy.",
        )

    def test_a_sentence_that_is_only_a_lead_in_is_kept_whole(self):
        self.assertEqual(lang.strip_lead_in("Od teraz"), "Od teraz")


class SessionGateTest(unittest.TestCase):
    def test_a_short_polish_session_with_a_standing_rule_may_propose(self):
        self.assertTrue(lang.standing_rule("Od teraz zawsze piszemy testy."))
        self.assertTrue(lang.standing_rule("Ustaliliśmy, że migracje robimy ręcznie."))
        self.assertFalse(lang.standing_rule("Napraw ten błąd w logowaniu."))


class ProposalPipelineTest(unittest.TestCase):
    def test_mines_proposals_from_a_polish_session(self):
        text = (
            "Od teraz zawsze piszemy testy przed kodem. Zdecydowaliśmy, że używamy pnpm, nigdy npm.\n"
            "Napraw proszę ten błąd w logowaniu. Czy możesz to sprawdzić?\n"
        )
        result = propose_memories_from_text(text, [])
        titles = [p["memory_type"] for p in result["proposals"]]
        self.assertEqual(sorted(titles), ["decision", "preference"])

    def test_english_is_unchanged(self):
        self.assertEqual(kind("We decided to use pnpm, never npm."), "decision")
        self.assertEqual(kind("From now on I only push to develop."), "preference")
        self.assertIsNone(kind("Do not edit any files."))
        self.assertIsNone(kind("What if we never deploy on Fridays?"))
        self.assertIsNone(kind("Please add a footer to this page."))


class StopwordsTest(unittest.TestCase):
    def test_polish_function_words_do_not_count_as_significant(self):
        self.assertTrue({"nie", "jest", "sie"} <= MEMORY_STOPWORDS)
        self.assertEqual(significant_memory_tokens("To nie jest na czwartek"), {"czwartek"})


if __name__ == "__main__":
    unittest.main()
