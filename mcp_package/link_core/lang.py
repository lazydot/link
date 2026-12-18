"""Language packs for the heuristics that read a person's own words.

Session capture decides what is worth proposing as memory by looking for cues ("from now on", "we decided", "I
prefer") and by throwing away what is not a standing rule (questions, requests to the agent, one-off tasks, hedges).
The English cues live in `memory.py`. This module adds the same cues for other languages without touching the
English behaviour: a pack can only add a match, never remove one.

A pack is a plain dict of slot -> tuple of regular expressions. Patterns are written against *folded* text: lower
case, with the language's diacritics replaced by their base letters (`fold`), so a Polish sentence typed with or
without "ąęłńóśźż" reads the same. Folding is length preserving, so a match position found in folded text is also the
position in the original text.

Slots (all optional):

  preference      explicit statements of what the user likes or wants (type "preference")
  decision        "we decided / agreed" (type "decision")
  project         "this project uses ..." (type "project")
  fact            stable facts about the user (type "fact")
  durability      standing-rule framings: "from now on", "by default", "every time" (type "preference")
  absolute        the words for always / never; mark a sentence as a rule
  bare_absolute   an always/never/avoid cue that only counts when anchored to the user's own voice
  first_person    words that anchor a sentence to the user's voice
  imperative_absolute  an always/never/avoid cue that opens the sentence, addressed to the agent
  hedge           "maybe", "not sure", "wondering": not a settled preference
  time_scoped     "this quarter / week / sprint": expires on its own
  request_to_agent  "I want you to ...": a request, not a preference
  intention       "I want to know / see / try ...": an intention for this conversation
  throwaway       jokes and hypotheticals
  third_party     "she never ...": someone else's habit
  stative         "always is / stays ...": describes behaviour, not a rule
  time_bound      "today / tomorrow / right now"
  task_imperative "do not edit ...": an instruction for the current task unless it is phrased as a standing rule
  modal           words that turn a stative into a rule ("should", "must")
  lead_in         lead-ins to strip from the stored claim ("from now on,", "remember that")
  standing_rule   cues that let a short session propose memory (the session-end gate)
  stopwords       words recall and duplicate detection ignore
"""
from __future__ import annotations

import functools
import re
from typing import Mapping

# Length-preserving diacritic folding for every language with a pack. Each pack lists its own letters.
_FOLD_TABLES: dict[str, dict[int, str]] = {}


def _fold_table() -> dict[int, str]:
    table: dict[int, str] = {}
    for part in _FOLD_TABLES.values():
        table.update(part)
    return table


def fold(text: str) -> str:
    """Lower-case `text` and replace the diacritics of the packs' languages with base letters (same length)."""
    return str(text).lower().translate(_fold_table())


# --------------------------------------------------------------------------------------------------------------------
# Polish. Patterns are folded: write "ze" for "że", "wole" for "wolę", "zdecydowalismy" for "zdecydowaliśmy".
# --------------------------------------------------------------------------------------------------------------------
_FOLD_TABLES["pl"] = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzacelnoszz")

_PL_ABSOLUTE = r"(?:zawsze|nigdy)"
_PL_NEG_VERBS = (
    r"(?:rob|uzywaj|pisz|commituj|pushuj|mergeuj|dodawaj|usuwaj|zmieniaj|wdrazaj|ruszaj|dotykaj|edytuj|"
    r"kasuj|nadpisuj|wrzucaj|wolno|powinno sie)"
)
_PL_FIRST_VERBS = (
    r"(?:wole|lubie|chce|potrzebuje|uzywam|pisze|pracuje|robie|wdrazam|jestem|mam|staram sie|preferuje|"
    r"commituje|pushuje|mergeuje)"
)

POLISH: Mapping[str, tuple[str, ...]] = {
    "preference": (
        r"\b(?:wole|lubie|preferuje|preferujemy|wolimy|lubimy)\b",
        r"\b(?:chce|chcemy|potrzebuje|potrzebujemy)\s*,?\s*zeby\b",
        r"\buzytkownik\s+(?:woli|lubi|preferuje|chce|potrzebuje)\b",
        r"\b(?:agent|agenci|asystent)\w*\s+(?:powinien|powinna|powinni|powinny|ma)\s+(?:zawsze|nigdy|unikac|uzywac|preferowac)\b",
        r"\b(?:wdrazam|wdrazamy|pushuje|pushujemy|commituje|commitujemy|mergeuje|mergujemy|wypuszczam|"
        r"wypuszczamy|uzywam|uzywamy|pisze|piszemy|pracuje|pracujemy)\s+(?:tylko|wylacznie|jedynie)\b",
    ),
    "decision": (
        r"\b(?:zdecydowalismy|zdecydowalem|zdecydowalam|ustalilismy|ustalilem|ustalilam|uzgodnilismy|"
        r"postanowilismy|wybralismy|zgodzilismy sie|przyjelismy)\b",
        r"\b(?:zespol|projekt)\s+(?:zdecydowal|ustalil|postanowil|wybral|uzgodnil)\w*\b",
        r"\bdecyzja\s*:",
    ),
    "project": (
        r"\b(?:projekt|repo|repozytorium|aplikacja)\s+(?:uzywa|wymaga|dziala|przechowuje|trzyma|korzysta|wypuszcza)\b",
        r"\b(?:ten projekt|to repo|to repozytorium|ta aplikacja)\s+(?:uzywa|wymaga|trzyma|przechowuje|korzysta)\b",
    ),
    "fact": (
        r"\b(?:jestem|pracuje)\s+(?:w|we|jako|nad|dla|z)\b",
        r"\bmoja\s+(?:rola|strefa czasowa)\b",
        r"\buzytkownik\s+(?:jest|pracuje|ma)\b",
    ),
    "durability": (
        r"\b(?:od teraz|odtad|od dzisiaj|na przyszlosc|w przyszlosci|za kazdym razem|kazdorazowo|domyslnie|"
        r"z reguly|nigdy wiecej)\b",
        r"\b(?:kiedykolwiek|ilekroc|zawsze gdy|zawsze kiedy)\b.*\b(?:powinien|powinna|powinno|powinni|musi|musimy|trzeba|nalezy)\b",
    ),
    "absolute": (rf"\b{_PL_ABSOLUTE}\b",),
    "bare_absolute": (rf"\b(?:prosze\s+)?(?:{_PL_ABSOLUTE}|unikaj|unikamy|nie\s+{_PL_NEG_VERBS})\b",),
    "first_person": (
        r"\b(?:ja|my|mi|mnie|nam|nas|moj|moja|moje|moim|moich|nasz|nasza|nasze|naszym|naszych|prosze|uzytkownik)\b",
        rf"\b{_PL_FIRST_VERBS}\b",
        r"\b\w{3,}(?:emy|imy|amy|smy)\b",
    ),
    "imperative_absolute": (rf"^(?:nie,?\s+)?(?:prosze\s+)?(?:{_PL_ABSOLUTE}|unikaj|nie\s+{_PL_NEG_VERBS})\b",),
    "hedge": (
        r"\b(?:chyba|byc moze|nie jestem pewien|nie jestem pewna|nie wiem czy|zastanawiam sie|rozwazam|rozwazamy|"
        r"ewentualnie|mozliwe ze)\b",
    ),
    "time_scoped": (r"\bw tym (?:kwartale|tygodniu|sprincie|miesiacu)\b",),
    "request_to_agent": (
        r"\b(?:chce|chcemy|potrzebuje|potrzebujemy|chcialbym|chcialabym|chcielibysmy)\s*,?\s*(?:zebys|zebyscie|abys|abyscie)\b",
    ),
    "intention": (
        r"\b(?:chce|chcemy|potrzebuje|potrzebujemy|chcialbym|chcialabym)\s+(?:wiedziec|zobaczyc|wygrac|sprobowac|"
        r"sprawdzic|zrozumiec|nauczyc sie|potwierdzic|upewnic sie|wymyslic|znalezc|poszukac)\b",
    ),
    "throwaway": (
        r"\b(?:haha+|hehe+|lol|xd+|rotfl)\b",
        r"^(?:co jesli|zalozmy|wyobraz sobie|powiedzmy)\b",
        r"\bco jesli\b",
    ),
    "third_party": (rf"\b(?:ona|on|oni|one)\s+(?:\w+\s+)?{_PL_ABSOLUTE}\b",),
    "stative": (
        rf"\b{_PL_ABSOLUTE}\s+(?:jest|sa|byl|byla|bylo|byli|byly|bedzie|zostaje|pozostaje|wydaje sie|wiem|wie|"
        r"wiemy|dzieje sie|zdarza sie|dostaje|pokazuje|dziala)\b",
    ),
    "time_bound": (
        r"\b(?:dzisiaj|dzis|jutro|wczoraj|dzisiejszej nocy|w tej chwili|obecnie|aktualnie)\b",
        r"(?<!od )\bteraz\b",
    ),
    "task_imperative": (
        r"^(?:nie,?\s+)?(?:prosze\s+)?(?:unikaj|nie\s+(?:edytuj|rob|zmieniaj|dotykaj|usuwaj|ruszaj|dodawaj|pisz|"
        r"uruchamiaj|wdrazaj))\b",
    ),
    "modal": (r"\b(?:powinno|powinien|powinna|powinni|powinny|musi|musza|nalezy|trzeba|mozna|nie wolno|zeby|aby|niech)\b[^.;]*$",),
    "lead_in": (
        r"^(?:prosze[, ]+)?(?:zapamietaj|pamietaj)(?:\s*[,:]?\s*ze)?\s*[,:]?\s+",
        r"^(?:od teraz|odtad|od dzisiaj|na przyszlosc)[,\s]+",
    ),
    "standing_rule": (
        r"\b(?:od teraz|odtad|na przyszlosc|zawsze|nigdy|domyslnie|z reguly|za kazdym razem|zdecydowalismy|"
        r"ustalilismy|uzgodnilismy|wole|preferuje|preferujemy|wolimy|zapamietaj|pamietaj ze)\b",
    ),
    "stopwords": (
        "nie sie jest jak dla ale czy oraz przez przed tego tych jego jej tym tej ten tez juz tylko bardzo gdy "
        "kiedy ktory ktora ktore ktorych ktorego mozna trzeba nalezy powinien powinna powinno moze mamy jesli "
        "aby zeby ich nas nam uzytkownik uzytkownika sa byc jestesmy ma to co po za od we na do ze bo "
    ).split(),
}

PACKS: Mapping[str, Mapping[str, tuple[str, ...]]] = {"pl": POLISH}


@functools.lru_cache(maxsize=None)
def _compiled(slot: str) -> re.Pattern[str] | None:
    patterns = [p for pack in PACKS.values() for p in pack.get(slot, ()) if slot != "stopwords"]
    if not patterns:
        return None
    return re.compile("|".join(f"(?:{p})" for p in patterns), re.DOTALL)


def search(slot: str, text: str) -> re.Match[str] | None:
    """First match of any pack's `slot` patterns in `text` (folded here), or None."""
    pattern = _compiled(slot)
    return pattern.search(fold(text)) if pattern else None


def matches(slot: str, text: str) -> bool:
    return search(slot, text) is not None


def strip_lead_in(text: str) -> str:
    """Remove a leading "from now on," / "remember that" in any pack's language; other text is returned as is."""
    pattern = _compiled("lead_in")
    if not pattern:
        return text
    found = pattern.match(fold(text))
    return text[found.end():] if found and found.end() < len(text) else text


def standing_rule(text: str) -> bool:
    """Does a short session state a standing rule in a pack language (the session-end gate)?"""
    return matches("standing_rule", text)


def stative_is_description(text: str) -> bool:
    """A pack-language "always/never <is/stays/...>" that describes behaviour rather than states a rule."""
    folded = fold(text.strip())
    pattern = _compiled("stative")
    if not pattern:
        return False
    found = pattern.search(folded)
    if not found:
        return False
    if re.match(r"(?:prosze\s+)?(?:zawsze|nigdy)\b", folded):
        return False  # opens with the absolute: an imperative, not a description
    modal = _compiled("modal")
    return not (modal and modal.search(folded[: found.start()]))


def bare_absolute_counts(text: str, *, explicit: bool = False) -> bool:
    """A pack-language bare always/never cue that is anchored to the user's voice (or explicitly saved)."""
    if not matches("bare_absolute", text):
        return False
    return explicit or matches("first_person", text) or matches("imperative_absolute", text)


def stopwords() -> frozenset[str]:
    return frozenset(w for pack in PACKS.values() for w in pack.get("stopwords", ()))
