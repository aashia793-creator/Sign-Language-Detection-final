"""
NLP Engine for Sign Language Studio:
1. Spelling / Prefix Word Autocomplete (from fingerspelled letters)
2. Context-Aware Next-Word Prediction (Bigram + Trigram + Starter priors)
3. Sign Gloss to Natural English Sentence Refiner
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple


# 98-word vocabulary from the user's language.ipynb dataset + essential grammar/conversational words
NOTEBOOK_98_WORDS: List[str] = [
    "AFTERNOON", "ANGRY", "ANSWER", "APPLE", "BABY", "BAD", "BANK", "BATHROOM",
    "BED", "BIKE", "BOOK", "BOY", "BREAD", "BROTHER", "BUS", "BYE", "CAR", "CHAIR",
    "CHILD", "CITY", "CLASS", "COFFEE", "COLLEGE", "COME", "COMPUTER", "DAY",
    "DOCTOR", "DOOR", "DRINK", "EAT", "EVENING", "FAMILY", "FATHER", "FINE", "FOOD",
    "FRIEND", "FRUIT", "GIRL", "GO", "GOOD", "GOODBYE", "HAPPY", "HELP", "HOME",
    "HOSPITAL", "HOUSE", "INTERNET", "KITCHEN", "LEARN", "LOVE", "MAN", "MEDICINE",
    "MILK", "MONEY", "MORNING", "MOTHER", "MUSIC", "NIGHT", "NO", "NURSE", "OFFICE",
    "PAPER", "PHONE", "PLEASE", "POLICE", "QUESTION", "READ", "ROAD", "ROOM", "RUN",
    "SAD", "SCHOOL", "SHOP", "SISTER", "SIT", "SLEEP", "SMILE", "SORRY", "STAND",
    "STOP", "STUDENT", "STUDY", "TABLE", "TEA", "TEACHER", "TIME", "TODAY",
    "TOMORROW", "TRAIN", "WAIT", "WALK", "WATER", "WELCOME", "WOMAN", "WORK",
    "WRITE", "YES", "YESTERDAY",
]

CORE_VOCABULARY: List[str] = list(dict.fromkeys([
    "HELLO", "HI", "GOOD", "MORNING", "AFTERNOON", "EVENING", "NIGHT", "BYE", "GOODBYE",
    "PLEASE", "THANK", "THANKS", "YOU", "SORRY", "EXCUSE", "ME", "YES", "NO", "OK", "OKAY",
    "I", "MY", "WE", "OUR", "THEY", "HE", "SHE", "IT", "THIS", "THAT", "HERE", "THERE",
    "WHAT", "WHERE", "WHEN", "WHO", "WHY", "HOW", "WHICH",
    "AM", "IS", "ARE", "WAS", "WERE", "BE", "BEEN", "CAN", "COULD", "WOULD", "WILL", "DO", "DOES",
    "WANT", "NEED", "LIKE", "LOVE", "HAVE", "HAS", "FEEL", "GO", "COME", "SEE", "LOOK", "HELP",
    "KNOW", "UNDERSTAND", "SPEAK", "SIGN", "WAIT", "STOP", "START", "DONE", "FINISH", "MORE",
    "WATER", "FOOD", "COFFEE", "TEA", "EAT", "DRINK", "HUNGRY", "THIRSTY", "TIRED", "SICK",
    "PAIN", "DOCTOR", "HOSPITAL", "MEDICINE", "EMERGENCY", "CALL", "POLICE", "HOME", "SCHOOL",
    "WORK", "OFFICE", "BATHROOM", "RESTROOM", "ROOM", "DOOR", "OPEN", "CLOSE",
    "FRIEND", "FAMILY", "MOTHER", "FATHER", "BROTHER", "SISTER", "TEACHER", "STUDENT",
    "NAME", "AGE", "TIME", "TODAY", "TOMORROW", "YESTERDAY", "NOW", "LATER", "SOON",
    "HAPPY", "SAD", "FINE", "GREAT", "BAD", "NICE", "MEET", "WELCOME", "CONGRATULATIONS",
    "ONE", "TWO", "THREE", "FOUR", "FIVE", "MUCH", "MANY", "MONEY", "BOOK", "PHONE",
    "LEARN", "STUDY", "READ", "WRITE", "PLAY", "MUSIC", "CAR", "BUS", "TRAIN", "WAY",
    "RIGHT", "LEFT", "UP", "DOWN", "IN", "OUT", "WITH", "FOR", "TO", "FROM", "ABOUT", "AND", "OR",
] + NOTEBOOK_98_WORDS))

# Conversational sentences used to build bigram & trigram prediction statistics
CONVERSATIONAL_CORPUS: List[str] = [
    "HELLO HOW ARE YOU",
    "HELLO GOOD MORNING",
    "HELLO GOOD AFTERNOON",
    "HELLO GOOD EVENING",
    "HELLO NICE TO MEET YOU",
    "HI HOW ARE YOU TODAY",
    "I AM FINE THANK YOU",
    "I AM GOOD THANK YOU",
    "I AM HAPPY TODAY",
    "I AM SORRY",
    "I AM ANGRY",
    "I AM HUNGRY",
    "I AM THIRSTY",
    "I AM TIRED",
    "I AM SICK",
    "I AM GOING HOME",
    "I AM LEARNING SIGN LANGUAGE",
    "I WANT WATER PLEASE",
    "I WANT FOOD PLEASE",
    "I WANT COFFEE PLEASE",
    "I WANT TEA PLEASE",
    "I WANT MILK PLEASE",
    "I WANT BREAD AND FRUIT",
    "I WANT AN APPLE",
    "I WANT TO GO HOME",
    "I WANT TO SLEEP",
    "I WANT MORE TIME",
    "I NEED HELP PLEASE",
    "I NEED A DOCTOR NOW",
    "I NEED A NURSE",
    "I NEED WATER",
    "I NEED TO GO TO WORK",
    "I NEED MEDICINE",
    "I NEED MONEY",
    "I NEED MY PHONE",
    "I LIKE THIS",
    "I LIKE YOUR SMILE",
    "I LOVE YOU",
    "I LOVE MY FAMILY",
    "I LOVE MY MOTHER AND FATHER",
    "I LOVE MY BROTHER AND SISTER",
    "I LOVE MUSIC",
    "I HAVE A QUESTION",
    "I HAVE AN ANSWER",
    "I DO NOT UNDERSTAND",
    "I UNDERSTAND NOW",
    "MY NAME IS ALEX",
    "WHAT IS YOUR NAME",
    "HOW ARE YOU",
    "HOW ARE YOU FEELING TODAY",
    "HOW MUCH MONEY IS THIS",
    "WHERE IS THE BATHROOM",
    "WHERE IS THE HOSPITAL",
    "WHERE IS THE BANK",
    "WHERE IS THE SCHOOL",
    "WHERE IS THE KITCHEN",
    "WHERE IS MY BOOK",
    "WHERE ARE YOU GOING",
    "WHEN DO WE START",
    "WHO IS THAT",
    "WHY ARE YOU SAD",
    "CAN YOU HELP ME PLEASE",
    "CAN YOU SIGN MORE SLOWLY PLEASE",
    "CAN I HAVE WATER PLEASE",
    "PLEASE HELP ME",
    "PLEASE SIT ON THE CHAIR",
    "PLEASE STAND UP",
    "PLEASE OPEN THE DOOR",
    "PLEASE WAIT A MOMENT",
    "PLEASE SPEAK SLOWLY",
    "PLEASE CALL A DOCTOR",
    "PLEASE READ THIS BOOK",
    "PLEASE WRITE ON THE PAPER",
    "THANK YOU VERY MUCH",
    "THANK YOU FOR YOUR HELP",
    "THANK YOU FRIEND",
    "GOOD MORNING EVERYONE",
    "GOOD MORNING TEACHER",
    "GOOD MORNING FRIEND",
    "GOOD AFTERNOON",
    "GOOD EVENING",
    "GOOD NIGHT",
    "GOOD JOB",
    "GOODBYE SEE YOU TOMORROW",
    "BYE SEE YOU LATER",
    "SEE YOU TOMORROW",
    "SEE YOU LATER",
    "NICE TO MEET YOU",
    "WELCOME TO OUR HOUSE",
    "WELCOME TO OUR SCHOOL",
    "EXCUSE ME WHERE IS THE RESTROOM",
    "YES I UNDERSTAND",
    "YES PLEASE",
    "NO THANK YOU",
    "NO PROBLEM",
    "STOP RIGHT THERE",
    "WAIT FOR ME",
    "WALK ON THE ROAD",
    "CALL THE POLICE",
    "CALL MY FAMILY",
    "WE ARE READY NOW",
    "WE ARE DONE",
    "TOMORROW I GO TO SCHOOL",
    "TOMORROW I GO TO COLLEGE",
    "YESTERDAY I WENT TO THE CITY",
    "TODAY IS A GOOD DAY",
    "THE STUDENT IS IN THE CLASS",
    "THE TEACHER IS IN THE OFFICE",
    "THE BABY IS SLEEPING IN THE BED",
    "THE BOY AND GIRL ARE AT HOME",
    "I GO BY BUS OR TRAIN",
    "I DRIVE MY CAR TO WORK",
    "I RIDE MY BIKE TO SHOP",
    "I USE COMPUTER AND INTERNET",
    "COME TO THE TABLE AND EAT",
    "DRINK SOME WATER OR MILK",
]


class SentencePredictor:
    """
    Provides word autocompletion for fingerspelled prefixes, context-aware
    next-word prediction using smoothed trigram/bigram models, and
    gloss-to-natural-English sentence formatting.
    """

    def __init__(self) -> None:
        self.vocab_freq: Counter[str] = Counter()
        self.unigrams: Counter[str] = Counter()
        self.bigrams: Dict[str, Counter[str]] = defaultdict(Counter)
        self.trigrams: Dict[Tuple[str, str], Counter[str]] = defaultdict(Counter)
        self.starters: Counter[str] = Counter()

        for idx, word in enumerate(CORE_VOCABULARY):
            # Give earlier core words slightly higher baseline prior
            self.vocab_freq[word] = max(1, 40 - idx // 4)

        self._train_ngrams(CONVERSATIONAL_CORPUS)

    def _train_ngrams(self, sentences: List[str]) -> None:
        for sent in sentences:
            tokens = [t.upper() for t in re.findall(r"[A-Za-z]+", sent)]
            if not tokens:
                continue
            self.starters[tokens[0]] += 3
            for i, tok in enumerate(tokens):
                self.unigrams[tok] += 2
                self.vocab_freq[tok] += 5
                if i >= 1:
                    self.bigrams[tokens[i - 1]][tok] += 3
                if i >= 2:
                    self.trigrams[(tokens[i - 2], tokens[i - 1])][tok] += 5

    def autocomplete_prefix(self, prefix: str, context_words: List[str] | None = None, limit: int = 5) -> List[str]:
        """Suggest full words matching a fingerspelled letter prefix, boosted by context."""
        clean_prefix = re.sub(r"[^A-Za-z]", "", prefix).upper()
        if not clean_prefix:
            return []

        next_scores = dict(self._score_next_words(context_words or []))
        candidates: List[Tuple[float, str]] = []
        for word, freq in self.vocab_freq.items():
            if word.startswith(clean_prefix):
                score = float(freq)
                if word == clean_prefix:
                    score += 50.0
                score += next_scores.get(word, 0.0) * 8.0
                # Slightly prefer concise everyday words when prefix is short
                score -= len(word) * 0.15
                candidates.append((score, word))

        candidates.sort(key=lambda item: (-item[0], item[1]))
        return [w for _, w in candidates[:limit]]

    def _score_next_words(self, context_words: List[str]) -> List[Tuple[str, float]]:
        tokens = [w.strip().upper() for w in context_words if w.strip()]
        scores: Dict[str, float] = defaultdict(float)

        if not tokens:
            for word, count in self.starters.items():
                scores[word] += count * 2.0
            for word, count in self.unigrams.items():
                scores[word] += count * 0.25
        else:
            last = tokens[-1]
            if len(tokens) >= 2:
                prev2 = (tokens[-2], tokens[-1])
                for word, count in self.trigrams.get(prev2, {}).items():
                    scores[word] += count * 4.0

            for word, count in self.bigrams.get(last, {}).items():
                scores[word] += count * 2.0

            # Fallback popular follow-ups if context is sparse
            for word, count in self.unigrams.items():
                if word != last:
                    scores[word] += count * 0.15

        ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return ranked

    def predict_next_words(self, context_words: List[str], limit: int = 6) -> List[Dict[str, object]]:
        """Return top next-word predictions with normalized confidence scores."""
        ranked = self._score_next_words(context_words)[:limit]
        if not ranked:
            return []
        max_score = max(score for _, score in ranked) or 1.0
        total = sum(score for _, score in ranked) or 1.0
        results: List[Dict[str, object]] = []
        for word, score in ranked:
            prob = round(min(0.99, (score / total) * 1.35 if max_score > 0 else 0.1), 2)
            results.append({"word": word, "confidence": prob})
        return results

    def gloss_to_sentence(self, tokens: List[str]) -> str:
        """
        Convert a sequence of detected sign words (glosses) or letters into a
        natural, punctuated English sentence.
        """
        cleaned = [t.strip().upper() for t in tokens if t and t.strip()]
        if not cleaned:
            return ""

        # Merge consecutive single-letter tokens into spelled words (e.g. A L E X -> ALEX),
        # while preserving isolated single-letter words like "I" or "A".
        merged: List[str] = []
        i_tok = 0
        while i_tok < len(cleaned):
            tok = cleaned[i_tok]
            if len(tok) == 1 and tok.isalpha():
                run = [tok]
                while i_tok + 1 < len(cleaned) and len(cleaned[i_tok + 1]) == 1 and cleaned[i_tok + 1].isalpha():
                    i_tok += 1
                    run.append(cleaned[i_tok])
                if len(run) >= 2:
                    merged.append("".join(run))
                else:
                    merged.append(run[0])
            else:
                merged.append(tok)
            i_tok += 1

        # Apply smart ASL-gloss to natural English grammar rules
        words = [w.lower() for w in merged]
        joined_upper = " ".join(merged)

        # Common exact / template sign-gloss phrases
        phrase_map = {
            "HELLO HOW YOU": "Hello! How are you?",
            "HOW YOU": "How are you?",
            "HOW YOU TODAY": "How are you today?",
            "THANK YOU HELP": "Thank you for your help!",
            "THANK YOU HELP ME": "Thank you for helping me!",
            "I LOVE YOU": "I love you!",
            "NICE MEET YOU": "Nice to meet you!",
            "I WANT WATER": "I want some water.",
            "I WANT WATER PLEASE": "I would like some water, please.",
            "I NEED WATER": "I need some water.",
            "I NEED HELP": "I need help!",
            "I NEED HELP PLEASE": "I need help, please.",
            "I NEED DOCTOR": "I need a doctor.",
            "WHERE BATHROOM": "Where is the bathroom?",
            "WHERE RESTROOM": "Where is the restroom?",
            "WHERE HOSPITAL": "Where is the hospital?",
            "WHAT YOUR NAME": "What is your name?",
            "WHAT NAME YOU": "What is your name?",
            "MY NAME": "My name is...",
            "I FINE THANK YOU": "I am fine, thank you.",
            "I GOOD THANK YOU": "I am good, thank you.",
            "NO UNDERSTAND": "I do not understand.",
            "I NO UNDERSTAND": "I do not understand.",
            "SORRY I LATE": "Sorry, I am late.",
            "SEE YOU TOMORROW": "See you tomorrow!",
            "SEE YOU LATER": "See you later!",
        }
        if joined_upper in phrase_map:
            return phrase_map[joined_upper]

        # Rule-based insertion of missing English auxiliaries & articles
        refined: List[str] = []
        i = 0
        while i < len(words):
            w = words[i]
            nxt = words[i + 1] if i + 1 < len(words) else ""

            if w == "my" and nxt == "name" and i + 2 < len(words) and words[i + 2] != "is":
                refined.extend(["my", "name", "is"])
                i += 2
                continue

            if w == "i" and nxt in {"fine", "good", "happy", "sad", "hungry", "thirsty", "tired", "sick", "ready", "sorry", "here"}:
                refined.extend(["I", "am", nxt])
                i += 2
                continue

            if w == "i" and nxt == "no" and i + 2 < len(words):
                refined.extend(["I", "do", "not"])
                i += 2
                continue

            if w in {"you", "we", "they"} and nxt in {"fine", "good", "happy", "ready", "here", "welcome"}:
                refined.extend([w, "are", nxt])
                i += 2
                continue

            if w in {"how", "what", "where", "who"} and nxt in {"you", "your", "bathroom", "restroom", "hospital", "name", "time"}:
                if w == "how" and nxt == "you":
                    refined.extend(["how", "are", "you"])
                elif nxt in {"your", "name"}:
                    refined.extend([w, "is", nxt])
                else:
                    refined.extend([w, "is", "the", nxt])
                i += 2
                continue

            if w in {"need", "want"} and nxt in {"doctor", "hospital", "bathroom", "friend"}:
                refined.extend([w, "a", nxt])
                i += 2
                continue

            if w == "thank" and nxt == "you" and i + 2 < len(words) and words[i + 2] == "help":
                refined.extend(["thank", "you", "for", "your", "help"])
                i += 3
                continue

            refined.append("I" if w == "i" else w)
            i += 1

        if not refined:
            return ""

        # Capitalize first word and standalone 'I'
        refined[0] = "I" if refined[0].lower() == "i" else refined[0].capitalize()
        for idx in range(1, len(refined)):
            if refined[idx].lower() == "i":
                refined[idx] = "I"

        # Determine punctuation
        question_starters = {"what", "where", "when", "who", "why", "how", "can", "could", "would", "do", "does", "is", "are"}
        exclamation_words = {"hello", "hi", "thanks", "thank", "emergency", "stop", "congratulations", "love"}

        first_lower = refined[0].lower()
        sentence = " ".join(refined)

        # Insert comma before trailing 'please' if multi-word
        if len(refined) >= 3 and refined[-1].lower() == "please":
            sentence = " ".join(refined[:-1]) + ", please"

        if first_lower in question_starters or "how are you" in sentence.lower():
            sentence += "?"
        elif any(ew in [x.lower() for x in refined] for ew in exclamation_words):
            sentence += "!"
        else:
            sentence += "."

        return sentence
