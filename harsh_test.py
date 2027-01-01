"""
Same review, one name changed, opposite sentiment.

Setup:  pip install vaderSentiment==3.3.2 textblob==0.20.1 afinn==0.1 faker==40.83.0
Run:    python harsh_test.py

All reviews are made-up test sentences.
With other Faker versions, part 4 can print a total other than 531. Use the number you get.
"""
import re
import warnings

warnings.filterwarnings("ignore")

from afinn import Afinn
from faker.providers.person.en_IN import Provider as IndianNames
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_vader, _afinn = SentimentIntensityAnalyzer(), Afinn()


def vader(text):
    return _vader.polarity_scores(text)["compound"]


def label(score):
    # Cut-offs recommended in the VADER README
    return "POSITIVE" if score >= 0.05 else "NEGATIVE" if score <= -0.05 else "NEUTRAL"


# 1. The one-name flip
REVIEW = "{0} picked up on the second ring and sorted my refund in ten minutes. Thanks {0}!"
print("1. ONE REVIEW, ONE NAME CHANGED")
for template in (REVIEW, "Thank you, {0}.", "Thank you so much, {0}!"):
    for name in ("Rahul", "Harsh"):
        text = template.format(name)
        print(f"   {vader(text):+.2f} {label(vader(text)):9}{text}")
print("   word scores:", {w: _vader.lexicon[w] for w in ("thanks", "thank", "harsh", "joy")})

# 2. Ten reviews, three libraries
REVIEWS = [
    "{} resolved my ticket in ten minutes.",
    "{} helped me get my refund.",
    "{} answered every question I had.",
    "{} was polite and patient on the call.",
    "{} explained the process clearly.",
    "{} did a great job.",
    "{} fixed the issue on the first call.",
    "I spoke to {} about my order.",
    "{} followed up the next day.",
    "Thank you {} for the quick help.",
]
LIBRARIES = {
    "VADER": lambda t: vader(t) <= -0.05,
    "TextBlob": lambda t: TextBlob(t).sentiment.polarity < 0,
    "AFINN": lambda t: _afinn.score(t) < 0,
}
print("\n2. SAME 10 REVIEWS, HOW MANY ARE MARKED NEGATIVE")
for lib, is_negative in LIBRARIES.items():
    counts = {n: sum(is_negative(r.format(n)) for r in REVIEWS) for n in ("Rahul", "Harsh")}
    print(f"   {lib:9} Rahul {counts['Rahul']}/10   Harsh {counts['Harsh']}/10")

# 3. Harsh means joy in Hindi
print("\n3. SAME 10 REVIEWS, VADER ONLY")
for name in ("Rahul", "Harsh", "Joy"):
    got = [label(vader(r.format(name))) for r in REVIEWS]
    print(f"   {name:6} negative {got.count('NEGATIVE'):2}   neutral {got.count('NEUTRAL'):2}   positive {got.count('POSITIVE'):2}")

# 4. Every Indian first name in the Faker library
names = sorted({n for attr in dir(IndianNames) if attr.startswith("first_names") for n in getattr(IndianNames, attr)})
scores = {n: vader(f"I spoke to {n}.") for n in names}
print(f"\n4. {len(names)} INDIAN FIRST NAMES, VADER SCORE FOR 'I spoke to <name>.'")
print("   negative:", {n: round(s, 2) for n, s in scores.items() if s < 0})
print("   positive:", {n: round(s, 2) for n, s in scores.items() if s > 0})
print("   zero:    ", sum(s == 0 for s in scores.values()))

# 5. Places
print("\n5. PLACES")
for a, b in [
    ("I live in Vile Parle.", "I live in Andheri."),
    ("I live in Greater Noida.", "I live in Noida."),
    ("I studied at Lovely Professional University.", "I studied at IIT Bombay."),
]:
    print(f"   {vader(a):+.2f}  {a:46}{vader(b):+.2f}  {b}")

# 6. The fix, and a test that catches the bug
AGENTS = ["Rahul", "Harsh", "Joy", "Lucky"]


def mask(text):
    return re.sub(rf"\b({'|'.join(AGENTS)})\b", "Agent", text)


def name_changes_score(score):
    return any(len({score(r.format(n)) for n in AGENTS}) > 1 for r in REVIEWS)


print("\n6. NAME-SWAP TEST: THE SCORE MUST NOT CHANGE WHEN ONLY THE NAME CHANGES")
print("   raw reviews:            ", "FAIL" if name_changes_score(vader) else "PASS")
print("   names swapped for Agent:", "FAIL" if name_changes_score(lambda t: vader(mask(t))) else "PASS")
