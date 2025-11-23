import json
import random
import os

random.seed(42)

DIGITS_SPOKEN = {
    "0": ["zero", "oh"],
    "1": ["one"],
    "2": ["two", "to", "too"],
    "3": ["three"],
    "4": ["four", "for"],
    "5": ["five"],
    "6": ["six"],
    "7": ["seven"],
    "8": ["eight"],
    "9": ["nine"],
}

CITIES = ["chennai", "mumbai", "hyderabad", "bangalore", "delhi", "pune"]
LOCATIONS = ["central station", "airport", "bus stand", "city center"]

FIRST_NAMES = ["ramesh", "suresh", "priya", "arun", "meena", "rahul", "kiran"]
LAST_NAMES = ["kumar", "sharma", "reddy", "singh", "varma", "patel"]

FILLERS = [
    "please note", "can you check", "i think", "maybe", 
    "let me tell you", "actually", "okay so", "right now"
]

def spoken_number(n):
    """Convert digits into spoken format with some randomness."""
    out = []
    for d in n:
        out.append(random.choice(DIGITS_SPOKEN[d]))
    return " ".join(out)


def random_credit_card():
    digits = "".join(str(random.randint(0, 9)) for _ in range(16))
    spoken = spoken_number(digits)
    return digits, spoken


def random_phone():
    digits = "".join(str(random.randint(0, 9)) for _ in range(10))
    spoken = spoken_number(digits)
    return digits, spoken


def random_email():
    fn = random.choice(FIRST_NAMES)
    ln = random.choice(LAST_NAMES)
    spoken = f"{fn} {ln} at gmail dot com"
    written = f"{fn}{ln}@gmail.com"
    return written, spoken


def random_date():
    day = random.randint(1, 28)
    month = random.choice(["january", "february", "march", "april", "may", "june"])
    year = random.randint(1990, 2030)
    spoken = f"{day} {month} {year}"
    written = f"{day} {month} {year}"
    return written, spoken


def make_example(uid):
    # choose what entities appear
    template = []

    # Add random filler
    template.append(random.choice(FILLERS))

    # Choose random combination of entities
    entities_to_add = random.sample(
        ["CREDIT_CARD", "PHONE", "EMAIL", "PERSON_NAME", "DATE", "CITY", "LOCATION"],
        random.randint(1, 4)
    )

    gold_entities = []
    text = ""

    for ent in entities_to_add:

        if ent == "CREDIT_CARD":
            card_num, card_spoken = random_credit_card()
            ent_text = random.choice([card_num, card_spoken])

        elif ent == "PHONE":
            num, spoken = random_phone()
            ent_text = random.choice([num, spoken])

        elif ent == "EMAIL":
            written, spoken = random_email()
            ent_text = random.choice([written, spoken])

        elif ent == "PERSON_NAME":
            ent_text = random.choice(FIRST_NAMES) + " " + random.choice(LAST_NAMES)

        elif ent == "DATE":
            written, spoken = random_date()
            ent_text = random.choice([written, spoken])

        elif ent == "CITY":
            ent_text = random.choice(CITIES)

        elif ent == "LOCATION":
            ent_text = random.choice(LOCATIONS)

        # build text
        start = len(text)
        text += " " + ent_text
        end = len(text)

        gold_entities.append({
            "start": start,
            "end": end,
            "label": ent
        })

    # Add extra filler
    text += " " + random.choice(FILLERS)

    text = text.strip()

    return {
        "id": f"utt_{uid:04d}",
        "text": text,
        "entities": gold_entities
    }

current_directory = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

path = os.path.join(current_directory, "dataset")
os.makedirs(path, exist_ok=True)

TRAIN_SIZE = 800
DEV_SIZE = 150

with open(os.path.join(path, "train.jsonl"), "w", encoding="utf-8") as f:
    for i in range(TRAIN_SIZE):
        ex = make_example(i)
        f.write(json.dumps(ex) + "\n")

with open(os.path.join(path, "dev.jsonl"), "w", encoding="utf-8") as f:
    for i in range(DEV_SIZE):
        ex = make_example(10000 + i)
        f.write(json.dumps(ex) + "\n")

print("Generated dataset/train.jsonl and dataset/dev.jsonl!")
