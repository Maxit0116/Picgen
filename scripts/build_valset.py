#!/usr/bin/env python3
"""Build and validate the Picgen train/val description sets and proxy VQA."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_TRAIN = ROOT / "data" / "official" / "train.csv"
VAL_DESCRIPTIONS = ROOT / "data" / "val" / "descriptions.csv"
VAL_QUESTIONS = ROOT / "data" / "val" / "questions.csv"
TRAIN_DESCRIPTIONS = ROOT / "data" / "train" / "descriptions.csv"

MAX_LEN = 200
AVG_LEN_MIN = 35.0
AVG_LEN_MAX = 70.0
VAL_COUNT = 80
TRAIN_COUNT = 60
QUESTIONS_PER_VAL = 4
SHARED_CATEGORIES = ("landscapes", "abstract", "fashion")
HELD_OUT_CATEGORIES = ("animals", "plants", "food", "tools", "vehicles", "furniture")
REQUIRED_HELD_OUT = 5
YES_NO_CHOICES = ["yes", "no"]

BANNED_TOKENS = (
    "man",
    "woman",
    "person",
    "people",
    "he",
    "she",
    "his",
    "her",
    "boy",
    "girl",
    "child",
    "human",
    "brand",
    "trademark",
    "copyright",
)
BRAND_PLACEHOLDERS = (
    "acme",
    "brandx",
    "brandname",
    "companyx",
    "fakeco",
    "samplebrand",
    "placeholder",
    "lorem",
    "ipsum",
)
TOKEN_RE = re.compile(r"[A-Za-z]+")


def yn(question: str, answer: str) -> dict:
    return {"question": question, "choices": list(YES_NO_CHOICES), "answer": answer}


def mc(question: str, choices: list[str], answer: str) -> dict:
    return {"question": question, "choices": list(choices), "answer": answer}


def item(description: str, category: str, questions: list[dict] | None = None) -> dict:
    row = {"description": description, "category": category}
    if questions is not None:
        row["questions"] = questions
    return row


VAL_ITEMS = [
    item(
        "a misty granite canyon with a thin waterfall and wet moss",
        "landscapes",
        [
            yn("Is the canyon misty?", "yes"),
            yn("Is the canyon shown as dry and sunny?", "no"),
            mc(
                "What is falling in the canyon?",
                ["a thin waterfall", "heavy snow", "blowing sand", "dry leaves"],
                "a thin waterfall",
            ),
            mc(
                "What covers some of the rock?",
                ["wet moss", "fresh paint", "deep snow", "dry sand"],
                "wet moss",
            ),
        ],
    ),
    item(
        "rolling wheat fields under a pale cloudy morning sky",
        "landscapes",
        [
            yn("Are the wheat fields rolling?", "yes"),
            yn("Is the sky described as a clear night?", "no"),
            mc(
                "What covers the fields?",
                ["wheat", "snow", "sand", "water"],
                "wheat",
            ),
            mc(
                "How is the morning sky described?",
                ["pale and cloudy", "starlit", "storm-black", "sunset orange"],
                "pale and cloudy",
            ),
        ],
    ),
    item(
        "a rocky shoreline with tide pools reflecting a gray sky",
        "landscapes",
        [
            yn("Is the shoreline rocky?", "yes"),
            yn("Are the tide pools reflecting a bright sunset?", "no"),
            mc(
                "What is on the shoreline?",
                ["tide pools", "a lighthouse", "pine trees", "a train"],
                "tide pools",
            ),
            mc(
                "What color is the reflected sky?",
                ["gray", "crimson", "gold", "green"],
                "gray",
            ),
        ],
    ),
    item(
        "an alpine meadow dotted with yellow wildflowers after rain",
        "landscapes",
        [
            yn("Is this an alpine meadow?", "yes"),
            yn("Are the wildflowers described as purple?", "no"),
            mc(
                "What color are the wildflowers?",
                ["yellow", "black", "blue", "white"],
                "yellow",
            ),
            mc(
                "What recently happened in the meadow?",
                ["rain", "a snowfall", "a fire", "a drought"],
                "rain",
            ),
        ],
    ),
    item(
        "a red sandstone arch standing against a clear evening sky",
        "landscapes",
        [
            yn("Is the arch made of sandstone?", "yes"),
            yn("Is the evening sky described as stormy?", "no"),
            mc(
                "What color is the sandstone arch?",
                ["red", "blue", "green", "white"],
                "red",
            ),
            mc(
                "What stands against the sky?",
                ["a sandstone arch", "a lighthouse", "a barn", "a tower"],
                "a sandstone arch",
            ),
        ],
    ),
    item(
        "a dense bamboo grove with pale sunlight through the stalks",
        "landscapes",
        [
            yn("Is the bamboo grove dense?", "yes"),
            yn("Is the grove shown at night without sunlight?", "no"),
            mc(
                "What fills the grove?",
                ["bamboo stalks", "pine trees", "cactus", "wheat"],
                "bamboo stalks",
            ),
            mc(
                "How is the sunlight described?",
                ["pale", "neon", "crimson", "absent"],
                "pale",
            ),
        ],
    ),
    item(
        "a frozen mountain lake ringed by dark snow-dusted pine trees",
        "landscapes",
        [
            yn("Is the mountain lake frozen?", "yes"),
            yn("Are the pines described as tropical palms?", "no"),
            mc(
                "What rings the lake?",
                ["dark pine trees", "city buildings", "sand dunes", "cactus"],
                "dark pine trees",
            ),
            mc(
                "What is on the pine trees?",
                ["snow dust", "flowers", "fruit", "vines"],
                "snow dust",
            ),
        ],
    ),
    item(
        "a lone desert mesa glowing orange at golden hour",
        "landscapes",
        [
            yn("Is the mesa in a desert?", "yes"),
            yn("Is the scene set at midnight?", "no"),
            mc(
                "What color does the mesa glow?",
                ["orange", "blue", "green", "white"],
                "orange",
            ),
            mc(
                "When is the scene set?",
                ["golden hour", "midnight", "noon fog", "dawn rain"],
                "golden hour",
            ),
        ],
    ),
    item(
        "a winding river cutting through hills of autumn trees",
        "landscapes",
        [
            yn("Is the river winding?", "yes"),
            yn("Are the hills covered in snow rather than autumn trees?", "no"),
            mc(
                "What cuts through the hills?",
                ["a winding river", "a railway", "a wall", "a road"],
                "a winding river",
            ),
            mc(
                "What covers the hills?",
                ["autumn trees", "bare ice", "city blocks", "sand"],
                "autumn trees",
            ),
        ],
    ),
    item(
        "a quiet marsh with tall reeds and perfectly still water",
        "landscapes",
        [
            yn("Is the marsh quiet?", "yes"),
            yn("Is the water described as crashing waves?", "no"),
            mc(
                "What grows in the marsh?",
                ["tall reeds", "pine trees", "cactus", "wheat"],
                "tall reeds",
            ),
            mc(
                "How is the water described?",
                ["perfectly still", "stormy", "frozen solid", "boiling"],
                "perfectly still",
            ),
        ],
    ),
    item(
        "a deep volcanic crater lake under heavy storm clouds",
        "landscapes",
        [
            yn("Is the lake inside a volcanic crater?", "yes"),
            yn("Is the sky described as clear and cloudless?", "no"),
            mc(
                "What kind of lake is shown?",
                ["a crater lake", "a lagoon", "a swimming pool", "a frozen pond"],
                "a crater lake",
            ),
            mc(
                "What is in the sky?",
                ["heavy storm clouds", "a clear moon", "no clouds", "sunrise gold"],
                "heavy storm clouds",
            ),
        ],
    ),
    item(
        "a narrow cliffside path above white crashing ocean waves",
        "landscapes",
        [
            yn("Is the path on a cliffside?", "yes"),
            yn("Is the path beside a quiet desert?", "no"),
            mc(
                "What is below the path?",
                ["crashing ocean waves", "a forest floor", "a wheat field", "a city street"],
                "crashing ocean waves",
            ),
            mc(
                "How is the path described?",
                ["narrow", "wide", "underground", "indoor"],
                "narrow",
            ),
        ],
    ),
    item(
        "a moonlit orchard of bare trees on frosted ground",
        "landscapes",
        [
            yn("Is the orchard moonlit?", "yes"),
            yn("Are the trees described as full of summer leaves?", "no"),
            mc(
                "What kind of trees are in the orchard?",
                ["bare trees", "palm trees", "bamboo", "cactus"],
                "bare trees",
            ),
            mc(
                "What covers the ground?",
                ["frost", "sand", "water", "flowers"],
                "frost",
            ),
        ],
    ),
    item(
        "a moss-covered waterfall spilling into a shaded ravine",
        "landscapes",
        [
            yn("Is the waterfall moss-covered?", "yes"),
            yn("Does the waterfall spill onto an open desert?", "no"),
            mc(
                "Where does the waterfall spill?",
                ["a shaded ravine", "a city street", "a wheat field", "a rooftop"],
                "a shaded ravine",
            ),
            mc(
                "What covers the waterfall?",
                ["moss", "snow paint", "sand", "cloth"],
                "moss",
            ),
        ],
    ),
    item(
        "overlapping cyan circles fading across a cream background",
        "abstract",
        [
            yn("Are the circles overlapping?", "yes"),
            yn("Are the circles crimson?", "no"),
            mc(
                "What color are the circles?",
                ["cyan", "black", "gold", "red"],
                "cyan",
            ),
            mc(
                "What color is the background?",
                ["cream", "black", "navy", "rust"],
                "cream",
            ),
        ],
    ),
    item(
        "a lattice of thin gold lines drawn over deep navy",
        "abstract",
        [
            yn("Are the gold lines thin?", "yes"),
            yn("Is the ground color described as cream?", "no"),
            mc(
                "What forms the lattice?",
                ["thin gold lines", "thick red bars", "green dots", "white cubes"],
                "thin gold lines",
            ),
            mc(
                "What color sits behind the lattice?",
                ["deep navy", "cream", "lime", "white"],
                "deep navy",
            ),
        ],
    ),
    item(
        "swirling emerald ribbons wrapping around a black void",
        "abstract",
        [
            yn("Are the ribbons swirling?", "yes"),
            yn("Is the void described as white?", "no"),
            mc(
                "What color are the ribbons?",
                ["emerald", "khaki", "ivory", "gray"],
                "emerald",
            ),
            mc(
                "What do the ribbons wrap around?",
                ["a black void", "a gold cube", "a white disk", "a red star"],
                "a black void",
            ),
        ],
    ),
    item(
        "stacked ochre cubes receding into a dusty haze",
        "abstract",
        [
            yn("Are the cubes stacked?", "yes"),
            yn("Are the cubes described as cyan?", "no"),
            mc(
                "What color are the cubes?",
                ["ochre", "navy", "lime", "white"],
                "ochre",
            ),
            mc(
                "What do the cubes recede into?",
                ["a dusty haze", "clear water", "a forest", "a night sky"],
                "a dusty haze",
            ),
        ],
    ),
    item(
        "jagged white lightning bolts on a charcoal field",
        "abstract",
        [
            yn("Are the lightning bolts jagged?", "yes"),
            yn("Are the bolts described as gold?", "no"),
            mc(
                "What color are the lightning bolts?",
                ["white", "green", "blue", "red"],
                "white",
            ),
            mc(
                "What color is the field behind them?",
                ["charcoal", "cream", "yellow", "pink"],
                "charcoal",
            ),
        ],
    ),
    item(
        "concentric rose-colored rings around a lime center",
        "abstract",
        [
            yn("Are the rings concentric?", "yes"),
            yn("Is the center described as navy?", "no"),
            mc(
                "What color are the rings?",
                ["rose", "black", "teal", "khaki"],
                "rose",
            ),
            mc(
                "What color is the center?",
                ["lime", "white", "gold", "brown"],
                "lime",
            ),
        ],
    ),
    item(
        "scattered ivory dots forming a loose inward spiral",
        "abstract",
        [
            yn("Are the dots scattered?", "yes"),
            yn("Do the dots form a rigid square grid?", "no"),
            mc(
                "What color are the dots?",
                ["ivory", "crimson", "navy", "black"],
                "ivory",
            ),
            mc(
                "What shape do the dots form?",
                ["a loose inward spiral", "a straight line", "a cube", "a triangle"],
                "a loose inward spiral",
            ),
        ],
    ),
    item(
        "interlocking teal hexagons tiled on a warm sand field",
        "abstract",
        [
            yn("Are the hexagons interlocking?", "yes"),
            yn("Are the hexagons described as magenta?", "no"),
            mc(
                "What shapes are tiled?",
                ["hexagons", "circles", "stars", "crescents"],
                "hexagons",
            ),
            mc(
                "What color is the field?",
                ["warm sand", "deep navy", "black", "lime"],
                "warm sand",
            ),
        ],
    ),
    item(
        "a single saffron spiral painted on matte black",
        "abstract",
        [
            yn("Is there a single spiral?", "yes"),
            yn("Is the background described as cream?", "no"),
            mc(
                "What color is the spiral?",
                ["saffron", "teal", "white", "violet"],
                "saffron",
            ),
            mc(
                "How is the black background described?",
                ["matte", "glossy silver", "transparent", "striped"],
                "matte",
            ),
        ],
    ),
    item(
        "translucent violet planes crossing at a sharp angle",
        "abstract",
        [
            yn("Are the violet planes translucent?", "yes"),
            yn("Do the planes meet at a soft curve rather than a sharp angle?", "no"),
            mc(
                "What color are the planes?",
                ["violet", "ochre", "khaki", "green"],
                "violet",
            ),
            mc(
                "How do the planes cross?",
                ["at a sharp angle", "as parallel stripes", "as a circle", "as dots"],
                "at a sharp angle",
            ),
        ],
    ),
    item(
        "wavy coral bands drifting across a pale blue wash",
        "abstract",
        [
            yn("Are the bands wavy?", "yes"),
            yn("Is the wash described as charcoal?", "no"),
            mc(
                "What color are the bands?",
                ["coral", "navy", "black", "lime"],
                "coral",
            ),
            mc(
                "What do the bands drift across?",
                ["a pale blue wash", "a red grid", "a gold cube", "bare wood"],
                "a pale blue wash",
            ),
        ],
    ),
    item(
        "clustered amber diamonds outlined with thin black lines",
        "abstract",
        [
            yn("Are the diamonds clustered?", "yes"),
            yn("Are the outlines described as thick white?", "no"),
            mc(
                "What color are the diamonds?",
                ["amber", "teal", "ivory", "navy"],
                "amber",
            ),
            mc(
                "What outlines the diamonds?",
                ["thin black lines", "gold dots", "no lines", "red dashes"],
                "thin black lines",
            ),
        ],
    ),
    item(
        "a tight checker of indigo and pearl-colored squares",
        "abstract",
        [
            yn("Is the checker tight?", "yes"),
            yn("Are the squares described as crimson and gold?", "no"),
            mc(
                "Which two square colors are named?",
                ["indigo and pearl", "red and green", "black and gold", "cyan and rust"],
                "indigo and pearl",
            ),
            mc(
                "What pattern do the squares form?",
                ["a checker", "a spiral", "a single ring", "scattered dots"],
                "a checker",
            ),
        ],
    ),
    item(
        "looping mint-green strokes layered over a rust wash",
        "abstract",
        [
            yn("Are the strokes looping?", "yes"),
            yn("Is the wash described as pale blue?", "no"),
            mc(
                "What color are the strokes?",
                ["mint-green", "black", "gold", "navy"],
                "mint-green",
            ),
            mc(
                "What are the strokes layered over?",
                ["a rust wash", "a cream grid", "bare white", "a night sky"],
                "a rust wash",
            ),
        ],
    ),
    item(
        "a camel wool blazer with dark horn buttons",
        "fashion",
        [
            yn("Is the blazer made of wool?", "yes"),
            yn("Is the blazer described as navy?", "no"),
            mc(
                "What color is the blazer?",
                ["camel", "black", "red", "white"],
                "camel",
            ),
            mc(
                "What kind of buttons are on the blazer?",
                ["dark horn buttons", "silver zippers", "plastic snaps", "no buttons"],
                "dark horn buttons",
            ),
        ],
    ),
    item(
        "wide-leg linen trousers dyed in pale sage green",
        "fashion",
        [
            yn("Are the trousers wide-leg?", "yes"),
            yn("Are the trousers described as leather?", "no"),
            mc(
                "What fabric are the trousers?",
                ["linen", "wool", "silk", "denim"],
                "linen",
            ),
            mc(
                "What color are the trousers?",
                ["pale sage green", "black", "crimson", "navy"],
                "pale sage green",
            ),
        ],
    ),
    item(
        "a quilted navy vest with a tall stand-up collar",
        "fashion",
        [
            yn("Is the vest quilted?", "yes"),
            yn("Is the vest described as sleeveless with a low scoop neck?", "no"),
            mc(
                "What color is the vest?",
                ["navy", "camel", "white", "red"],
                "navy",
            ),
            mc(
                "What kind of collar does the vest have?",
                ["a tall stand-up collar", "no collar", "a wide sailor collar", "a fur hood"],
                "a tall stand-up collar",
            ),
        ],
    ),
    item(
        "brown suede ankle boots with a low stacked heel",
        "fashion",
        [
            yn("Are the boots made of suede?", "yes"),
            yn("Are the boots described as tall knee-high boots?", "no"),
            mc(
                "What color are the boots?",
                ["brown", "white", "red", "silver"],
                "brown",
            ),
            mc(
                "What kind of heel do the boots have?",
                ["a low stacked heel", "a stiletto heel", "no heel at all", "a platform wedge"],
                "a low stacked heel",
            ),
        ],
    ),
    item(
        "a floral cotton sundress with short puff sleeves",
        "fashion",
        [
            yn("Is the sundress made of cotton?", "yes"),
            yn("Is the sundress described as plain black wool?", "no"),
            mc(
                "What pattern is on the sundress?",
                ["floral", "checkered", "striped", "solid gray"],
                "floral",
            ),
            mc(
                "What kind of sleeves does it have?",
                ["short puff sleeves", "long fitted sleeves", "no sleeves", "bell sleeves"],
                "short puff sleeves",
            ),
        ],
    ),
    item(
        "a charcoal turtleneck sweater with ribbed cuffs",
        "fashion",
        [
            yn("Is the sweater a turtleneck?", "yes"),
            yn("Is the sweater described as cream colored?", "no"),
            mc(
                "What color is the sweater?",
                ["charcoal", "white", "yellow", "pink"],
                "charcoal",
            ),
            mc(
                "What is ribbed on the sweater?",
                ["the cuffs", "the hem only as lace", "nothing", "the collar as fur"],
                "the cuffs",
            ),
        ],
    ),
    item(
        "a pleated midi skirt in dusty rose fabric",
        "fashion",
        [
            yn("Is the skirt pleated?", "yes"),
            yn("Is the skirt described as a mini skirt?", "no"),
            mc(
                "What length is the skirt?",
                ["midi", "mini", "floor-length train", "shorts"],
                "midi",
            ),
            mc(
                "What color is the fabric?",
                ["dusty rose", "black", "navy", "lime"],
                "dusty rose",
            ),
        ],
    ),
    item(
        "a natural canvas tote bag with leather handles",
        "fashion",
        [
            yn("Is the tote made of canvas?", "yes"),
            yn("Are the handles described as chain metal?", "no"),
            mc(
                "What color or finish is the canvas?",
                ["natural", "neon pink", "black patent", "silver"],
                "natural",
            ),
            mc(
                "What are the handles made of?",
                ["leather", "rope", "plastic", "wood"],
                "leather",
            ),
        ],
    ),
    item(
        "a blue-and-white striped cotton shirt with rolled sleeves",
        "fashion",
        [
            yn("Is the shirt striped?", "yes"),
            yn("Is the shirt described as solid black wool?", "no"),
            mc(
                "What colors are the stripes?",
                ["blue and white", "red and gold", "black only", "green and yellow"],
                "blue and white",
            ),
            mc(
                "How are the sleeves worn?",
                ["rolled", "buttoned long", "cut off", "puffed"],
                "rolled",
            ),
        ],
    ),
    item(
        "a cream merino cardigan with wooden toggle buttons",
        "fashion",
        [
            yn("Is the cardigan made of merino?", "yes"),
            yn("Are the buttons described as metal snaps?", "no"),
            mc(
                "What color is the cardigan?",
                ["cream", "charcoal", "navy", "red"],
                "cream",
            ),
            mc(
                "What kind of buttons does it have?",
                ["wooden toggle buttons", "silver zippers", "no closures", "pearl snaps"],
                "wooden toggle buttons",
            ),
        ],
    ),
    item(
        "a faded denim jacket closed with copper rivets",
        "fashion",
        [
            yn("Is the denim jacket faded?", "yes"),
            yn("Is the jacket described as bright orange corduroy?", "no"),
            mc(
                "What metal details close the jacket?",
                ["copper rivets", "gold zippers", "plastic snaps", "wooden toggles"],
                "copper rivets",
            ),
            mc(
                "What fabric is the jacket?",
                ["denim", "silk", "linen", "velvet"],
                "denim",
            ),
        ],
    ),
    item(
        "a pale silk blouse tied with a bow at the neck",
        "fashion",
        [
            yn("Is the blouse made of silk?", "yes"),
            yn("Is the blouse described as a hooded sweatshirt?", "no"),
            mc(
                "What color is the blouse?",
                ["pale", "black", "crimson", "navy"],
                "pale",
            ),
            mc(
                "What is at the neck of the blouse?",
                ["a bow", "a fur collar", "a zipper", "a scarf"],
                "a bow",
            ),
        ],
    ),
    item(
        "a charcoal felt fedora with a narrow stitched brim",
        "fashion",
        [
            yn("Is the fedora made of felt?", "yes"),
            yn("Is the brim described as extra wide?", "no"),
            mc(
                "What color is the fedora?",
                ["charcoal", "white", "red", "cream"],
                "charcoal",
            ),
            mc(
                "How is the brim described?",
                ["narrow and stitched", "wide and floppy", "missing", "fur-lined"],
                "narrow and stitched",
            ),
        ],
    ),
    item(
        "a pair of cream leather loafers with tassel fronts",
        "fashion",
        [
            yn("Are the loafers made of leather?", "yes"),
            yn("Are the loafers described as black hiking boots?", "no"),
            mc(
                "What color are the loafers?",
                ["cream", "navy", "red", "black"],
                "cream",
            ),
            mc(
                "What detail is on the fronts?",
                ["tassels", "laces", "buckles only", "fur trim"],
                "tassels",
            ),
        ],
    ),
    item(
        "a red fox curled asleep on a mossy fallen log",
        "animals",
        [
            yn("Is the fox asleep?", "yes"),
            yn("Is the fox standing in a river?", "no"),
            mc(
                "What animal is shown?",
                ["a fox", "an owl", "a turtle", "a cat"],
                "a fox",
            ),
            mc(
                "Where is the fox?",
                ["on a mossy fallen log", "on a windowsill", "in a pond", "on a fence post"],
                "on a mossy fallen log",
            ),
        ],
    ),
    item(
        "a barn owl perched quietly on a wooden fence post",
        "animals",
        [
            yn("Is the owl perched?", "yes"),
            yn("Is the owl flying over the ocean?", "no"),
            mc(
                "What kind of owl is shown?",
                ["a barn owl", "a snowy owl", "an eagle", "a crow"],
                "a barn owl",
            ),
            mc(
                "Where is the owl perched?",
                ["a wooden fence post", "a mossy log", "a lily pad", "a windowsill"],
                "a wooden fence post",
            ),
        ],
    ),
    item(
        "a spotted green frog sitting on a round lily pad",
        "animals",
        [
            yn("Is the frog spotted?", "yes"),
            yn("Is the frog sitting on a rock in a desert?", "no"),
            mc(
                "What color is the frog?",
                ["green", "red", "white", "black"],
                "green",
            ),
            mc(
                "Where is the frog sitting?",
                ["a round lily pad", "a fence post", "a windowsill", "a fallen log"],
                "a round lily pad",
            ),
        ],
    ),
    item(
        "a sea turtle gliding through clear turquoise water",
        "animals",
        [
            yn("Is the turtle a sea turtle?", "yes"),
            yn("Is the turtle resting on dry sand?", "no"),
            mc(
                "What is the turtle doing?",
                ["gliding through water", "sleeping on a log", "sitting on a pad", "perched on a post"],
                "gliding through water",
            ),
            mc(
                "How is the water described?",
                ["clear and turquoise", "muddy brown", "frozen", "dark and stormy"],
                "clear and turquoise",
            ),
        ],
    ),
    item(
        "a striped tabby cat curled on a sunny windowsill",
        "animals",
        [
            yn("Is the cat a tabby?", "yes"),
            yn("Is the cat swimming in a pond?", "no"),
            mc(
                "What pattern is on the cat?",
                ["striped", "solid white", "spotted like a frog", "plain black"],
                "striped",
            ),
            mc(
                "Where is the cat curled?",
                ["a sunny windowsill", "a lily pad", "a fence post", "a mossy log"],
                "a sunny windowsill",
            ),
        ],
    ),
    item(
        "a small hedgehog walking among fallen oak leaves",
        "animals",
        [
            yn("Is the hedgehog small?", "yes"),
            yn("Is the hedgehog swimming in clear water?", "no"),
            mc(
                "What animal is walking?",
                ["a hedgehog", "a fox", "an owl", "a swan"],
                "a hedgehog",
            ),
            mc(
                "What is the hedgehog walking among?",
                ["fallen oak leaves", "snow drifts", "sand dunes", "reeds"],
                "fallen oak leaves",
            ),
        ],
    ),
    item(
        "two white swans floating on a still dark pond",
        "animals",
        [
            yn("Are there two swans?", "yes"),
            yn("Are the swans described as black?", "no"),
            mc(
                "What color are the swans?",
                ["white", "black", "red", "brown"],
                "white",
            ),
            mc(
                "Where are the swans floating?",
                ["a still dark pond", "a river rapid", "the open ocean", "a fountain"],
                "a still dark pond",
            ),
        ],
    ),
    item(
        "a potted fern with long arching green fronds",
        "plants",
        [
            yn("Is the fern in a pot?", "yes"),
            yn("Is the fern described as a cactus?", "no"),
            mc(
                "What plant is shown?",
                ["a fern", "a sunflower", "lavender", "a bonsai pine"],
                "a fern",
            ),
            mc(
                "How are the fronds described?",
                ["long and arching", "short and spiky", "dried and brown", "tiny and round"],
                "long and arching",
            ),
        ],
    ),
    item(
        "a tall sunflower turning toward a bright window",
        "plants",
        [
            yn("Is the sunflower tall?", "yes"),
            yn("Is the sunflower facing a dark cave?", "no"),
            mc(
                "What plant is turning?",
                ["a sunflower", "a fern", "a cactus", "wheat"],
                "a sunflower",
            ),
            mc(
                "What is the sunflower turning toward?",
                ["a bright window", "the ground", "a wall clock", "a pond"],
                "a bright window",
            ),
        ],
    ),
    item(
        "fresh lavender stems arranged in a clear glass jar",
        "plants",
        [
            yn("Are the lavender stems fresh?", "yes"),
            yn("Are the stems placed in a clay pot of soil?", "no"),
            mc(
                "What plant is in the jar?",
                ["lavender", "sunflower", "fern", "cactus"],
                "lavender",
            ),
            mc(
                "What holds the stems?",
                ["a clear glass jar", "a ceramic dish", "twine only", "a wooden crate"],
                "a clear glass jar",
            ),
        ],
    ),
    item(
        "a miniature bonsai pine in a shallow ceramic dish",
        "plants",
        [
            yn("Is the pine a bonsai?", "yes"),
            yn("Is the pine growing in an open forest?", "no"),
            mc(
                "What kind of tree is shown?",
                ["a pine", "an oak", "a palm", "bamboo"],
                "a pine",
            ),
            mc(
                "What holds the bonsai?",
                ["a shallow ceramic dish", "a glass jar", "a wooden crate", "bare ground"],
                "a shallow ceramic dish",
            ),
        ],
    ),
    item(
        "a round barrel cactus with small pink blooms",
        "plants",
        [
            yn("Is the cactus round?", "yes"),
            yn("Are the blooms described as large yellow sunflowers?", "no"),
            mc(
                "What plant is shown?",
                ["a cactus", "a fern", "lavender", "a monstera"],
                "a cactus",
            ),
            mc(
                "What color are the blooms?",
                ["pink", "blue", "white", "black"],
                "pink",
            ),
        ],
    ),
    item(
        "golden wheat stalks tied together with brown twine",
        "plants",
        [
            yn("Are the wheat stalks golden?", "yes"),
            yn("Are the stalks tied with a silk ribbon?", "no"),
            mc(
                "What plant is bundled?",
                ["wheat", "lavender", "fern", "bamboo"],
                "wheat",
            ),
            mc(
                "What ties the stalks?",
                ["brown twine", "a leather strap", "a metal clip", "a glass jar"],
                "brown twine",
            ),
        ],
    ),
    item(
        "a large monstera leaf showing deep split edges",
        "plants",
        [
            yn("Is the monstera leaf large?", "yes"),
            yn("Is the leaf described as a small round cactus pad?", "no"),
            mc(
                "What plant leaf is shown?",
                ["monstera", "oak", "pine", "wheat"],
                "monstera",
            ),
            mc(
                "What is notable about the leaf edges?",
                ["deep splits", "smooth circles", "burned tips", "no edges"],
                "deep splits",
            ),
        ],
    ),
    item(
        "a white bowl of tomato soup topped with basil",
        "food",
        [
            yn("Is the soup tomato soup?", "yes"),
            yn("Is the soup served in a wooden board?", "no"),
            mc(
                "What tops the soup?",
                ["basil", "maple syrup", "powdered sugar", "thyme only"],
                "basil",
            ),
            mc(
                "What holds the soup?",
                ["a white bowl", "a glass jar", "a loaf of bread", "a plate"],
                "a white bowl",
            ),
        ],
    ),
    item(
        "a loaf of crusty sourdough bread on a wooden board",
        "food",
        [
            yn("Is the bread crusty?", "yes"),
            yn("Is the bread described as a slice of lemon tart?", "no"),
            mc(
                "What kind of bread is shown?",
                ["sourdough", "rye crackers", "cornbread muffins", "flatbread only"],
                "sourdough",
            ),
            mc(
                "Where is the loaf placed?",
                ["a wooden board", "a glass bowl", "a soup bowl", "a jar"],
                "a wooden board",
            ),
        ],
    ),
    item(
        "a slice of lemon tart dusted with powdered sugar",
        "food",
        [
            yn("Is the tart lemon tart?", "yes"),
            yn("Is the dessert described as pancakes?", "no"),
            mc(
                "What is dusted on the tart?",
                ["powdered sugar", "basil", "thyme", "cocoa only"],
                "powdered sugar",
            ),
            mc(
                "How much tart is shown?",
                ["a slice", "a whole unsliced tart", "only crumbs", "a loaf"],
                "a slice",
            ),
        ],
    ),
    item(
        "roasted orange carrots glazed with honey and thyme",
        "food",
        [
            yn("Are the carrots roasted?", "yes"),
            yn("Are the carrots described as raw and unglazed?", "no"),
            mc(
                "What color are the carrots?",
                ["orange", "purple", "white", "black"],
                "orange",
            ),
            mc(
                "What glazes the carrots?",
                ["honey and thyme", "maple syrup only", "tomato soup", "cream"],
                "honey and thyme",
            ),
        ],
    ),
    item(
        "a tall stack of pancakes soaked in maple syrup",
        "food",
        [
            yn("Is the pancake stack tall?", "yes"),
            yn("Are the pancakes described as dry with no syrup?", "no"),
            mc(
                "What soaks the pancakes?",
                ["maple syrup", "tomato soup", "honey thyme glaze", "powdered sugar only"],
                "maple syrup",
            ),
            mc(
                "What food is stacked?",
                ["pancakes", "bread slices", "carrots", "berries"],
                "pancakes",
            ),
        ],
    ),
    item(
        "mixed red berries and cream served in a glass bowl",
        "food",
        [
            yn("Are the berries mixed?", "yes"),
            yn("Are the berries served on a wooden board without a bowl?", "no"),
            mc(
                "What color are the berries?",
                ["red", "blue only", "green", "black"],
                "red",
            ),
            mc(
                "What is served with the berries?",
                ["cream", "maple syrup", "basil", "thyme"],
                "cream",
            ),
        ],
    ),
    item(
        "a claw hammer with a worn wooden handle on a bench",
        "tools",
        [
            yn("Is the hammer a claw hammer?", "yes"),
            yn("Is the handle described as new polished metal?", "no"),
            mc(
                "What tool is on the bench?",
                ["a hammer", "shears", "a compass", "a ruler"],
                "a hammer",
            ),
            mc(
                "What is the handle made of?",
                ["wood", "rubber only", "glass", "leather"],
                "wood",
            ),
        ],
    ),
    item(
        "garden pruning shears with worn green rubber grips",
        "tools",
        [
            yn("Are the shears garden pruning shears?", "yes"),
            yn("Are the grips described as new red leather?", "no"),
            mc(
                "What color are the grips?",
                ["green", "black", "gold", "white"],
                "green",
            ),
            mc(
                "What covers the grips?",
                ["worn rubber", "fresh paint", "cloth wrap", "bare steel only"],
                "worn rubber",
            ),
        ],
    ),
    item(
        "a brass pocket compass resting on an open paper map",
        "tools",
        [
            yn("Is the compass made of brass?", "yes"),
            yn("Is the compass resting on a closed book?", "no"),
            mc(
                "What tool is shown?",
                ["a compass", "a hammer", "a wrench", "a paintbrush"],
                "a compass",
            ),
            mc(
                "What is the compass resting on?",
                ["an open paper map", "a workbench only", "a glass jar", "a lily pad"],
                "an open paper map",
            ),
        ],
    ),
    item(
        "a steel open-end wrench lying beside a hex bolt",
        "tools",
        [
            yn("Is the wrench made of steel?", "yes"),
            yn("Is the wrench lying beside a wooden hammer?", "no"),
            mc(
                "What kind of wrench is shown?",
                ["open-end", "pipe wrench only", "socket set", "pliers"],
                "open-end",
            ),
            mc(
                "What is beside the wrench?",
                ["a hex bolt", "a paintbrush", "a map", "a ruler"],
                "a hex bolt",
            ),
        ],
    ),
    item(
        "a flat paintbrush with a worn wooden handle",
        "tools",
        [
            yn("Is the paintbrush flat?", "yes"),
            yn("Is the handle described as new plastic?", "no"),
            mc(
                "What tool is shown?",
                ["a paintbrush", "a wrench", "shears", "a compass"],
                "a paintbrush",
            ),
            mc(
                "How is the wooden handle described?",
                ["worn", "brand new", "missing", "gold plated"],
                "worn",
            ),
        ],
    ),
    item(
        "a yellow folding ruler opened into a right angle",
        "tools",
        [
            yn("Is the ruler a folding ruler?", "yes"),
            yn("Is the ruler shown fully closed and straight?", "no"),
            mc(
                "What color is the ruler?",
                ["yellow", "black", "red", "white"],
                "yellow",
            ),
            mc(
                "What angle is the ruler opened into?",
                ["a right angle", "a closed line", "a full circle", "a spiral"],
                "a right angle",
            ),
        ],
    ),
    item(
        "a red city bicycle leaning against a brick wall",
        "vehicles",
        [
            yn("Is the bicycle red?", "yes"),
            yn("Is the bicycle parked beside the ocean with no wall?", "no"),
            mc(
                "What vehicle is shown?",
                ["a bicycle", "a tram", "a sailboat", "a locomotive"],
                "a bicycle",
            ),
            mc(
                "What is the bicycle leaning against?",
                ["a brick wall", "a tree", "a boat dock", "a fence post"],
                "a brick wall",
            ),
        ],
    ),
    item(
        "a wooden rowboat pulled onto a sandy shore",
        "vehicles",
        [
            yn("Is the rowboat wooden?", "yes"),
            yn("Is the boat sailing on open water?", "no"),
            mc(
                "What vehicle is shown?",
                ["a rowboat", "a bicycle", "a tram", "a locomotive"],
                "a rowboat",
            ),
            mc(
                "Where is the rowboat?",
                ["a sandy shore", "rusty rails", "a brick wall", "cobblestones"],
                "a sandy shore",
            ),
        ],
    ),
    item(
        "a yellow tram waiting on wet cobblestone tracks",
        "vehicles",
        [
            yn("Is the tram yellow?", "yes"),
            yn("Are the tracks described as dry desert rails?", "no"),
            mc(
                "What vehicle is waiting?",
                ["a tram", "a sailboat", "a bicycle", "a rowboat"],
                "a tram",
            ),
            mc(
                "What are the tracks set in?",
                ["wet cobblestones", "sand", "snow", "grass"],
                "wet cobblestones",
            ),
        ],
    ),
    item(
        "a small wooden sailboat with a white triangular sail",
        "vehicles",
        [
            yn("Is the sailboat small?", "yes"),
            yn("Is the sail described as a red square sail?", "no"),
            mc(
                "What shape is the sail?",
                ["triangular", "square", "round", "missing"],
                "triangular",
            ),
            mc(
                "What color is the sail?",
                ["white", "black", "yellow", "green"],
                "white",
            ),
        ],
    ),
    item(
        "a cargo bicycle carrying a slatted wooden crate",
        "vehicles",
        [
            yn("Is the bicycle a cargo bicycle?", "yes"),
            yn("Is the bicycle carrying a metal toolbox instead of a crate?", "no"),
            mc(
                "What is the bicycle carrying?",
                ["a wooden crate", "a sail", "passengers", "a rowboat"],
                "a wooden crate",
            ),
            mc(
                "How is the crate described?",
                ["slatted", "sealed metal", "glass", "cloth"],
                "slatted",
            ),
        ],
    ),
    item(
        "a black steam locomotive waiting on rusty rails",
        "vehicles",
        [
            yn("Is the locomotive a steam locomotive?", "yes"),
            yn("Is the locomotive described as a yellow tram?", "no"),
            mc(
                "What color is the locomotive?",
                ["black", "red", "white", "green"],
                "black",
            ),
            mc(
                "What is the locomotive waiting on?",
                ["rusty rails", "cobblestones", "a sandy shore", "a brick wall"],
                "rusty rails",
            ),
        ],
    ),
    item(
        "an oak writing desk with a single brass-handled drawer",
        "furniture",
        [
            yn("Is the writing desk made of oak?", "yes"),
            yn("Does the desk have many drawers?", "no"),
            mc(
                "What furniture is shown?",
                ["a writing desk", "a rocking chair", "a bookshelf", "a bench"],
                "a writing desk",
            ),
            mc(
                "What is on the drawer?",
                ["a brass handle", "a lock only", "no hardware", "a leather strap"],
                "a brass handle",
            ),
        ],
    ),
    item(
        "a woven wicker armchair with a faded blue cushion",
        "furniture",
        [
            yn("Is the armchair made of wicker?", "yes"),
            yn("Is the cushion described as bright new red?", "no"),
            mc(
                "What furniture is shown?",
                ["an armchair", "a table", "a desk", "a bookshelf"],
                "an armchair",
            ),
            mc(
                "What color is the cushion?",
                ["faded blue", "black", "white", "green"],
                "faded blue",
            ),
        ],
    ),
    item(
        "a round walnut dining table with gently curved legs",
        "furniture",
        [
            yn("Is the dining table round?", "yes"),
            yn("Is the table described as a square glass coffee table?", "no"),
            mc(
                "What wood is the table?",
                ["walnut", "pine", "oak", "bamboo"],
                "walnut",
            ),
            mc(
                "How are the legs described?",
                ["gently curved", "straight metal", "missing", "blocky square"],
                "gently curved",
            ),
        ],
    ),
    item(
        "a tall pine bookshelf filled with cloth-bound books",
        "furniture",
        [
            yn("Is the bookshelf tall?", "yes"),
            yn("Is the bookshelf described as empty?", "no"),
            mc(
                "What wood is the bookshelf?",
                ["pine", "walnut", "oak", "metal"],
                "pine",
            ),
            mc(
                "What fills the bookshelf?",
                ["cloth-bound books", "plants", "dishes", "tools"],
                "cloth-bound books",
            ),
        ],
    ),
    item(
        "a wooden rocking chair placed beside a sunny window",
        "furniture",
        [
            yn("Is the chair a rocking chair?", "yes"),
            yn("Is the chair placed in a dark closet?", "no"),
            mc(
                "What furniture is shown?",
                ["a rocking chair", "a desk", "a bench", "a table"],
                "a rocking chair",
            ),
            mc(
                "Where is the chair placed?",
                ["beside a sunny window", "on a sandy shore", "in a marsh", "on rusty rails"],
                "beside a sunny window",
            ),
        ],
    ),
    item(
        "a low oak bench fitted with a woven rush seat",
        "furniture",
        [
            yn("Is the bench low?", "yes"),
            yn("Is the seat described as a thick leather cushion?", "no"),
            mc(
                "What wood is the bench?",
                ["oak", "pine", "walnut", "metal"],
                "oak",
            ),
            mc(
                "What is the seat made of?",
                ["woven rush", "glass", "stone", "leather"],
                "woven rush",
            ),
        ],
    ),
]


TRAIN_ITEMS = [
    item("a quiet harbor of small boats under a pink dawn sky", "landscapes"),
    item("an old stone bridge crossing a narrow mountain stream", "landscapes"),
    item("light rain falling on an empty cobbled village square", "landscapes"),
    item("a wide field of lavender stretching toward low hills", "landscapes"),
    item("green northern lights above a dark snowy ridge", "landscapes"),
    item("a sandy dune with sparse beach grass bending in wind", "landscapes"),
    item("a still tropical lagoon ringed by tall palm trees", "landscapes"),
    item("pale mist rising from a forest lake at sunrise", "landscapes"),
    item("a canyon river running between tall red rock walls", "landscapes"),
    item("terraced rice paddies reflecting a pale morning sky", "landscapes"),
    item("spiraling cobalt ribbons layered on a pale gray ground", "abstract"),
    item("black triangles stacked into a tall uneven tower", "abstract"),
    item("a burst of magenta dots circling a white disk", "abstract"),
    item("overlapping olive rings fading softly at the edges", "abstract"),
    item("a grid of silver dots warped into soft waves", "abstract"),
    item("crimson arcs crossing a wide field of pale sand", "abstract"),
    item("translucent green cubes floating in a straight row", "abstract"),
    item("jagged orange shards radiating from a dark center", "abstract"),
    item("a single black circle interrupted by short gold dashes", "abstract"),
    item("layered cream paper shapes with roughly torn edges", "abstract"),
    item("a navy raincoat closed with round brass snap buttons", "fashion"),
    item("a knitted beanie made from forest green wool", "fashion"),
    item("a natural linen apron with two deep front pockets", "fashion"),
    item("a plaid wool scarf finished with short fringed ends", "fashion"),
    item("a white oxford shirt with a crisp pointed collar", "fashion"),
    item("a brown leather belt with a simple brass buckle", "fashion"),
    item("a pair of dark hiking boots with bright red laces", "fashion"),
    item("a cropped cardigan knitted in dusty blue yarn", "fashion"),
    item("a small velvet evening clutch with a gold clasp", "fashion"),
    item("a straw sun hat finished with a black ribbon band", "fashion"),
    item("a gray heron standing still in shallow water", "animals"),
    item("a sleepy raccoon curled inside a hollow log", "animals"),
    item("a colorful macaw perched on a bare wooden branch", "animals"),
    item("a brown rabbit nibbling clover in short grass", "animals"),
    item("a spotted seal resting on a flat wet shoreline rock", "animals"),
    item("a clay pot of basil filled with broad green leaves", "plants"),
    item("white orchids blooming along a slender green stem", "plants"),
    item("a cluster of red maple leaves on a thin branch", "plants"),
    item("a hanging ivy plant trailing down from a shelf", "plants"),
    item("a young oak sapling rooted in dark garden soil", "plants"),
    item("a ceramic mug of cocoa with a cinnamon stick", "food"),
    item("a wedge of cheddar cheese beside a bunch of grapes", "food"),
    item("a bowl of oatmeal topped with sliced ripe banana", "food"),
    item("grilled corn on the cob brushed with melted butter", "food"),
    item("a chocolate brownie cut into neat small squares", "food"),
    item("a claw hammer and loose nails on raw plywood", "tools"),
    item("a spirit level resting flat on a timber beam", "tools"),
    item("a pair of metal tweezers lying on a white cloth", "tools"),
    item("a screwdriver with a translucent yellow handle", "tools"),
    item("a spool of brown twine beside a pair of open scissors", "tools"),
    item("a green canoe drifting slowly on a calm lake", "vehicles"),
    item("a red fire engine parked beside a street hydrant", "vehicles"),
    item("a yellow bus waiting on a quiet country road", "vehicles"),
    item("a wooden farm wagon with iron-rimmed wheels", "vehicles"),
    item("a silver scooter parked beside a city curb", "vehicles"),
    item("a pine nightstand with an open lower shelf", "furniture"),
    item("a brown leather sofa with two square cushions", "furniture"),
    item("a glass-top coffee table standing on black legs", "furniture"),
    item("a tall wooden wardrobe with two paneled doors", "furniture"),
    item("a metal folding chair leaning against a wall", "furniture"),
]


def normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in TOKEN_RE.findall(text)]


def banned_hits(text: str) -> list[str]:
    tokens = tokenize(text)
    hits = [tok for tok in tokens if tok in BANNED_TOKENS or tok in BRAND_PLACEHOLDERS]
    lowered = text.lower()
    for marker in ("®", "™", "©", "[brand]", "{brand}", "<brand>"):
        if marker in lowered or marker in text:
            hits.append(marker)
    return hits


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_official_descriptions(path: Path = OFFICIAL_TRAIN) -> list[str]:
    return [row["description"] for row in load_csv(path)]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(rows)


def build_val_description_rows() -> list[dict[str, str]]:
    rows = []
    for index, rec in enumerate(VAL_ITEMS, start=1):
        rows.append(
            {
                "id": f"val{index:04d}",
                "description": rec["description"],
                "category": rec["category"],
                "split": "val",
            }
        )
    return rows


def build_val_question_rows() -> list[dict[str, str]]:
    rows = []
    for index, rec in enumerate(VAL_ITEMS, start=1):
        item_id = f"val{index:04d}"
        for question in rec["questions"]:
            rows.append(
                {
                    "id": item_id,
                    "question": question["question"],
                    "choices": json.dumps(question["choices"], ensure_ascii=True),
                    "answer": question["answer"],
                }
            )
    return rows


def build_train_description_rows() -> list[dict[str, str]]:
    rows = []
    for index, rec in enumerate(TRAIN_ITEMS, start=1):
        rows.append(
            {
                "id": f"train{index:04d}",
                "description": rec["description"],
                "category": rec["category"],
                "split": "train",
            }
        )
    return rows


def write_datasets() -> None:
    write_csv(
        VAL_DESCRIPTIONS,
        ["id", "description", "category", "split"],
        build_val_description_rows(),
    )
    write_csv(
        VAL_QUESTIONS,
        ["id", "question", "choices", "answer"],
        build_val_question_rows(),
    )
    write_csv(
        TRAIN_DESCRIPTIONS,
        ["id", "description", "category", "split"],
        build_train_description_rows(),
    )


def _require_columns(rows: list[dict[str, str]], columns: tuple[str, ...], label: str) -> list[str]:
    if not rows:
        return [f"{label} is empty"]
    missing = [col for col in columns if col not in rows[0]]
    if missing:
        return [f"{label} missing columns: {', '.join(missing)}"]
    return []


def _check_descriptions(
    rows: list[dict[str, str]],
    *,
    expected_split: str,
    id_prefix: str,
    label: str,
) -> list[str]:
    errors = _require_columns(rows, ("id", "description", "category", "split"), label)
    if errors:
        return errors
    seen_ids: set[str] = set()
    seen_desc: set[str] = set()
    for row in rows:
        item_id = row["id"].strip()
        description = row["description"]
        category = row["category"].strip()
        split = row["split"].strip()
        if not item_id.startswith(id_prefix):
            errors.append(f"{label} id {item_id!r} does not start with {id_prefix}")
        if item_id in seen_ids:
            errors.append(f"{label} duplicate id {item_id}")
        seen_ids.add(item_id)
        if split != expected_split:
            errors.append(f"{label} {item_id} split is {split!r}, expected {expected_split!r}")
        if not description.strip():
            errors.append(f"{label} {item_id} has empty description")
        if len(description) > MAX_LEN:
            errors.append(f"{label} {item_id} length {len(description)} exceeds {MAX_LEN}")
        hits = banned_hits(description)
        if hits:
            errors.append(f"{label} {item_id} banned tokens: {', '.join(hits)}")
        key = normalize_text(description)
        if key in seen_desc:
            errors.append(f"{label} duplicate description: {description}")
        seen_desc.add(key)
        if not category:
            errors.append(f"{label} {item_id} missing category")
    lengths = [len(row["description"]) for row in rows]
    if lengths:
        average = sum(lengths) / len(lengths)
        if not (AVG_LEN_MIN <= average <= AVG_LEN_MAX):
            errors.append(
                f"{label} average length {average:.1f} is outside {AVG_LEN_MIN:.0f}-{AVG_LEN_MAX:.0f}"
            )
    return errors


def parse_choices(raw: str) -> list[str]:
    value = json.loads(raw)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError("choices must be a JSON list of strings")
    return value


def validate_files(
    *,
    val_descriptions: Path = VAL_DESCRIPTIONS,
    val_questions: Path = VAL_QUESTIONS,
    train_descriptions: Path = TRAIN_DESCRIPTIONS,
    official_train: Path = OFFICIAL_TRAIN,
) -> list[str]:
    errors: list[str] = []
    for path in (val_descriptions, val_questions, train_descriptions, official_train):
        if not path.exists():
            errors.append(f"missing file: {path}")
    if errors:
        return errors

    val_rows = load_csv(val_descriptions)
    question_rows = load_csv(val_questions)
    train_rows = load_csv(train_descriptions)
    official_desc = {normalize_text(text) for text in load_official_descriptions(official_train)}

    if len(val_rows) != VAL_COUNT:
        errors.append(f"expected {VAL_COUNT} val descriptions, found {len(val_rows)}")
    if len(train_rows) != TRAIN_COUNT:
        errors.append(f"expected {TRAIN_COUNT} train descriptions, found {len(train_rows)}")

    errors.extend(
        _check_descriptions(val_rows, expected_split="val", id_prefix="val", label="val")
    )
    errors.extend(
        _check_descriptions(train_rows, expected_split="train", id_prefix="train", label="train")
    )

    val_categories = {row["category"] for row in val_rows}
    for category in SHARED_CATEGORIES:
        if category not in val_categories:
            errors.append(f"val set missing shared category {category}")
    held_out_present = [category for category in HELD_OUT_CATEGORIES if category in val_categories]
    if len(held_out_present) < REQUIRED_HELD_OUT:
        errors.append(
            f"val set has {len(held_out_present)} held-out categories, need at least {REQUIRED_HELD_OUT}"
        )

    val_desc = {normalize_text(row["description"]) for row in val_rows}
    train_desc = {normalize_text(row["description"]) for row in train_rows}
    overlap_official_val = sorted(val_desc & official_desc)
    overlap_official_train = sorted(train_desc & official_desc)
    overlap_train_val = sorted(train_desc & val_desc)
    if overlap_official_val:
        errors.append(f"val overlaps official train: {overlap_official_val}")
    if overlap_official_train:
        errors.append(f"extra train overlaps official train: {overlap_official_train}")
    if overlap_train_val:
        errors.append(f"train/val leakage: {overlap_train_val}")

    q_errors = _require_columns(question_rows, ("id", "question", "choices", "answer"), "questions")
    errors.extend(q_errors)
    if q_errors:
        return errors

    questions_by_id: dict[str, list[dict[str, str]]] = defaultdict(list)
    yn_count = 0
    mc_count = 0
    val_ids = {row["id"] for row in val_rows}
    for row in question_rows:
        item_id = row["id"]
        if item_id not in val_ids:
            errors.append(f"question id {item_id} is not a val description id")
        questions_by_id[item_id].append(row)
        hits = banned_hits(row["question"]) + banned_hits(row["answer"])
        if hits:
            errors.append(f"question for {item_id} banned tokens: {', '.join(hits)}")
        try:
            choices = parse_choices(row["choices"])
        except (json.JSONDecodeError, ValueError) as exc:
            errors.append(f"question for {item_id} has invalid choices: {exc}")
            continue
        if row["answer"] not in choices:
            errors.append(f"question for {item_id} answer {row['answer']!r} not in choices")
        if choices == YES_NO_CHOICES:
            yn_count += 1
        elif len(choices) == 4 and len(set(choices)) == 4:
            mc_count += 1
        else:
            errors.append(
                f"question for {item_id} must be yes/no or 4 unique choices, got {choices}"
            )

    for item_id in sorted(val_ids):
        count = len(questions_by_id.get(item_id, []))
        if count != QUESTIONS_PER_VAL:
            errors.append(f"{item_id} has {count} questions, expected {QUESTIONS_PER_VAL}")

    if yn_count == 0 or mc_count == 0:
        errors.append("questions must mix yes/no and 4-choice items")
    return errors


def summarize() -> dict:
    val_rows = load_csv(VAL_DESCRIPTIONS)
    train_rows = load_csv(TRAIN_DESCRIPTIONS)
    question_rows = load_csv(VAL_QUESTIONS)
    val_lengths = [len(row["description"]) for row in val_rows]
    train_lengths = [len(row["description"]) for row in train_rows]
    yn_count = 0
    mc_count = 0
    for row in question_rows:
        choices = parse_choices(row["choices"])
        if choices == YES_NO_CHOICES:
            yn_count += 1
        elif len(choices) == 4:
            mc_count += 1
    return {
        "val_count": len(val_rows),
        "train_count": len(train_rows),
        "question_count": len(question_rows),
        "val_categories": dict(Counter(row["category"] for row in val_rows)),
        "train_categories": dict(Counter(row["category"] for row in train_rows)),
        "val_avg_len": (sum(val_lengths) / len(val_lengths)) if val_lengths else 0.0,
        "train_avg_len": (sum(train_lengths) / len(train_lengths)) if train_lengths else 0.0,
        "yes_no_questions": yn_count,
        "choice_questions": mc_count,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or validate Picgen val/train description sets.")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate existing CSV files without rewriting them",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.validate_only:
        write_datasets()
    errors = validate_files()
    if errors:
        print("validation failed:")
        for error in errors:
            print(f"- {error}")
        return 1
    stats = summarize()
    print("validation passed")
    print(f"val descriptions: {stats['val_count']}")
    print(f"train descriptions: {stats['train_count']}")
    print(f"questions: {stats['question_count']}")
    print(f"val average length: {stats['val_avg_len']:.1f}")
    print(f"train average length: {stats['train_avg_len']:.1f}")
    print(f"val categories: {stats['val_categories']}")
    print(f"train categories: {stats['train_categories']}")
    print(f"yes/no questions: {stats['yes_no_questions']}")
    print(f"4-choice questions: {stats['choice_questions']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
