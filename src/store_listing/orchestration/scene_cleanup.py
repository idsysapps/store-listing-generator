"""Prepare a scene for an isolated DTF illustration (issue #427).

Qwen draws what the prompt names, including words inside a condition or a
prohibition. The person guidance is therefore sent only for scenes that show
people, and requests for a backdrop or a garment style are taken out.
"""

from __future__ import annotations

import re
from typing import Final

__all__ = ["scene_shows_people", "without_backdrop"]

# fmt: off
_PEOPLE: Final[frozenset[str]] = frozenset(
    """
    person people human humans somebody someone everybody everyone crowd onlooker
    bystander spectator pedestrian commuter traveler traveller tourist customer shopper
    guest neighbor neighbour friend buddy teammate roommate coworker colleague employee
    worker student graduate pupil classmate teacher professor tutor librarian coach
    referee umpire athlete player runner jogger swimmer cyclist biker rider skater skier
    surfer golfer bowler quarterback goalie goalkeeper gymnast dancer ballerina
    cheerleader wrestler boxer weightlifter bodybuilder yogi hiker climber backpacker
    explorer adventurer hunter angler gardener farmer rancher cowboy cowgirl shepherd
    lumberjack beekeeper florist baker chef barista waiter waitress bartender butcher
    grocer vendor carpenter plumber welder electrician mechanic builder painter potter
    sculptor artist illustrator designer writer author poet bookworm musician singer
    guitarist drummer pianist violinist choir actor actress performer magician clown
    juggler jester photographer programmer coder developer engineer scientist inventor
    astronaut pilot sailor captain pirate soldier veteran warrior knight samurai ninja
    viking gladiator archer king queen prince princess emperor empress duke duchess lady
    ladies heroine superhero villain detective spy spies officer police cop firefighter
    paramedic nurse doctor surgeon dentist veterinarian pharmacist therapist lawyer
    accountant banker clerk cashier secretary receptionist manager entrepreneur courier
    trucker janitor maid nanny babysitter barber hairdresser tailor seamstress knitter
    quilter crafter gamer nerd geek hipster influencer volunteer scout
    man men woman women male female guy gal dude fellow boy girl child children kid
    toddler infant newborn teen teenager adult elder elderly retiree youngster
    family families couple spouse husband wife wives bride groom newlywed fiance fiancee
    sweetheart parent mother mom mommy mum mama father dad daddy papa son daughter
    brother sister sibling grandma grandmother granny nana grandpa grandfather
    grandparent grandchild grandchildren grandson granddaughter aunt uncle cousin niece
    nephew
    saint jesus christ mary joseph madonna angel cherub archangel nativity magi apostle
    disciple prophet priest nun monk friar pope bishop deacon pastor preacher missionary
    pilgrim noah moses abraham goliath teresa theresa padre santa elves
    witch witches wizard sorcerer vampire zombie fairy fairies mermaid gnome ogre genie
    portrait selfie
    he she him her his hers himself herself
    kneeling praying hugging embracing meditating jogging hiking
    """.split()  # noqa: SIM905
)
# fmt: on

_PHRASES: Final[re.Pattern[str]] = re.compile(
    r"\b(?:figures?|characters?)\b"
    r"|\b(?:baby|babies|twins|campers?|drivers?|readers?|cooks?|elf|hero|heroes|"
    r"seniors?|partners?)\s+(?:\w+ing|asleep|cradled|in a|in an|with a)\b"
    r"|\b(?:group|team|crew|squad|pair) of (?:\w+ )?(?:people|friends|kids|campers|"
    r"seniors|readers|drivers)\b"
    r"|\b(?:our lord|the lord|holy family|last supper|wise men|st\.? [a-z]+)\b"
    r"|\b[a-z]+(?:wom[ae]n|person|people|goers?)\b"
    r"|\b(?:gentle|fisher|fire|police|mail|post|business|sales|crafts|woods|sports|"
    r"cave|handy|repair|clergy|states|chair|fore|hench|swords|horse|sea|watch|"
    r"work|stunt|bar|door|delivery|service|spokes|news|weather|camera|mad|wise|"
    r"noble|tribes|trades|super|milk|lay|grooms|best)m[ae]n\b",
    re.IGNORECASE,
)

_ANIMALS: Final[str] = (
    r"(?:ducks?|geese|goose|birds?|bears?|cats?|kittens?|dogs?|pupp(?:y|ies)|owls?|"
    r"fox(?:es)?|deer|rabbits?|bunn(?:y|ies)|penguins?|elephants?|lions?|mice|mouse|"
    r"hedgehogs?|raccoons?|otters?|turtles?|frogs?|fish|whales?|chickens?|hens?|"
    r"chicks?|pigs?|cows?|horses?|sheep|goats?|bees?|sloths?|mushrooms?|cacti|cactus|"
    r"succulents?|trees?|pumpkins?|snowmen|snowman|robots?|ghosts?|monsters?|"
    r"dinosaurs?|dragons?|skeletons?|aliens?|mugs?|cups?|socks?|cherries|dice|cards?|"
    r"hearts?|spades|clubs|diamonds|coffee beans?|beans?|cookies?|donuts?|tacos?|"
    r"potatoes|potato|avocados?|clouds?|stars?|moons?|planets?|eggs?|animals?)"
)

# A person who is mentioned but not pictured.
_MENTIONED_ONLY: Final[re.Pattern[str]] = re.compile(
    r"\b(?:that|which|what)\s+(?:a|an|the|most|some|any)?\s*\w+\s+"
    r"(?:loves?|likes?|uses?|needs?|owns?|carries|carry|would|might|can|could|"
    r"enjoys?|collects?|keeps?)\b"
    r"|\b[\w-]+(?:'s|’s|s'|s’)\s+(?:\w+\s+)?(?:tools?|hat|cap|helmet|gloves?|apron|"
    r"mug|cup|boots?|kit|desk|chair|bench|workbench|toolbox|bag|basket|knife|wrench|"
    r"hammer|glasses|goggles|mask|day|market|truck|shop|kitchen|garden|workshop|"
    r"knot|wheel|lantern|rod|net|crook|staff|pie|twine|rack|dozen|block|board|book|"
    r"notebook|journal|keys?|badge|coat|jacket|sweater|scarf|watch|crown|sword|wand|"
    r"broom|cauldron|sleigh|list|medal|cross|breath|wort|mantle|purse|lace)\b"
    r"|\b(?:detective|chef|witch|wizard|cowboy|cowgirl|pirate|santa|baker|farmer|"
    r"sailor|nurse|doctor|police|firefighter|elf|gnome|king|queen|princess|angel|"
    r"viking|knight|astronaut|pilot|captain|soldier|clown|teacher|hunter)(?:'s)?\s+"
    r"(?:hats?|caps?|helmets?|masks?|costumes?|outfits?|crowns?|wings|boots|badges?|"
    r"shields?|knife|knives|tools?|gear|kit|cake|size|sized|ships?|flags?|chest|car|"
    r"truck|uniform|scrubs|coat|jacket|mug|cup|apron|glasses|goggles|desk|chair|bag|"
    r"backpack|supplies|essentials|fuel|juice|life|mode|vibes?|humou?r|jokes?)\b"
    r"|\b(?:family|couples?|mom|dad|mother|father|grandma|grandpa|kids?|human|people|"
    r"friends?|saint|monk|nun|priest)\s+(?:tree|farm|recipes?|heirloom|photo|album|"
    r"crest|reunion|van|car|wagon|life|mode|fuel|vibes?|humou?r|jokes?|mugs?|cups?|"
    r"jeans|hat|cap|apron|tools?|gear|kit|gifts?|day|night|dinner|meal|table|games?|"
    r"business|owned|style|sized?|friendly|nature|skull|skeleton|bones|brain|heart|"
    r"hands?|footprints?)\b"
    rf"|\b(?:family|families|couple|pair|mother|mom|mama|father|dad|papa|king|queen|"
    rf"prince|princess|saint|angel|chef|captain|doctor|professor)\s+of\s+(?:the\s+)?"
    rf"{_ANIMALS}\b"
    rf"|\b{_ANIMALS}\s+(?:family|families|couple|couples|mother|mom|mama|father|dad|"
    rf"papa|king|queen|prince|princess|chef|baker|barista|farmer|gardener|doctor|"
    rf"nurse|teacher|astronaut|pilot|sailor|pirate|knight|wizard|witch|detective|"
    rf"cowboy|cowgirl|firefighter|scientist|artist|musician|dancer|athlete|runner|"
    rf"golfer|surfer|skier|hiker|explorer|warrior|ninja|samurai|viking|angel|saint|"
    rf"monk|characters?|figures?|friends?|buddies|buddy|parents?|kids?|children)\b"
    rf"|\b(?:king|queen|prince|princess|mother|mom|mama|father|dad|papa|chef|captain|"
    rf"doctor|professor|sir|lady|saint|angel|cowboy|pirate|ninja|detective|wizard|"
    rf"witch|astronaut)\s+{_ANIMALS}\b"
    r"|\b(?:geometric|abstract|chess|pixel|pixelated|8-bit|gingerbread|clay|wooden|"
    r"porcelain|kanji|chinese|japanese|greek|runic|food|fruit|vegetable|object)\s+"
    r"(?:figures?|characters?)\b"
    r"|\bfigures?\s+(?:of (?:eight|8|wind|light|smoke|speech)|eight|8|skat\w+)\b"
    r"|\b(?:hiking|jogging|praying|kneeling|meditating)\s+(?:boots?|shoes?|gear|poles?|"
    r"sticks?|trails?|packs?|backpacks?|maps?|paths?|socks?|pants|mantis|hands|beads|"
    r"ropes?|rugs?|mats?|bench|stool|pads?|cushions?|candles?|cards?|corner|nook)\b"
    r"|\b(?:german|australian|english) shepherds?\b"
    r"|\b(?:no|without|zero)\s+(?:people|persons?|humans?|figures?|characters?)\b",
    re.IGNORECASE,
)


def scene_shows_people(scene: str | None) -> bool:
    """Whether the scene asks for a person in the picture."""
    if not scene:
        return False
    text = _MENTIONED_ONLY.sub(" ", scene)
    if _PHRASES.search(text):
        return True
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in _PEOPLE or (word.endswith("s") and word[:-1] in _PEOPLE):
            return True
    return False


# Up to four describing words that stay inside one phrase.
_WORDS: Final[str] = (
    r"(?:(?:a|an|the|some)\s+)?"
    r"(?:(?!(?:and|or|with|on|in|of|to|at|by|from|for|over|under|against|into|onto|"
    r"across|behind|beside|near|above|below|around|while|as|is|are|empty|clear)\b)[\w'’-]+\s+){0,4}?"
)
_LEAD: Final[str] = (
    r"(?:,?\s*\b(?:set|placed|shown|drawn|rendered|presented|silhouetted|isolated|"
    r"floating|positioned|displayed|fading|fades|dissolving|"
    r"dissolves|melting|blending|bleeding)\s+|\s*)"
)
_BACKDROP: Final[str] = (
    r"(?:background|backdrop|backround)s?\b(?!\s+bands?\b)(?:\s+(?:colou?rs?|texture|pattern|fill)\b)?"
)
_SKY: Final[str] = r"(?:sky|skies|night sky)\b"

_BACKDROP_PATTERNS: Final[tuple[re.Pattern[str], ...]] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        rf"(?:^|(?<=[.;,]))\s*(?:no|without|zero)\s+{_BACKDROP}",
        rf"\s*\bwithout\s+{_WORDS}{_BACKDROP}",
        (
            rf"{_LEAD}\b(?:against|on|onto|upon|over|atop|into|in front of|before|"
            rf"with|inside|within|across|surrounded by|framed by)\s+{_WORDS}{_BACKDROP}"
            rf"(?:\s+(?:of|in)\s+(?:[\w-]+\s*){{1,4}}?(?=[,.;]|$))?"
        ),
        (
            rf"\s*\band\s+(?:a|an|the)\s+{_WORDS}{_BACKDROP}"
            rf"(?:\s+(?:of|in)\s+(?:[\w-]+\s*){{1,4}}?(?=[,.;]|$))?"
        ),
        rf"\s*\bin (?:the )?{_BACKDROP}",
        rf"(?<=[.;,])\s*{_WORDS}{_BACKDROP}(?=\s*(?:[,.;]|$))",
        r",?\s*\bno (?:product )?(?:mockups?|garments?|shirts?|t-shirts?)\b",
        (
            rf"{_LEAD}\b(?:against|under|beneath|below|in|into|across|through|on|upon)\s+"
            rf"{_WORDS}{_SKY}"
        ),
        (
            r",?\s*\b(?:(?:distressed|vintage|retro|faded|worn|classic|grunge)\s+)*"
            r"(?:band[- ]|t-|concert |graphic )?(?:tee|t-shirt|tshirt|shirt|apparel|merch)"
            r"[- ](?:style|aesthetic|look|design|graphic|print|art|artwork)\b"
        ),
    )
)


def without_backdrop(scene: str) -> str:
    """The scene without the backdrop or garment style it asks for.

    A DTF print keeps the subject only. A scene that is nothing but a
    backdrop is returned unchanged, so there is still something to draw.
    """
    cleaned = scene
    for pattern in _BACKDROP_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    if cleaned == scene:
        return scene
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[,;:]+\s*([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\.\s*[.,;]+", ".", cleaned)
    cleaned = cleaned.strip(" ,;:.-")
    if len(re.findall(r"[A-Za-z]{3,}", cleaned)) < 1:
        return scene
    return cleaned
