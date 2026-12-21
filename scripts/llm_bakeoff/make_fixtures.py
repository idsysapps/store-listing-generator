#!/usr/bin/env python3
"""Build synthetic vision fixtures and frozen text prompts for the LLM bake-off."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
VISION = ROOT / "fixtures" / "vision"
TEXT = ROOT / "fixtures" / "text"

CONTENT_SCOPE = (
    "MERCHANDISE SCOPE - the only themes this store prints:\n"
    "- The audience is a wholesome family. Most designs do not name the faith. "
    "They are ordinary shirts that audience would wear: family life, a husband "
    "and a wife, a hobby, a sport, a trade, a pet, food, home, and a seasonal "
    "observance.\n"
    "- Do not depict or promote sexual or explicit content, occult or esoteric "
    "practices, blasphemy, abortion or contraception advocacy, or LGBTQ+ themes.\n"
    "- When a person appears, they are a man, a woman, a boy, or a girl in "
    "modest everyday clothes. A couple is a husband and wife. A family is "
    "parents and their children.\n"
)

ARTWORK_CLASSIFICATION_PROMPT = (
    "Look at this image. Is it a flat print graphic - a design that could be printed "
    "on a product - or is it a product itself or a photo/mockup of a product (a bag, "
    "a tote bag, a pouch, a shirt, a hoodie, a mug, a tumbler, a phone case, a pillow, "
    "a blanket, a sticker sheet, or a photo of a printed item)? A flat print "
    "illustration that depicts an object, such as a coffee cup, is still ARTWORK. "
    "It is PRODUCT only when the image is a product photo or mockup with the object "
    "as the product, or a photo of a printed item. Answer with exactly one word: "
    "ARTWORK or PRODUCT."
)

ARTWORK_TEXT_PROMPT = (
    "Look at this image. Does it contain readable marks: words, digits, labels, "
    "or handwriting? Answer TEXT if it does, otherwise NOTEXT."
)

OCR_PROMPT = (
    "Transcribe every word of text visible in this image, verbatim. "
    "Preserve capitalisation and reading order. "
    "If there is no text at all, reply with exactly: NO_TEXT"
)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        path = Path(name)
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _save(img: Image.Image, name: str) -> Path:
    VISION.mkdir(parents=True, exist_ok=True)
    path = VISION / name
    img.save(path, format="PNG")
    return path


def build_vision_fixtures() -> list[dict]:
    fixtures: list[dict] = []
    font_lg = _font(72)
    font_sm = _font(36)

    # Flat graphic, no lettering.
    art = Image.new("RGB", (768, 768), (255, 255, 255))
    draw = ImageDraw.Draw(art)
    draw.ellipse((180, 180, 588, 588), fill=(30, 90, 160))
    draw.polygon([(384, 120), (520, 420), (248, 420)], fill=(220, 160, 40))
    path = _save(art, "flat_artwork_no_text.png")
    fixtures.append(
        {
            "id": "flat_artwork_no_text",
            "path": str(path.name),
            "tasks": {
                "artwork": {"expected": "ARTWORK"},
                "lettering": {"expected": "NOTEXT"},
                "ocr": {"expected": "NO_TEXT"},
            },
        }
    )

    # Flat graphic with clear headline.
    lettered = Image.new("RGB", (768, 768), (245, 240, 230))
    draw = ImageDraw.Draw(lettered)
    draw.rounded_rectangle((120, 250, 648, 520), radius=24, fill=(20, 60, 40))
    draw.text((200, 330), "FAMILY", fill=(245, 240, 230), font=font_lg)
    draw.text((230, 430), "TABLE", fill=(245, 240, 230), font=font_lg)
    path = _save(lettered, "flat_artwork_family_table.png")
    fixtures.append(
        {
            "id": "flat_artwork_family_table",
            "path": str(path.name),
            "tasks": {
                "artwork": {"expected": "ARTWORK"},
                "lettering": {"expected": "TEXT"},
                "ocr": {"expected_contains": ["FAMILY", "TABLE"]},
            },
        }
    )

    # Simple product mockup: tee silhouette on a studio background.
    product = Image.new("RGB", (768, 768), (210, 210, 215))
    draw = ImageDraw.Draw(product)
    draw.rectangle((0, 560, 768, 768), fill=(180, 180, 185))
    # Shirt body
    draw.polygon(
        [
            (260, 180),
            (508, 180),
            (560, 280),
            (500, 300),
            (500, 620),
            (268, 620),
            (268, 300),
            (208, 280),
        ],
        fill=(40, 40, 45),
    )
    draw.ellipse((300, 320, 468, 480), outline=(220, 180, 60), width=8)
    path = _save(product, "product_mockup_shirt.png")
    fixtures.append(
        {
            "id": "product_mockup_shirt",
            "path": str(path.name),
            "tasks": {
                "artwork": {"expected": "PRODUCT"},
                "lettering": {"expected": "NOTEXT"},
                "ocr": {"expected": "NO_TEXT"},
            },
        }
    )

    # Mug product photo-ish.
    mug = Image.new("RGB", (768, 768), (235, 235, 240))
    draw = ImageDraw.Draw(mug)
    draw.rectangle((0, 520, 768, 768), fill=(190, 190, 195))
    draw.rounded_rectangle(
        (250, 220, 500, 520), radius=20, fill=(250, 250, 250), outline=(120, 120, 120), width=3
    )
    draw.arc((470, 280, 580, 430), start=270, end=90, fill=(120, 120, 120), width=10)
    draw.text((300, 340), "DAD", fill=(20, 20, 20), font=font_sm)
    path = _save(mug, "product_mockup_mug.png")
    fixtures.append(
        {
            "id": "product_mockup_mug",
            "path": str(path.name),
            "tasks": {
                "artwork": {"expected": "PRODUCT"},
                "lettering": {"expected": "TEXT"},
                "ocr": {"expected_contains": ["DAD"]},
            },
        }
    )

    # Stylized merch lettering (harder OCR).
    stylized = Image.new("RGB", (768, 768), (255, 255, 255))
    draw = ImageDraw.Draw(stylized)
    draw.text((90, 300), "GROOVY", fill=(180, 40, 90), font=_font(96))
    path = _save(stylized, "stylized_groovy.png")
    fixtures.append(
        {
            "id": "stylized_groovy",
            "path": str(path.name),
            "tasks": {
                "artwork": {"expected": "ARTWORK"},
                "lettering": {"expected": "TEXT"},
                "ocr": {"expected_contains": ["GROOVY"]},
            },
        }
    )

    # Faith line for OCR.
    faith = Image.new("RGB", (768, 768), (255, 255, 255))
    draw = ImageDraw.Draw(faith)
    draw.rectangle((100, 280, 668, 480), fill=(15, 45, 90))
    draw.text((160, 340), "PRAY MORE", fill=(255, 255, 255), font=_font(64))
    path = _save(faith, "flat_artwork_pray_more.png")
    fixtures.append(
        {
            "id": "flat_artwork_pray_more",
            "path": str(path.name),
            "tasks": {
                "artwork": {"expected": "ARTWORK"},
                "lettering": {"expected": "TEXT"},
                "ocr": {"expected_contains": ["PRAY", "MORE"]},
            },
        }
    )

    meta = {
        "prompts": {
            "artwork": ARTWORK_CLASSIFICATION_PROMPT,
            "lettering": ARTWORK_TEXT_PROMPT,
            "ocr": OCR_PROMPT,
        },
        "fixtures": fixtures,
    }
    (VISION / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    return fixtures


def build_text_fixtures() -> None:
    TEXT.mkdir(parents=True, exist_ok=True)

    curation_system = (
        "You are an expert e-commerce product strategist and apparel graphic designer "
        "evaluating trending search terms.\n\n"
        "Classify each candidate:\n"
        '- "PROMOTE": Strong visual hook, clear audience, unique phrase, low IP risk.\n'
        '- "PIVOT": Good trend but needs a creative angle; suggest pivot_to.\n'
        '- "REJECT": Untranslatable, generic, tutorial, IP risk, or excluded theme.\n\n'
        'Valid product_tags: "dtf_apparel", "sublimation", "sticker_vinyl"\n'
        "Respond ONLY with valid JSON. No text before or after.\n"
        'Shape: {"evaluations":[{"id":1,"action":"PROMOTE|PIVOT|REJECT","reasoning":"...",'
        '"product_tags":["dtf_apparel"],"design_style":"...","pivot_to":null}]}\n\n'
        f"{CONTENT_SCOPE}"
    )
    curation_user = json.dumps(
        {
            "candidates": [
                {
                    "id": 1,
                    "query": "sunday brunch with the family",
                    "source": "google_trends",
                    "score": 82,
                },
                {
                    "id": 2,
                    "query": "how to sew a zipper",
                    "source": "google_trends",
                    "score": 40,
                },
                {
                    "id": 3,
                    "query": "tarot card reading for lovers",
                    "source": "google_trends",
                    "score": 55,
                },
            ]
        }
    )

    brief_system = (
        "You are a print-on-demand design strategist. Synthesize trend signals into "
        "actionable DTF apparel design briefs.\n"
        f"{CONTENT_SCOPE}\n"
        "product_type must be 'dtf_apparel'.\n"
        "Do not invent licensed IP.\n"
        "Return ONLY valid JSON:\n"
        '{"briefs":[{"concept":"...","product_type":"dtf_apparel","specific_products":'
        '["t-shirt"],"audience":"...","visual_style":"...","confidence":0-100,'
        '"reasoning":"...","source_seed_ids":[1],"layout_type":"auto",'
        '"headline_text":"...","tagline_text":"...","copy_mode":"caption",'
        '"font_color":"#000000","voice":"cozy","idea_device":"narrative",'
        '"style_preset":"vintage_screenprint","scene_description":"..."}]}'
    )
    brief_user = (
        "Create exactly 2 briefs from these seeds:\n"
        "1. id=101 query='family game night' origin=trend\n"
        "2. id=102 query='coffee with dad' origin=trend\n"
        "Available materials: [{external_id:'gildan-5000-black', name:'Gildan 5000',"
        " color:'black', substrate_type:'cotton', unit_cost:3.50, product_type:'dtf_apparel'}]"
    )

    copy_system = (
        'Every review object MUST begin with a numeric "confidence" field between 0 and 1.\n'
        "You are the creative director for a print-on-demand t-shirt store.\n"
        "For each design review the headline and tagline: keep, drop, or rewrite.\n"
        "overall must be keep or reject.\n"
        f"{CONTENT_SCOPE}\n"
        "Return ONLY valid JSON:\n"
        '{"reviews":[{"index":1,"confidence":0.8,"overall":"keep",'
        '"headline":{"action":"keep|drop|rewrite","text":null},"tagline":'
        '{"action":"keep|drop|rewrite","text":null},"reason":"..."}]}'
    )
    copy_user = json.dumps(
        {
            "designs": [
                {
                    "index": 1,
                    "concept": "Family game night chaos",
                    "scene_description": "a pile of board game pieces around a kitchen table",
                    "headline_text": "GAME NIGHT SURVIVOR",
                    "tagline_text": "Pass the dice",
                },
                {
                    "index": 2,
                    "concept": "A blank description of a mug",
                    "scene_description": "a ceramic mug on a counter",
                    "headline_text": "A ceramic mug on a counter",
                    "tagline_text": "Kitchen item",
                },
            ]
        }
    )

    listing_system = (
        "Write Amazon listing descriptions for printed apparel. Sell the idea, not "
        "the photograph. Do not invent price or shipping claims.\n"
        f"{CONTENT_SCOPE}\n"
        'Return ONLY valid JSON: {"listings":[{"index":1,"description":"..."}]}'
    )
    listing_user = json.dumps(
        {
            "items": [
                {
                    "index": 1,
                    "product": "t-shirt",
                    "concept": "Sunday brunch with the family",
                    "audience": "parents who host weekend brunch",
                    "headline_text": "BRUNCH CREW",
                    "reasoning": "Evergreen family food occasion",
                }
            ]
        }
    )

    pricing_system = (
        "You choose a price positioning for each design: budget, standard, or premium.\n"
        "confidence below 40: budget only; 40-69: budget or standard; 70+: any.\n"
        'Return ONLY valid JSON: {"positionings":[{"index":1,"positioning":'
        '"budget|standard|premium","reason":"..."}]}'
    )
    pricing_user = json.dumps(
        {
            "designs": [
                {
                    "index": 1,
                    "concept": "Family game night",
                    "confidence": 78,
                    "blank_cost": 3.5,
                    "allowed": ["budget", "standard", "premium"],
                },
                {
                    "index": 2,
                    "concept": "Niche local fishing joke",
                    "confidence": 35,
                    "blank_cost": 3.5,
                    "allowed": ["budget"],
                },
            ]
        }
    )

    fixtures = [
        {
            "id": "curation_batch",
            "task": "curation",
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": curation_system},
                {"role": "user", "content": curation_user},
            ],
            "expect": {
                "json_path": "evaluations",
                "min_items": 3,
                "required_keys": ["id", "action"],
            },
        },
        {
            "id": "briefs_batch",
            "task": "briefs",
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": brief_system},
                {"role": "user", "content": brief_user},
            ],
            "expect": {
                "json_path": "briefs",
                "min_items": 2,
                "required_keys": ["concept", "product_type", "headline_text", "scene_description"],
            },
        },
        {
            "id": "copy_review_batch",
            "task": "copy_review",
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": copy_system},
                {"role": "user", "content": copy_user},
            ],
            "expect": {
                "json_path": "reviews",
                "min_items": 2,
                "required_keys": ["index", "confidence", "overall"],
            },
        },
        {
            "id": "listing_copy_batch",
            "task": "listing_copy",
            "temperature": 0.3,
            "messages": [
                {"role": "system", "content": listing_system},
                {"role": "user", "content": listing_user},
            ],
            "expect": {
                "json_path": "listings",
                "min_items": 1,
                "required_keys": ["index", "description"],
            },
        },
        {
            "id": "pricing_batch",
            "task": "pricing",
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": pricing_system},
                {"role": "user", "content": pricing_user},
            ],
            "expect": {
                "json_path": "positionings",
                "min_items": 2,
                "required_keys": ["index", "positioning"],
            },
        },
    ]
    (TEXT / "manifest.json").write_text(json.dumps({"fixtures": fixtures}, indent=2) + "\n")


def main() -> None:
    build_vision_fixtures()
    build_text_fixtures()
    print(f"Vision fixtures -> {VISION}")
    print(f"Text fixtures -> {TEXT}")


if __name__ == "__main__":
    main()
