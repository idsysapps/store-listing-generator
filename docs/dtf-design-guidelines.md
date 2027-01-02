# DTF design guidelines: the garment is the background

A DTF print is ink on the shirt. Every transparent pixel in the print file is
unprinted, so the garment colour shows through. That makes transparency a
design material, not just a cut-out.

Large solid fields of ink make a shirt feel stiff and plastic. Keep the printed
area to the idea: the subject, the words, and any carrier the design actually
needs.

## Rules

- **Do not print a backdrop.** No background rectangle, no full-bleed scene,
  no solid plate behind the type. The scene is the subject, not a scene with a
  background.
- **Design the negative space.** Let the shirt colour show around and through
  the design. A shape can be defined by what is *not* printed.
- **Keep the ink to the subject, the words and intentional carriers.** A sign,
  label, banner or screen is a carrier: the words belong on it. A
  plate behind a slogan is not.
- **Prefer type directly on the garment.** Use a solid band or bar only when
  the text plan names a carrier.
- **No default die-cut sticker border.** A white outline around the artwork is
  printed ink. Use it only when the design needs a contrast outline, and keep
  it thin.
- **Design for dark and light shirts.** Do not rely on a printed white
  background for legibility. Use contrast, a thin outline or a halo sparingly.
- **Stay inside the placement.** No edge-to-edge art unless the product is
  full-bleed (for example sublimation, where the background is printed).

## What this looks like in the pipeline

- For `dtf_apparel`, the artwork is generated on a magenta key background and
  keyed out. The magenta is **not** printed; the alpha channel is the print
  area.
- The keyed matte gets a sub-pixel alpha feather before the despill and the
  colour bleed, so a subject's edge does not print as a staircase and the
  colour under the soft edge is cleaned up afterwards. Letter counters are
  punched out after the feather, so a hole stays a hole.
- The compositor reads the keyed alpha and moves a caption to a clear band
  above or below the art when the subject reaches into the template's clear
  zone. A clear template zone is kept as it is; if the ink leaves no clear
  band, the template zone is the fallback.
- `build_flux_prompt` asks for the pictured subject as a standalone
  illustration on magenta. "The garment is the background" means transparent
  pixels, so the real shirt colour shows through. A drawn garment would print
  as a shirt-shaped patch of ink.
- Qwen draws words it reads inside a condition or a prohibition, so the
  prompt for a DTF scene without a silhouette only says what to draw. It
  names no apparel or products, and the retry after a mockup does the same.
  The guidance on how to draw people is included only when the scene or the
  regeneration feedback shows people. Requests for a background, a sky behind
  the subject, or a garment style are removed from the scene
  (`scene_cleanup.py`).
- Every DTF render is rejected when the magenta key covers too little of the
  frame. That catches a product photo before background removal. A silhouette
  brief then keys the magenta locally; other DTF briefs still use BiRefNet.
- The brief prompt carries `DTF_RULES`: the garment is the background, keep the
  ink to the subject/words/carriers, and use negative space.
- The text compositor only draws a solid bar when the text plan needs a
  carrier. A typographic plan puts the words straight on the shirt.
- The hero/model-text prompts use a screen-printed apparel graphic for DTF, not
  a die-cut sticker, so no default white border is drawn.
- Every DTF render logs its opaque coverage (`alpha > 0` as a share of the
  canvas). Coverage above 65% logs a warning: the design may print as a large
  solid area. On the caption path this is a warning, not a rejection; a large
  subject can be intentional.
- With `IMAGE_CANDIDATE_COUNT=2`, the renderer compares two candidates and
  keeps the one with less type on the subject, less key residue, less light
  fill and a cleaner edge. The QA gate measures text contrast against the
  recommended garment, not against the magenta key.
- The type_hero path uses the same print measurements on each keyed candidate:
  coverage, magenta residue, light fill, and a sticker border. It uploads a
  candidate that passes. When every candidate fails, the brief is marked
  needs_attention and nothing is uploaded.
- A scene that fills the print area (a seamless pattern, an all-over repeat,
  a full-bleed sheet) is not a type_hero. It renders as a caption, and the
  prompt asks for isolated motifs rather than a sheet of ink.
- `TEXT_EMBED_PROFILE` turns on DTF-safe text embedding for planned carriers:
  `off` is the default, `v11`/`v12` are the standard wear levels, and `v13`
  is the heavy distressed level. The font still owns spelling. Glyph pixels
  stay at 100% opacity; texture is applied to the shading layer, and distress
  is a binary knockout, never a semi-transparent letter.

## Garment material and colour

The brief recommends materials from the published catalogue. Those rows come
from the cost-book material stream and are validated against what cost-book
actually offers; never invent a garment colour.

- The **first recommended material is the garment**. Its `color` is the shirt
  colour, and the mockup/listing uses that colour.
- **Black or dark garment** (Jet Black, Dark Heather): the black areas of the
  design are the shirt, not ink. Draw bright, light colours, drop
  near-black pixels from the print file, and use a bright ink for the text.
- **Light or white garment**: the design is printed in ink. Keep the black
  areas and use a deeper coloured ink for the text.
- **Colour**: sellable designs are drawn in full colour. Each brief gets one
  of several bright three-ink palettes (`design_palette.py`), matched to its
  garment so every line keeps a contrast of at least 3:1. Black or white text
  is replaced by the lead ink, and only long small print uses a neutral.
- A design built for a dark garment is not offered on a light one unless the
  black is printed; the recommended material decides.

## Checks

- Review the design on a dark and a light shirt mockup, not only on white.
- Look for a printed rectangle, a solid band behind the text, or a sticker
  border that was not intentional.
- Check the opaque coverage in the render log. A design that covers most of
  its placement should have a reason.

## Mood and variety

- Everyday designs are cheerful and welcoming. Devotional designs stay
  reverent, in rich colour (`colour_phrase` in `design_palette.py`).
- Each brief slot gets its own seed, and repeated or worn-out subjects are
  rejected (`subject_freshness.py`). The words of a lockup are written as one
  phrase and keep any live trend the brief merged in (`lockup_copy.py`).
- A headstone carries text only when the design is about a graveyard.
- A batch is shared out over the active colours of the same garment at the
  same cost, and a brief that named no garment is given one that fits its
  product (`spread_garment_colours`).
