"""The idea device of a design.

A brief can be varied in its silhouette (the design templates) and still be
the same picture: one object, standing still, on a plain field. The brief
prompt asked for "ONE idea, not a list of objects", and the model wrote
"a bold minimalist illustration of a running figure with a finisher medal".
There is no idea in that, only a subject (issue #240).

An idea device is *how* the scene is built, not what it is about. The closed
vocabulary below carries an instruction, so the model does not fall back on
the first noun it thought of. The devices carry no example scenes: the model
copied those word for word, whatever the seed was about (issue #423). Each brief of a batch is
given a device slot, so the batch covers the vocabulary instead of the model
picking the same safe device eight times.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Final

__all__ = [
    "DEVICE_IDS",
    "IDEA_DEVICES",
    "IdeaDevice",
    "device_for",
    "idea_device_rules",
    "plan_device_slots",
]


@dataclass(frozen=True)
class IdeaDevice:
    """One way a scene can carry an idea."""

    id: str
    label: str
    instruction: str


IDEA_DEVICES: Final[dict[str, IdeaDevice]] = {
    "juxtaposition": IdeaDevice(
        id="juxtaposition",
        label="Juxtaposition",
        instruction="the subject paired with one surprising companion, the two doing something together",
    ),
    "transformation": IdeaDevice(
        id="transformation",
        label="Transformation",
        instruction="the subject caught halfway through turning into something else",
    ),
    "scale": IdeaDevice(
        id="scale",
        label="Scale",
        instruction="the subject made far too big or far too small for what it is doing",
    ),
    "narrative": IdeaDevice(
        id="narrative",
        label="Narrative",
        instruction="a funny or telling moment caught mid-action, with a before and an after implied",
    ),
    "collection": IdeaDevice(
        id="collection",
        label="Collection",
        instruction="a lively set of three to five different subjects, each with its own character",
    ),
    "pattern": IdeaDevice(
        id="pattern",
        label="Pattern",
        instruction="one or two motifs repeated at playful angles as a decorative system",
    ),
}

DEVICE_IDS: Final[tuple[str, ...]] = tuple(IDEA_DEVICES)


def device_for(name: str | None) -> IdeaDevice | None:
    """The device a brief named, or None when it named none we use."""
    if not name:
        return None
    return IDEA_DEVICES.get(name.strip().lower())


def idea_device_rules() -> str:
    """The idea-device rules, for the prompts that write the scene of a design."""
    lines = [
        "IDEA DEVICE - how the scene is built, not what it is about:",
        (
            "- The scene is a moment, a transformation or a world, not a still life of "
            "one object on a plain field."
        ),
    ]
    for device in IDEA_DEVICES.values():
        lines.append(f"- {device.id}: {device.instruction}.")
    lines.append(
        "- Each brief uses the idea_device of its brief slot in the input. A null "
        "idea_device means that slot has no picture. If the device is 'pattern', "
        "the motif fills the design. Otherwise the scene shows the idea happening, "
        "not the object sitting still. Keep the device name out of the concept and "
        "the scene."
    )
    return "\n".join(lines) + "\n"


def plan_device_slots(count: int, batch_id: str = "") -> list[str]:
    """``count`` device ids for a batch, seeded by the batch.

    A pass over the vocabulary comes first, so a batch of eight covers six
    devices and repeats two of them; a device is never handed out a third
    time until every device has had two slots.
    """
    rng = random.Random(f"{batch_id}|devices|{count}")
    picks: list[str] = []
    while len(picks) < count:
        pass_ = list(DEVICE_IDS)
        rng.shuffle(pass_)
        picks.extend(pass_)
    return picks[:count]
