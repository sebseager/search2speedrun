"""World-independent classes for Super Mario Land background tile ids (the env's `grid` background layer).

CLASS[id] is EMPTY (0), SOLID (1), or HAZARD (2). The rule: an id >= 0x60 is SOLID, below is EMPTY, with
two exceptions, 0xF4 (coin) is EMPTY and 0xED (spikes) is HAZARD.

The rule comes from clearing traces of the development levels 1-1, 1-2, 2-1, 3-1, and 4-1 only. In them, no
id below 0x60 ever supported Mario on a ground frame. A coin (0xF4) is collected on contact, so it is EMPTY.
On 3-1, landing on 0xED killed small Mario and shrank big Mario; 0xED is visible on no other development level.

Limits. SOLID means "can be stood on": jump-through platforms (1-2: 0x68-0x6A; 2-1: 0x60, 0x61, 0x63) are
SOLID here though Mario passes up through them; the table cannot say which ids are one-way. The tile sets
differ by world, and the traces cover one or two levels per world, so ids never touched in these levels take
the rule's default unverified (for example 0x74-0x79, 0xE8). 0xED as spikes is two events on one level.
Sprites (enemies, lifts, moving platforms, power-ups) are not background tiles and are not classified here.
"""
import numpy as np

EMPTY, SOLID, HAZARD = 0, 1, 2
N_CLASSES = 3

CLASS = np.where(np.arange(256) >= 0x60, SOLID, EMPTY).astype(np.uint8)
CLASS[0xF4] = EMPTY  # coin
CLASS[0xED] = HAZARD  # spikes (3-1)
