"""The chains of Appendix F.4. Each builder returns a Chain at breaking size d (d = 0: the label is exactly conserved)."""
import math
from .criterion import Chain


def interlock(d, s=1.0, u=1.0, b=0.5, r=5.0, o=1.0, c=1.0, kt=0.5):
    """Walker x on 0..3 (label x >= 2), door y (1 = open), tilt t. The walker crosses 1<->2 only through the open door;
    it steps onto a door-side site (1 or 2) only while the door is shut, and the door opens only while no walker stands
    at it. At d > 0 both interlocks leak: the door opens at a door-side walker at rate d*o, and the walker steps onto a
    door-side site through the open door at rate d*s. The tilt flips on its own and biases every walker move."""
    def rates(st):
        x, y, t = st; R = math.exp(b * (2 * t - 1)); L = 1 / R; out = []
        gate_in = (1.0 if y == 0 else d)
        if x == 0: out.append(((1, y, t), s * gate_in * R))
        if x == 1: out += [((0, y, t), u * L), ((2, y, t), r * (y == 1) * R)]
        if x == 2: out += [((3, y, t), u * R), ((1, y, t), r * (y == 1) * L)]
        if x == 3: out.append(((2, y, t), s * gate_in * L))
        if y == 0: out.append(((x, 1, t), o * (1.0 if x in (0, 3) else d)))
        else: out.append(((x, 0, t), c))
        out.append(((x, y, 1 - t), kt))
        return out
    return Chain([4, 2, 2], ['x', 'y', 't'], rates, lambda st: int(st[0] >= 2), core=0)


def follower(d, r=2.0):
    """Walker x on 0..3 (label x >= 2) slaved to a switch h: it crosses 1->2 only when h = 1 and 2->1 only when h = 0.
    The switch is conserved at d = 0 and flips at rate d."""
    def rates(st):
        x, h = st; out = []
        if x == 0: out.append(((1, h), 1.0))
        if x == 1: out += [((0, h), 1.0), ((2, h), r * (h == 1))]
        if x == 2: out += [((3, h), 1.0), ((1, h), r * (h == 0))]
        if x == 3: out.append(((2, h), 1.0))
        out.append(((x, 1 - h), d))
        return out
    return Chain([4, 2], ['x', 'h'], rates, lambda st: int(st[0] >= 2), core=0)


def guard(d, shield, r=1.0, alpha=5.0, alpha0=0.2, beta=1.0):
    """Walker x on 0..3 (label x >= 2) that never crosses at d = 0; a guard g switches on mostly while the walker
    stands at 1 or 2. At d > 0 the walker crosses at rate d*r, multiplied by `shield` while the guard is on
    (shield = 1: the guard does not touch the breaking; shield < 1: the guard resists it)."""
    def rates(st):
        x, g = st; out = []; k = d * r * (shield if g == 1 else 1.0)
        if x == 0: out.append(((1, g), 1.0))
        if x == 1: out += [((0, g), 1.0), ((2, g), k)]
        if x == 2: out += [((3, g), 1.0), ((1, g), k)]
        if x == 3: out.append(((2, g), 1.0))
        out.append(((x, 1 - g), (alpha * (x in (1, 2)) + alpha0) if g == 0 else beta))
        return out
    return Chain([4, 2], ['x', 'g'], rates, lambda st: int(st[0] >= 2), core=0)


def stuck_door(d, r=5.0, kt=0.5):
    """Walker x on 0..3 (label x >= 2) and a door y (1 = open) that the walker crosses only while open; a tilt t flips
    on its own and touches nothing. At d = 0 the door never opens. At d > 0 it opens at rate d, and only while the
    walker is away from it (x in {0, 3}): the environment reacts to the region only at order d. Closes at rate 1."""
    def rates(st):
        x, y, t = st; out = []
        if x == 0: out.append(((1, y, t), 1.0))
        if x == 1: out += [((0, y, t), 1.0), ((2, y, t), r * (y == 1))]
        if x == 2: out += [((3, y, t), 1.0), ((1, y, t), r * (y == 1))]
        if x == 3: out.append(((2, y, t), 1.0))
        out.append(((x, 1, t), d * (x in (0, 3))) if y == 0 else ((x, 0, t), 1.0))
        out.append(((x, y, 1 - t), kt))
        return out
    return Chain([4, 2, 2], ['x', 'y', 't'], rates, lambda st: int(st[0] >= 2), core=0)


def follower_asym(d, r=2.0):
    """The follower with an asymmetric switch: it flips up at rate d and down at rate 3d."""
    def rates(st):
        x, h = st; out = []
        if x == 0: out.append(((1, h), 1.0))
        if x == 1: out += [((0, h), 1.0), ((2, h), r * (h == 1))]
        if x == 2: out += [((3, h), 1.0), ((1, h), r * (h == 0))]
        if x == 3: out.append(((2, h), 1.0))
        out.append(((x, 1 - h), d if h == 0 else 3 * d))
        return out
    return Chain([4, 2], ['x', 'h'], rates, lambda st: int(st[0] >= 2), core=0)
