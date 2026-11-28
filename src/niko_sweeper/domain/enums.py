"""Enumerations shared by the domain models."""

from enum import StrEnum


class CellState(StrEnum):
    """Visibility state of a single board cell.

    Only :attr:`REVEALED` cells were opened by the player. ``POST_LOSS`` cells are
    non-mine cells exposed only after a loss and never count as player-opened.
    """

    HIDDEN = "hidden"
    REVEALED = "revealed"
    POST_LOSS = "post_loss"
    BOMB = "bomb"


class RewardType(StrEnum):
    """Reward carried by a non-mine cell."""

    MONEY_BAG = "money_bag"
    DIAMOND = "diamond"


class GameOutcome(StrEnum):
    """Observed result of a round."""

    WIN = "win"
    LOSS = "loss"
    UNKNOWN = "unknown"


class PayoutKind(StrEnum):
    """Whether an observed payout already includes the bet."""

    GROSS = "gross"
    NET = "net"
    UNKNOWN = "unknown"
