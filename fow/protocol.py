"""Local text protocol (mimics the arena's shape).

referee -> bot:
    color white|black
    obs <64 chars>                 (every ply, each bot gets its own view)
    clock <remaining_ms> <inc_ms>  (when it is the bot's move)
    forced <uci>                   (random-opening plies: the referee moved for you)
    illegal                        (your last move was illegal on the true board; send another)
    end <result>
bot -> referee:
    move <uci>
Any other stdout line from the bot is a forfeit.
"""
from __future__ import annotations

import chess

RESULTS = ("white", "black", "draw")


def fmt_color(color: chess.Color) -> str:
    return "white" if color == chess.WHITE else "black"


def parse_color(s: str) -> chess.Color:
    if s == "white":
        return chess.WHITE
    if s == "black":
        return chess.BLACK
    raise ValueError(f"bad color {s!r}")


def fmt_move(move: chess.Move) -> str:
    return f"move {move.uci()}"


def parse_move_line(line: str) -> chess.Move | None:
    parts = line.split()
    if len(parts) != 2 or parts[0] != "move":
        return None
    try:
        return chess.Move.from_uci(parts[1])
    except ValueError:
        return None
