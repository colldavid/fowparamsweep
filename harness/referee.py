"""Referee: spawns two bots as subprocesses, holds the true board, sends each
its observation every ply, enforces the clock, adjudicates by rules.terminal,
and writes games/<id>.jsonl with both bots' log lines merged and the true FEN
per ply. Supports a random opening of n_random_plies (default 4) so games
differ. After the game, agent-type bots' plies are enriched with
truth_in_belief / truth_in_sample by deterministically replaying the belief.
"""
from __future__ import annotations

import json
import os
import queue
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chess

from fow import rules
from fow import protocol
from fow.belief import fen_key

ROOT = Path(__file__).resolve().parents[1]
GRACE_S = 10.0          # watchdog beyond the clock; the clock itself decides forfeits
MAX_RETRIES = 5


class BotProc:
    def __init__(self, cfg_path: str, game_seed: int):
        env = dict(os.environ, FOW_GAME_SEED=str(game_seed))
        self.proc = subprocess.Popen(
            [sys.executable, str(ROOT / "bot.py"), "--config", cfg_path],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, cwd=str(ROOT), env=env)
        self.out_q: queue.Queue[str | None] = queue.Queue()
        self.logs: list[dict] = []
        self._junk: list[str] = []
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _read_stdout(self):
        for line in self.proc.stdout:
            self.out_q.put(line.rstrip("\n"))
        self.out_q.put(None)

    def _read_stderr(self):
        for line in self.proc.stderr:
            line = line.strip()
            if not line:
                continue
            try:
                self.logs.append(json.loads(line))
            except json.JSONDecodeError:
                self._junk.append(line)

    def send(self, line: str) -> None:
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except OSError:
            pass

    def recv(self, timeout: float) -> str | None:
        try:
            return self.out_q.get(timeout=timeout)
        except queue.Empty:
            return None

    def pop_log(self, ply: int) -> dict | None:
        # bots emit one JSON per decision with its ply; small wait for the pipe
        deadline = time.monotonic() + 0.5
        while time.monotonic() < deadline:
            for entry in reversed(self.logs):
                if entry.get("ply") == ply:
                    return entry
            time.sleep(0.005)
        return self.logs[-1] if self.logs else None

    def kill(self):
        try:
            self.proc.kill()
        except OSError:
            pass


def parse_tc(tc: str) -> tuple[float, float]:
    base, _, inc = tc.partition("+")
    return float(base), float(inc or 0)


def play_game(game_id: str, white_cfg: str, black_cfg: str, out_dir: str,
              seed: int, tc: str = "60+1", n_random_plies: int = 4,
              enrich: bool = True) -> dict:
    out_path = Path(out_dir) / "games" / f"{game_id}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    base_s, inc_s = parse_tc(tc)
    bots = {chess.WHITE: BotProc(white_cfg, seed), chess.BLACK: BotProc(black_cfg, seed)}
    bots[chess.WHITE].send("color white")
    bots[chess.BLACK].send("color black")

    board = chess.Board()
    remaining = {chess.WHITE: base_s, chess.BLACK: base_s}
    rng = random.Random(seed ^ 0x9E3779B9)
    records: list[dict] = []
    result, reason = None, "terminal"
    ply = 0

    while True:
        t = rules.terminal(board)
        if t is not None:
            result = t
            break
        mover = board.turn
        other = not mover
        obs_w = rules.observation(board, chess.WHITE)
        obs_b = rules.observation(board, chess.BLACK)
        bots[chess.WHITE].send("obs " + obs_w)
        bots[chess.BLACK].send("obs " + obs_b)
        rec = {"ply": ply, "mover": protocol.fmt_color(mover),
               "true_fen": board.fen(), "obs_white": obs_w, "obs_black": obs_b}
        legal = {m.uci(): m for m in rules.pseudo_legal_moves(board)}

        if ply < n_random_plies:
            mv = legal[sorted(legal)[rng.randrange(len(legal))]]
            bots[mover].send(f"forced {mv.uci()}")
            rec.update(move=mv.uci(), forced=True, time_s=0.0)
        else:
            bots[mover].send(f"clock {int(remaining[mover] * 1000)} {int(inc_s * 1000)}")
            t0 = time.monotonic()
            rejected: list[str] = []
            mv = None
            while True:
                line = bots[mover].recv(timeout=remaining[mover] + GRACE_S)
                if line is None:
                    result, reason = protocol.fmt_color(other), "timeout"
                    break
                m = protocol.parse_move_line(line)
                if m is None:
                    result, reason = protocol.fmt_color(other), "protocol"
                    break
                if m.uci() in legal:
                    mv = legal[m.uci()]
                    break
                rejected.append(m.uci())
                if len(rejected) > MAX_RETRIES:
                    result, reason = protocol.fmt_color(other), "illegal"
                    break
                bots[mover].send("illegal")
            elapsed = time.monotonic() - t0
            remaining[mover] -= elapsed
            if mv is not None and remaining[mover] < 0:
                result, reason = protocol.fmt_color(other), "timeout"
                mv = None
            if mv is None:
                records.append(rec)
                break
            remaining[mover] += inc_s
            rec.update(move=mv.uci(), time_s=round(elapsed, 4),
                       remaining_s=round(remaining[mover], 2))
            if rejected:
                rec["rejected"] = rejected
            log = bots[mover].pop_log(ply)
            if log is not None:
                rec["bot"] = log

        board.push(mv)
        records.append(rec)
        ply += 1

    for b in bots.values():
        b.send(f"end {result}")
    time.sleep(0.05)
    junk = {protocol.fmt_color(c): bots[c]._junk for c in bots if bots[c]._junk}
    for b in bots.values():
        b.kill()

    summary = {"type": "result", "game_id": game_id, "result": result, "reason": reason,
               "plies": ply, "seed": seed, "tc": tc, "n_random_plies": n_random_plies,
               "white_cfg": white_cfg, "black_cfg": black_cfg}
    if junk:
        summary["junk"] = junk

    if enrich:
        try:
            _enrich(records, white_cfg, black_cfg, seed)
        except Exception as e:      # enrichment must never lose a finished game
            summary["enrich_error"] = repr(e)

    tmp = out_path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
        f.write(json.dumps(summary) + "\n")
    os.replace(tmp, out_path)
    return summary


def _enrich(records: list[dict], white_cfg: str, black_cfg: str, seed: int) -> None:
    """Replay each agent bot's belief deterministically; the referee adds
    true_fen (already logged), truth_in_belief and truth_in_sample."""
    from fow.agent import BeliefDriver
    for color, cfg_path in ((chess.WHITE, white_cfg), (chess.BLACK, black_cfg)):
        with open(cfg_path) as f:
            cfg = json.load(f)
        if cfg.get("type", "agent") != "agent":
            continue
        name = protocol.fmt_color(color)
        driver = BeliefDriver(color, cfg, seed)
        for rec in records:
            obs = rec["obs_white"] if color == chess.WHITE else rec["obs_black"]
            driver.on_obs(rec["ply"], obs)
            if rec["mover"] == name:
                rec[f"truth_in_belief"] = driver.belief.contains(rec["true_fen"])
                rec[f"belief_size_replay"] = driver.belief.size
                if "move" not in rec:
                    continue
                if not rec.get("forced"):
                    sampled = driver.sample_keys()
                    rec[f"truth_in_sample"] = fen_key(rec["true_fen"]) in sampled
                    for u in rec.get("rejected", []):
                        driver.on_reject(chess.Move.from_uci(u))
                driver.on_own_move(chess.Move.from_uci(rec["move"]))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--white", required=True)
    ap.add_argument("--black", required=True)
    ap.add_argument("--games", type=int, default=1)
    ap.add_argument("--tc", default="60+1")
    ap.add_argument("--out", default="results/adhoc")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-random-plies", type=int, default=4)
    ap.add_argument("--no-enrich", action="store_true")
    args = ap.parse_args()
    for g in range(args.games):
        s = play_game(f"adhoc_{args.seed + g:04d}", args.white, args.black,
                      args.out, args.seed + g, tc=args.tc,
                      n_random_plies=args.n_random_plies, enrich=not args.no_enrich)
        print(json.dumps(s))


if __name__ == "__main__":
    main()
