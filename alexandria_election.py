#!/usr/bin/env python3
# alexandria_election.py
#
# Tabulates Alexandria election results from raw forum-exported text.
# - MMP mode (A.P.018): STV direct mandates + Sainte-Laguë PR with
#   primary/substitute party votes; closed-list top-ups; 5-decimal rounding.
# - D'Hondt closed-list mode (A.P.028).
#
# Inputs:
#   --candidates-file: text block of candidate ballots like the one posted
#   --parties-file:    text block of party ballots like the one posted
#   --party-lists:     JSON mapping { "PARTY": ["Candidate1", ...], ... }
#   --seats:           total seats in parliament
#   --mode:            mmp | dhondt
#
# Notes:
# - For MMP: default direct seats = ceil(seats/2).
# - Party votes: defaults to primary + substitute (top 2 preferences).
#   Extras on a ballot are ignored unless you pass --max-party-prefs > 2.
# - Party eligibility threshold per A.P.018 §5b(2): floor(total_votes/seats).
# - If a primary vote is ineligible, transfers to substitute (and beyond
#   if allowed).
# - STV implements Gregory fractional transfer, 5-decimal rounding.
# - Independents: if present among direct winners, by default they reduce
#   the PR seat pool for parties (toggle with --indie-reduce false).

import argparse
import json
import math
import random
import re
from collections import defaultdict, Counter, deque
from dataclasses import dataclass
from decimal import Decimal, getcontext, ROUND_HALF_UP
from typing import Dict, List, Tuple, Set, Optional

# Decimal precision and rounding to 5 decimals as per the Act
getcontext().prec = 28
Q5 = Decimal("0.00001")


def q5(x: Decimal) -> Decimal:
    return x.quantize(Q5, rounding=ROUND_HALF_UP)


@dataclass
class STVWinner:
    candidate: str
    party: str
    final_count: Decimal
    win_round: int


def parse_candidate_ballots(raw: str) -> Tuple[List[List[str]], Dict[str, str]]:
    """
    Parse candidate ballot block from the posted text.

    Returns:
      ballots: list of ranked candidate name lists (strings), in order.
      cand_party: mapping candidate -> party code.
    """
    # Matches "Name(PARTY)" tokens (alphanum + underscore names).
    token_re = re.compile(r"([A-Za-z0-9_]+)\(([A-Z]+)\)")
    ballots: List[List[str]] = []
    cand_party: Dict[str, str] = {}

    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        if not line.startswith("Voter"):
            continue
        # Extract all Name(Party) tokens in order
        picks = token_re.findall(line)
        if not picks:
            continue
        ranked: List[str] = []
        for name, party in picks:
            ranked.append(name)
            # Record consistent party mapping
            if name in cand_party and cand_party[name] != party:
                raise ValueError(
                    f"Inconsistent party for {name}: "
                    f"{cand_party[name]} vs {party}"
                )
            cand_party[name] = party
        ballots.append(ranked)
    return ballots, cand_party


def parse_party_ballots(
    raw: str, max_party_prefs: int = 2
) -> List[List[str]]:
    """
    Parse party ballot block from the posted text.

    Returns:
      ballots: list of party preference lists (uppercased codes).
               Only the first 'max_party_prefs' parties are retained.
    """
    ballots: List[List[str]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        if not line.startswith("Voter"):
            continue
        # Right side contains comma-separated party codes; they're uppercase
        # Extract tokens like SKP, POLARIS, LPS, GREEN
        parts = [p.strip().upper() for p in line.split() if p.isupper()]
        # Fallback: if the above misses, try a more permissive pick
        if not parts:
            # Capture after the last timestamp; safer way:
            # Find all uppercase words of length >= 2
            parts = re.findall(r"\b[A-Z]{2,}\b", line)
        # Deduplicate keeping order
        seen = set()
        ordered = []
        for p in parts:
            if p not in seen:
                seen.add(p)
                ordered.append(p)
        if not ordered:
            continue
        ballots.append(ordered[:max_party_prefs])
    return ballots


def sainte_lague_allocation(
    party_votes: Dict[str, int],
    seats: int,
    tie_break_order: Optional[List[str]] = None,
) -> Dict[str, int]:
    """
    Allocate seats with Sainte-Laguë: quotients v/(2*s+1).
    Tie break: higher raw votes, then provided tie_break_order, then name.
    """
    # Prepare tie-break precedence
    if tie_break_order is None:
        tie_break_order = sorted(party_votes.keys())

    def tie_key(party: str) -> Tuple[int, int, str]:
        # Negative votes for descending priority
        return (-party_votes[party], tie_break_order.index(party), party)

    seats_alloc = {p: 0 for p in party_votes}
    for _ in range(seats):
        best_party = None
        best_q = -1.0
        # Track ties
        tied: List[str] = []
        for p, v in party_votes.items():
            s = seats_alloc[p]
            q = v / (2 * s + 1)
            if q > best_q + 1e-12:
                best_q = q
                best_party = p
                tied = [p]
            elif abs(q - best_q) <= 1e-12:
                tied.append(p)
        if len(tied) == 1:
            seats_alloc[best_party] += 1
        else:
            # Resolve tie via tie_key
            tied.sort(key=lambda x: tie_key(x))
            seats_alloc[tied[0]] += 1
    return seats_alloc


def dhondt_allocation(
    party_votes: Dict[str, int],
    seats: int,
    tie_break_order: Optional[List[str]] = None,
) -> Dict[str, int]:
    """
    Allocate seats with D'Hondt: quotients v/(s+1).
    Tie break: higher raw votes, then provided tie_break_order, then name.
    """
    if tie_break_order is None:
        tie_break_order = sorted(party_votes.keys())

    def tie_key(party: str) -> Tuple[int, int, str]:
        return (-party_votes[party], tie_break_order.index(party), party)

    seats_alloc = {p: 0 for p in party_votes}
    for _ in range(seats):
        best_party = None
        best_q = -1.0
        tied: List[str] = []
        for p, v in party_votes.items():
            s = seats_alloc[p]
            q = v / (s + 1)
            if q > best_q + 1e-12:
                best_q = q
                best_party = p
                tied = [p]
            elif abs(q - best_q) <= 1e-12:
                tied.append(p)
        if len(tied) == 1:
            seats_alloc[best_party] += 1
        else:
            tied.sort(key=lambda x: tie_key(x))
            seats_alloc[tied[0]] += 1
    return seats_alloc


def stv_gregory(
    ballots: List[List[str]],
    seats: int,
    cand_party: Dict[str, str],
    rnd_seed: int = 42,
    verbose: bool = True
) -> Tuple[List[STVWinner], Dict[str, Decimal]]:
    """
    Single Transferable Vote (Gregory fractional transfer).
    Now with verbose logging of each round if verbose=True.
    """
    random.seed(rnd_seed)
    candidates: Set[str] = set()
    for b in ballots:
        for c in b:
            candidates.add(c)
    continuing: Set[str] = set(candidates)
    winners: List[STVWinner] = []

    class B:
        __slots__ = ("prefs", "idx", "w")
        def __init__(self, prefs):
            self.prefs = prefs
            self.idx = 0
            self.w = Decimal(1)

    bstate: List[B] = [B(list(b)) for b in ballots]

    def first_continuing_index(b: B) -> int:
        for i, c in enumerate(b.prefs):
            if c in continuing:
                return i
        return -1

    counts: Dict[str, Decimal] = {c: Decimal(0) for c in candidates}
    for b in bstate:
        i = first_continuing_index(b)
        if i >= 0:
            b.idx = i
            counts[b.prefs[b.idx]] += b.w

    total_valid = Decimal(len(bstate))
    quota = q5(total_valid / Decimal(seats + 1))

    history: List[Dict[str, Decimal]] = []

    def round_counts():
        for c in counts:
            counts[c] = q5(counts[c])

    round_counts()
    history.append(dict(counts))

    round_num = 1

    def print_round():
        if not verbose:
            return
        print(f"\n===== ROUND {round_num} =====")
        print(f"Quota: {quota}")
        for c in sorted(continuing):
            print(f"{c} ({cand_party.get(c,'IND')}): {counts[c]} votes")
        print("============================")

    def elect_if_any_surplus():
        nonlocal round_num
        elected_any = False
        elect_now = [c for c in continuing if counts[c] >= quota and len(winners) < seats]
        for c in elect_now:
            if c not in continuing:
                continue
            V = counts[c]
            winners.append(STVWinner(
                candidate=c,
                party=cand_party.get(c, "INDEPENDENT"),
                final_count=q5(V),
                win_round=round_num
            ))
            if verbose:
                print(f"✅ {c} ({cand_party.get(c,'IND')}) ELECTED with {V} votes")
            TV = (V - quota) / V if V > 0 else Decimal(0)
            continuing.remove(c)
            counts[c] = q5(counts[c])
            for b in bstate:
                if b.idx < len(b.prefs) and b.prefs[b.idx] == c:
                    transfer_w = q5(b.w * TV)
                    b.w = q5(b.w - transfer_w)
                    j = b.idx + 1
                    while j < len(b.prefs) and b.prefs[j] not in continuing:
                        j += 1
                    if j < len(b.prefs):
                        b.idx = j
                        counts[b.prefs[b.idx]] += transfer_w
            round_counts()
            history.append(dict(counts))
            round_num += 1
            print_round()
            elected_any = True
        return elected_any

    def eliminate_lowest():
        nonlocal round_num
        min_val = None
        tied = []
        for c in continuing:
            v = counts[c]
            if (min_val is None) or (v < min_val - Decimal("0.0000001")):
                min_val = v
                tied = [c]
            elif abs(v - min_val) <= Decimal("0.0000001"):
                tied.append(c)
        if len(tied) > 1:
            # Try previous rounds
            for r in range(len(history) - 2, -1, -1):
                prev = history[r]
                pv = [(c, prev.get(c, Decimal(0))) for c in tied]
                pv.sort(key=lambda x: x[1])
                if pv[0][1] < pv[-1][1]:
                    tied = [pv[0][0]]
                    break
            if len(tied) > 1:
                print("\n⚠️  STV TIE ALERT! ⚠️")
                for c in tied:
                    print(f" - {c} ({cand_party.get(c,'IND')}) with {counts[c]} votes")
                chosen = random.choice(tied)
                print(f"🎲 RANDOM ELIMINATION: {chosen} eliminated!\n")
                tied = [chosen]
        elim = tied[0]
        if verbose:
            print(f"❌ Eliminating {elim} ({cand_party.get(elim,'IND')}) with {counts[elim]} votes")
        for b in bstate:
            if b.idx < len(b.prefs) and b.prefs[b.idx] == elim:
                j = b.idx + 1
                while j < len(b.prefs) and b.prefs[j] not in continuing:
                    j += 1
                if j < len(b.prefs):
                    b.idx = j
                    counts[b.prefs[b.idx]] += b.w
        continuing.remove(elim)
        round_counts()
        history.append(dict(counts))
        round_num += 1
        print_round()
        return elim

    print_round()
    while len(winners) < seats and continuing:
        if len(continuing) == (seats - len(winners)):
            for c in list(continuing):
                winners.append(STVWinner(
                    candidate=c,
                    party=cand_party.get(c, "INDEPENDENT"),
                    final_count=q5(counts[c]),
                    win_round=round_num
                ))
                if verbose:
                    print(f"✅ {c} ({cand_party.get(c,'IND')}) AUTO-ELECTED (remaining seats match candidates)")
                continuing.remove(c)
            break
        if elect_if_any_surplus():
            continue
        eliminate_lowest()

    final_counts = {c: q5(counts[c]) for c in counts}
    return winners, final_counts


def apply_party_threshold_and_transfers(
    ballots: List[List[str]],
    seats_for_parties: int,
    max_party_prefs: int = 2,
) -> Tuple[Dict[str, int], Dict[str, int]]:
    """
    Apply eligibility threshold and transfer primaries of ineligible parties
    to substitutes (and beyond if allowed by max_party_prefs).

    Returns:
      votes: final party vote tallies after transfers
      primaries: raw primary counts before transfers
    """
    primaries: Counter = Counter()
    for b in ballots:
        if b:
            primaries[b[0]] += 1

    total_votes = sum(primaries.values())
    threshold = math.floor(total_votes / seats_for_parties) if seats_for_parties else 0

    # Determine eligible parties
    eligible: Set[str] = {p for p, v in primaries.items() if v >= threshold}

    # Transfer per-ballot where primary is ineligible
    final_counts: Counter = Counter()
    for b in ballots:
        assigned = False
        for i in range(min(len(b), max_party_prefs)):
            p = b[i]
            if p in eligible:
                final_counts[p] += 1
                assigned = True
                break
        if not assigned and b:
            # If none of provided prefs are eligible, the ballot exhausts
            pass

    # If threshold is 0 (e.g., seats_for_parties > total_votes), all eligible
    if threshold == 0:
        # Simply count primaries
        final_counts = Counter()
        for b in ballots:
            if b:
                final_counts[b[0]] += 1

    return dict(final_counts), dict(primaries)


def compute_mmp(
    candidate_ballots: List[List[str]],
    cand_party: Dict[str, str],
    party_ballots: List[List[str]],
    party_lists: Dict[str, List[str]],
    total_seats: int,
    direct_seats: Optional[int] = None,
    indie_reduce: bool = True,
    max_party_prefs: int = 2,
    rnd_seed: int = 42,
) -> Dict:
    """
    MMP per A.P.018:
      - STV direct seats
      - Party seats by Sainte-Laguë, with primary/substitute votes
      - Closed lists fill top-ups
      - No overhang: if direct > entitlement, drop lowest direct winners
    """
    if direct_seats is None:
        direct_seats = math.ceil(total_seats / 2)

    stv_winners, final_counts = stv_gregory(
        candidate_ballots, direct_seats, cand_party, rnd_seed
    )

    # Count direct winners by party (incl. independents)
    direct_by_party: Counter = Counter()
    independent_winners = 0
    for w in stv_winners:
        if w.party == "INDEPENDENT":
            independent_winners += 1
        else:
            direct_by_party[w.party] += 1

    # Seats available to parties
    party_pool = total_seats - (independent_winners if indie_reduce else 0)

    votes_after, primaries = apply_party_threshold_and_transfers(
        party_ballots, party_pool, max_party_prefs=max_party_prefs
    )

    # Parties possibly not in votes_after (0)
    for p in list({cand_party[c] for c in cand_party}):
        votes_after.setdefault(p, 0)

    # Sainte-Laguë allocation across party_pool seats
    tie_order = sorted(votes_after.keys(), key=lambda p: (-votes_after[p], p))
    pr_seats = sainte_lague_allocation(
        votes_after, party_pool, tie_break_order=tie_order
    )

    # Determine party entitlements vs direct wins
    kept_direct: Dict[str, List[STVWinner]] = defaultdict(list)
    dropped_direct: Dict[str, List[STVWinner]] = defaultdict(list)
    for p in pr_seats:
        kept_direct[p] = []
        dropped_direct[p] = []

    # Rank direct winners within each party by final_count desc, then win_round
    by_party_winners: Dict[str, List[STVWinner]] = defaultdict(list)
    for w in stv_winners:
        by_party_winners[w.party].append(w)

    for p, lst in by_party_winners.items():
        if p == "INDEPENDENT":
            continue
        ent = pr_seats.get(p, 0)
        # Sort: higher final_count first, earlier win_round first
        lst_sorted = sorted(
            lst, key=lambda x: (-x.final_count, x.win_round, x.candidate)
        )
        # Keep at most entitlement
        for i, w in enumerate(lst_sorted):
            if i < ent:
                kept_direct[p].append(w)
            else:
                dropped_direct[p].append(w)

    # Top-up list seats: ent - len(kept_direct)
    list_members: Dict[str, List[str]] = defaultdict(list)
    final_mps: List[Tuple[str, str, str]] = []  # (party, candidate, source)

    # Add independents (if any)
    for w in by_party_winners.get("INDEPENDENT", []):
        final_mps.append(("INDEPENDENT", w.candidate, "Direct"))

    # Add kept direct winners
    for p in sorted(pr_seats.keys()):
        for w in kept_direct[p]:
            final_mps.append((p, w.candidate, "Direct"))

    # Fill list seats
    for p, ent in pr_seats.items():
        need = ent - len(kept_direct[p])
        if need <= 0:
            continue
        pl = party_lists.get(p, [])
        used = {w.candidate for w in kept_direct[p]}
        # Also exclude anyone elected direct (other parties) if mis-tagged
        used.update({c for pp, c, src in final_mps if pp == p})
        # Fill in order
        for c in pl:
            if need <= 0:
                break
            if c in used:
                continue
            list_members[p].append(c)
            final_mps.append((p, c, "List"))
            need -= 1

    # Compose summary
    summary = {
        "mode": "MMP (STV + Sainte-Laguë)",
        "total_seats": total_seats,
        "party_pool": party_pool,
        "direct_seats": direct_seats,
        "independent_direct_winners": independent_winners,
        "party_votes_primary": primaries,
        "party_votes_final": votes_after,
        "pr_seats": pr_seats,
        "direct_by_party": {p: len(v) for p, v in kept_direct.items()},
        "dropped_direct": {
            p: [w.candidate for w in ws] for p, ws in dropped_direct.items()
        },
        "final_mps": final_mps,
        "stv_winners": [
            {
                "candidate": w.candidate,
                "party": w.party,
                "final_count": str(w.final_count),
                "win_round": w.win_round,
            }
            for w in stv_winners
        ],
    }
    return summary


def compute_dhondt_closed_list(
    party_ballots: List[List[str]],
    party_lists: Dict[str, List[str]],
    total_seats: int,
    max_party_prefs: int = 2,
) -> Dict:
    """
    D'Hondt closed-list PR (Emergency Amendment A.P.028).
    """
    votes_after, primaries = apply_party_threshold_and_transfers(
        party_ballots, total_seats, max_party_prefs=max_party_prefs
    )
    tie_order = sorted(votes_after.keys(), key=lambda p: (-votes_after[p], p))
    seats = dhondt_allocation(votes_after, total_seats, tie_break_order=tie_order)

    final_mps: List[Tuple[str, str, str]] = []
    for p, n in seats.items():
        pl = party_lists.get(p, [])
        if n > len(pl):
            # Not enough candidates in list; fill as many as possible
            take = len(pl)
        else:
            take = n
        for i in range(take):
            final_mps.append((p, pl[i], "List"))

    summary = {
        "mode": "D'Hondt closed list",
        "total_seats": total_seats,
        "party_votes_primary": primaries,
        "party_votes_final": votes_after,
        "seats_by_party": seats,
        "final_mps": final_mps,
    }
    return summary


def main():
    ap = argparse.ArgumentParser(
        description="Alexandria election tabulator"
    )
    ap.add_argument(
        "--candidates-file",
        type=str,
        required=False,
        help="Path to raw candidate ballots text",
    )
    ap.add_argument(
        "--parties-file",
        type=str,
        required=True,
        help="Path to raw party ballots text",
    )
    ap.add_argument(
        "--party-lists",
        type=str,
        required=True,
        help="Path to JSON mapping PARTY -> [candidate order]",
    )
    ap.add_argument(
        "--seats",
        type=int,
        required=True,
        help="Total seats in Parliament",
    )
    ap.add_argument(
        "--mode",
        choices=["mmp", "dhondt"],
        default="mmp",
        help="Election mode",
    )
    ap.add_argument(
        "--direct-seats",
        type=int,
        default=None,
        help="Direct seats (default ceil(seats/2))",
    )
    ap.add_argument(
        "--max-party-prefs",
        type=int,
        default=2,
        help="Max party prefs per ballot (default 2)",
    )
    ap.add_argument(
        "--indie-reduce",
        action="store_true",
        help="Reduce PR pool by independent direct winners (MMP)",
    )
    ap.add_argument(
        "--no-indie-reduce",
        dest="indie_reduce",
        action="store_false",
        help="Do not reduce PR pool by independents (MMP)",
    )
    ap.set_defaults(indie_reduce=True)
    ap.add_argument(
        "--stv-seed",
        type=int,
        default=42,
        help="Random seed for STV tie-breaks",
    )
    args = ap.parse_args()

    # Load inputs
    with open(args.parties_file, "r", encoding="utf-8") as f:
        party_raw = f.read()
    with open(args.party_lists, "r", encoding="utf-8") as f:
        party_lists = json.load(f)

    party_ballots = parse_party_ballots(
        party_raw, max_party_prefs=args.max_party_prefs
    )

    if args.mode == "mmp":
        if not args.candidates_file:
            raise SystemExit(
                "MMP mode requires --candidates-file (candidate ballots)."
            )
        with open(args.candidates_file, "r", encoding="utf-8") as f:
            cand_raw = f.read()
        cand_ballots, cand_party = parse_candidate_ballots(cand_raw)

        summary = compute_mmp(
            cand_ballots,
            cand_party,
            party_ballots,
            party_lists,
            total_seats=args.seats,
            direct_seats=args.direct_seats,
            indie_reduce=args.indie_reduce,
            max_party_prefs=args.max_party_prefs,
            rnd_seed=args.stv_seed,
        )
    else:
        summary = compute_dhondt_closed_list(
            party_ballots,
            party_lists,
            total_seats=args.seats,
            max_party_prefs=args.max_party_prefs,
        )

    # Pretty print summary
    def print_kv(d, title):
        print(title)
        for k in sorted(d.keys()):
            print(f"- {k}: {d[k]}")

    print(f"Mode: {summary['mode']}")
    print(f"Total seats: {summary['total_seats']}")

    if args.mode == "mmp":
        print(f"Direct seats: {summary['direct_seats']}")
        print(
            f"Party pool seats: {summary['party_pool']} "
            f"(independent direct winners: "
            f"{summary['independent_direct_winners']})"
        )
        print_kv(summary["party_votes_primary"], "Party votes (primary):")
        print_kv(summary["party_votes_final"], "Party votes (after transfers):")
        print_kv(summary["pr_seats"], "PR seats by party (Sainte-Laguë):")
        print_kv(summary["direct_by_party"], "Kept direct seats by party:")
        if any(summary["dropped_direct"].values()):
            print_kv(
                summary["dropped_direct"], "Dropped direct winners (overhang fix):"
            )
    else:
        print_kv(summary["party_votes_primary"], "Party votes (primary):")
        print_kv(summary["party_votes_final"], "Party votes (after transfers):")
        print_kv(summary["seats_by_party"], "Seats by party (D'Hondt):")

    print("Final MPs (party, candidate, source):")
    for p, c, src in summary["final_mps"]:
        print(f"- {p}: {c} [{src}]")


if __name__ == "__main__":
    main()