"""Turn episodes into evidence-backed tactical insights (episode- and pattern-level)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from ..config import TacticalThresholds
from .frames import Scene
from .offball import Episode
from .stats import player_name, team_name

Insight = dict[str, Any]

CAP = 0.9  # confidence is never presented as certainty
LABELS = {
    "opportunity": "Potential opportunity",
    "positive": "Positive pattern",
    "weakness": "Potential weakness",
    "observation": "Observation",
}


def fmt_t(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def _poss_factor(scene: Scene, i0: int, i1: int) -> float:
    """How trustworthy the possession context of the span was (0.4 - 1.0)."""
    c = scene.carrier_conf[i0 : i1 + 1]
    st = scene.state_team[i0 : i1 + 1] >= 0
    if len(c) == 0 or not st.any():
        return 0.5
    return float(np.clip(0.4 + 0.6 * np.mean(c[st]), 0.4, 1.0))


def _conf(scene: Scene, ep: Episode) -> float:
    return float(min(CAP, ep["quality"] * _poss_factor(scene, ep["i0"], ep["i1"])))


def _u(scene: Scene) -> str:
    return scene.unit_label


def _base(scene: Scene, ep: Episode, **kw: Any) -> Insight:
    ev = dict(
        metrics=ep["metrics"],
        unit=_u(scene),
        snapshot=dict(t=float(scene.times[ep["peak"]]), frame_idx=int(ep["frame_idx"]), players=ep["players"]),
        possession_confidence=round(_poss_factor(scene, ep["i0"], ep["i1"]), 2),
    )
    ev.update(kw.pop("evidence", {}))
    ins = dict(
        team=ep["team"],
        players=ep["players"],
        t_start=ep["t_start"],
        t_end=ep["t_end"],
        frame_idx=ep["frame_idx"],
        evidence=ev,
        confidence=round(_conf(scene, ep), 3),
        scope="episode",
    )
    ins.update(kw)
    return ins


def _tid(scene: Scene, ep: Episode, k: int) -> int:
    return int(ep["players"][k])


def _name(scene: Scene, tid: int) -> str:
    j = scene.ids.index(tid)
    return player_name(tid, int(scene.teams[j]))


# --------------------------------------------------------------------- per episode
def _run_insight(scene: Scene, ep: Episode) -> Insight:
    m, u = ep["metrics"], _u(scene)
    p = _name(scene, ep["players"][0])
    parts = [
        f"{p} made a {m['distance_forward']:.0f} {u} forward run over {m['duration_s']:.1f} s "
        f"with the nearest opponent {m['nearest_opponent_end']:.0f} {u} away at its end"
    ]
    if m["crossed_line"]:
        parts.append(", moving through the opposing defensive line")
    elif m["beyond_line"]:
        parts.append(", ending beyond the opposing defensive line")
    text = "".join(parts) + "."
    if m["ball_received_within_2s"]:
        kind, cat = "run_rewarded", "positive"
        text += " The ball reached them within 2 s."
        why = "Runs that pull defenders away or arrive in free space create the pass that breaks a line; here the movement was rewarded."
    elif m["carrier"] is not None and m["lane_to_runner"] >= 0.5:
        kind, cat = "run_unused", "opportunity"
        text += (
            f" The ball was not played to them within 2 s although the lane from "
            f"{_name(scene, m['carrier'])} looked open (openness {m['lane_to_runner']:.2f})."
        )
        why = (
            "An open lane to a runner in space is a high-value pass; not using it may "
            "waste the advantage, or the carrier may not have seen the run (not verifiable from video)."
        )
    else:
        kind, cat = "run_into_space", "observation"
        why = "Forward runs into free space stretch the defence and create room for teammates, even when they are not used."
    return _base(scene, ep, kind=kind, category=cat, observation=text, why=why, label=LABELS[cat])


def _option_insight(scene: Scene, ep: Episode) -> Insight:
    m, u = ep["metrics"], _u(scene)
    recv, car = _name(scene, m["receiver"]), _name(scene, m["carrier"])
    if ep["kind"] == "option_used":
        text = (
            f"{recv} offered an open forward passing option to {car} for {m['duration_s']:.1f} s "
            f"(option score {m['mean_option_score']:.2f}, {m['median_forward_gain']:.0f} {u} ahead) "
            f"and received the ball."
        )
        why = "Creating a clear forward option and getting the pass is the basic support behaviour."
        return _base(scene, ep, kind="option_used", category="positive", observation=text, why=why, label=LABELS["positive"])
    other = m["pass_made_elsewhere_to"]
    outcome = (
        f"The next confirmed carrier was {_name(scene, other)}."
        if other is not None
        else ("The carrier kept the ball." if m["carrier_kept_ball"] else "Possession was lost or became unclear.")
    )
    text = (
        f"A potentially useful forward passing lane to {recv} stayed available for {m['duration_s']:.1f} s "
        f"(option score {m['mean_option_score']:.2f}, {m['median_forward_gain']:.0f} {u} ahead of {car}) "
        f"but was not used. {outcome}"
    )
    why = (
        "A sustained open lane to an advanced teammate is a progression opportunity; the carrier may "
        "have had reasons to decline it (pressure, technique, a better option off-screen)."
    )
    return _base(scene, ep, kind="option_unused", category="opportunity", observation=text, why=why, label=LABELS["opportunity"])


def _overlap_insight(scene: Scene, ep: Episode) -> Insight:
    m, u = ep["metrics"], _u(scene)
    r, c = _name(scene, m["runner"]), _name(scene, m["carrier"])
    text = (
        f"{r} made an overlapping run on the outside of {c}, moving from behind to ahead of the carrier at "
        f"{m['runner_speed']:.1f} {u}/s ({m['lateral_offset']:.0f} {u} wider) within {m['duration_s']:.1f} s."
    )
    text += " The ball was played to them." if m["ball_received_within_2s"] else " The ball was not played to them within 2 s."
    why = "Overlaps give the carrier an extra outlet and can drag a full-back out of position."
    cat = "positive" if m["ball_received_within_2s"] else "observation"
    return _base(scene, ep, kind="overlap", category=cat, observation=text, why=why, label=LABELS[cat])


def _uncovered_insight(scene: Scene, ep: Episode) -> Insight:
    m, u = ep["metrics"], _u(scene)
    att = _name(scene, m["attacker"])
    dfn = _name(scene, m["nearest_defender"]) if m["nearest_defender"] is not None else "no defender"
    text = (
        f"Opposing {att} advanced {m['advance']:.0f} {u} over {m['duration_s']:.1f} s with no defender "
        f"closer than {m['min_defender_distance']:.0f} {u} and none goal-side in range. "
        f"The nearest defender at the end of the run was {dfn}."
    )
    why = "An advancing attacker who is not tracked or screened can receive between the lines or run onto a through ball."
    return _base(scene, ep, kind="uncovered_advance", category="weakness", observation=text, why=why, label=LABELS["weakness"])


def _stretch_insight(scene: Scene, ep: Episode) -> Insight:
    m, u = ep["metrics"], _u(scene)
    text = (
        f"{team_name(ep['team'])}'s depth span grew to {m['peak_extent']:.0f} {u} (typical "
        f"{m['median_extent']:.0f} {u}) for {m['duration_s']:.1f} s while the opposition had the ball."
    )
    why = "A stretched team leaves space between lines for the attacking side to receive and turn."
    return _base(scene, ep, kind="defensive_stretch", category="weakness", observation=text, why=why, label=LABELS["weakness"])


def _transition_insights(scene: Scene, ep: Episode) -> list[Insight]:
    m, u = ep["metrics"], _u(scene)
    out = []
    loser, winner = m["losing_team"], m["winning_team"]
    ep["t_start"]
    if (
        m["players_within_25m"] >= 2
        and m["players_closing_ball"] == 0
        and m["mean_ball_distance_end"] >= m["mean_ball_distance_start"] - 1.0
    ):
        text = (
            f"After {team_name(loser)} lost possession, none of the {m['players_within_25m']} players within 25 {u} of the ball "
            f"closed it down within 3 s (mean distance {m['mean_ball_distance_start']:.0f} -> {m['mean_ball_distance_end']:.0f} {u})."
        )
        why = "A slow reaction after a turnover gives the new possessor time and space to attack the transition."
        e = _base(
            scene, ep, kind="transition_slow_reaction", category="weakness", observation=text, why=why, label=LABELS["weakness"], team=loser
        )
        e["confidence"] = round(min(CAP, 0.55 * _poss_factor(scene, ep["i0"], ep["i1"]) + 0.1), 3)
        out.append(e)
    runs = m["winner_forward_runs"]
    if len(runs) >= 2:
        names = ", ".join(_name(scene, r) for r in sorted(set(runs)))
        text = f"Within 3 s of {team_name(winner)} winning possession, forward runs were made by {names}."
        why = "Immediate forward movement after winning the ball is the core of a counter-attack."
        e = _base(
            scene, ep, kind="transition_counter_runs", category="positive", observation=text, why=why, label=LABELS["positive"], team=winner
        )
        e["confidence"] = round(min(CAP, 0.6 * _poss_factor(scene, ep["i0"], ep["i1"]) + 0.1), 3)
        e["players"] = sorted(set(int(r) for r in runs))
        out.append(e)
    return out


# ----------------------------------------------------------------- pattern building
def _pattern(
    scene: Scene,
    eps: list[Insight],
    kind: str,
    category: str,
    team: int,
    players: list[int],
    text: str,
    why: str,
    extra: dict[str, Any] | None = None,
) -> Insight:
    ts = sorted(e["t_start"] for e in eps)
    mean_c = float(np.mean([e["confidence"] for e in eps]))
    n = len(eps)
    conf = min(CAP, mean_c * min(1.0, 0.55 + 0.15 * n))
    best = max(eps, key=lambda e: e["confidence"])
    ev = dict(
        n_episodes=n,
        timestamps=[round(t, 1) for t in ts],
        supporting_episode_ids=None,
        unit=_u(scene),
        snapshot=best["evidence"].get("snapshot"),
        possession_confidence=round(float(np.mean([e["evidence"].get("possession_confidence", 0.5) for e in eps])), 2),
    )
    ev.update(extra or {})
    return dict(
        kind=kind, category=category, scope="pattern", team=team, players=players,
        t_start=ts[0], t_end=max(e["t_end"] for e in eps), frame_idx=best["frame_idx"],
        observation=text, evidence=ev, confidence=round(conf, 3), why=why, label=LABELS[category],
    )  # fmt: skip


def _ts_list(eps: list[Insight], k: int = 6) -> str:
    ts = sorted(e["t_start"] for e in eps)
    s = ", ".join(fmt_t(t) for t in ts[:k])
    return s + (f" (+{len(ts) - k} more)" if len(ts) > k else "")


def build_insights(
    scene: Scene,
    thr: TacticalThresholds,
    episodes: list[Episode],
    opt: np.ndarray,
    max_episode_insights_per_kind: int = 10,
) -> list[Insight]:
    """Create insights from detector episodes; discard anything below the confidence floor."""
    by_kind: dict[str, list[Insight]] = defaultdict(list)
    for ep in episodes:
        k = ep["kind"]
        if k == "run":
            by_kind[k].append(_run_insight(scene, ep))
        elif k in ("option_used", "option_unused"):
            by_kind[k].append(_option_insight(scene, ep))
        elif k == "overlap":
            by_kind[k].append(_overlap_insight(scene, ep))
        elif k == "uncovered_advance":
            by_kind[k].append(_uncovered_insight(scene, ep))
        elif k == "stretch":
            by_kind[k].append(_stretch_insight(scene, ep))
        elif k == "transition":
            by_kind[k].extend(_transition_insights(scene, ep))
        elif k in ("beyond_line", "congestion"):
            by_kind[k].append(_base(scene, ep, kind=k, category="observation", observation="", why="", label=LABELS["observation"]))

    u = _u(scene)
    out: list[Insight] = []

    def keep(items: list[Insight]) -> list[Insight]:
        items = [i for i in items if i["confidence"] >= thr.min_confidence]
        items.sort(key=lambda i: -i["confidence"])
        return items[:max_episode_insights_per_kind]

    # --- episode level -------------------------------------------------------
    for kind in ("run", "option_used", "option_unused", "overlap", "uncovered_advance", "stretch"):
        out.extend(keep(by_kind.get(kind, [])))
    for kind in ("transition",):
        out.extend(keep(by_kind.get(kind, [])))

    # --- patterns ------------------------------------------------------------
    def group(items: list[Insight], key) -> dict[Any, list[Insight]]:
        g: dict[Any, list[Insight]] = defaultdict(list)
        for i in items:
            g[key(i)].append(i)
        return g

    runs_all = [i for k in ("run_rewarded", "run_unused", "run_into_space") for i in by_kind.get("run", []) if i["kind"] == k]
    for pid, eps in group(runs_all, lambda i: i["players"][0]).items():
        if len(eps) < 2:
            continue
        unused = sum(1 for e in eps if e["kind"] != "run_rewarded")
        beyond = sum(1 for e in eps if e["evidence"]["metrics"]["beyond_line"] or e["evidence"]["metrics"]["crossed_line"])
        text = (
            f"{_name(scene, pid)} made {len(eps)} forward runs into space while their team attacked "
            f"({beyond} reaching or crossing the opposing last line); {unused} did not lead to a pass within 2 s. "
            f"Times: {_ts_list(eps)}."
        )
        out.append(
            _pattern(
                scene,
                eps,
                "run_pattern",
                "positive" if unused < len(eps) / 2 else "opportunity",
                eps[0]["team"],
                [pid],
                text,
                "Repeated runs into unoccupied space show the player reliably looks to attack depth; "
                "unused runs suggest the team is not yet connecting with that movement.",
            )
        )
    unused_opts = by_kind.get("option_unused", [])
    for pid, eps in group(unused_opts, lambda i: i["evidence"]["metrics"]["receiver"]).items():
        if len(eps) < 2:
            continue
        text = f"{_name(scene, pid)} repeatedly offered an open forward passing lane that went unused ({len(eps)} times: {_ts_list(eps)})."
        out.append(
            _pattern(
                scene,
                eps,
                "unused_option_pattern",
                "opportunity",
                eps[0]["team"],
                [pid],
                text,
                "A recurring, available but unused progression route points to a possible pass-selection "
                "or connection issue between this player and their teammates.",
            )
        )
    for pid, eps in group(by_kind.get("option_used", []), lambda i: i["evidence"]["metrics"]["receiver"]).items():
        if len(eps) < 2:
            continue
        text = f"{_name(scene, pid)} created forward passing options that were used {len(eps)} times ({_ts_list(eps)})."
        out.append(
            _pattern(
                scene,
                eps,
                "option_creator_pattern",
                "positive",
                eps[0]["team"],
                [pid],
                text,
                "Reliable, well-timed forward movement into open lanes is what keeps possession progressing.",
            )
        )
    for pid, eps in group(by_kind.get("overlap", []), lambda i: i["evidence"]["metrics"]["runner"]).items():
        if len(eps) < 2:
            continue
        text = f"{_name(scene, pid)} made {len(eps)} overlapping runs ({_ts_list(eps)})."
        out.append(
            _pattern(
                scene,
                eps,
                "overlap_pattern",
                "positive",
                eps[0]["team"],
                [pid],
                text,
                "Repeated overlaps indicate a coordinated wide-attack pattern with the player on the inside.",
            )
        )
    bl = [i for i in by_kind.get("beyond_line", []) if i["confidence"] >= thr.min_confidence]
    for pid, eps in group(bl, lambda i: i["players"][0]).items():
        if len(eps) < 2:
            continue
        total = sum(e["evidence"]["metrics"]["duration_s"] for e in eps)
        text = (
            f"{_name(scene, pid)} was repeatedly positioned beyond the opposing last defensive line while their team "
            f"had the ball ({len(eps)} spells, {total:.0f} s in total: {_ts_list(eps)}). "
            f"Offside status cannot be judged from this analysis."
        )
        out.append(
            _pattern(
                scene,
                eps,
                "beyond_line_pattern",
                "observation",
                eps[0]["team"],
                [pid],
                text,
                "A player who repeatedly holds a position behind the defence ties defenders to them; if the "
                "ball is rarely played there, the position may be wasted (or offside).",
                extra=dict(total_s=round(total, 1)),
            )
        )
    cg = [i for i in by_kind.get("congestion", []) if i["confidence"] >= thr.min_confidence]
    for pair, eps in group(cg, lambda i: tuple(sorted(i["players"]))).items():
        total = sum(e["evidence"]["metrics"]["duration_s"] for e in eps)
        if len(eps) < 2 and total < 6.0:
            continue
        a, b = pair
        text = (
            f"{_name(scene, a)} and {_name(scene, b)} occupied nearly the same space (within {thr.congestion_radius:.0f} {u}-equivalent) "
            f"while both off the ball: {len(eps)} spell(s), {total:.0f} s in total ({_ts_list(eps)})."
        )
        out.append(
            _pattern(
                scene,
                eps,
                "congestion_pattern",
                "weakness",
                eps[0]["team"],
                [a, b],
                text,
                "Two attackers in the same zone reduce the width and depth of the attack and make both easier to defend.",
                extra=dict(total_s=round(total, 1)),
            )
        )
    unc = by_kind.get("uncovered_advance", [])
    for pid, eps in group([i for i in unc if len(i["players"]) > 1], lambda i: i["players"][1]).items():
        if len(eps) < 2:
            continue
        text = (
            f"{_name(scene, pid)} was the nearest defender in {len(eps)} situations where an opponent advanced "
            f"without being picked up ({_ts_list(eps)})."
        )
        out.append(
            _pattern(
                scene,
                eps,
                "coverage_pattern",
                "weakness",
                eps[0]["team"],
                [pid],
                text,
                "A repeated gap in tracking opposing runners points to a marking or role-communication issue.",
            )
        )
    stretch = by_kind.get("stretch", [])
    for team, eps in group(stretch, lambda i: i["team"]).items():
        if len(eps) >= 2:
            text = f"{team_name(team)}'s shape became stretched while defending {len(eps)} times ({_ts_list(eps)})."
            out.append(
                _pattern(
                    scene,
                    eps,
                    "stretch_pattern",
                    "weakness",
                    team,
                    [],
                    text,
                    "Repeated stretching while defending suggests the lines are not moving together.",
                )
            )
    trans = by_kind.get("transition", [])
    slow = [i for i in trans if i["kind"] == "transition_slow_reaction"]
    for team, eps in group(slow, lambda i: i["team"]).items():
        n_events = sum(1 for e in episodes if e["kind"] == "transition" and e["team"] == team)
        if len(eps) >= 2:
            text = f"{team_name(team)} reacted slowly after losing possession in {len(eps)} of {n_events} transitions ({_ts_list(eps)})."
            out.append(
                _pattern(
                    scene,
                    eps,
                    "slow_transition_pattern",
                    "weakness",
                    team,
                    [],
                    text,
                    "Consistent slow reactions to turnovers hand the opponent time to attack an unbalanced shape.",
                )
            )
    for team, eps in group([i for i in trans if i["kind"] == "transition_counter_runs"], lambda i: i["team"]).items():
        if len(eps) >= 2:
            text = f"{team_name(team)} sent two or more players forward within 3 s of winning the ball {len(eps)} times ({_ts_list(eps)})."
            out.append(
                _pattern(
                    scene,
                    eps,
                    "counter_pattern",
                    "positive",
                    team,
                    [],
                    text,
                    "Quick forward support after recoveries is a hallmark of an effective counter-attack.",
                )
            )

    # players who rarely offer a viable option while their team has the ball
    for j, tid in enumerate(scene.ids):
        team = int(scene.teams[j])
        if team < 0:
            continue
        col = opt[:, j]
        near_ball = np.zeros(scene.n_t, bool)
        c_idx = np.where(scene.carrier >= 0)[0]
        for i in c_idx:
            c = scene.carrier[i]
            if (scene.teams[c] == team and c != j and np.isfinite(scene.pos[i, j]).all()
                    and np.linalg.norm(scene.pos[i, j] - scene.pos[i, c]) / scene.m2u <= 35.0):  # fmt: skip
                near_ball[i] = True
        n = int(near_ball.sum())
        if n * scene.dt < 15.0:
            continue
        vals = col[near_ball]
        vals = vals[np.isfinite(vals)]
        if len(vals) < n * 0.8 or np.mean(vals < 0.15) < 0.75:
            continue
        i_peak = int(np.where(near_ball)[0][0])
        text = (
            f"{_name(scene, tid)} offered few viable passing options while within 35 {u}-equivalent of their team's carrier: "
            f"option score below 0.15 for {np.mean(vals < 0.15) * 100:.0f}% of {n * scene.dt:.0f} s of that phase."
        )
        why = (
            "This can reflect the player's role (e.g. a holding or covering player), tight marking or blocked lanes - "
            "it is not by itself a mistake."
        )
        pseudo: Insight = dict(
            kind="few_options", category="observation", scope="pattern", team=team, players=[int(tid)],
            t_start=float(scene.times[i_peak]), t_end=float(scene.times[np.where(near_ball)[0][-1]]),
            frame_idx=scene.frame_at(i_peak), observation=text, why=why, label=LABELS["observation"],
            confidence=round(min(0.7, 0.45 + 0.1 * min(3, n * scene.dt / 30)), 3),
            evidence=dict(unit=u, share_below_threshold=round(float(np.mean(vals < 0.15)), 2),
                          phase_seconds=round(n * scene.dt, 1),
                          snapshot=dict(t=float(scene.times[i_peak]), frame_idx=scene.frame_at(i_peak), players=[int(tid)])),
        )  # fmt: skip
        out.append(pseudo)

    out = [i for i in out if i["confidence"] >= thr.min_confidence]
    out.sort(key=lambda i: (-i["confidence"], i["t_start"]))
    return out
