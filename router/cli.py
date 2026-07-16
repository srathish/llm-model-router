"""Command line interface: ``route`` a single request or ``simulate`` a file."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .classify import HeuristicClassifier, LLMClassifier
from .client import AnthropicClient, MockClient
from .ledger import Ledger, PriceBook
from .policy import TierConfig
from .request import Request
from .router import Router
from .shadow import ShadowSampler

PACKAGE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = PACKAGE_DIR.parent / "config"
DEFAULT_SAMPLE_RATE = 0.3
DEFAULT_SEED = 1234


def _build_client(mock: bool):
    return MockClient() if mock else AnthropicClient()


def _build_classifier(kind: str, client, tiers: TierConfig):
    if kind == "llm":
        return LLMClassifier(client, model=tiers.bottom.model)
    return HeuristicClassifier()


def _load_requests(path: str | Path) -> list[Request]:
    requests: list[Request] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            requests.append(Request.from_dict(json.loads(line)))
    return requests


def _fmt_usd(amount: float) -> str:
    return f"${amount:,.6f}"


def render_report(
    router: Router, tiers: TierConfig, ledger: Ledger, shadow: ShadowSampler
) -> str:
    lines: list[str] = []
    lines.append("# LLM router simulation report")
    lines.append("")
    lines.append(
        f"Requests: {ledger.requests}  |  classifier: {router.classifier.name}"
        f"  |  client: {router.client.name}"
    )
    lines.append("")

    lines.append("## Requests and cost per tier")
    lines.append("")
    lines.append("| Tier | Model | Requests | Input tok | Output tok | Cost (USD) |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
    for tier in tiers.tiers:
        usage = ledger.usage_for(tier.name)
        lines.append(
            f"| {tier.name} | `{tier.model}` | {usage.requests} | "
            f"{usage.input_tokens:,} | {usage.output_tokens:,} | "
            f"{_fmt_usd(usage.cost)} |"
        )
    total_in = sum(ledger.usage_for(t.name).input_tokens for t in tiers.tiers)
    total_out = sum(ledger.usage_for(t.name).output_tokens for t in tiers.tiers)
    lines.append(
        f"| **total** |  | **{ledger.requests}** | **{total_in:,}** | "
        f"**{total_out:,}** | **{_fmt_usd(ledger.actual_cost)}** |"
    )
    lines.append("")

    lines.append("## Cost vs an all-premium baseline")
    lines.append("")
    lines.append(f"- Actual spend: **{_fmt_usd(ledger.actual_cost)}**")
    lines.append(
        f"- All-`{ledger.prices.baseline_model}` baseline: "
        f"**{_fmt_usd(ledger.baseline_cost)}**"
    )
    lines.append(
        f"- Savings: **{_fmt_usd(ledger.savings)}** "
        f"(**{ledger.savings_pct:.1f}%** below baseline)"
    )
    lines.append("")

    lines.append("## Shadow quality checks")
    lines.append("")
    lines.append(f"- Sample rate: {shadow.sample_rate:.0%} of non-premium traffic")
    lines.append(
        f"- Sampled {shadow.sampled} of {shadow.eligible} eligible "
        "(cheap/mid-tier) requests"
    )
    lines.append(
        f"- Disagreements vs premium: {shadow.disagreements} "
        f"(**{shadow.disagreement_rate:.1%}** of sampled)"
    )
    lines.append("")
    if shadow.categories():
        lines.append("| Category | Sampled | Disagreements | Rate |")
        lines.append("| --- | ---: | ---: | ---: |")
        for stat in shadow.categories():
            lines.append(
                f"| {stat.category} | {stat.sampled} | {stat.disagreements} | "
                f"{stat.disagreement_rate:.0%} |"
            )
        lines.append("")
    return "\n".join(lines)


def _cmd_route(args: argparse.Namespace) -> int:
    tiers = TierConfig.load(CONFIG_DIR / "tiers.json")
    client = _build_client(args.mock)
    classifier = _build_classifier(args.classifier, client, tiers)
    router = Router(tiers=tiers, classifier=classifier, client=client)

    request = Request(prompt=args.request, tools=args.tools)
    difficulty = router.classify(request)
    decision = tiers.decide(request, difficulty)

    signals = "  ".join(f"{k}={v:.2f}" for k, v in difficulty.signals.items())
    print(f'Request : "{args.request}"')
    print(f"Difficulty: {difficulty.score:.2f}  ({signals})")
    print(f"Decision : tier={decision.tier}  model={decision.model}")
    print(f"Rationale: {decision.rationale}")
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    tiers = TierConfig.load(CONFIG_DIR / "tiers.json")
    prices = PriceBook.load(CONFIG_DIR / "pricing.json")
    client = _build_client(args.mock)
    classifier = _build_classifier(args.classifier, client, tiers)
    ledger = Ledger(prices)
    shadow = ShadowSampler(
        client=client,
        premium_model=tiers.top.model,
        premium_tier=tiers.top.name,
        sample_rate=args.sample_rate,
        seed=args.seed,
    )
    router = Router(
        tiers=tiers, classifier=classifier, client=client, ledger=ledger, shadow=shadow
    )

    requests = _load_requests(args.traffic)
    if not requests:
        print(f"No requests found in {args.traffic}", file=sys.stderr)
        return 1
    for request in requests:
        router.execute(request)

    print(render_report(router, tiers, ledger, shadow))
    return 0


def build_parser() -> argparse.ArgumentParser:
    # Shared flags accepted either before or after the subcommand.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--mock",
        action="store_true",
        help="Use the offline MockClient (no API key required).",
    )
    common.add_argument(
        "--classifier",
        choices=("heuristic", "llm"),
        default="heuristic",
        help="Difficulty classifier to use (default: heuristic).",
    )

    parser = argparse.ArgumentParser(
        prog="router",
        description="Difficulty-aware, cost-optimizing LLM router.",
        parents=[common],
    )
    sub = parser.add_subparsers(dest="command", required=True)

    route = sub.add_parser(
        "route",
        parents=[common],
        help="Route a single request and print the decision.",
    )
    route.add_argument("request", help="The request text to route.")
    route.add_argument(
        "--tools", action="store_true", help="Mark the request as needing tool use."
    )
    route.set_defaults(func=_cmd_route)

    simulate = sub.add_parser(
        "simulate",
        parents=[common],
        help="Route a .jsonl traffic file and print a markdown report.",
    )
    simulate.add_argument("traffic", help="Path to a .jsonl file of requests.")
    simulate.add_argument("--sample-rate", type=float, default=DEFAULT_SAMPLE_RATE)
    simulate.add_argument("--seed", type=int, default=DEFAULT_SEED)
    simulate.set_defaults(func=_cmd_simulate)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
