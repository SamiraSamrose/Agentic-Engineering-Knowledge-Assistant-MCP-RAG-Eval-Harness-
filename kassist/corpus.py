"""Deterministic synthetic engineering corpus + ground-truth facts.

Why synthetic: real internal docs can't be published, and a generated corpus gives exact ground truth
(every fact has a known value, source doc and sentence), so retrieval and answer quality are measurable
at any scale. Realism features that make naive RAG fail on purpose:
  * 600 services with confusable names (same word parts recombined) and identically-templated docs
  * ~half of the fact sentences refer to "it"/"this service", so the entity lives only in the title
  * heavy shared boilerplate paragraphs that dominate unweighted similarity
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path

WORDS_A = ("ledger payments billing auth search catalog inventory shipping notify profile session routing pricing fraud "
           "audit report media export import stream cache quota tenant identity order cart refund invoice risk feed "
           "geo wallet coupon loyalty chat video ads email sms push").split()
WORDS_B = ("sync gateway worker scheduler indexer relay api proxy collector resolver broker engine store tracker "
           "manager processor exporter validator router monitor").split()
TEAMS = ("core-platform money-movement growth identity data-infra search-ranking logistics trust-safety messaging "
         "media-platform commerce risk-eng observability developer-productivity mobile-backend partner-integrations "
         "ml-platform storage networking billing-ops customer-support analytics marketplace security-eng reliability").split()
DBS = ["PostgreSQL", "Spanner", "Bigtable", "Firestore", "Redis", "Cassandra", "MySQL", "DynamoDB"]
REJECTED = ["MongoDB", "Elasticsearch", "CockroachDB", "SQLite", "Memcached", "Neo4j", "ClickHouse", "Kafka Streams"]
CAUSES = ["expired TLS certificate", "connection pool exhaustion", "bad config push", "disk full on primary node",
          "unbounded retry storm", "clock skew between replicas", "schema migration lock", "DNS misconfiguration",
          "memory leak in the request cache", "quota exhaustion on a downstream API", "failed leader election",
          "hot partition on the ingest topic"]
LANGS = ["Go", "Java", "Python", "Rust", "Kotlin", "TypeScript"]

# fact -> (doc kind, named template, pronoun template, direct Q, glossary-paraphrase Q, hard-paraphrase Q)
FACTS: dict[str, dict] = {
    "port": dict(kind="config", named="{S} listens on port {v}.", pron="It listens on port {v}.",
                 direct="Which port does {S} listen on?", gloss="Which listening socket does {S} bind to?",
                 hard="At which network number does {S} accept inbound traffic?"),
    "connlimit": dict(kind="config", named="The connection limit for {S} is {v} concurrent connections.",
                      pron="The connection limit is {v} concurrent connections.",
                      direct="What is the connection limit for {S}?", gloss="What is the connection cap for {S}?",
                      hard="How many simultaneous clients can {S} serve at once?"),
    "timeout": dict(kind="config", named="Requests to {S} time out after {v} seconds.",
                    pron="Requests time out after {v} seconds.",
                    direct="After how many seconds do requests to {S} time out?",
                    gloss="What is the request deadline for {S}?",
                    hard="How long will {S} wait before abandoning a request?"),
    "retries": dict(kind="config", named="{S} retries failed calls up to {v} times.",
                    pron="It retries failed calls up to {v} times.",
                    direct="How many times does {S} retry failed calls?", gloss="What is the retry budget for {S}?",
                    hard="How many attempts does {S} make before it gives up on a failed request?"),
    "slo": dict(kind="runbook", named="The p99 latency SLO for {S} is {v} ms.", pron="Its p99 latency SLO is {v} ms.",
                direct="What is the p99 latency SLO for {S}?", gloss="What is the latency target for {S}?",
                hard="What is the slowest acceptable response time for {S} at the 99th percentile?"),
    "oncall": dict(kind="runbook", named="The primary oncall rotation for {S} is {v}.",
                   pron="The primary oncall rotation is {v}.",
                   direct="Which oncall rotation covers {S}?", gloss="Which pager rotation covers {S}?",
                   hard="Which engineers get woken up when {S} breaks at night?"),
    "channel": dict(kind="runbook", named="For {S}, escalate in the Slack channel {v}.",
                    pron="Escalate in the Slack channel {v}.",
                    direct="Which Slack channel should I use to escalate issues with {S}?",
                    gloss="What is the escalation channel for {S}?",
                    hard="Where do I go to reach humans about {S} outages?"),
    "rollback": dict(kind="runbook", named="To roll back {S}, redeploy the pinned tag {v}.",
                     pron="To roll back, redeploy the pinned tag {v}.",
                     direct="Which tag do I redeploy to roll back {S}?", gloss="Which tag should be used to revert {S}?",
                     hard="What known-good build should be restored for {S} after a bad release?"),
    "datastore": dict(kind="adr", named="{S} stores its state in {v}.", pron="It stores its state in {v}.",
                      direct="Where does {S} store its state?", gloss="Which database does {S} use?",
                      hard="What technology holds the long-term data for {S}?"),
    "rejected": dict(kind="adr", named="The rejected alternative for {S} was {v}.",
                     pron="The rejected alternative was {v}.",
                     direct="What alternative was rejected for {S}?", gloss="Which option was discarded for {S}?",
                     hard="What else did the team look at for {S} before settling on the current design?"),
    "decision": dict(kind="adr", named="The architecture decision for {S} was adopted on {v}.",
                     pron="This decision was adopted on {v}.",
                     direct="On what date was the architecture decision for {S} adopted?",
                     gloss="When was the architecture decision for {S} ratified?",
                     hard="At what point in time did the team commit to the design of {S}?"),
    "incident": dict(kind="postmortem", named="The incident affecting {S} was tracked as {v}.",
                     pron="The incident was tracked as {v}.",
                     direct="Under which incident id was the outage of {S} tracked?",
                     gloss="What is the incident number for the {S} outage?",
                     hard="Where can I find the record of the {S} outage in the incident tool?"),
    "rootcause": dict(kind="postmortem", named="The root cause of the {S} incident was {v}.",
                      pron="The root cause was {v}.",
                      direct="What was the root cause of the {S} incident?",
                      gloss="What was the underlying cause of the {S} outage?",
                      hard="Why did {S} break down in the last major outage?"),
    "duration": dict(kind="postmortem", named="The {S} incident duration was {v} minutes.",
                     pron="The incident duration was {v} minutes.",
                     direct="What was the duration of the {S} incident, in minutes?",
                     gloss="What was the outage length for {S}, in minutes?",
                     hard="How long was {S} unavailable to users during the outage?"),
    "owner": dict(kind="ownership", named="{S} is owned by the {v} team.", pron="It is owned by the {v} team.",
                  direct="Which team owns {S}?", gloss="Which team is the maintainer of {S}?",
                  hard="Who should I talk to about changing {S}?"),
    "language": dict(kind="ownership", named="{S} is written in {v}.", pron="It is written in {v}.",
                     direct="What programming language is {S} written in?", gloss="Which language is {S} implemented in?",
                     hard="What would I need to know to read the source of {S}?"),
}
KIND_FACTS = {k: [f for f, s in FACTS.items() if s["kind"] == k] for k in ("runbook", "config", "adr", "postmortem", "ownership")}

MISSING_FACT_QS = [
    "What GPU quota does {S} have?", "What is the monthly cloud cost of {S}?", "Which compliance audit covers {S}?",
    "How many engineers work on {S}?", "What is the data retention policy of {S}?", "What is the pricing plan for {S}?",
    "Which vendor contract does {S} depend on?", "What is the disaster recovery region for {S}?",
]

BOILER = {
    "runbook": [
        "This runbook follows the platform handbook and should be reviewed every quarter by the owning team.",
        "Before taking any action, check the shared status dashboard and confirm the alert is not a duplicate.",
        "Record every manual step in the incident log so that the postmortem has an accurate timeline.",
        "Do not restart more than one replica at a time unless the incident commander explicitly approves it.",
        "Customer-facing communication goes through the support liaison and never directly from the on-call engineer.",
        "Dashboards for this service are linked from the internal developer portal under the reliability section.",
    ],
    "config": [
        "Configuration is stored in the central config repository and rolled out through the standard deploy pipeline.",
        "Changes to these values require a review from a second engineer and a successful canary stage.",
        "Defaults below apply to production; staging environments use relaxed values documented in the handbook.",
        "Never edit live configuration by hand; use the deploy tool so the change is audited and reversible.",
        "Values are validated at startup and the process refuses to boot when a required setting is missing.",
        "Environment overrides are applied after the base file and are logged once during initialization.",
    ],
    "adr": [
        "This architecture decision record captures the context, the decision and its consequences for future readers.",
        "The decision was reviewed in the architecture forum and recorded with the agreed supersession policy.",
        "Consequences include operational overhead, migration cost and the training needed for new maintainers.",
        "Alternatives were compared on cost, operability, team familiarity and long-term vendor risk.",
        "Revisit this record when traffic grows by an order of magnitude or when a better option becomes available.",
        "Status values follow the shared template: proposed, accepted, deprecated or superseded.",
    ],
    "postmortem": [
        "This postmortem is blameless and focuses on systems and process rather than individuals.",
        "Action items were filed in the tracker and assigned an owner and a due date during the review meeting.",
        "Customer impact was assessed by the support team and summarized in the monthly reliability report.",
        "Detection came from automated alerting, followed by manual confirmation from the on-call engineer.",
        "The review meeting included representatives from adjacent teams who depend on this service.",
        "Lessons learned are shared in the weekly engineering newsletter and the reliability guild channel.",
    ],
    "ownership": [
        "Ownership metadata is synchronized nightly from the service catalog and may lag by a day.",
        "New contributors should read the contribution guide and set up the local toolchain before opening a pull request.",
        "The code lives in the monorepo and follows the shared style guide and linting rules.",
        "Questions about roadmap and priorities go to the product manager listed in the service catalog.",
        "Dependencies are tracked automatically and upgraded through the weekly maintenance window.",
        "Access to production is granted through the standard just-in-time approval workflow.",
    ],
}
SECTIONS = {
    "runbook": ["Overview", "Service level objectives", "Escalation", "Rollback"],
    "config": ["Overview", "Networking", "Limits", "Resilience"],
    "adr": ["Context", "Decision", "Alternatives", "Consequences"],
    "postmortem": ["Summary", "Impact", "Root cause", "Follow-ups"],
    "ownership": ["Overview", "Ownership", "Implementation", "Contributing"],
}
# which section each fact sentence lives in (index into SECTIONS[kind])
FACT_SECTION = {
    "slo": 1, "oncall": 2, "channel": 2, "rollback": 3,
    "port": 1, "connlimit": 2, "timeout": 3, "retries": 3,
    "datastore": 1, "rejected": 2, "decision": 1,
    "incident": 0, "duration": 1, "rootcause": 2,
    "owner": 1, "language": 2,
}


@dataclass
class Doc:
    doc_id: str
    title: str
    service: str
    team: str
    kind: str
    text: str
    facts: dict = field(default_factory=dict)  # fact -> {"value":..., "sentence":...}


def _value(rng: random.Random, fact: str, team: str) -> str:
    return {
        "port": lambda: str(rng.randint(3000, 9999)),
        "connlimit": lambda: str(rng.randrange(100, 5000, 50)),
        "timeout": lambda: str(rng.randint(2, 90)),
        "retries": lambda: str(rng.randint(1, 9)),
        "slo": lambda: str(rng.randrange(50, 2000, 10)),
        "oncall": lambda: f"oncall-{team}-{rng.randint(1, 4)}",
        "channel": lambda: f"#{team}-ops",
        "rollback": lambda: f"stable-{rng.randint(2022, 2025)}q{rng.randint(1, 4)}-{rng.randint(100, 999)}",
        "datastore": lambda: rng.choice(DBS),
        "rejected": lambda: rng.choice(REJECTED),
        "decision": lambda: f"{rng.randint(2021, 2025)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}",
        "incident": lambda: f"INC-{rng.randint(1000, 9999)}",
        "rootcause": lambda: rng.choice(CAUSES),
        "duration": lambda: str(rng.randint(5, 480)),
        "owner": lambda: team,
        "language": lambda: rng.choice(LANGS),
    }[fact]()


def service_names(n: int, seed: int = 7) -> tuple[list[str], list[str]]:
    """Return (real services, held-out confusable names that do NOT exist)."""
    pairs = [f"{a}-{b}" for a in WORDS_A for b in WORDS_B]
    rng = random.Random(seed)
    rng.shuffle(pairs)
    return pairs[:n], pairs[n:]


def generate_corpus(n_services: int = 600, seed: int = 13, p_named: float = 0.5) -> tuple[list[Doc], list[str]]:
    rng = random.Random(seed)
    services, fakes = service_names(n_services)
    docs: list[Doc] = []
    for svc in services:
        team = rng.choice(TEAMS)
        tier, reviewed = rng.randint(0, 3), f"{rng.randint(2023, 2025)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        for kind, fact_names in KIND_FACTS.items():
            secs = SECTIONS[kind]
            bodies: list[list[str]] = [[] for _ in secs]
            facts: dict = {}
            for f in fact_names:
                v = _value(rng, f, team)
                spec = FACTS[f]
                tpl = spec["named"] if rng.random() < p_named else spec["pron"]
                sent = tpl.format(S=svc, v=v)
                bodies[FACT_SECTION[f]].append(sent)
                facts[f] = {"value": v, "sentence": sent}
            for body in bodies:
                body.extend(rng.sample(BOILER[kind], 2))
                rng.shuffle(body)
            title = f"{kind.capitalize()}: {svc}"
            lines = [f"# {title}", f"Team: {team} | Tier: {tier} | Last reviewed: {reviewed}", ""]
            for name, body in zip(secs, bodies):
                lines += [f"## {name}", " ".join(body), ""]
            docs.append(Doc(f"{kind}-{svc}", title, svc, team, kind, "\n".join(lines).strip() + "\n", facts))
    return docs, fakes


def save_docs(docs: list[Doc], path: str | Path) -> str:
    import hashlib
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    with p.open("w") as fh:
        for d in docs:
            line = json.dumps(asdict(d), sort_keys=True)
            h.update(line.encode())
            fh.write(line + "\n")
    return h.hexdigest()


def load_docs(path: str | Path) -> list[Doc]:
    out = []
    with Path(path).open() as fh:
        for line in fh:
            out.append(Doc(**json.loads(line)))
    return out
