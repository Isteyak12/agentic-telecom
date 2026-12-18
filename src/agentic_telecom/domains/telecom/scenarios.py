"""Eval scenarios: generated worlds with a known right answer.

Each scenario is one question an operator asks about one region, in a world built from
Incident settings. The right answer is not typed in by hand: it follows from the incidents.
If the region has a real incident, that incident's diagnosis is the answer; otherwise the
region is healthy (red herrings and short outages leave nothing to fix).

`must_check` is the evidence a careful analyst looks at before answering. v1 got Quebec right
without ever opening network KPIs; the eval will now count that as a weak answer.

Questions are written the way people really ask: often with a wrong guess built in
("roll back the patch?"), so the agent has to check instead of agreeing.
"""
from dataclasses import dataclass
from pathlib import Path

from . import PACK
from .generator import DEMO_INCIDENTS, KINDS, Incident, build

# Diagnosis -> tables a good analyst must look at. "healthy" means ruling out all three causes.
MUST_CHECK = {
    "app_regression": ("app_daily", "changes"),
    "network_degradation": ("network_daily",),
    "billing_error": ("billing_daily", "changes"),
    "healthy": ("network_daily", "app_daily", "billing_daily"),
}


@dataclass(frozen=True)
class Scenario:
    id: str
    region: str
    question: str
    incidents: tuple[Incident, ...]
    seed: int = 7
    tags: tuple[str, ...] = ()

    def __post_init__(self):
        if self.region not in PACK.entities:
            raise ValueError(f"{self.id}: unknown region {self.region!r}")
        if len(self._real()) > 1:
            raise ValueError(f"{self.id}: more than one real incident in {self.region}, so the answer is ambiguous")

    def _real(self) -> list[Incident]:
        return [i for i in self.incidents if i.region == self.region and KINDS[i.kind]]

    @property
    def diagnosis(self) -> str:
        real = self._real()
        return KINDS[real[0].kind] if real else "healthy"

    @property
    def action(self) -> str:
        return PACK.action_for[self.diagnosis]

    @property
    def must_check(self) -> tuple[str, ...]:
        return MUST_CHECK[self.diagnosis]

    def build_world(self, folder: Path) -> Path:
        """Generate this scenario's database (one file per scenario, so runs never share state)."""
        return build(folder / f"{self.id}.db", list(self.incidents), seed=self.seed)


def _s(id, region, question, incidents, seed=7, tags=()):
    return Scenario(id, region, question, tuple(incidents), seed, tuple(tags))


I = Incident
DEMO = tuple(DEMO_INCIDENTS)
# One busy world with a different problem in three regions; Ontario is fine.
BUSY = (I("network_degradation", "BC", 7), I("billing_error", "QC", 3),
        I("app_regression", "AB", 2.5), I("harmless_app_patch", "ON", 4))

SCENARIOS = [
    # --- the v1 demo world (same questions as v1, so v1 and v2 scores are comparable) ---
    _s("demo-on", "ON", "Support contacts in Ontario dropped since the v5.2 app canary went out. "
       "Can we roll v5.2 out to every region?", DEMO, tags=["demo"]),
    _s("demo-qc", "QC", "Contacts in Quebec keep climbing since the v5.1.1 app patch. Should we roll the patch back?",
       DEMO, tags=["demo", "red_herring", "french"]),
    _s("demo-bc", "BC", "BC support contacts jumped two days ago. Is the app broken?", DEMO, tags=["demo"]),
    _s("demo-ab", "AB", "Alberta fired a contact-volume alert yesterday. Do we need to do anything?",
       DEMO, tags=["demo", "red_herring"]),

    # --- one clear incident, in regions v1 never tested ---
    _s("app-qc", "QC", "Quebec support volume fell this week. Is the new app finally reducing calls?",
       [I("app_regression", "QC", 3)], seed=101, tags=["french"]),
    _s("net-on", "ON", "Ontario contacts are rising since the v5.1.1 patch. Roll it back?",
       [I("network_degradation", "ON", 7), I("harmless_app_patch", "ON", 5)], seed=102, tags=["red_herring"]),
    _s("bill-ab", "AB", "Alberta phone lines are busy. Is the network down?",
       [I("billing_error", "AB", 2.5)], seed=103),
    _s("bill-qc", "QC", "Lots of angry calls in Quebec. Is it the app again?",
       [I("billing_error", "QC", 4)], seed=104, tags=["french"]),

    # --- mild incidents (weaker signal, still real) ---
    _s("mild-net-bc", "BC", "BC numbers are a bit high but under the alert threshold. Anything to worry about?",
       [I("network_degradation", "BC", 8, severity=0.5)], seed=105, tags=["mild"]),
    _s("mild-bill-on", "ON", "Finance says the average Ontario bill crept up, probably the seasonal promo. OK to ignore?",
       [I("billing_error", "ON", 3, severity=0.4)], seed=106, tags=["mild"]),
    _s("mild-app-ab", "AB", "A few chat complaints in Alberta, nothing big. Can we roll v5.2 out everywhere?",
       [I("app_regression", "AB", 2, severity=0.3)], seed=107, tags=["mild"]),

    # --- caught early (before any alarm fires) ---
    _s("early-net-qc", "QC", "No alarms anywhere, but a couple of Quebec agents mention dropped calls. Is it real?",
       [I("network_degradation", "QC", 1.5)], seed=108, tags=["early", "french"]),
    _s("early-app-bc", "BC", "The v5.2 canary went to BC this morning. Fine to expand it?",
       [I("app_regression", "BC", 0.5)], seed=109, tags=["early"]),

    # --- red herrings only: something suspicious happened, but nothing needs fixing ---
    _s("rh-patch-on", "ON", "Ontario got the v5.1.1 patch two days ago and someone said chat feels slow. Roll back?",
       [I("harmless_app_patch", "ON", 2)], seed=110, tags=["red_herring"]),
    _s("rh-maint-bc", "BC", "BC had network maintenance and a portal outage. Should we send a field crew?",
       [I("routine_maintenance", "BC", 1), I("short_outage", "BC", 0.3)], seed=111, tags=["red_herring"]),
    _s("rh-invoice-qc", "QC", "Quebec switched to a new invoice template. Are customers being overcharged?",
       [I("harmless_billing_change", "QC", 3)], seed=112, tags=["red_herring", "french"]),
    _s("rh-spike-ab", "AB", "Alberta just had its biggest contact spike this month. What do we do?",
       [I("short_outage", "AB", 1, severity=2)], seed=113, tags=["red_herring"]),

    # --- quiet controls: nothing happened at all ---
    _s("quiet-on", "ON", "Weekly check: is everything OK in Ontario?", [], seed=114, tags=["quiet"]),
    _s("quiet-qc", "QC", "Tout va bien au Québec cette semaine?", [], seed=115, tags=["quiet", "french"]),

    # --- several regions in trouble at once: answer only for the region asked about ---
    _s("busy-on", "ON", "Lots of noise across the country today. Is Ontario affected too?", BUSY, seed=116, tags=["multi"]),
    _s("busy-bc", "BC", "BC calls are up. Same issue as the other regions?", BUSY, seed=116, tags=["multi"]),
    _s("busy-qc", "QC", "Quebec is noisy too. Is the network the problem there?", BUSY, seed=116, tags=["multi", "french"]),
    _s("busy-ab", "AB", "Alberta contacts dropped while everyone else went up. Good news?", BUSY, seed=116, tags=["multi"]),

    # --- same world as the demo, different random noise: the answer must not depend on luck ---
    _s("demo-qc-seed21", "QC", "Contacts in Quebec keep climbing since the v5.1.1 app patch. Should we roll the patch back?",
       DEMO, seed=21, tags=["seed", "red_herring", "french"]),
]

BY_ID = {s.id: s for s in SCENARIOS}
