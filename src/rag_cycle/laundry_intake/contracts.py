from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class Record:
    ticket: str
    group: str
    zone: str
    observed: datetime
    received: datetime
    readings: tuple[float, ...]
    actual: float | None
    verified: datetime | None
    revision: int
    # All credible weighing variants for a contested same-revision batch,
    # including ``readings`` itself. Empty for an ordinary record.
    alternatives: tuple[tuple[float, ...], ...] = ()
    # True when credible same-batch weighings or truths disagree. A disputed
    # label is never used for training, even when every source agrees on it.
    disputed: bool = False
    # True when a late re-weigh record refreshed a still-pending arrangement.
    reweighed: bool = False
    # Physical on-hand inventory (kg) for this batch line, when supplied.
    stock: float | None = None

    @property
    def weighings(self):
        return self.alternatives or (self.readings,)
