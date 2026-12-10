"""Private host policy. Only trusted startup code chooses the audience and source rooms."""
from dataclasses import dataclass
from pathlib import Path

from .recall_packets import has_locator


@dataclass(frozen=True)
class DeliveryScope:
    agent: str
    database: str
    room: str
    branch: str
    sources: frozenset[tuple[str, str, str]]

    def __post_init__(self):
        def valid(value):
            return type(value) is str and bool(value.strip()) and value == value.strip()
        if (not all(valid(s) for s in (self.agent, self.database, self.room, self.branch))
                or type(self.sources) is not frozenset or not self.sources
                or any(type(row) is not tuple or len(row) != 3 or not all(map(valid, row))
                       for row in self.sources)):
            raise ValueError("invalid delivery scope")

    @classmethod
    def bind(cls, gateway, *, room, branch, sources):
        if not isinstance(sources, (list, tuple)) or not all(type(s) in (list, tuple) for s in sources):
            raise ValueError("invalid delivery sources")
        return cls(gateway.agent_id, str(Path(gateway.db_path).resolve(strict=True)),
                   room, branch, frozenset(tuple(s) for s in sources))

    def accepts(self, gateway, room, branch):
        try:
            return (room == self.room and branch == self.branch and gateway.agent_id == self.agent
                    and str(Path(gateway.db_path).resolve(strict=True)) == self.database)
        except (OSError, RuntimeError, ValueError):
            return False

    def permits(self, gateway, quotes):
        """Reopen the precise span with current read permissions. All quotes or none."""
        for quote in quotes:
            pointer = quote["expand"]
            page = gateway.expand(pointer)
            record = page["record"]
            if (not has_locator(record)
                    or (record["source_kind"], record["conversation_id"], record["branch_id"]) not in self.sources
                    or record["record_id"] != pointer["record_id"]
                    or record["role"] != quote["role"] or record["source_kind"] != quote["source"]
                    or page["content_sha256"] != pointer["expected_content_sha256"]
                    or page["offset"] != pointer["offset"] or len(page["content"]) != pointer["length"]
                    or page["content"] != quote["text"]):
                return False
        return True
