import copy
import json
from dataclasses import asdict, dataclass, field


@dataclass
class State:
    task: str
    domain: str
    q: str
    public: dict = field(default_factory=dict)
    history: list = field(default_factory=list)
    fields: dict = field(default_factory=dict)
    answer: str = ""
    version: int = 0
    error: str = ""
    pending: bool = False
    feedback: str = ""
    cost: int = 0
    decisions: int = 0
    terminal: str = ""
    won: bool = False
    observations: list = field(default_factory=list)
    commands: list = field(default_factory=list)
    trusted: list = field(default_factory=list)

    @property
    def valid(self):
        return bool(self.answer and not self.error and not self.pending)

    def clone(self):
        return copy.deepcopy(self)

    def visible(self):
        return dict(
            problem=self.q,
            public=self.public,
            history=self.history,
            candidate=self.answer,
            version=self.version,
            feedback=self.feedback,
            error=self.error,
            pending=self.pending,
        )

    def prompt(self):
        return json.dumps(self.visible(), ensure_ascii=False)

    def snapshot(self):
        return asdict(self)

    def roles(self):
        return [h["role"] for h in self.history if h["role"] in ("P", "N", "C", "V", "R")]

    def replace(self, value):
        self.version += 1
        self.answer = value
        self.error = ""
        self.fields.pop("V", None)
