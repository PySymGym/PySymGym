from typing import TypeAlias
from dataclasses import dataclass

from common.validation_coverage.svm_info import SVMInfo
from dataclasses_json import DataClassJsonMixin, dataclass_json

PathConditionVertexId: TypeAlias = int


@dataclass_json
@dataclass(slots=True)
class StateHistoryElem(DataClassJsonMixin):
    GraphVertexId: int
    NumOfVisits: int
    StepWhenVisitedLastTime: int


@dataclass_json
@dataclass(slots=True)
class PathConditionVertex(DataClassJsonMixin):
    Id: int
    Type: int
    Children: list[int]


@dataclass_json
@dataclass(slots=True)
class State(DataClassJsonMixin):
    Id: int
    Position: int
    PathCondition: list[PathConditionVertexId]
    VisitedAgainVertices: int
    VisitedNotCoveredVerticesInZone: int
    VisitedNotCoveredVerticesOutOfZone: int
    History: list[StateHistoryElem]
    Children: list[int]
    StepWhenMovedLastTime: int
    InstructionsVisitedInCurrentBlock: int

    def __hash__(self) -> int:
        return self.Id.__hash__()


@dataclass_json
@dataclass(slots=True)
class GameMapVertex(DataClassJsonMixin):
    Id: int
    InCoverageZone: bool
    BasicBlockSize: int
    CoveredByTest: bool
    VisitedByState: bool
    TouchedByState: bool
    ContainsCall: bool
    ContainsThrow: bool
    States: list[int]


@dataclass_json
@dataclass(slots=True)
class GameEdgeLabel(DataClassJsonMixin):
    Token: int


@dataclass_json
@dataclass(slots=True)
class GameMapEdge(DataClassJsonMixin):
    VertexFrom: int
    VertexTo: int
    Label: GameEdgeLabel


@dataclass_json
@dataclass(slots=True)
class GameState(DataClassJsonMixin):
    GraphVertices: list[GameMapVertex]
    States: list[State]
    PathConditionVertices: list[PathConditionVertex]
    Map: list[GameMapEdge]


@dataclass_json
@dataclass(slots=True)
class GameMap(DataClassJsonMixin):
    StepsToPlay: int
    StepsToStart: int
    AssemblyFullName: str
    NameOfObjectToCover: str
    DefaultSearcher: str
    MapName: str


@dataclass(slots=True)
class GameMap2SVM:
    GameMap: GameMap
    SVMInfo: SVMInfo


@dataclass_json
@dataclass(slots=True)
class MoveReward(DataClassJsonMixin):
    ForCoverage: int
    ForVisitedInstructions: int


@dataclass_json
@dataclass(slots=True)
class Reward(DataClassJsonMixin):
    ForMove: MoveReward
    MaxPossibleReward: int
