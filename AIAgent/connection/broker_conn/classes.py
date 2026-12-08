from dataclasses import dataclass
from typing import TypeAlias

from common.typealias import SVMName
from dataclasses_json import DataClassJsonMixin, dataclass_json

WSUrl: TypeAlias = str


@dataclass_json
@dataclass(slots=True, frozen=True)
class ServerInstanceInfo(DataClassJsonMixin):
    svm_name: SVMName
    port: int
    ws_url: WSUrl
    pid: int | None
