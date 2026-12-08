from abc import ABC, abstractmethod


class GameInterruptedError(Exception, ABC):
    """Game was unexpectedly interrupted due to external reasons"""

    @property
    @abstractmethod
    def desc(self) -> str: ...


class ProcessStoppedError(GameInterruptedError):
    """SVM's process unexpectedly stopped"""

    @property
    def desc(self) -> str:
        return "SVM's process unexpectedly stopped"


class ConnectionLostError(GameInterruptedError):
    """Connection to SVM was lost"""

    @property
    def desc(self) -> str:
        return "Connection to SVM was lost"


class ProtocolVersionMismatchError(GameInterruptedError):
    """The game server speaks a protocol version the client does not"""

    @property
    def desc(self) -> str:
        return "the game server speaks an incompatible protocol version"
