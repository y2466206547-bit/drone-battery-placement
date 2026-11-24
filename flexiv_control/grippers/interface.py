from abc import ABC, abstractmethod


class GripperInterface(ABC):
    """Normalized opening: 0 closed, 1 open. Connecting never activates/moves."""

    @abstractmethod
    def connect(self):
        pass

    @abstractmethod
    def disconnect(self):
        pass

    @abstractmethod
    def get_state(self):
        pass

    @abstractmethod
    def move_state(self, state, **kwargs):
        pass

    @abstractmethod
    def stop(self):
        pass

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.disconnect()
