from abc import ABC, abstractmethod


class BaseAgent(ABC):
    @abstractmethod
    def select_action(self, state) -> int:
        raise NotImplementedError

    @abstractmethod
    def update(self, transition, done) -> None:
        raise NotImplementedError

    @abstractmethod
    def save(self, path) -> None:
        raise NotImplementedError

    @abstractmethod
    def load(self, path) -> None:
        raise NotImplementedError