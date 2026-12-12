from typing import Any, overload

from . import _Like, _Shape, ndarray

type _Seed = int | float | str | bytes | bytearray | None

class Generator:
    def __init__(self, seed: _Seed = None) -> None: ...
    @overload
    def uniform(
        self, low: float = 0.0, high: float = 1.0, size: None = None
    ) -> float: ...
    @overload
    def uniform(
        self, low: float = 0.0, high: float = 1.0, *, size: _Shape
    ) -> ndarray: ...
    @overload
    def uniform(self, low: float, high: float, size: _Shape) -> ndarray: ...
    @overload
    def uniform(
        self, low: float = 0.0, high: float = 1.0, size: _Shape | None = None
    ) -> float | ndarray: ...
    @overload
    def normal(
        self, loc: float = 0.0, scale: float = 1.0, size: None = None
    ) -> float: ...
    @overload
    def normal(
        self, loc: float = 0.0, scale: float = 1.0, *, size: _Shape
    ) -> ndarray: ...
    @overload
    def normal(self, loc: float, scale: float, size: _Shape) -> ndarray: ...
    @overload
    def normal(
        self, loc: float = 0.0, scale: float = 1.0, size: _Shape | None = None
    ) -> float | ndarray: ...
    @overload
    def integers(
        self, low: int, high: int | None = None, size: None = None
    ) -> int: ...
    @overload
    def integers(
        self, low: int, high: int | None = None, *, size: _Shape
    ) -> ndarray: ...
    @overload
    def integers(
        self, low: int, high: int | None, size: _Shape
    ) -> ndarray: ...
    @overload
    def integers(
        self, low: int, high: int | None = None, size: _Shape | None = None
    ) -> int | ndarray: ...
    @overload
    def random(self, size: None = None) -> float: ...
    @overload
    def random(self, size: _Shape) -> ndarray: ...
    @overload
    def random(self, size: _Shape | None = None) -> float | ndarray: ...
    @overload
    def standard_normal(self, size: None = None) -> float: ...
    @overload
    def standard_normal(self, size: _Shape) -> ndarray: ...
    @overload
    def standard_normal(
        self, size: _Shape | None = None
    ) -> float | ndarray: ...
    @overload
    def choice(
        self,
        a: _Like,
        size: None = None,
        replace: bool = True,
        p: _Like = None,
    ) -> Any: ...
    @overload
    def choice(
        self, a: _Like, size: _Shape, replace: bool = True, p: _Like = None
    ) -> ndarray: ...
    @overload
    def choice(
        self,
        a: _Like,
        size: _Shape | None = None,
        replace: bool = True,
        p: _Like = None,
    ) -> Any | ndarray: ...
    def dirichlet(
        self, alpha: _Like, size: _Shape | None = None
    ) -> ndarray: ...

class RandomState(Generator):
    randint = Generator.integers
    random_sample = Generator.random
    def seed(self, seed: _Seed = None) -> None: ...
    @overload
    def rand(self) -> float: ...
    @overload
    def rand(self, first: int, /, *shape: int) -> ndarray: ...
    @overload
    def randn(self) -> float: ...
    @overload
    def randn(self, first: int, /, *shape: int) -> ndarray: ...

def default_rng(seed: _Seed = None) -> Generator: ...

_rng: RandomState
seed = _rng.seed
random = _rng.random
random_sample = _rng.random_sample
normal = _rng.normal
uniform = _rng.uniform
randint = _rng.randint
choice = _rng.choice
dirichlet = _rng.dirichlet
standard_normal = _rng.standard_normal
rand = _rng.rand
randn = _rng.randn
