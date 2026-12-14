"""Spatial algorithms for small numeric tables."""

from piko.science.spatial import distance, transform
from piko.science.spatial._kdtree import KDTree

__all__ = ["KDTree", "distance", "transform"]
