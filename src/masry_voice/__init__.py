"""masry-voice — an open pipeline for Egyptian Arabic narration.

text  ->  numbers spoken out  ->  cut at every numeral, read each alone,
       ->  join with a 30 ms crossfade  ->  per-speaker voices
       ->  ambience and effects underneath  ->  mixed master.
"""
__version__ = "0.1.0"
from .text import normalize
from .script import parse, split_at_numbers
from .render import render_line
from .engines import build as build_engine
from .episode import run
__all__ = ["normalize", "parse", "split_at_numbers", "render_line", "build_engine", "run"]
