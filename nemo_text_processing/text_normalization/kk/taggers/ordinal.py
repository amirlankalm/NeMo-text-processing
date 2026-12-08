# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_SIGMA, GraphFst
from nemo_text_processing.text_normalization.en.utils import load_labels
from nemo_text_processing.text_normalization.kk.utils import get_abs_path

# Ordinal suffixes as they are written after the digits, in full ("5-інші") or short ("5-ші").
WRITTEN_SUFFIXES = ("ыншы", "інші", "ншы", "нші", "сыншы", "шы", "ші")

KAZAKH_LOWER = pynini.union(*"аәбвгғдеёжзийкқлмнңоөпрстуұүфхһцчшщъыіьэюя")

# Suffixes that make an adjective from a noun, e.g. "5 жылдық" (five-year), where the number is a cardinal.
ADJECTIVE_SUFFIXES = ("лық", "лік", "дық", "дік", "тық", "тік")


class OrdinalFst(GraphFst):
    """
    Finite state transducer for classifying ordinals, e.g.
        5-ші -> ordinal { integer: "бесінші" }
        40-ыншы -> ordinal { integer: "қырқыншы" }

    The ordinal suffix is added to the last number word, e.g. 21-ші -> "жиырма бірінші".
    A written suffix is only accepted if the ordinal ends with it, e.g. "5-ші" and "6-шы", but not "5-шы".

    In the spelling rules the hyphen also stands for a dropped ordinal suffix before a noun,
    e.g. 5-сынып -> "бесінші сынып", 2018-жылы -> "екі мың он сегізінші жылы". `with_noun` reads these
    for the nouns in data/ordinal_nouns.tsv, so that other words after a hyphen, e.g. "5-тік" (five-point),
    are not read as ordinals.

    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple options (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, deterministic: bool = True):
        super().__init__(name="ordinal", kind="classify", deterministic=deterministic)

        ordinals = load_labels(get_abs_path("data/numbers/ordinals.tsv"))
        # The last number word starts the number or follows a space.
        before_last_word = pynini.closure(NEMO_SIGMA + " ", 0, 1)

        to_ordinal = pynini.union(*[pynini.cross(word, ordinal) for word, ordinal in ordinals])
        ordinal_graph = cardinal.graph @ (before_last_word + to_ordinal)

        with_suffix = []
        for word, ordinal in ordinals:
            suffixes = [suffix for suffix in WRITTEN_SUFFIXES if ordinal.endswith(suffix)]
            with_suffix.append(before_last_word + pynini.cross(word + "|" + pynini.union(*suffixes), ordinal))
        written_suffix = pynini.cross("-", "|") + pynini.union(*WRITTEN_SUFFIXES)
        suffix_graph = (cardinal.graph + written_suffix) @ pynini.union(*with_suffix)

        self.fst = self.add_tokens(self._integer(suffix_graph)).optimize()

        nouns = pynini.union(*[row[0] for row in load_labels(get_abs_path("data/ordinal_nouns.tsv"))])
        adjective = pynini.union(*ADJECTIVE_SUFFIXES) + pynini.closure(KAZAKH_LOWER)
        noun = nouns + (pynini.closure(KAZAKH_LOWER) - adjective)
        number = self.add_tokens(self._integer(ordinal_graph))
        self.with_noun = (number + pynini.cross("-", " } tokens { name: \"") + noun + pynutil.insert("\"")).optimize()

    def _integer(self, graph: "pynini.FstLike") -> "pynini.FstLike":
        return pynutil.insert("integer: \"") + graph + pynutil.insert("\"")
