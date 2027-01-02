# Dialect layers

One file per dialect, same three-column format as `lexicon/eg-pron.tsv`:

    written<TAB>spoken<TAB>alternative

`eg-pron.tsv` is the Cairene base. A dialect file holds only the words whose reading differs
from Cairene, so `load` stacks it on top of the base instead of replacing it:

    lexicon.load(dialect="saidi")            # the dictionary, with the Saidi readings on top
    masry-voice say --text "..." --dialect saidi

`load(path)` still replaces the whole stack, which is what `--lexicon` does.

Every file says in its own header what it changed, how it was produced, and whether a human has
listened to it yet (`status: draft` means nobody has).
