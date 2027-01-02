# Dialect layers

One file per dialect, same three-column format as `lexicon/eg-pron.tsv`:

    written<TAB>spoken<TAB>alternative

`eg-pron.tsv` is the Cairene base. A dialect file holds only the words whose reading differs
from Cairene, so `load` can stack it on top of the base instead of replacing it.

Every file says in its own header what it changed, how it was produced, and whether a human has
listened to it yet (`status: draft` means nobody has).
