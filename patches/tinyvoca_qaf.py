
# ---- appended by masry-voice: one qaf, and no phonemes the corpus cannot teach ----
# Measured on our 19.45 h corpus: the Egyptian front end emits q for 25% of the clips that contain
# ق and ʔ for the other 75%, which leaves q at 0.16% of all phonemes. A 5.7M model cannot learn a
# phoneme it sees that rarely, and q is exactly what sits inside القطب, one of the words that came
# out garbled. Cairene Arabic has no q at all, so map it to the glottal stop the model has 40k
# examples of. TINY_VOCA_QAF=g gives the Upper Egyptian g instead (8.7k examples).
# p appears once and v 23 times in the whole corpus: Egyptian Arabic has neither, so map them to
# the nearest native sounds unless TINY_VOCA_KEEP_LOAN=1 asks to keep them for English words.
import os as _os

_qaf_original_phonemize = phonemize


def _masry_rewrite(symbols):
    qaf = _os.environ.get("TINY_VOCA_QAF", "ʔ")
    if qaf not in SYMBOL_TO_ID:                      # the inventory spells g as ɡ (U+0261)
        qaf = "ɡ" if qaf == "g" and "ɡ" in SYMBOL_TO_ID else "ʔ"
    keep_loans = _os.environ.get("TINY_VOCA_KEEP_LOAN", "0") == "1"
    out = []
    for s in symbols:
        if s == "q":
            out.append(qaf)
        elif s == "p" and not keep_loans:
            out.append("b")
        elif s == "v" and not keep_loans:
            out.append("f")
        else:
            out.append(s)
    return tuple(out)


def phonemize(text, addressee=None):
    result = _qaf_original_phonemize(text, addressee)
    symbols = _masry_rewrite(result.symbols)
    if symbols == tuple(result.symbols):
        return result
    return Phonemized(symbols, tuple(SYMBOL_TO_ID[s] for s in symbols),
                      result.stress, result.unknown, result.optional, result.diacritized)
