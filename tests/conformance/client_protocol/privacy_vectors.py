"""One list of utterances through two implementations of the spoken privacy phrases: the Python policy
(`onmysayso_memory.memory.Privacy.phrase_mode`, a `\\b` regex) and the server under test. Both must name the same
mode. Against the Python mock this is the policy agreeing with itself; against another core it checks that
core's tokenizer against Python's idea of a word character, which is where a
phrase can be hidden: `private` followed by a punctuation mark Python treats as a boundary but a tokenizer
treats as part of the word is a fail-open for privacy.
"""

# Written with escapes where a character is invisible; each line is one group.
VECTORS = [
    # plain and case
    "hi", "keep this private", "Keep This PRIVATE please", "keep that private", "keep it private", "this is private",
    "privately", "off the record", "OFF THE RECORD", "off  the\trecord", "off the\nrecord", "off the record and private",
    # near misses that must not match
    "privates", "privateer", "off-the-record", "off the-record", "private_", "_private", "private2", "2private", "keepthis private",
    # ASCII and typographic punctuation, spaces
    "(private)", "private.", "private,", "“off the record”", "off the record…", "private—don't", "«private»",
    "keep this private", "off the　record", "off the record", "off the\x85record", "off the\x1frecord",
    # characters that Python treats as boundaries and a naive tokenizer as letters (probes from a review)
    "keep this private।", "off the record،", "private﻿", "\U0001f512️private", "private\u200b", "\u200bprivate",
    "privaté", "priv́ate", "́private", "private‍", "private⃣", "private。", "private，", "private؟",
    "private\U0001f512", "\U0001f512private",
    # symbols and unassigned code points that Python's \w calls boundaries (second set of probes)
    "keep this private\u2122", "private\u2103", "private\u2116", "private\u0378", "private\u1fbf", "private\U0001d6c1",
    "private\u03f6", "private\u218a", "off the record\u2122",
    # letters and digits of other scripts next to a phrase: part of the word, no match
    "privateé", "éprivate", "privateΩ", "жprivate", "私private", "private私", "privateא", "privateا",
    "privateक", "privateก", "private한", "ｐrivate", "private１", "private²", "private\U0001d41a",
    # case folding Python applies to non-ASCII characters
    "keep thiſ private", "Keep this private", "İ keep this private", "keep this prıvate",
]
