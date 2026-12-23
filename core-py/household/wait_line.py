"""One short line the core says itself when a tool is slow and nothing has been said yet in the turn.

A small local model often calls its tools without a word first, so a request that takes a while was met with silence. The
brain's event loop says one of these lines (see ``HouseholdBrain.reply``): after ``wait_line_after_s`` of a tool running, or at
once when a program starts a sleep at least that long. Nothing here looks at the request, the tool or the program, and a line
says nothing about what is being done or whether it worked.
"""

DEFAULT_AFTER_S = 1.0
# Three words or more: shorter pieces are not spoken early by a voice client that treats the line as ordinary reply text.
LINES = ("Okay, working on that.", "Okay, give me a moment.", "One moment, please.")
