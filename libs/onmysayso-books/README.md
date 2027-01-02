# onmysayso-books

Reads an EPUB aloud into a private audiobook with an exact map between text and time, and keeps the reading place in step with
KOReader. Does not import the core; the core does not name it.

- `inspect BOOK`: chapters, what is skipped, and how long it takes.
- `make BOOK --out DIR --tts-host HOST --tts-port PORT`: one sound file per chapter and `map.jsonl`, over a Wyoming voice server; it goes
  on where it stopped. Useful: `--chapters 1-3`, `--from-percent P` or `--from-place`, `--pronunciation FILE` (`word = say it like this`).
- `where MAP (--second S | --percent P | --chapter C | --phrase TEXT | --from-place)`: from time to text and back.
- `place check|get|put BOOK --server URL --user NAME --password-env VAR`: KOReader's sync protocol, which Booklore serves under
  `/api/koreader`. `--help` of each command has the rest.

## The reading place
- Both sides need the very same file: KOReader knows a book by a hash of its bytes.
- `put` reads the server first and does not go back without `--back` or `--force`. That another device moved it
  meanwhile is only noticed with `--before`.
- When KOReader's position does not fit the text, the percentage is used, and reading starts a few sentences earlier. Positions count
  the characters of the file as written. KOReader may collapse white space, so a place can be a few characters off (not tried yet).
- `ReadingSession` takes a `ResolvedPlace` and always keeps `expected_file_id` (from `resolved.book_file_id` or the explicit argument).
  It compares the server with the resolved web place, and refuses to write while reading is still behind KOReader's place.
- For a book with only KOReader's percentage, the web place is not written until reading finishes the sentence covering that percentage
  (reaching the next sentence, or the end of the final sentence).

## Safety
- Standard library only for reading; limits on size and ratio, no paths out of the book, no external entities. Files are private (0600).
- What leaves the machine: the text to the voice server you name, and with `place` the file's hash and position to the server you name.
  Passwords come from an environment variable and are in no message. Plain http only to this machine or a private address.

## Standalone
`git sparse-checkout set libs/onmysayso-books libs/onmysayso-client libs/onmysayso-protocol libs/onmysayso-voice libs/onmysayso-providers`,
then `uv run --package onmysayso-books pytest libs/onmysayso-books/tests`.

## Sources (`sources.py`)
`BookSource` is the one interface: `books`, `find`, `reading`, `fetch`, and `place` (where to start, and saving what was heard).
`BookloreSource`, `OpdsSource`, `CalibreSource` and `FolderSource` implement it; `KoreaderPlaces` puts a KOReader sync login's place before theirs; `Library` combines them. To add another, subclass `BookSource`
(or the base that keeps places in SaySo's own file) and add it in `wiring.open_shelves`. The core's settings are in `core-py/README.md`.
