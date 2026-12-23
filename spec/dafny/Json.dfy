// Minimal JSON text helpers for the vector generators. Output only: nothing here parses.
// Strings are Dafny `string` (sequences of char); every string the generators emit is ASCII without quotes or
// backslashes, which `Quote` asserts by construction (it escapes nothing, so callers must not pass such characters).
module Json {
  function Digit(d: nat): char requires d < 10 { (('0' as int) + d) as char }

  // Decimal text of a natural number.
  function NatToString(n: nat): string
    decreases n
  {
    if n < 10 then [Digit(n)] else NatToString(n / 10) + [Digit(n % 10)]
  }

  function IntToString(i: int): string {
    if i < 0 then "-" + NatToString(-i) else NatToString(i)
  }

  // Characters that need no escape in a JSON string. Everything the generators emit is plain ASCII.
  predicate PlainChar(c: char) { c != '"' && c != '\\' && (' ' <= c <= '~') }
  predicate Plain(s: string) { forall i :: 0 <= i < |s| ==> PlainChar(s[i]) }

  // Total escaping: quote and backslash get a backslash, any other non-printable character becomes '?'.
  // (The generators never produce such characters; totality just keeps the vector code free of side conditions.)
  function EscapeChar(c: char): string {
    if c == '"' then "\\\"" else if c == '\\' then "\\\\" else if PlainChar(c) then [c] else "?"
  }

  function Escape(s: string): string decreases |s| {
    if |s| == 0 then "" else EscapeChar(s[0]) + Escape(s[1..])
  }

  function Quote(s: string): string { "\"" + Escape(s) + "\"" }

  // A fixed prefix with a number appended, e.g. Id("zr_ex1_", 7) == "zr_ex1_7".
  function Id(prefix: string, n: nat): string { prefix + NatToString(n) }

  function Bool(b: bool): string { if b then "true" else "false" }

  function Join(parts: seq<string>, sep: string): string
    decreases |parts|
  {
    if |parts| == 0 then ""
    else if |parts| == 1 then parts[0]
    else parts[0] + sep + Join(parts[1..], sep)
  }

  function Arr(items: seq<string>): string { "[" + Join(items, ",") + "]" }

  // A key/value pair; the value is already JSON text.
  function Field(key: string, value: string): string { Quote(key) + ":" + value }

  function Obj(fields: seq<string>): string { "{" + Join(fields, ",") + "}" }

  function QuoteAll(items: seq<string>): seq<string>
  { seq(|items|, i requires 0 <= i < |items| => Quote(items[i])) }

  function Null(): string { "null" }

  // Sanity: the helpers produce what the runners expect.
  lemma JsonSmoke()
    ensures NatToString(1005) == "1005"
    ensures Obj([Field("a", "1"), Field("b", Bool(true))]) == "{\"a\":1,\"b\":true}"
    ensures Arr([Quote("x"), Quote("y")]) == "[\"x\",\"y\"]"
  {
  }
}
