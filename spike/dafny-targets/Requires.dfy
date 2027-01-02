// A precondition and a `nat` parameter, both proved for verified callers only.
module M {
  function Half(n: nat): nat requires n % 2 == 0 { n / 2 }
}
