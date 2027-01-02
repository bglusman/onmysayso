// A caller outside Dafny breaks both: 7 is odd, -7 is not a nat. Nothing stops either call.
public static class OutsideCaller {
  public static void Main() {
    System.Console.WriteLine($"Half(7) = {M.__default.Half(7)}, Half(-7) = {M.__default.Half(-7)}");
  }
}
