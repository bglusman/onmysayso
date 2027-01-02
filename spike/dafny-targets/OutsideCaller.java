// A caller outside Dafny breaks both: 7 is odd, -7 is not a nat. Nothing stops either call.
import java.math.BigInteger;

public class OutsideCaller {
  public static void main(String[] args) {
    System.out.println("Half(7) = " + M.__default.Half(BigInteger.valueOf(7))
        + ", Half(-7) = " + M.__default.Half(BigInteger.valueOf(-7)));
  }
}
