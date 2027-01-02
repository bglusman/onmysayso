// A thin outside caller for one vector kind: JSON in, generated functions, compare. Not a checked front.
// The JDK has no JSON reader, so this one relies on the vectors' fixed compact form and rejects anything else.
import Voice.*;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public class RoomPolicyCheck {
  static final String TIER = "\"(adult|teen|restricted)\"";
  static final String BOOL = "(true|false)";
  static final Pattern LINE = Pattern.compile(
      "\\{\"kind\":\"room_policy\",\"id\":\"\\w+\",\"input\":\\{\"room_kind\":\"(private|shared)\",\"consent\":" + BOOL
      + ",\"has_people\":" + BOOL + ",\"unknown_ceiling\":" + TIER + ",\"recognized\":" + BOOL
      + ",\"person\":(?:null|\\{\"enrolled\":" + BOOL + ",\"has_role\":" + BOOL + ",\"role\":" + TIER
      + ",\"is_child\":" + BOOL + "\\}),\"recording_requested\":" + BOOL + ",\"recording_everyone\":" + BOOL
      + "\\},\"expected\":\\{\"ceiling\":" + TIER + ",\"ceiling_rank\":(\\d+),\"recording_active\":" + BOOL
      + "\\}\\}");

  // "restricted" names both the child and unknown tiers; their outputs here are the same.
  static SpeakerTier tier(String name) {
    return name.equals("adult") ? SpeakerTier.create_AdultTier()
        : name.equals("teen") ? SpeakerTier.create_TeenTier() : SpeakerTier.create_ChildTier();
  }

  static boolean flag(Matcher m, int group) {
    return Boolean.parseBoolean(m.group(group));
  }

  public static void main(String[] args) throws Exception {
    int total = 0, failed = 0;
    for (String line : java.nio.file.Files.readAllLines(java.nio.file.Path.of(args[0]))) {
      Matcher m = LINE.matcher(line);
      if (!m.matches()) throw new IllegalArgumentException("unexpected vector: " + line);
      Option<PersonEntry> person = m.group(6) == null
          ? Option.<PersonEntry>create_None(PersonEntry._typeDescriptor())
          : Option.<PersonEntry>create_Some(PersonEntry._typeDescriptor(),
              PersonEntry.create(flag(m, 6), flag(m, 7), tier(m.group(8)), flag(m, 9)));
      RoomCfg room = RoomCfg.create(
          m.group(1).equals("private") ? RoomKind.create_PrivateRoom() : RoomKind.create_SharedRoom(),
          flag(m, 2) ? RecordingConsent.create_ConsentOn() : RecordingConsent.create_ConsentOff(),
          flag(m, 3), tier(m.group(4)));
      RoomTurn turn = RoomTurn.create(flag(m, 5), person, flag(m, 10), flag(m, 11));
      SpeakerTier ceiling = Voice.__default.RoomSpeakerCeiling(room, turn);
      total++;
      if (!Voice.__default.SpeakerTierName(ceiling).verbatimString().equals(m.group(12))
          || Voice.__default.SpeakerTierRank(ceiling).intValue() != Integer.parseInt(m.group(13))
          || Voice.__default.RoomRecordingActive(room, turn) != flag(m, 14)) {
        failed++;
      }
    }
    System.out.println("room_policy from file inputs: " + total + " vectors, " + failed + " failed");
    if (total == 0 || failed > 0) System.exit(1);
  }
}
