// A thin outside caller for one vector kind: JSON in, generated functions, compare. Not a checked front.
using System.Linq;
using System.Text.Json;
using Voice;

public static class RoomPolicyCheck {
  static _ISpeakerTier Tier(JsonElement v) => v.GetString() switch {
    "adult" => SpeakerTier.create_AdultTier(),
    "teen" => SpeakerTier.create_TeenTier(),
    // "restricted" names both the child and unknown tiers; their outputs here are the same.
    "restricted" => SpeakerTier.create_ChildTier(),
    _ => throw new System.Exception($"unknown tier {v}"),
  };

  public static int Main(string[] args) {
    int total = 0, failed = 0;
    foreach (var line in System.IO.File.ReadLines(args[0])) {
      var vector = JsonDocument.Parse(line).RootElement;
      var input = vector.GetProperty("input");
      bool Flag(JsonElement o, string key) => o.GetProperty(key).GetBoolean();
      var p = input.GetProperty("person");
      _IOption<_IPersonEntry> person = p.ValueKind == JsonValueKind.Null
          ? Option<_IPersonEntry>.create_None()
          : Option<_IPersonEntry>.create_Some(PersonEntry.create(
              Flag(p, "enrolled"), Flag(p, "has_role"), Tier(p.GetProperty("role")), Flag(p, "is_child")));
      var room = RoomCfg.create(
          input.GetProperty("room_kind").GetString() switch {
            "private" => RoomKind.create_PrivateRoom(),
            "shared" => RoomKind.create_SharedRoom(),
            var other => throw new System.Exception($"unknown room_kind {other}"),
          },
          Flag(input, "consent") ? RecordingConsent.create_ConsentOn() : RecordingConsent.create_ConsentOff(),
          Flag(input, "has_people"), Tier(input.GetProperty("unknown_ceiling")));
      var turn = RoomTurn.create(
          Flag(input, "recognized"), person, Flag(input, "recording_requested"), Flag(input, "recording_everyone"));
      var ceiling = Voice.__default.RoomSpeakerCeiling(room, turn);
      var want = vector.GetProperty("expected");
      var name = string.Concat(Voice.__default.SpeakerTierName(ceiling).CloneAsArray().Select(r => r.ToString()));
      total++;
      if (name != want.GetProperty("ceiling").GetString()
          || Voice.__default.SpeakerTierRank(ceiling) != want.GetProperty("ceiling_rank").GetInt32()
          || Voice.__default.RoomRecordingActive(room, turn) != want.GetProperty("recording_active").GetBoolean()) {
        failed++;
      }
    }
    System.Console.WriteLine($"room_policy from file inputs: {total} vectors, {failed} failed");
    return total == 0 || failed > 0 ? 1 : 0;
  }
}
