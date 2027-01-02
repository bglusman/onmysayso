#!/usr/bin/env bash
# Spike: translate spec/dafny to C# and Java, build both, compare with spec/vectors. Nothing is written inside the repo.
#   spike/dafny-targets/build.sh <build directory outside the repo>
# Needs dafny (spec/dafny/VERSION), a .NET 8 SDK and a JDK; set DOTNET and JAVA_HOME if they are not on PATH.
# Proofs are spec/check's job, not this script's.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
spec="$here/../../spec"
out="${1:?usage: build.sh <build directory>}"
mkdir -p "$out"
out="$(cd "$out" && pwd)"
dotnet="${DOTNET:-dotnet}"
javac="${JAVA_HOME:+$JAVA_HOME/bin/}javac"
java="${JAVA_HOME:+$JAVA_HOME/bin/}java"
export DOTNET_CLI_HOME="$out/dotnet-home" NUGET_PACKAGES="$out/nuget" DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1
rm -rf "$out/cs" "$out/java" "$out/requires"

translate() { # <language> <source.dfy> <output>; the caller verifies Requires.dfy, spec/check verifies the model
  dafny translate "$1" --no-verify --include-runtime --output "$3" "$2" >/dev/null
}
csbuild() { # <directory> <startup class> <source file>...
  local dir="$1" start="$2"
  shift 2
  mkdir -p "$dir"
  cp "$@" "$dir/"
  cat >"$dir/spike.csproj" <<XML
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net8.0</TargetFramework><StartupObject>$start</StartupObject></PropertyGroup>
</Project>
XML
  (cd "$dir" && "$dotnet" build -c Release -o bin/out spike.csproj >build.log) || { cat "$dir/build.log" >&2; exit 1; }
}
javabuild() { # <generated source directory> <class directory> <extra source>...
  local src="$1" classes="$2"
  shift 2
  mkdir -p "$classes"
  # Dafny 4.11.0 writes a bare @Override. The model's `datatype Override` (ZoneIsolation.dfy) hides java.lang.Override,
  # so the Java build fails unless the generated sources are edited like this.
  find "$src" -name '*.java' -exec perl -pi -e 's/\@Override\b/\@java.lang.Override/g' {} +
  find "$src" -name '*.java' >"$classes/sources"
  "$javac" -nowarn -d "$classes" @"$classes/sources" "$@"
}
same() { # <file of vectors>: the generator's output is exactly the committed vectors, order aside
  LC_ALL=C sort "$1" | cmp - "$out/committed.sorted"
}
cat "$spec"/vectors/*.jsonl | LC_ALL=C sort >"$out/committed.sorted"

translate cs "$spec/dafny/Main.dfy" "$out/cs/gen/Main"
translate java "$spec/dafny/Main.dfy" "$out/java/gen/Main"

csbuild "$out/cs/vectors" __CallToMain "$out/cs/gen/Main.cs"
"$dotnet" "$out/cs/vectors/bin/out/spike.dll" >"$out/cs/all.jsonl"
same "$out/cs/all.jsonl"
echo "C#: the generator reproduces all $(wc -l <"$out/cs/all.jsonl" | tr -d ' ') committed vectors"
csbuild "$out/cs/room" RoomPolicyCheck "$out/cs/gen/Main.cs" "$here/RoomPolicy.cs"
"$dotnet" "$out/cs/room/bin/out/spike.dll" "$spec/vectors/room_policy.jsonl"

javabuild "$out/java/gen/Main-java" "$out/java/classes" "$here/RoomPolicyCheck.java"
"$java" -Dstdout.encoding=UTF-8 -cp "$out/java/classes" Main >"$out/java/all.jsonl"
same "$out/java/all.jsonl"
echo "Java: the generator reproduces all $(wc -l <"$out/java/all.jsonl" | tr -d ' ') committed vectors"
"$java" -cp "$out/java/classes" RoomPolicyCheck "$spec/vectors/room_policy.jsonl"

dafny verify "$here/Requires.dfy"
translate cs "$here/Requires.dfy" "$out/requires/cs/Requires"
translate java "$here/Requires.dfy" "$out/requires/java/Requires"
csbuild "$out/requires/run" OutsideCaller "$out/requires/cs/Requires.cs" "$here/OutsideCaller.cs"
javabuild "$out/requires/java/Requires-java" "$out/requires/classes" "$here/OutsideCaller.java"
echo "C# outside caller:   $("$dotnet" "$out/requires/run/bin/out/spike.dll")"
echo "Java outside caller: $("$java" -cp "$out/requires/classes" OutsideCaller)"
