#!/usr/bin/env bash
set -euo pipefail

# Deterministic unsigned / ad-hoc-signed IPA packager & verifier for Local Typeless.
# Default mode applies ad-hoc signing (`codesign -s -`) with Target entitlements embedded
# so TrollStore preserves `increased-memory-limit` & App Groups, while SideStore, AltStore,
# Feather, and Sideloadly cleanly replace the signature during user re-signing.
# Pass `--no-adhoc-sign` to skip ad-hoc signing and strip `_CodeSignature`.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

APP_PATH=""
VERSION=""
OUT_DIR="$REPO_ROOT/build"
ENTITLEMENTS_DIR="$REPO_ROOT/App/Config"
ADHOC_SIGN=1

usage() {
  cat <<EOF
Usage: $(basename "$0") --app <path/to/LocalTypeless.app> [options]

Options:
  --app <path>              Path to built LocalTypeless.app (required)
  --version <ver>           Version string for output filename (default: CFBundleShortVersionString)
  --out-dir <dir>           Output directory (default: ./build)
  --entitlements-dir <dir>  Directory containing *.entitlements (default: ./App/Config)
  --no-adhoc-sign           Produce strictly unsigned payload (no ad-hoc signature)
  -h, --help                Show this help
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --app)
      APP_PATH="$2"
      shift 2
      ;;
    --version)
      VERSION="$2"
      shift 2
      ;;
    --out-dir)
      OUT_DIR="$2"
      shift 2
      ;;
    --entitlements-dir)
      ENTITLEMENTS_DIR="$2"
      shift 2
      ;;
    --no-adhoc-sign)
      ADHOC_SIGN=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [ -z "$APP_PATH" ] || [ ! -d "$APP_PATH" ]; then
  echo "ERROR: --app must point to an existing .app bundle directory (got: '$APP_PATH')" >&2
  exit 1
fi

PLIST_BUDDY="/usr/libexec/PlistBuddy"
if [ ! -x "$PLIST_BUDDY" ]; then
  echo "ERROR: $PLIST_BUDDY not found (macOS is required to package and verify IPAs)." >&2
  exit 1
fi

if [ -z "$VERSION" ]; then
  VERSION="$("$PLIST_BUDDY" -c "Print :CFBundleShortVersionString" "$APP_PATH/Info.plist")"
fi

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/localtypeless-ipa.XXXXXX")"
cleanup() {
  rm -rf "$STAGE_DIR"
}
trap cleanup EXIT

PAYLOAD_DIR="$STAGE_DIR/Payload"
STAGED_APP="$PAYLOAD_DIR/LocalTypeless.app"
mkdir -p "$PAYLOAD_DIR"

echo "==> Staging app bundle into $STAGED_APP"
ditto "$APP_PATH" "$STAGED_APP"

# Remove accidental signing residue / Finder metadata.
find "$STAGED_APP" \( -name ".DS_Store" -o -name "._*" -o -name "*.mobileprovision" -o -name "*.provisionprofile" \) -delete
find "$STAGED_APP" -name "_CodeSignature" -type d -prune -exec rm -rf {} +

echo "==> Verifying bundle structure and Info.plist metadata"
require_plist_key() {
  local plist="$1"
  local key="$2"
  local expected="${3:-}"
  local actual
  if ! actual="$("$PLIST_BUDDY" -c "Print :$key" "$plist" 2>/dev/null)"; then
    echo "ERROR: Missing key '$key' in $plist" >&2
    exit 1
  fi
  if [ -n "$expected" ] && [ "$actual" != "$expected" ]; then
    echo "ERROR: Expected '$key' == '$expected' in $plist, got '$actual'" >&2
    exit 1
  fi
  echo "    [ok] $(basename "$(dirname "$plist")")/$key = $actual"
}

APP_PLIST="$STAGED_APP/Info.plist"
KB_APPEX="$STAGED_APP/PlugIns/LocalTypelessKeyboard.appex"
WG_APPEX="$STAGED_APP/PlugIns/LocalTypelessWidgets.appex"

for req in "$STAGED_APP/LocalTypeless" "$APP_PLIST" "$KB_APPEX/LocalTypelessKeyboard" "$KB_APPEX/Info.plist" "$WG_APPEX/LocalTypelessWidgets" "$WG_APPEX/Info.plist"; do
  if [ ! -e "$req" ]; then
    echo "ERROR: Required bundle artifact missing: $req" >&2
    exit 1
  fi
done

require_plist_key "$APP_PLIST" "CFBundleIdentifier"
require_plist_key "$APP_PLIST" "CFBundleShortVersionString"
require_plist_key "$APP_PLIST" "CFBundleVersion"
require_plist_key "$APP_PLIST" "MinimumOSVersion"
require_plist_key "$APP_PLIST" "NSSupportsLiveActivities" "true"
require_plist_key "$APP_PLIST" "NSMicrophoneUsageDescription"

MIN_OS="$("$PLIST_BUDDY" -c "Print :MinimumOSVersion" "$APP_PLIST")"
MIN_MAJOR="${MIN_OS%%.*}"
if [ "$MIN_MAJOR" -lt 27 ]; then
  echo "ERROR: MinimumOSVersion must be >= 27.0 for CoreAI (got: $MIN_OS)" >&2
  exit 1
fi

BG_MODES="$("$PLIST_BUDDY" -c "Print :UIBackgroundModes" "$APP_PLIST" 2>/dev/null || true)"
if ! echo "$BG_MODES" | grep -q "audio"; then
  echo "ERROR: UIBackgroundModes must include 'audio' in $APP_PLIST" >&2
  exit 1
fi
echo "    [ok] UIBackgroundModes includes audio"

require_plist_key "$KB_APPEX/Info.plist" "NSExtension:NSExtensionPointIdentifier" "com.apple.keyboard-service"
require_plist_key "$KB_APPEX/Info.plist" "NSExtension:NSExtensionAttributes:RequestsOpenAccess" "true"
require_plist_key "$WG_APPEX/Info.plist" "NSExtension:NSExtensionPointIdentifier" "com.apple.widgetkit-extension"

# Ensure no unexpected extra .appex plugins crept in (keep <= 3 App IDs for free Apple IDs).
APPEX_COUNT="$(find "$STAGED_APP/PlugIns" -maxdepth 1 -name "*.appex" -type d | wc -l | tr -d ' ')"
if [ "$APPEX_COUNT" -ne 2 ]; then
  echo "ERROR: Expected exactly 2 app extensions (Keyboard + Widgets), found $APPEX_COUNT" >&2
  exit 1
fi
echo "    [ok] Extension count = $APPEX_COUNT (3 total App IDs incl. main app)"

echo "==> Checking linked libraries with otool -L"
check_binary_links() {
  local bin="$1"
  local is_ext="$2"
  local libs
  libs="$(otool -L "$bin" | tail -n +2 | awk '{print $1}')"
  echo "    --- $(basename "$bin") ---"
  echo "$libs" | sed 's/^/        /'

  local bad_pattern="AppleNeuralEngine\.framework|MLCompute\.framework|IOKit\.framework|/System/Library/PrivateFrameworks/"
  if echo "$libs" | grep -Eq "$bad_pattern"; then
    echo "ERROR: Forbidden private framework reference found in $bin:" >&2
    echo "$libs" | grep -E "$bad_pattern" >&2
    exit 1
  fi

  if [ "$is_ext" = "1" ]; then
    local ext_forbidden="CoreAI\.framework|CoreML\.framework|AVFoundation\.framework|AVFAudio\.framework"
    if echo "$libs" | grep -Eq "$ext_forbidden"; then
      echo "ERROR: Extension $bin must not link ML/audio frameworks:" >&2
      echo "$libs" | grep -E "$ext_forbidden" >&2
      exit 1
    fi
  fi
}

check_binary_links "$STAGED_APP/LocalTypeless" 0
check_binary_links "$KB_APPEX/LocalTypelessKeyboard" 1
check_binary_links "$WG_APPEX/LocalTypelessWidgets" 1

if [ "$ADHOC_SIGN" -eq 1 ]; then
  echo "==> Applying ad-hoc signatures with embedded entitlements (inner-to-outer)"
  if [ -d "$STAGED_APP/Frameworks" ]; then
    find "$STAGED_APP/Frameworks" -maxdepth 1 \( -name "*.framework" -o -name "*.dylib" \) | LC_ALL=C sort | while IFS= read -r fw; do
      codesign --force --sign - --timestamp=none "$fw"
    done
  fi

  KB_ENT="$ENTITLEMENTS_DIR/Keyboard.entitlements"
  WG_ENT="$ENTITLEMENTS_DIR/Widgets.entitlements"
  APP_ENT="$ENTITLEMENTS_DIR/LocalTypeless.entitlements"

  for ent in "$KB_ENT" "$WG_ENT" "$APP_ENT"; do
    if [ ! -f "$ent" ]; then
      echo "ERROR: Entitlements file missing: $ent" >&2
      exit 1
    fi
  done

  codesign --force --sign - --timestamp=none --entitlements "$KB_ENT" "$KB_APPEX"
  codesign --force --sign - --timestamp=none --entitlements "$WG_ENT" "$WG_APPEX"
  codesign --force --sign - --timestamp=none --entitlements "$APP_ENT" "$STAGED_APP"

  echo "==> Verifying embedded entitlements"
  codesign -d --entitlements :- "$STAGED_APP" 2>/dev/null | sed 's/^/    /'
  codesign --verify --deep --strict "$STAGED_APP"
  echo "    [ok] Ad-hoc signature verified"
else
  echo "==> Skipping ad-hoc signing (--no-adhoc-sign specified)"
fi

echo "==> Normalizing timestamps for deterministic archive"
TZ=UTC find "$PAYLOAD_DIR" -exec touch -h -t 202601010000.00 {} +

IPA_NAME="LocalTypeless-${VERSION}-unsigned.ipa"
IPA_PATH="$OUT_DIR/$IPA_NAME"
SHA_PATH="${IPA_PATH}.sha256"

rm -f "$IPA_PATH" "$SHA_PATH"

echo "==> Packing $IPA_PATH"
(
  cd "$STAGE_DIR"
  find Payload -print | LC_ALL=C sort | zip -y -X -q -@ "$IPA_PATH"
)

(
  cd "$OUT_DIR"
  shasum -a 256 "$IPA_NAME" > "${IPA_NAME}.sha256"
)

IPA_BYTES="$(wc -c < "$IPA_PATH" | tr -d ' ')"
echo "==> Done"
echo "    IPA:    $IPA_PATH ($IPA_BYTES bytes)"
echo "    SHA256: $(cat "$SHA_PATH")"
