#!/usr/bin/env bash
# Launch the Gambit Play Bots auto-player with the project's virtualenv.
# Examples:
#   ./run_bot.sh --inspect
#   ./run_bot.sh --dry-run --url https://www.gambit.example/play-bots
#   ./run_bot.sh --live --bot-type calling_station
set -euo pipefail
cd "$(dirname "$0")"
# shellcheck disable=SC1091
source venv/bin/activate
exec python -m bot.autoplayer "$@"
