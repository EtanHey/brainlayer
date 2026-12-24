# Alert relay (`com.etanhey.brainlayer-alert-relay`)

One hub Mac reads the BrainBar badge of every configured Mac every two minutes and tells the people
in charge what changed: one entry in a text file they already read, and one webhook POST that wakes
whoever is on call. No model is involved. Source: `scripts/fleet/alert_relay.py`, standard library
only; it never opens a database.

It is separate from the [health relay](health-relay.md), which confirms critical faults over several
five-minute readings, also watches the watcher and job files, and escalates after 30 minutes.

## What it says, and when

| What a Mac's badge shows | What the relay does |
|---|---|
| A new critical alert, or a warning that turned critical | Told on the first pass that sees it |
| A new warning | Told once it has lasted 10 minutes |
| A critical alert that stays | Repeated every 2 hours |
| An alert that went away, or eased to a warning | Told after it has stayed that way for 30 minutes |
| Only the message text changed | Nothing |

The half hour before "cleared" is what keeps a flapping alert to one report, and it means the last
word about an alert that is still red is never "cleared".

What the relay cannot see is a critical alert too, and clears nothing:

| Code | Meaning |
|---|---|
| `relay_unreachable` | No answer over ssh for 10 minutes. Time the hub itself slept does not count |
| `relay_badge_stale` | The badge is over 10 minutes old, or dated in the future |
| `relay_badge_missing`, `relay_badge_unreadable`, `relay_badge_unknown_schema` | The file is gone, damaged, or a shape this relay does not know |
| `relay_red_unexplained`, `relay_unnamed_alert` | The badge is red but names no critical alert, or an alert has no usable code |
| `relay_inbox_failing`, `relay_webhook_failing` | One output has failed for 10 minutes. The other one says so |
| `relay_state_lost`, `relay_state_unwritable` | The relay's memory was damaged (current alerts are repeated), or cannot be saved (it speaks on one pass per half hour) |

A Mac that has just started or woken gets 10 minutes before its badge counts as stale or missing.

## Outputs

- **Text file.** One entry per pass at most, for all Macs together, in one append under a file lock.
  The file is never created: a missing file is a failure, not a fresh start.
- **Webhook.** The body holds only Mac labels, alert codes and counts. It never holds message text.
  Only a 2xx answer counts as delivered; redirects are refused.

Each output is retried on every pass until it takes what it is owed. A crash between sending and
saving can repeat an entry; it does not lose one.

## Install

1. Copy `alert_relay.py` to a fixed place outside any checkout.
2. Write `~/.config/brainlayer/alert-relay.json` from `scripts/fleet/alert-relay.example.json`, then
   `chmod 600` it. It holds the webhook URL, which is a secret; the relay refuses the file if anyone
   else can read it. `to` is the text after the arrow in each heading. A Mac without `ssh` is read
   directly. For the others, `ssh` is a host alias that already works without a password prompt.
3. Check everything without sending: `/usr/bin/python3 -I <script> --install-check`
4. Send one entry marked TEST to both outputs: `/usr/bin/python3 -I <script> --test`
5. Fill in `__SCRIPT__` and `__LOG_DIR__` in `scripts/fleet/com.etanhey.brainlayer-alert-relay.plist`,
   put it in `~/Library/LaunchAgents`, and load it with `launchctl bootstrap gui/$(id -u) <plist>`.

To remove it, run `launchctl bootout gui/$(id -u)/com.etanhey.brainlayer-alert-relay` and delete the
plist.

## Is the relay itself alive?

Every finished pass writes `heartbeat.json` in `state_dir`: `pass_at`, what each Mac looked like, and
what each output is still owed. If `pass_at` is over 10 minutes old, the relay is dead, stuck, or its
config was refused; `alert-relay.err.log` says which. Nothing reads the heartbeat yet.

A pass that takes over 5 minutes is killed, and a second pass never runs beside the first.
