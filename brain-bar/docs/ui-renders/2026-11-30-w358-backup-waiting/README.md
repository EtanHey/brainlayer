# Backup waiting with a late Drive copy

These light and dark fixture renders use a three-day-old Drive copy and a backup waiting for disk space.

| Page | Before, reviewed head `83a0ebc17` | After, review fix |
| --- | --- | --- |
| Overview | The Drive station says the backup is waiting, while the headline says “All good.” [Light](before/overview-light.png) · [Dark](before/overview-dark.png) | The headline explains that the Drive copy is late and gives the waiting reason. The Drive station is amber. [Light](after/overview-light.png) · [Dark](after/overview-dark.png) |
| Backups | The waiting reason appears in the timeline and the three-day age is neutral. [Light](before/backups-light.png) · [Dark](before/backups-dark.png) | The late-copy notice appears above the timeline, and the three-day age is amber. [Light](after/backups-light.png) · [Dark](after/backups-dark.png) |

The fixed views show no upload progress bar or report button for the waiting backup.
