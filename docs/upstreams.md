# Upstream versions

Most filters are ported from another project. This table has the release whose output each filter is compared with, and the commit it was ported from. A commit with * was worked out later, from dates and the code.

| Filter | Upstream | Release | Ported from |
|---|---|---|---|
| [DeblockQED](filters/deblockqed.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) | 3.0.0 | [`de0ba4a`](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack/commit/de0ba4a1ab2c1aa1bdf8024e62d551402e2a2cf6) |

## Changes since

These upstream changes are newer than the port, and the filter here doesn't have them.

| Filter | Upstream change | Difference |
|---|---|---|
| [DeblockQED](filters/deblockqed.md) | [vs-jetpack](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack) [`4becec0`](https://github.com/Jaded-Encoding-Thaumaturgy/vs-jetpack/commit/4becec082c1c1990ac4d476bd26df5b1defe8b82) | `deblock_qed` no longer multiplies the strong difference by 1.01. |
