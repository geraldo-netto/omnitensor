# Runtime snapshot

The runtime snapshot is contract version `1`, and every block the schema
declares is required: `version`, `generatedAt`, `devices`, `metrics`,
`profiles`, `alerts`, `inputs`, `selectedFiles`, `kernelTelemetry`,
`pluginTelemetry` and `policy`. There is no shorter version-one shape. A
document that leaves a block out — one written by an earlier runtime, or a
stored fixture from before the block existed — is refused by the schema rather
than read as an older dialect, and readers do not fall back to what they did
before a block was published.

`pluginTelemetry` has its own version. Version `1` contains one entry per
installed plugin, however many, sorted by plugin ID. Every entry has a fixed allowlist of health,
current-stage, artifact-readiness, queue/activity, timestamp, and
saturating-counter fields. Free-form diagnostic detail is not published. IDs,
error codes, timestamps and counters are bounded by the canonical schema; the
number of plugins and the queued and active job counts are not (OMNI-0702). The service registers every installed version-two plugin manifest, and
consumers inspect `pluginTelemetry.version` before using its entries.

## Consumers

OmniTensor validates every published document against
`schemas/runtime-snapshot.schema.json` before writing it. The desktop client
(`../xpuwlm`) and the Cinnamon panel (`../cinnamon-xpuwlm`) both refuse a
document that omits a required block, and say so as a malformed snapshot
rather than drawing defaults. A schema change is therefore made in all three
repositories together.

## Kernel telemetry (`kernelTelemetry`)

The version-one block publishes only aggregate run-queue and block-I/O
latency histograms plus monotonic counters. Series, bucket counts, names,
timestamps, details, and integer magnitudes are all bounded. Process, user,
cgroup, path, and payload identity is rejected by the helper reader before a
document can reach this contract.

`state` distinguishes a ready sample from an absent, unreachable, or invalid
helper. Those states carry empty measurements rather than invented zeroes: an
idle kernel and an unavailable probe are not the same observation.

The `resource-scheduler` collector consumes the same aggregate. It exposes
sample counts plus P50 and P95 log2-bucket upper bounds for the declared
run-queue and block-I/O histograms. This keeps model features fixed and bounded
while deterministic scheduling enforcement remains outside accelerator code.

## Input roots (`inputs`)

The `inputs` block states where a caller may stage a referenced input
buffer and how large one may be. It exists because a caller cannot discover
those paths any other way: a path outside the configured roots is refused with
the same answer as a path that does not exist, deliberately, so that refusals
cannot be used to probe the filesystem — and that also makes trial and error
useless for finding the right directory.

`roots` is bounded at eight entries and `maxBytes` restates the per-reference
byte ceiling the service enforces. Empty roots mean the service will read no
referenced file at all, which is the default: referencing a file is a
capability, not something that is on unless configured off.

The block is republished on every tick rather than fixed at startup, so a
consumer that cached it would keep offering a directory the service has stopped
reading.

## Plugin inventory (`DescribePlugins`)

The snapshot answers "what is the runtime doing"; it deliberately does not
answer "why is this profile doing nothing". That question needs what a plugin
*declares* against what it *has*, which is what `DescribePlugins` returns,
validated against `plugin-inventory.schema.json`.

Each entry carries the plugin's identity and source, its negotiated protocol
range and capabilities, its triggers, the readiness of every declared artifact
with the reason when one is not ready, and every declared permission with
whether it is currently granted. Declared-but-ungranted is reported explicitly
because that is the case a user can act on.

Two omissions are deliberate. Configuration **values** never appear — only the
declared schema — because a value can be a resolved secret; fields marked
`x-omnitensor-secret` are listed by name in `secretConfigurationKeys` so a
consumer renders a control rather than a value. And the document is built
entirely from installed metadata and artifact-store state: asking what a plugin
requires must never mean importing and running its code.

The method is read-only and takes no arguments, so it cannot be used to change
policy or to probe for a plugin that is not installed.

## Contract handshake (`DescribeContract`)

Every other method assumes the caller already knows what this service speaks.
Before this method existed there was no way to ask: a client called something
and read the failure, and "this service is older than you" arrives looking
exactly like "this service is broken" — a `method-unknown` error, or a refusal
code. Introspection does not close the gap either, because it enumerates
method *names*, and two services can both export `SubmitJob` while disagreeing
completely about what a submission looks like.

`DescribeContract` takes no arguments and returns a document validated against
`runtime-contract.schema.json`:

```json
{
  "version": 1,
  "methods": ["apply-command", "cancel-job", "describe-contract", "…"],
  "schemas": {"runtime-job-submit": 1, "runtime-snapshot": 1, "…": 1}
}
```

`version` is the version of this description, not of the contracts it
describes. `methods` is every method the control surface exports, including this
one — a handshake a client must already know another method to reach is not a
handshake. `schemas` maps each wire contract to the version its own schema
pins; a name absent from the map is a document this service does not speak.

Neither list is written by hand. `methods` is asserted against the methods
the control transport dispatches and `schemas` is read from the shipped schema
files, so a method or a contract added on one side cannot go unannounced on
the other. A schema pinning no version is omitted rather than guessed at: an
announced version nobody enforces is worse than no announcement.

The method is quota-guarded like every other, with the smallest allowance of
any of them, because a handshake is issued once per client per connection.

## Model calibration (`calibrations`, OMNI-0706)

`start-calibration` runs one workload's evaluation corpus on every installed
model the workload can select, one model at a time on the workload's chosen
GPU. No model is loaded in the service: the runtime starts
`omnitensor.benchmark.calibration_worker` in the sandbox a plugin worker gets,
with only the workload's render node mounted and the runtime's GPU lease held,
so a GPU fault ends the child and never the service. One workload calibrates at
a time; a second request is queued, not refused. `cancel-calibration` withdraws
a queued workload, stops the running one after the case in hand, and stops the
child at once when asked again. There is no per-case timeout and no output cap.

The snapshot's optional `calibrations` block carries the running calibration
(`active`: workload, model, model n of m, cases done of the corpus), the queue,
and per workload each model's last measurement: correct cases, rules score,
seconds per case, the corpus digest and when it was measured, or why the model
could not be measured. Results are kept in `calibrations.json` beside the
snapshot as each model finishes, so a cancelled calibration keeps every model
it measured.
