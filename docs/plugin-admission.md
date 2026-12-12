# Plugin admission: how weight decides anything for plugin workloads

An inference job queues in a scheduler backend lane, where the profile's
`weight` decides how often it is served while lanes contend. A job that runs in
an **installed plugin** — `ask-selected-files`, `selected-text-tools`,
`file-organizer`, `event-extraction`, `media-transcription` and the other
external providers — never entered those lanes. It was handed to its worker the
moment it was accepted, so:

- every plugin ran as many jobs at once as callers submitted, and
- `weight` was a stored number that ordered nothing,

which is why a settings surface could only draw Enabled, Weight and Run-on
disabled for exactly the workloads a person starts by hand.

`omnitensor.plugin_admission.PluginAdmissionQueue` is the missing half.

## How it works

1. **A slot, not a queue ticket.** Before its worker call begins, a plugin job
   takes one of a bounded number of slots. The slot is held for the whole
   worker call and released when it settles. A pool released at dispatch would
   bound nothing.
2. **Stride selection.** When the pool is full, waiting profiles are ordered by
   the rule the scheduler already uses: the pending profile with the smallest
   pass value goes next, and its pass advances by `1 / weight`. A profile at
   weight 5 is therefore served about five times per weight-1 serve *while both
   have work waiting*. With no contention, weight changes nothing — there is
   nothing to order.
3. **Newcomers join at virtual time.** A profile that has just started waiting
   adopts the smallest pass currently tracked, so it cannot monopolise the pool
   "catching up" on service it never waited for.
4. **Disabled means held, not dropped.** A profile the policy rejects (its
   `enabled` is false, or the whole runtime is paused) keeps its place and its
   queued jobs. Its pass is clamped up to the pool's virtual time, so being
   held neither banks credit nor costs it any. Re-enabling it, or unpausing,
   kicks the pool immediately rather than waiting for a running job to finish.
5. **Cancelling while queued is free.** The worker call has not started, so
   there is nothing to stop and no slot to give back.
6. **However long the queue, a job waits.** The pool has no waiting bound: a
   plugin job waits here for a slot until it runs or is cancelled, and the
   pool never refuses one because others were submitted first. A
   waiting job holds no model and no worker, only its place in line; the width
   and the pressure gate below decide whether one more starts.

Policy for a plugin profile is adopted the first time the runtime discovers it
(`OmniTensorService._adopt_plugin_profiles`) and is persisted like any other
policy, so a plugin someone disabled or weighted stays that way across
restarts. Adoption increments the policy revision — a client holding the
previous revision refreshes, exactly as after any other policy change.

## Tuning

| Knob | Default | Ceiling | What it controls |
| --- | --- | --- | --- |
| `pluginSlots` (policy, `set-plugin-slots`) | 4 | none | Plugin jobs running at once, across every plugin |
| `OMNITENSOR_MEMORY_PRESSURE_PERCENT` | 80 | 99 | Memory-plus-swap use at which the pool narrows to one |
| `OMNITENSOR_CPU_PRESSURE_PERCENT` | 80 | 99 | Load per core reported as saturated; does not hold work by itself |

Choosing a value:

- **4 (default).** A plugin worker is a whole process, usually holding a model.
  Four is wide enough that ordinary use does not queue behind one long answer,
  and the pressure gate below decides whether a fifth would fit.
- **1.** Strict serialisation. Useful on a machine with one GPU and a large
  model, where two concurrent workers means both are slow or one is killed.
  Weight still orders who goes next.
- **8 or more.** Only with the memory to hold that many workers at once. Past
  the point where jobs stop waiting, weight stops meaning anything, because
  nothing contends.

It is policy, set by a client like the pause and the default GPU: send
`apply-command` `set-plugin-slots` with a `null` profile ID and a whole number
from 1, or `null` to hand the width back to the runtime. There is no ceiling:
the memory gate below is what says a host cannot start one more worker. The runtime
stores it in the policy file, applies it at once — a wider pool serves what
waits straight away, a narrower one lets running jobs finish — and publishes it
at `policy.pluginSlots` in the snapshot (absent while the runtime's own width
applies) and `portfolio.pluginSlots` in the acknowledgement. The runtime's own
width is always published as `policy.runtimePluginSlots`, so a client can say
what handing the choice back comes to without guessing it. It used to be the
unit environment variable `OMNITENSOR_PLUGIN_SLOTS`, which no client could
change; that variable is no longer read (OMNI-0676).

## Host pressure

The per-worker ceilings this service used to carry — a memory budget, a process
count, a descriptor count — are gone. They guessed, one worker at a time, what
the machine could hold, and guessed wrong in both directions: a 512 MiB memory
budget killed a Qwen worker that legitimately held 831 MB once its model had
loaded, while nothing at all stopped four such workers starting together.

What replaces them is one measurement of the whole host, taken at the moment a
slot would be handed out:

- **Memory including swap**, as a share of total memory plus total swap, using
  the kernel's own `MemAvailable` rather than free memory — reclaimable cache is
  available, not pressure. At or above `OMNITENSOR_MEMORY_PRESSURE_PERCENT` the
  pool narrows to **one** slot.
- **CPU**, as one-minute load average per core. Reported, and never holds work
  on its own: a pegged CPU is usually a job doing exactly what it was asked to.

Three properties worth knowing:

- **It narrows, it never closes.** One job always runs. The pressure is often
  somebody else's browser, and a runtime that stopped until an unrelated
  process let go would be worse than one that slows down.
- **Work waits rather than being refused.** A held job stays in the weighted
  queue and is served when there is room, in the order weight decides.
- **It cannot stop a single job from filling the machine.** Admission sees the
  host before the worker maps its model. The gate limits how many such loads
  happen at once; it does not predict the size of one.

An unreadable `/proc` reads as no pressure, which lets the runtime work on a
host whose `/proc` is not what this expects rather than stopping every job on
it.

## Reading it back

The published snapshot now carries a profile entry for every installed plugin,
not only for catalog workloads: `status` (`idle`, `running`, or `paused` when
policy holds it), `queued`, and a detail naming the weight it is waiting at.
That entry is also what tells a client the profile is governed at all — the
reason the three policy controls can be drawn live for plugins.
