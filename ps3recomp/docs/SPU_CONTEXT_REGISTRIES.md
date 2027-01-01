# Per-context DMA and reservation ownership

The SPURS HLE retains a context for each workload/lane across scheduling quanta.
That count can exceed the physical SPU count even when only one policy executes
at a time. The previous global eight-entry MFC table assigned all later contexts
one shared engine; the coherence table omitted later reservation holders.
Retained contexts beyond that limit could therefore share DMA completion state
or miss reservation events when later workloads ran.

An MFC engine is now part of its context (`spu::mfc::MfcEngine`), so there is
nothing to look up, claim or release, and a zeroed context has a fresh engine.
The coherence list (`spu::coherency`) grows with the live reservation holders,
including contexts paused between policy quanta.

A context has one execution owner. It may be paused and resumed without losing
its engine, stalled-list state or registration. Its owner must stop accessing it
before release/reset/free, and unregister it from the coherence list first.

It does not prove full scheduler conformance. Inherited global workload/lane
caching, workload removal/finalization, raw-SPU restart, and stopping threads
before group destruction still need separate lifecycle review. The existing
unlocked coherence bitmap fast-path reads are unchanged. Missing registration
loses same-value and ABA invalidations that snapshot polling cannot reconstruct.

`cargo test -p perihelion-ctests --test spu` runs POSIX C fixtures. They cover
lists stalled in the same tag group of 12 contexts and their acknowledgement one
by one, 20 reservation holders, same-value/ABA stores, unregister/re-register and
range cleanup.
