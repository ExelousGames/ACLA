# Renderer audio

Import the singleton from `services/audio`. Keep prepared URLs, `TtsPack` objects,
and replay decisions in the component that owns them. Stop that component's
handles when replacing its content or unmounting.

```ts
const playback = audioManager.play({
    url: savedPack.audioDataUrl,
    type: 'voice',
    priority: 50,
    volume: 0.9,
    onComplete: (outcome) => { /* update this caller's presentation */ },
});
const outcome = await playback.finished;
```

`finished` always resolves with `completed`, `replaced`, `rejected`, `cancelled`,
or `failed` (including an `Error`). `stop()` cancels just that handle. Terminal
notifications run asynchronously, once, after resources have been released.

URL and WAV callers can supply `onLevel(level, positionMs)` to receive peak output amplitude
in [0, 1] and the media playback position. This creates a Web Audio analyser sampled every 16 ms while playback
is running; silence reports zero, and pause/wait resets the level. The meter and
audio context are disposed with the playback request. Callers without `onLevel`
retain ordinary media playback.

For repeated URL playback, create a player and prepare it when enabling the feature:

```ts
const player = audioManager.createPlayer('voice');
await player.prepare(); // Create and resume one media element, context and analyser.
const playback = player.play({ url: savedPack.audioDataUrl, priority: 25, onLevel });
// Later clips use player.play(...) and the same audio graph.
player.dispose(); // Cancel this player's active handle and close its context.
```

Each clip still competes through the same type/priority arbitration. Completion,
replacement, failure and `stop()` clear that clip's handlers and meter timer while
retaining the player's graph. Dispose the player when its owner is disabled or
unmounted. Ordinary `audioManager.play()` and stream resource lifetimes are unchanged.

There is one admitted request per type (`voice`, `music`, `alert`). A higher
priority, or a newer equal priority, replaces the incumbent. Lower priorities
are rejected. Other types continue independently. Audible voice multiplies
music's configured volume by 0.2; voice becoming idle or terminal restores it.

```ts
const stream = audioManager.createStream({
    type: 'voice', priority: 50, format: 'pcm16', sampleRate: 24000,
    onStart: () => { /* audible */ },
    onIdle: () => { /* no longer audible; still admitted */ },
});
stream.enqueuePcm16(chunk); // Mono little-endian PCM16 ArrayBuffer; copied on enqueue.
stream.finish();            // Close input and finish after all scheduled audio ends.
await stream.finished;
```

For sequential base64 WAV chunks, use `format: 'wav'` and
`enqueueBase64Wav(base64)`. Enqueue methods return `false` for invalidated or
finished handles. Streams first compete when a nonempty chunk arrives and keep
admission through silence until `finish()`, `stop()`, replacement, or failure.
Discarded streams never compete again. Explicit replay requires a new handle;
the caller's saved assets remain intact.

Local narrated graphs use `Tts`, which preserves `play()`/`stop()`.

## Verification

Run the renderer tests and the TypeScript checker.

```sh
npm test -- --watchAll=false --runInBand
npx tsc --noEmit
```
