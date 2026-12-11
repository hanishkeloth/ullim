# Voices

The local servers in `realtime/` speak with the recordings in this folder. None are included.

1. Record 5 to 30 seconds of one person speaking naturally, close to the microphone, in a quiet
   room. A phone voice memo works.
2. Save it here as `.wav`, `.flac` or `.mp3`, for example `voices/me.wav`.
3. Start the server. The file name is the voice name; `ko` and `en` mean the default voice (the
   first file by name, or the file in `ULLIM_VOICE`).

**Use only your own voice, or the voice of someone who gave you explicit consent.** Do not use a
voice to impersonate anyone or to make generated speech pass as a real recording.

The model copies the recording's quality: noise, room echo and pace come through. The cleaner the
recording, the cleaner the speech.

Recordings in this folder are ignored by git, so they are never pushed by accident.
